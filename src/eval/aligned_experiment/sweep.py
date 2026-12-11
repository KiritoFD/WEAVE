"""A/B search for E00 x P00 using frozen, K1 + no-structure 2B inference."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from exp.deploy_v35.eval_gate import _eval_eps_750
from exp.deploy_v35.parity import load_rgb01_from_rel
from exp.deploy_v35.pipeline import _precompute_dpm2m_schedule, make_optimized_pipeline
from src.eval.ablation.cfg_branches import branch_spec, combine, eval_branches
from src.eval.aligned_experiment.scoring import build_scorer
from src.eval.metrics import enrich_rows
from src.train.core.support.analytic import reconstruct_analytic_draft
from src.utils.png_storage import validate_png_ids
from src.utils.protocol import EVAL_SEED, STYLES, load_tasks_750
from src.utils.raw_io import RawWriter
from src.utils.runtime import REPO, read_json, save_json, sha256_file, utc

GRID_LAMBDA = (0.70, 0.75, 0.80)
GRID_TAU = (0.62, 0.66, 0.70)
GUIDANCE = (0.90, 1.00, 1.10)
LATE_SCALE = (1.00, 1.10)
N_TASKS = 175
S_MIN, S_MAX = 0.60, 0.65


def _bss(dino_c: float, dino_s: float, top1: float) -> float:
    t_norm = (top1 - 0.20) / 0.80
    terms = (math.exp(-5.0 * dino_c), math.exp(-20.0 * (dino_s - 0.411641)),
             math.exp(-5.0 * t_norm))
    return -0.2 * math.log(sum(terms) / 3.0)


def stratified_task_subset(tasks: list[dict], sources_per_style: int = 7) -> list[dict]:
    sources = {}
    for task in tasks:
        sources.setdefault(task["source_stem"], (task["source_style_id"], task["source_rel_path"]))
    chosen = []
    for sid in range(len(STYLES)):
        group = sorted((stem, path) for stem, (style, path) in sources.items() if style == sid)
        if len(group) < sources_per_style:
            raise ValueError(f"need {sources_per_style} sources for {STYLES[sid]}, got {len(group)}")
        indices = np.linspace(0, len(group) - 1, sources_per_style, dtype=int)
        chosen.extend(group[int(i)][0] for i in indices)
    keep = set(chosen)
    subset = [task for task in tasks if task["source_stem"] in keep]
    ids = [task["task_id"] for task in subset]
    validate_png_ids(ids)
    if len(subset) != sources_per_style * len(STYLES) ** 2:
        raise ValueError(f"stratified subset is incomplete: {len(subset)} tasks")
    if len({task["source_stem"] for task in subset}) != len(chosen):
        raise ValueError("stratified subset contains duplicate source stems")
    return subset


@torch.inference_mode()
def integrate_k1_nostruct(pipe, ze_start, eps, y16, q32, target_tid, k1_style, *,
                          tau0, ws, wc, wsp, rescale_phi, gamma,
                          guidance_scale=1.0, late_scale=1.0, steps=6):
    """Integrate P with K1+No-Struct 2B and return latent plus all actual w_eff calls."""
    if pipe.fast_pcore is None:
        raise RuntimeError("K1+2B integration requires the optimized fast P-Core wrapper")
    if not 0.0 <= tau0 < 1.0 or steps != 6 or guidance_scale <= 0 or late_scale <= 0:
        raise ValueError("invalid frozen 6-step P recipe")
    batch, device = eps.shape[0], pipe.device
    z = (1.0 - float(tau0)) * eps + float(tau0) * ze_start
    spec = branch_spec("2b_nostruct", 0.0, batch, device)
    schedule = _precompute_dpm2m_schedule(steps, float(tau0), float(ws), float(wc),
                                          float(wsp), startup="midpoint")
    trace = []

    def evaluate(latent, row, phase, progress, t, ws_v, wc_v, wsp_v):
        fields = eval_branches(pipe.fast_pcore, latent, t, y16, q32, target_tid,
                               k1_style, float(gamma), spec, batch, device)
        scale_v = float(guidance_scale) * (float(late_scale) if progress >= 0.5 else 1.0)
        ws_eff, wsp_eff = float(ws_v) * scale_v, float(wsp_v) * scale_v
        velocity = combine(fields, "2b_nostruct", wc_v, ws_eff, wsp_eff)
        if rescale_phi > 0.0:
            ref_std = fields[0].flatten(1).std(1).view(batch, 1, 1, 1).clamp_min(1e-4)
            raw_std = velocity.flatten(1).std(1).view(batch, 1, 1, 1).clamp_min(1e-4)
            velocity = float(rescale_phi) * velocity * (ref_std / raw_std) + (1.0 - float(rescale_phi)) * velocity
        trace.append({"step": int(row["step"]), "phase": phase, "progress": float(progress),
                      "t": float(t), "ws": ws_eff, "wsp": wsp_eff, "w_eff": ws_eff + wsp_eff})
        return velocity

    previous = None
    for row in schedule:
        progress = float(row["p0"])
        v1 = evaluate(z, row, "start", progress, row["t0"], row["ws0"], row["wc0"], row["wsp0"])
        dt = float(row["dt"])
        if row["need_midpoint"]:
            pm = float(row["pm"])
            vm = evaluate(z + 0.5 * dt * v1, row, "midpoint", pm, row["tm"],
                          row["wsm"], row["wcm"], row["wspm"])
            z = z + dt * vm
        elif previous is not None:
            z = z + dt * (v1 + 0.5 * float(row["ratio_prev"]) * (v1 - previous))
        else:
            z = z + dt * v1
        previous = v1
    if len(trace) != steps + 1:
        raise ValueError(f"DPM2M midpoint schedule expected {steps + 1} evaluations, got {len(trace)}")
    return z, trace


def load_config(path: Path) -> dict:
    config = read_json(path)
    required = {"bundle_dir", "output_dir", "device", "batch_size", "compile_mode",
                "sources_per_style", "grid_lambda", "guidance_scale", "late_scale", "tau0_grid"}
    if set(config) != required:
        raise ValueError(f"config fields must exactly equal {sorted(required)}")
    if config["grid_lambda"] != list(GRID_LAMBDA) or config["tau0_grid"] != list(GRID_TAU):
        raise ValueError("A grid is frozen to lambda .70/.75/.80 x tau .62/.66/.70")
    if config["guidance_scale"] != list(GUIDANCE) or config["late_scale"] != list(LATE_SCALE):
        raise ValueError("B grid is frozen to full-curve x {0.9,1.0,1.1}, optional late x1.1")
    return config


def _load_tasks(config: dict) -> list[dict]:
    all_tasks = load_tasks_750()
    subset = stratified_task_subset(all_tasks, config["sources_per_style"])
    if len(subset) != N_TASKS:
        raise ValueError(f"this search freezes 7 sources/style x5 targets = {N_TASKS} tasks")
    return subset


def _summary(rows: list[dict]) -> dict:
    rows = enrich_rows(rows)
    groups = {"cross": [row for row in rows if row["is_cross"]],
              "same": [row for row in rows if not row["is_cross"]], "all": rows}
    result = {}
    for name, group in groups.items():
        dc = float(np.mean([row["dino_c"] for row in group]))
        ds = float(np.mean([row["dino_s"] for row in group]))
        top1 = float(np.mean([row["target_top1"] for row in group]))
        result[name] = {"n": len(group), "dino_c": dc, "dino_s": ds, "top1": top1,
                        "lpips": float(np.mean([row["lpips"] for row in group]))}
    result["all"]["bss"] = _bss(result["all"]["dino_c"], result["all"]["dino_s"],
                                  result["all"]["top1"])
    return result


def cpu_check(config: dict) -> dict:
    tasks = _load_tasks(config)
    schedule = _precompute_dpm2m_schedule(6, 0.66, 3.169, 3.2196, 1.783, startup="midpoint")
    trace = []
    for row in schedule:
        trace.append(float(row["ws0"] + row["wsp0"]))
        if row["need_midpoint"]:
            trace.append(float(row["wsm"] + row["wspm"]))
    if len(tasks) != 175 or sum(t["source_style_id"] != t["target_style_id"] for t in tasks) != 140:
        raise ValueError("stratified task contract must be 140 Cross + 35 Same")
    if len(trace) != 7 or not all(math.isfinite(weight) for weight in trace):
        raise ValueError("frozen schedule must log seven finite actual w_eff evaluations")
    if abs(trace[0] - 3.8822) > 1e-5:
        raise ValueError(f"A5 (.75,.66) anchor schedule mismatch: {trace[0]}")
    return {"tasks": 175, "cross": 140, "same": 35, "anchor": [0.75, 0.66],
            "anchor_w_eff": trace, "device_initialized": False}


def evaluate_sweep(config: dict, *, cpu_only: bool = False) -> dict:
    tasks = _load_tasks(config)
    if cpu_only:
        return cpu_check(config)
    device, output = config["device"], REPO / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    pipe = make_optimized_pipeline(bundle_dir=REPO / config["bundle_dir"], device=device,
                                   load_pcore=True, compile_mode=config["compile_mode"],
                                   compile_batches=(config["batch_size"],))
    eps_all = _eval_eps_750(750)
    task_indices = {task["task_id"]: index for index, task in enumerate(load_tasks_750())}
    eps = eps_all[[task_indices[task["task_id"]] for task in tasks]].to(device)
    score_outputs, referee_init_sec = build_scorer(device)
    sources = list(dict.fromkeys(task["source_rel_path"] for task in tasks))
    source_cache = {}
    for offset in range(0, len(sources), config["batch_size"]):
        paths = sources[offset:offset + config["batch_size"]]
        rgb = torch.stack([load_rgb01_from_rel(path) for path in paths]).to(device)
        encoded = pipe.prepare_source(rgb, need_y16=True)
        for index, path in enumerate(paths):
            source_cache[path] = {key: value[index].detach().cpu() for key, value in encoded.items()}
    all_ids = [task["task_id"] for task in tasks]
    subset_manifest = {"task_ids": all_ids, "sources_per_style": 7, "n_cross": 140,
                       "n_same": 35, "epsilon_seed": EVAL_SEED}
    save_json(output / "subset_manifest.json", subset_manifest)
    bank_path = REPO / "runs/v32_nodino/cache/k8_cnx417_bank.pt"
    bank = torch.load(bank_path, map_location="cpu", weights_only=False)
    if sha256_file(bank_path) != "481851e86278161bc7b77de2c514646e0d9f0ca0f5184412072783de710ff43a":
        raise ValueError("K1 prototype source differs from the frozen paper frontier bank")
    k1 = bank["sub_raw417"].mean(1).to(device)
    frozen_hashes = {"pcore.pt": "cb7dbaaef610309452ec48a95b50a1153405920880eb61408abb33243effbd16",
                     "ecore.pt": "08ee440630b796dc5c8b81f04bcbd461c3f9e5dae0d30b606dbcffef0c79af35",
                     "s10b_decoder.pt": "ac0bf25007d28b2234aa6afcfeab3dd35242f5aef69f9ed49194a9a2ba83a58d",
                     "k8_bank.pt": "481851e86278161bc7b77de2c514646e0d9f0ca0f5184412072783de710ff43a"}
    for name, expected in frozen_hashes.items():
        if sha256_file(REPO / config["bundle_dir"] / name) != expected:
            raise ValueError(f"bundle asset is not frozen P00 x E00: {name}")
    candidates = [(lam, tau) for lam in config["grid_lambda"] for tau in config["tau0_grid"]]
    common = {"ws": 3.169, "wc": 3.2196, "wsp": 1.783,
              "rescale_phi": 0.0, "gamma": 1.0, "lscale": 0.0}
    result = {"schema_version": 1, "created_utc": utc(), "config": config,
              "contract": {**subset_manifest, "bank": "mean of K8 sub_raw417, then K1 target prototype",
                           "integrator": "DPM2M 6 nominal steps, 7 velocity evaluations, true 2B",
                           "B_metric": "All generated/raw outputs judged by frozen FeatureStack"},
              "referee_init_sec": referee_init_sec,
              "weights": {name.removesuffix(".pt"): sha256_file(REPO / config["bundle_dir"] / name)
                          for name in frozen_hashes},
              "arms": []}
    raw_root = output / "raw"
    summaries = {}
    def run_candidate(phase, lam, tau, scale_g, late):
        name = f"{phase}_l{int(lam*100):03d}_t{int(tau*100):03d}_g{int(scale_g*100):03d}_late{int(late*100):03d}"
        writer = RawWriter(name, raw_root, kind="aligned_k1_nostruct_2b", expected_tasks=175,
                           png_compress_level=None)
        traces = []
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
        started = time.perf_counter()
        for offset in range(0, len(tasks), config["batch_size"]):
            group = tasks[offset:offset + config["batch_size"]]
            paths = [task["source_rel_path"] for task in group]
            source = torch.stack([source_cache[path]["z_s"] for path in paths]).to(device)
            c64 = torch.stack([source_cache[path]["c64"] for path in paths]).to(device)
            q32 = torch.stack([source_cache[path]["q16"] for path in paths]).to(device)
            y16 = torch.stack([source_cache[path]["y16"] for path in paths]).to(device)
            target = torch.tensor([task["target_style_id"] for task in group], device=device)
            eps_batch = eps[offset:offset + len(group)]
            ze = pipe._run_ecore(source, c64, q32, target, lam, eps_batch)
            ze = reconstruct_analytic_draft(ze, target, pipe.priors_a, mode="A3")
            latent, trace = integrate_k1_nostruct(
                pipe, ze, eps_batch, y16, q32, target, k1[target], tau0=tau,
                ws=common["ws"], wc=common["wc"], wsp=common["wsp"],
                rescale_phi=common["rescale_phi"], gamma=common["gamma"],
                guidance_scale=scale_g, late_scale=late, steps=6)
            traces.append(trace)
            writer.append([task["task_id"] for task in group], pipe._decode_s10(latent))
        torch.cuda.synchronize()
        generation_sec = time.perf_counter() - started
        trace = traces[0]
        if len(trace) != 7 or any(item != trace[0] for item in traces[1:]):
            raise ValueError(f"candidate {name} must log one complete seven-call trajectory")
        writer.finish(schedule={"lambda_E": lam, "tau0": tau, "steps": 6,
                                "guidance_scale": scale_g, "late_scale": late})
        generated, referee_sec = score_outputs(raw_root, name, tasks, device)
        generated["metrics"] = _summary(generated["rows"])
        record = {"candidate_id": name, "phase": phase, "lambda_E": lam, "tau0": tau,
                  "guidance_scale": scale_g, "late_scale": late,
                  "timing": {"generate_sec": generation_sec, "referee_sec": referee_sec,
                             "seconds_per_task": generation_sec / len(tasks),
                             "peak_vram_mb": torch.cuda.max_memory_allocated(device) / 2**20},
                  "trace": trace, "metrics": generated["metrics"], "eval_rows": generated["rows"]}
        summaries[(lam, tau, scale_g, late)] = record
        result["arms"].append(record)
        if phase == "A":
            completed = [arm for arm in result["arms"] if arm["phase"] == "A"]
            candidates_in_band = [arm for arm in completed
                                  if S_MIN <= arm["metrics"]["all"]["dino_c"] <= S_MAX]
            if candidates_in_band:
                provisional = max(candidates_in_band, key=lambda arm: arm["metrics"]["all"]["bss"])
                result["provisional_selected_A"] = {
                    key: provisional[key] for key in ("lambda_E", "tau0", "metrics", "candidate_id")}
        result["stage"] = ("A_search" if phase == "A" else "B_guidance")
        save_json(output / "sweep_progress.json", result)
        print(f"[{phase}] {name} generate={generation_sec:.2f}s referee={referee_sec:.2f}s "
              f"C={record['metrics']['all']['dino_c']:.4f} "
              f"S={record['metrics']['all']['dino_s']:.4f} "
              f"Top1={record['metrics']['all']['top1']:.4f} "
              f"BSS={record['metrics']['all']['bss']:.4f}", flush=True)
        return record

    for lam, tau in candidates:
        run_candidate("A", lam, tau, 1.0, 1.0)
    valid = [arm for arm in result["arms"]
             if S_MIN <= arm["metrics"]["all"]["dino_c"] <= S_MAX]
    if not valid:
        raise ValueError("no A candidate lies in frozen All175 DINO-C window [.60,.65]")
    selected_arm = max(valid, key=lambda arm: arm["metrics"]["all"]["bss"])
    result["selected_A"] = {key: selected_arm[key] for key in
                             ("lambda_E", "tau0", "metrics", "candidate_id")}
    result["selection_rule"] = "max All175 BSS within All175 DINO-C [.60,.65]"
    lam, tau = selected_arm["lambda_E"], selected_arm["tau0"]
    # Full-curve scaling is a distinct recipe: multiply both measured component weights.
    for scale_g in GUIDANCE:
        for late in LATE_SCALE:
            if scale_g == 1.0 and late == 1.0:
                anchor = next(arm for arm in result["arms"]
                              if arm["candidate_id"] == selected_arm["candidate_id"])
                result["arms"].append({**anchor,
                    "candidate_id": f"B_l{int(lam*100):03d}_t{int(tau*100):03d}_g100_late100",
                    "phase": "B", "reused_output_from": anchor["candidate_id"],
                    "timing": {"generate_sec": 0.0, "referee_sec": 0.0,
                               "peak_vram_mb": anchor["timing"]["peak_vram_mb"]}})
                continue
            run_candidate("B", lam, tau, scale_g, late)
    save_json(output / "sweep_summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cpu-check", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    print(json.dumps(evaluate_sweep(config, cpu_only=args.cpu_check), indent=2), flush=True)


if __name__ == "__main__":
    main()
