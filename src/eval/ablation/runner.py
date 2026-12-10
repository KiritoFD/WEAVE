"""Run fixed-checkpoint phase-A ablations on one explicitly selected device."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exp.deploy_v35 import P8_LOCKED_CFG
from exp.deploy_v35.eval_gate import _eval_eps_750, paired_cluster_bootstrap
from exp.deploy_v35.parity import load_rgb01_from_rel
from exp.deploy_v35.pipeline import make_optimized_pipeline
from exp.v35_final.common import make_v35_schedule
from src.eval.ablation.interventions import (analytic_draft, build_k_banks, choose_prototype,
                                             e_intervention, mean_prototype)
from src.eval.ablation.analysis import check_eval, factorial_bootstrap, matched_content_bootstrap
from src.eval.ablation.matrix import Arm, build_matrix
from src.eval.ablation.trajectory import integrate_ablation
from src.eval.runner import run_measure_batch_subprocess
from src.utils.protocol import EVAL_SEED, pick_wrong_cross_tid
from src.utils.runtime import read_json, save_json, sha256_file, utc
from src.eval.ablation.output import AblationPNGWriter


def hash_bundle(bundle: Path) -> dict:
    manifest_path = bundle / "manifest.json"
    manifest = read_json(manifest_path)
    entries = {}
    for name, expected in manifest["assets"].items():
        path = bundle / name
        digest = sha256_file(path)
        if path.stat().st_size != expected["bytes"] or digest != expected["sha256"]:
            raise ValueError(f"bundle asset identity mismatch: {path}")
        entries[name] = digest
    return {"manifest_sha256": sha256_file(manifest_path), "assets": entries}


def contract_hash(values: dict) -> str:
    encoded = json.dumps(values, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def random_routes(tasks: list[dict], seed: int, k: int = 8) -> dict[str, int]:
    return {task["task_id"]: int.from_bytes(
        hashlib.blake2b(f"{seed}:{task['task_id']}:k{k}".encode(), digest_size=8).digest(), "little"
    ) % k for task in tasks}


def phase_arms(families: set[str]) -> list[dict]:
    arms = [arm.to_dict() for arm in build_matrix()
            if arm.family in families and arm.family != "A5"]
    for knob in (.60, .85, 1.00, 1.25, 1.50):
        arms.append(Arm(f"base_p_s{round(knob * 100):03d}", "baseline", knob=knob).to_dict())
    for level in (.50, .75, .90, 1.00):
        arms.append(Arm(f"base_e_l{round(level * 100):03d}", "baseline", kind="e", knob=level,
                        analytic="A0").to_dict())
    if "A5" in families:
        for name, wrong_p, wrong_draft in (
                ("correct", False, False), ("wrong_p", True, False),
                ("wrong_draft", False, True), ("wrong_both", True, True)):
            for level in (.85, 1.00, 1.50):
                row = Arm(f"a5_{name}_s{round(level * 100):03d}", "A5", knob=level,
                          target=name).to_dict()
                row["wrong_p"], row["wrong_draft"] = wrong_p, wrong_draft
                arms.append(row)
    if len({arm["name"] for arm in arms}) != len(arms):
        raise ValueError("phase-A matrix has duplicate arm names")
    by_name = {arm["name"]: arm for arm in arms}
    for arm in arms:
        if arm["family"] == "A1" and arm["kind"] == "e":
            arm["anchor"] = "a1_e_only_a0_l090"
        elif arm["family"] == "A1":
            level = round(arm["knob"] * 100)
            start_name = "source" if arm["start"] == "source" else "e"
            arm["anchor"] = f"a1_{start_name}_a0_s{level:03d}"
        elif arm["family"] == "A2":
            arm["anchor"] = (f"base_p_s{round(arm['knob'] * 100):03d}"
                             if arm["routing"] in {"random", "anti", "mean"}
                             else f"a2_k8_s{round(arm['knob'] * 100):03d}")
        elif arm["family"] == "A3":
            arm["anchor"] = (f"base_e_l{round(arm['knob'] * 100):03d}" if arm["kind"] == "e"
                             else "base_p_s100")
        elif arm["family"] in {"A4", "A5"}:
            arm["anchor"] = f"base_p_s{round(arm['knob'] * 100):03d}"
        if arm.get("anchor") and arm["anchor"] not in by_name:
            raise ValueError(f"phase-A arm requires missing anchor: {arm['anchor']}")
    required = {arm["anchor"] for arm in arms if arm.get("anchor")}
    return [arm for arm in arms if arm["family"] in families or arm["name"] in required]


def smoke_arms(families: set[str]) -> list[dict]:
    representatives = {
        "A1": {"a1_e_full_luma_s100"},
        "A2": {"a2_random_s100", "a2_k1_s100", "a2_k8_s100"},
        "A3": {"a3_gate_locked_l075", "a3_no_route_l090"},
        "A4": {"a4_3b_nowsp_s100", "a4_no_q32_s100"},
        "A5": {"a5_wrong_both_s100"},
    }
    all_arms = phase_arms(families)
    selected_names = set().union(*(representatives[family] for family in families))
    arms = [arm for arm in all_arms if arm["name"] in selected_names]
    anchor_names = {arm["anchor"] for arm in arms if arm.get("anchor")}
    arms.extend(arm for arm in all_arms if arm["name"] in anchor_names
                and arm["name"] not in selected_names)
    if {arm["name"] for arm in arms} < selected_names:
        raise ValueError("smoke representative arm missing from phase-A matrix")
    return arms


def prepare_k_banks(output: Path, selected: set[str], production_bank: dict, device: str) -> dict[int, dict]:
    if "A2" not in selected:
        return {8: {**production_bank, "k_sub": 8}}
    bank_path = ROOT / "runs/v32_nodino/cache/k8_cnx417_bank.pt"
    scene_path = ROOT / "runs/v32_nodino/cache/cnx_stiefel_cache.pt"
    audit_path, cache_path = output / "k_bank_audit.json", output / "k_banks.pt"
    inputs = {"style_bank": sha256_file(bank_path), "scene_cache": sha256_file(scene_path)}
    if cache_path.is_file() != audit_path.is_file():
        raise ValueError("incomplete cached K-bank audit pair")
    if cache_path.is_file():
        audit = read_json(audit_path)
        if audit["inputs"] != inputs or sha256_file(cache_path) != audit["cache_sha256"]:
            raise ValueError("K-bank cache does not match its training feature sources")
        banks = torch.load(cache_path, map_location="cpu", weights_only=False)
        return {k: {**{name: value.to(device) if torch.is_tensor(value) else value
                       for name, value in bank.items()}, "k_sub": k}
                for k, bank in banks.items()}

    payload = torch.load(bank_path, map_location="cpu", weights_only=False)
    scene = torch.load(scene_path, map_location="cpu", weights_only=False)["train"]["cnx_gray"]
    from exp.v32_nodino import SEED_V32
    if (len(payload["core_idx_per_style"]) != 5
            or any(len(core) != 180 for core in payload["core_idx_per_style"])):
        raise ValueError("K sweep requires the five frozen train-side 180-painting style cores")
    banks = build_k_banks(payload["norm_417_all"], scene, payload["core_idx_per_style"],
                          (1, 2, 4, 8, 16), seed=SEED_V32, iters=35)
    raw_cosine = torch.nn.functional.cosine_similarity(
        banks[8]["sub_raw417"].flatten(0, 1),
        production_bank["sub_raw417"].cpu().float().flatten(0, 1), dim=1)
    scene_cosine = torch.nn.functional.cosine_similarity(
        banks[8]["sub_scene"].flatten(0, 1),
        production_bank["sub_scene"].cpu().float().flatten(0, 1), dim=1)
    banks[8] = {**{name: value.to(device) if torch.is_tensor(value) else value
                   for name, value in production_bank.items()}, "k_sub": 8}
    torch.save({k: {name: value.cpu() if torch.is_tensor(value) else value
                    for name, value in bank.items()} for k, bank in banks.items()}, cache_path)
    save_json(audit_path, {"inputs": inputs, "core_index_source": "k8_cnx417_bank.pt",
                           "feature_precision": str(payload["norm_417_all"].dtype),
                           "seed": SEED_V32, "iterations": 35,
                           "k8_source": "production_bundle",
                           "k_values": [1, 2, 4, 8, 16],
                           "k8_recluster_raw_min_cosine": float(raw_cosine.min()),
                           "k8_recluster_scene_min_cosine": float(scene_cosine.min()),
                           "cache_sha256": sha256_file(cache_path)})
    return {k: {**{name: value.to(device) if torch.is_tensor(value) else value
                   for name, value in bank.items()}, "k_sub": k}
            for k, bank in banks.items()}


def prepare_output_contract(output: Path, contract: dict) -> tuple[Path, dict]:
    output = output.resolve()
    manifest = output / "run_manifest.json"
    digest = contract_hash(contract)
    if output.exists() and any(output.iterdir()) and not manifest.is_file():
        raise FileExistsError(f"refusing to adopt nonempty output directory: {output}")
    if manifest.is_file() and read_json(manifest)["contract_sha256"] != digest:
        raise ValueError(f"output path belongs to a different experiment: {output}")
    if manifest.is_file():
        for path in output.rglob("*"):
            if not path.is_file() or path.name == "run_manifest.json":
                continue
            if path.is_relative_to(output / "png") or path.is_relative_to(output / "measured"):
                continue
            if path.is_relative_to(output / "arms"):
                continue
            if path.name in {"random_route_manifest.json", "k_banks.pt", "k_bank_audit.json"}:
                continue
            if path.name in {f"{family}_summary.json" for family in ("baseline", "A1", "A2", "A3", "A4", "A5")}:
                continue
            raise FileExistsError(f"unknown file inside ablation output contract: {path}")
    experiment = {"created_utc": read_json(manifest)["created_utc"] if manifest.is_file() else utc(),
                  **contract, "contract_sha256": digest}
    output.mkdir(parents=True, exist_ok=True)
    save_json(manifest, experiment)
    return manifest, experiment


@torch.inference_mode()
def generate_arm(pipe, arm: dict, tasks: list[dict], epsilon: torch.Tensor,
                 source_cache: dict[str, dict[str, torch.Tensor]], png_root: Path,
                 route_indices: dict[int, dict[str, int]], k_banks: dict[int, dict], *,
                 batch_size: int, metadata: dict, resume_generated: bool = False) -> Path:
    destination = png_root / arm["name"]
    writer = AblationPNGWriter(arm["name"], png_root, tasks,
                               kind=f"ablation_{arm['family']}",
                               contract_sha256=arm["contract_sha256"], metadata=metadata,
                               resume_unmanifested=True, resume_generated=resume_generated)
    if writer.complete:
        return destination

    artifact_path = png_root.parent / "arms" / f"{arm['name']}.json"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(json.dumps({**arm, "status": "running", **metadata},
                                        ensure_ascii=False, indent=2), encoding="utf-8")
    level, mode = float(arm["knob"]), arm["kind"]
    variant = arm["e_variant"] if arm["family"] == "A3" else "full"
    intervention = e_intervention(pipe, variant) if variant != "full" else nullcontext()
    with intervention:
        for offset in range(writer.n, len(tasks), batch_size):
            chunk = tasks[offset:offset + batch_size]
            device = pipe.device
            source = torch.stack([source_cache[t["source_rel_path"]]["z_s"] for t in chunk]).to(device)
            c64 = torch.stack([source_cache[t["source_rel_path"]]["c64"] for t in chunk]).to(device)
            layout = torch.stack([source_cache[t["source_rel_path"]]["g16"] for t in chunk]).to(device)
            q32 = torch.stack([source_cache[t["source_rel_path"]]["q16"] for t in chunk]).to(device)
            y16 = torch.stack([source_cache[t["source_rel_path"]]["y16"] for t in chunk]).to(device)
            source_style = torch.tensor([t["source_style_id"] for t in chunk], device=device, dtype=torch.long)
            target = torch.tensor([t["target_style_id"] for t in chunk], device=device, dtype=torch.long)
            wrong = pick_wrong_cross_tid(source_style, target)
            k = (int(arm["mask"][1:]) if arm["family"] == "A2" and arm["mask"].startswith("k")
                 else 8)
            random_k = torch.tensor([route_indices[k][t["task_id"]] for t in chunk], device=device)
            eps = epsilon[offset:offset + len(chunk)].to(device)

            if mode == "e":
                chosen_tid = wrong if arm["family"] == "A5" and arm.get("wrong_draft", False) else target
                latent = pipe._run_ecore(source, c64, q32, chosen_tid, level, eps)
                latent = analytic_draft(latent, chosen_tid, pipe.priors_a, arm["analytic"])
                rgb = pipe._decode_s10(latent)
            else:
                tid_p = wrong if arm["family"] == "A5" and arm.get("wrong_p", False) else target
                tid_d = wrong if arm["family"] == "A5" and arm.get("wrong_draft", False) else target
                if arm["start"] == "source":
                    start = analytic_draft(source, tid_d, pipe.priors_a, arm["analytic"])
                else:
                    schedule = make_v35_schedule(level, ws_mul=P8_LOCKED_CFG["ws_mul"],
                                                 wc_mul=P8_LOCKED_CFG["wc_mul"],
                                                 dtau0=P8_LOCKED_CFG["dtau0"])
                    e_lambda = float(schedule["draft_lambda"])
                    draft = pipe._run_ecore(source, c64, q32, tid_d,
                                            e_lambda, eps)
                    start = analytic_draft(draft, tid_d, pipe.priors_a, arm["analytic"])

                routing = arm["routing"] if arm["family"] in {"A2", "A4"} else "matched"
                mask = arm["mask"] if arm["family"] == "A2" else "none"
                bank = k_banks[k] if arm["family"] == "A2" else pipe.cnx_bank
                if arm["family"] == "A2" and routing == "mean":
                    style = mean_prototype(layout, tid_p, bank, mask)
                else:
                    style = choose_prototype(layout, tid_p, bank, random_k, routing, mask)[0]
                knob = make_v35_schedule(level, ws_mul=P8_LOCKED_CFG["ws_mul"],
                                         wc_mul=P8_LOCKED_CFG["wc_mul"],
                                         dtau0=P8_LOCKED_CFG["dtau0"])
                q_input = torch.zeros_like(q32) if arm["family"] == "A4" and arm["p_condition"] in {"no_q32", "no_struct"} else q32
                y_input = torch.zeros_like(y16) if arm["family"] == "A4" and arm["p_condition"] in {"no_y16", "no_struct"} else y16
                scale = (0.0 if arm["family"] == "A4" and arm["p_condition"] == "no_struct"
                         else float(knob["lscale"]))
                phi = float(knob["rescale_phi"] if arm["phi"] else 0.0)
                latent = integrate_ablation(
                    pipe, start, eps, y_input, q_input, tid_p, style,
                    tau0=float(knob["tau0"]), ws=float(knob["ws"]), wc=float(knob["wc"]),
                    wsp=float(knob["wsp"]), rescale_phi=phi, gamma=float(knob["gamma"]),
                    lscale=scale, steps=6, cfg_mode=arm["cfg"],
                )
                rgb = pipe._decode_s10(latent)
            writer.append([task["task_id"] for task in chunk], rgb)

    output_path = writer.finish()
    arm_artifact = {**arm, "status": "generated", **metadata}
    artifact_path.write_text(json.dumps(arm_artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", default="A1,A2,A3,A4,A5")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--bundle-dir", default=str(ROOT / "runs/deploy_bundle_v35"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--referee-batch", type=int, default=16)
    parser.add_argument("--compile-mode", default="reduce-overhead")
    parser.add_argument("--tasks", default="eval_protocol/tasks_750.json")
    parser.add_argument("--arms", default="")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    selected = {value.strip().upper() for value in args.families.split(",")}
    if not selected or selected - {"A1", "A2", "A3", "A4", "A5"}:
        parser.error("--families accepts A1,A2,A3,A4,A5")
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("phase-A CUDA execution requires the RTX 3060 device")

    output = Path(args.out_dir).resolve()
    bundle = Path(args.bundle_dir).resolve()
    bundle_identity = hash_bundle(bundle)
    checkpoint_identity = {path.name: sha256_file(path) for path in bundle.glob("*.pt")}
    tasks_all = read_json(ROOT / args.tasks)["tasks"]
    tasks = tasks_all[:8] if args.smoke else tasks_all
    epsilon = _eval_eps_750(len(tasks_all))[:len(tasks)]
    arms = phase_arms(selected)
    if args.arms:
        keep = {name.strip() for name in args.arms.split(",") if name.strip()}
        unknown = keep - {arm["name"] for arm in arms}
        if unknown:
            parser.error(f"--arms names are not in the phase-A matrix: {sorted(unknown)}")
        anchors = {arm["anchor"] for arm in arms if arm["name"] in keep and arm.get("anchor")}
        arms = [arm for arm in arms if arm["name"] in keep | anchors]
    if args.smoke:
        arms = smoke_arms(selected)

    source_ids = (ROOT / "exp/deploy_v35/pipeline.py", ROOT / "exp/deploy_v35/torch_opt.py",
                  ROOT / "exp/deploy_v35/eval_gate.py", ROOT / "src/model/e_core.py",
                  ROOT / "src/model/blocks.py", ROOT / "src/eval/ablation/runner.py",
                  ROOT / "src/eval/ablation/analysis.py", ROOT / "src/eval/ablation/interventions.py",
                  ROOT / "src/eval/ablation/matrix.py", ROOT / "src/eval/ablation/output.py",
                  ROOT / "src/eval/ablation/trajectory.py",
                  ROOT / "src/eval/measure.py", ROOT / "src/eval/metrics.py")
    experiment_contract = {
        "families": sorted(selected), "bundle_dir": str(bundle),
        "bundle": bundle_identity, "checkpoints": checkpoint_identity, "seed": args.seed,
        "epsilon_seed": EVAL_SEED, "tasks": [task["task_id"] for task in tasks],
        "mode": "smoke" if args.smoke else "full_test750", "device": args.device,
        "device_name": torch.cuda.get_device_name(torch.device(args.device)),
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "batch_size": args.batch_size, "referee_batch": args.referee_batch,
        "families_requested": sorted(selected),
        "task_file": args.tasks,
        "compile_mode": "" if args.smoke else args.compile_mode,
        "code": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in source_ids},
        "nominal_steps": 6, "solver_nfe": 7, "dual_cfg_branch_evaluations": 28,
        "schedule": P8_LOCKED_CFG,
    }
    manifest, experiment = prepare_output_contract(output, experiment_contract)

    random_k = {k: random_routes(tasks_all, args.seed, k) for k in (1, 2, 4, 8, 16)}
    save_json(output / "random_route_manifest.json", {"seed": args.seed, "task_k": random_k})
    selected_anchors = {arm["anchor"] for arm in arms if arm.get("anchor")}
    arms.extend(arm for arm in phase_arms(selected) if arm["family"] == "baseline"
                and arm["name"] in selected_anchors and arm["name"] not in {a["name"] for a in arms})
    for arm in arms:
        arm["contract_sha256"] = contract_hash({"run": experiment["contract_sha256"], "arm": arm})

    pipe = make_optimized_pipeline(bundle_dir=bundle, device=args.device, load_pcore=True,
                                   compile_mode=("" if args.smoke else args.compile_mode),
                                   compile_batches=(args.batch_size,))
    k_banks = prepare_k_banks(output, selected, pipe.cnx_bank, args.device)
    source_rel_paths = list(dict.fromkeys(task["source_rel_path"] for task in tasks))
    cache: dict[str, dict[str, torch.Tensor]] = {}
    with torch.inference_mode():
        for offset in range(0, len(source_rel_paths), args.batch_size):
            paths = source_rel_paths[offset:offset + args.batch_size]
            rgb = torch.stack([load_rgb01_from_rel(path) for path in paths]).to(pipe.device)
            source = pipe.prepare_source(rgb, need_y16=True)
            for i, path in enumerate(paths):
                cache[path] = {key: value[i].cpu() for key, value in source.items()}
                cache[path]["rgb01"] = rgb[i].cpu()

    image_root = output / "png"
    meta = {"run_manifest_sha256": sha256_file(manifest), "bundle_manifest_sha256": bundle_identity["manifest_sha256"],
            "checkpoint_sha256": checkpoint_identity, "random_route_seed": args.seed}
    for family in ["baseline", *sorted(selected)]:
        family_arms = [arm for arm in arms if arm["family"] == family]
        if not family_arms:
            continue
        if pipe is None:
            pipe = make_optimized_pipeline(bundle_dir=bundle, device=args.device, load_pcore=True,
                                           compile_mode=args.compile_mode,
                                           compile_batches=(args.batch_size,))
        for arm in family_arms:
            started = time.monotonic()
            path = generate_arm(pipe, arm, tasks, epsilon, cache, image_root, random_k, k_banks,
                                batch_size=args.batch_size, metadata=meta)
            print(f"[{family}] {arm['name']} tasks={len(tasks)} elapsed={time.monotonic() - started:.1f}s path={path}",
                  flush=True)
        if args.smoke:
            continue
        del pipe
        pipe = None
        gc.collect()
        torch.cuda.empty_cache()
        measured_items = [(image_root / arm["name"], output / "measured" / arm["name"], arm["name"])
                          for arm in family_arms]
        run_measure_batch_subprocess(measured_items, device=args.device,
                                     write_png=False, micro_batch=args.referee_batch)
        results = {}
        for arm in family_arms:
            results[arm["name"]] = check_eval(output / "measured" / arm["name"] / "eval.json", tasks)
            artifact_path = output / "arms" / f"{arm['name']}.json"
            artifact = read_json(artifact_path)
            artifact.update(status="measured", summary=results[arm["name"]])
            artifact_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
        paired_summary = {}
        for arm in family_arms:
            anchor = arm.get("anchor")
            anchor_eval = output / "measured" / anchor / "eval.json" if anchor else None
            if anchor_eval is not None and anchor_eval.is_file():
                paired = paired_cluster_bootstrap(output / "measured" / arm["name"] / "eval.json",
                                                  anchor_eval)
                paired_summary[arm["name"]] = {"anchor": anchor, "bootstrap": paired}
                save_json(output / "measured" / arm["name"] / "paired_vs_anchor.json",
                          {"anchor": anchor, "bootstrap": paired})
        if family == "A5":
            for level in (.85, 1.00, 1.50):
                paired_summary[f"s{round(level * 100):03d}_2x2"] = factorial_bootstrap(
                    output, level, seed=args.seed)
        if family == "A4":
            paired_summary["matched_content"] = matched_content_bootstrap(output, family_arms, seed=args.seed)
        if family == "A2":
            paired_summary["k_curves"] = {
                str(k): {arm["name"]: read_json(output / "measured" / arm["name"] /
                                                    "summary_arm.json")
                         for arm in family_arms if arm["name"].startswith(f"a2_k{k}_")}
                for k in (1, 2, 4, 8, 16)}
        save_json(output / f"{family}_summary.json", {
            "utc": utc(), "arms": {arm["name"]: read_json(output / "measured" / arm["name"] /
                                                            "summary_arm.json") for arm in family_arms},
            "paired_vs_anchor": paired_summary})
    del pipe
    print(f"{'SMOKE GENERATION' if args.smoke else 'PHASE A DONE'}: {output}", flush=True)


if __name__ == "__main__":
    main()
