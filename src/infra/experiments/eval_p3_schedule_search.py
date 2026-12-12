"""Stage 0 & 1 of 10h plan: Schedule audit + Exp A (lambda_E x tau0) + Exp B (2B guidance) on 150-task stratified subset."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from exp.deploy_v35 import P8_LOCKED_CFG
from exp.deploy_v35.eval_gate import _eval_eps_750
from exp.deploy_v35.pipeline import _precompute_dpm2m_schedule, make_optimized_pipeline
from exp.v34_frontier.stage_a_startpoint import reconstruct_analytic_draft
from exp.v35_final import RawWriterV35
from exp.v35_final.common import make_v35_schedule
from src.eval.ablation.cfg_branches import branch_spec, combine, eval_branches
from src.eval.ablation.interventions import mean_prototype
from src.eval.measure import measure_batch
from src.eval.metrics import enrich_rows, summarize_rows
from src.eval.runner import summarize_measured_arm
from src.infra.experiments.eval_p1_2x2 import bss, load_cached_sources, prepare_joint_bundle
from src.utils.protocol import EVAL_SEED
from src.utils.runtime import read_json, save_json


def subset_metrics(s: dict) -> dict[str, float]:
    c6 = s.get("cross600") or s["cross"]
    s1 = s.get("same150") or s["same"]
    dc = 0.8 * c6["dino_c"] + 0.2 * s1["dino_c"]
    ds = 0.8 * c6["dino_s"] + 0.2 * s1["dino_s"]
    t1 = 0.8 * c6["csd_top1"] + 0.2 * s1["csd_top1"]
    lp = 0.8 * c6["lpips"] + 0.2 * s1["lpips"]
    return {"dino_c": dc, "dino_s": ds, "csd_top1": t1, "lpips": lp, "bss": bss(dc, ds, t1)}

ROOT = Path(__file__).resolve().parents[3]


def stratified_subset(tasks: list[dict], n_sources: int) -> list[dict]:
    """Select n_sources (6 per source style -> n_sources * 5 tasks) preserving all 5 target styles."""
    by_src: dict[str, list[dict]] = {}
    for t in tasks:
        by_src.setdefault(t["source_stem"], []).append(t)
    by_style: dict[int, list[str]] = {i: [] for i in range(5)}
    for stem, rows in by_src.items():
        by_style[rows[0]["source_style_id"]].append(stem)
    per_style = max(1, n_sources // 5)
    chosen = []
    for i in range(5):
        chosen.extend(by_style[i][:per_style])
    chosen_set = set(chosen)
    return [t for t in tasks if t["source_stem"] in chosen_set]


@torch.inference_mode()
def integrate_2b_custom(pipe, ze, eps, y16, q32, tid, u_style, *, tau0, ws, wc, wsp,
                        rescale_phi, gamma, w_mul=1.0, late_boost=0.0, steps=6):
    batch, device = eps.shape[0], pipe.device
    tau = float(tau0)
    z = (1.0 - tau) * eps + tau * ze
    spec = branch_spec("2b_nostruct", 0.0, batch, device)
    sched = _precompute_dpm2m_schedule(steps, tau, ws, wc, wsp, startup="midpoint")
    w_eff_trace = []
    for row in sched:
        m0 = float(w_mul) * (1.0 + float(late_boost) if row["p0"] >= 0.5 else 1.0)
        mm = float(w_mul) * (1.0 + float(late_boost) if row["pm"] >= 0.5 else 1.0)
        row["w_eff0"] = (row["ws0"] + row["wsp0"]) * m0
        row["w_effm"] = (row["wsm"] + row["wspm"]) * mm
        row["ws0"], row["wsp0"] = row["ws0"] * m0, row["wsp0"] * m0
        row["wsm"], row["wspm"] = row["wsm"] * mm, row["wspm"] * mm
        w_eff_trace.append({"step": row["step"], "p0": round(row["p0"], 4), "w_eff0": round(row["w_eff0"], 4),
                            "pm": round(row["pm"], 4), "w_effm": round(row["w_effm"], 4)})

    fast = pipe.fast_pcore
    def step(zz, t_val, wc_v, ws_v, wsp_v):
        fields = eval_branches(fast, zz, t_val, y16, q32, tid, u_style, gamma, spec, batch, device)
        vel = combine(fields, "2b_nostruct", wc_v, ws_v, wsp_v)
        if rescale_phi > 0.0:
            s_ref = fields[0].flatten(1).std(1).view(batch, 1, 1, 1).clamp_min(1e-4)
            s_raw = vel.flatten(1).std(1).view(batch, 1, 1, 1).clamp_min(1e-4)
            vel = rescale_phi * vel * (s_ref / s_raw) + (1.0 - rescale_phi) * vel
        return vel

    prev = None
    for row in sched:
        v1 = step(z, row["t0"], row["wc0"], row["ws0"], row["wsp0"])
        dt = row["dt"]
        if row["need_midpoint"]:
            z = z + dt * step(z + 0.5 * dt * v1, row["tm"], row["wcm"], row["wsm"], row["wspm"])
        elif prev is not None:
            z = z + dt * (v1 + 0.5 * row["ratio_prev"] * (v1 - prev))
        else:
            z = z + dt * v1
        prev = v1
    return z, w_eff_trace


def run_and_score_subset(pipe, tasks, source_cache, epsilon, candidates: list[dict],
                         out_dir: Path, batch_size: int, referee_batch: int) -> dict[str, dict]:
    raw_root = out_dir / "raw"
    meas_root = out_dir / "measured"
    pending = []
    traces = {}
    for c in candidates:
        name = c["name"]
        sp = meas_root / name / "summary_arm.json"
        if sp.is_file():
            continue
        raw_dir = raw_root / name
        if not (raw_dir / "meta.json").is_file():
            writer = RawWriterV35(name, dec=None,
                                  device="cuda:0", raw_root=raw_root, expected_tasks=len(tasks))
            with torch.inference_mode():
                for offset in range(0, len(tasks), batch_size):
                    chunk = tasks[offset:offset + batch_size]
                    src_z = torch.stack([source_cache[t["source_rel_path"]]["z_s"] for t in chunk]).to("cuda:0")
                    c64 = torch.stack([source_cache[t["source_rel_path"]]["c64"] for t in chunk]).to("cuda:0")
                    layout = torch.stack([source_cache[t["source_rel_path"]]["g16"] for t in chunk]).to("cuda:0")
                    q32 = torch.stack([source_cache[t["source_rel_path"]]["q16"] for t in chunk]).to("cuda:0")
                    y16 = torch.stack([source_cache[t["source_rel_path"]]["y16"] for t in chunk]).to("cuda:0")
                    target = torch.tensor([t["target_style_id"] for t in chunk], device="cuda:0", dtype=torch.long)
                    eps = epsilon[offset:offset + len(chunk)].to("cuda:0")
                    draft = pipe._run_ecore(src_z, c64, q32, target, float(c["lam"]), eps)
                    start = reconstruct_analytic_draft(draft, target, pipe.priors_a, mode="A3")
                    style = mean_prototype(layout, target, pipe.cnx_bank, "none")
                    latent, w_trace = integrate_2b_custom(
                        pipe, start, eps, torch.zeros_like(y16), torch.zeros_like(q32), target, style,
                        tau0=float(c["tau0"]), ws=float(c["ws"]), wc=float(c["wc"]), wsp=float(c["wsp"]),
                        rescale_phi=float(c["rescale_phi"]), gamma=float(c["gamma"]),
                        w_mul=float(c.get("w_mul", 1.0)), late_boost=float(c.get("late_boost", 0.0)),
                    )
                    traces[name] = w_trace
                    rgb = pipe._decode_s10(latent)
                    writer.write_batch(latent, chunk, rgb_override=rgb)
            writer.finalize(arm=name, holdout=False, schedule=c, fcfg=P8_LOCKED_CFG)
            print(f"GENERATED {name} ({len(tasks)} tasks)", flush=True)
        pending.append((raw_dir, meas_root / name, name))

    if pending:
        pairs = [(r, o) for r, o, _ in pending]
        raw_rows = measure_batch(pairs, device="cuda:0", write_png=False,
                                 limit=len(tasks), micro_batch=referee_batch)
        for (raw, out, name), rows in zip(pending, raw_rows):
            rows = enrich_rows(rows)
            summary = summarize_rows(rows, require_full=False, expected_sources=max(1, len(tasks) // 5))
            save_json(Path(out) / "eval.json", {
                "n_total": len(rows), "n_cross": sum(r["is_cross"] for r in rows),
                "n_same": sum(not r["is_cross"] for r in rows),
                "task_ids": [r["task_id"] for r in rows],
                "rows": rows, "summary": summary,
            })
            save_json(Path(out) / "summary_arm.json", summarize_measured_arm(name, Path(out), expected_total=len(tasks)))

    res = {}
    for c in candidates:
        name = c["name"]
        s = read_json(meas_root / name / "summary_arm.json")
        res[name] = {**c, "w_eff_trace": traces.get(name, []), "summary": s, "all": subset_metrics(s)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e-arm", default="E00_pixel4_frozen")
    ap.add_argument("--p-arm", default="P00_b64_frozen")
    ap.add_argument("--output-dir", type=Path, default=Path("runs/p_2b_aligned_10h_20261212/schedule_search"))
    ap.add_argument("--n-sources", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--referee-batch", type=int, default=64)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = (ROOT / args.output_dir) if not args.output_dir.is_absolute() else args.output_dir
    if args.smoke:
        out_dir = ROOT / "runs/p3_sched_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stage 0: Schedule audit
    audit = {f"{s:.2f}": make_v35_schedule(s, ws_mul=P8_LOCKED_CFG["ws_mul"],
                                           wc_mul=P8_LOCKED_CFG["wc_mul"], dtau0=P8_LOCKED_CFG["dtau0"])
             for s in (0.75, 0.80, 0.85, 0.90, 0.95, 1.00)}
    save_json(out_dir / "schedule_audit.json", audit)

    all_tasks = read_json(ROOT / "eval_protocol/tasks_750.json")["tasks"]
    tasks = stratified_subset(all_tasks, 5 if args.smoke else args.n_sources)
    eps_all = _eval_eps_750(len(all_tasks))
    id_to_idx = {t["task_id"]: i for i, t in enumerate(all_tasks)}
    epsilon = torch.stack([eps_all[id_to_idx[t["task_id"]]] for t in tasks])

    bundle_dir = out_dir / "joint_bundle"
    prepare_joint_bundle(args.e_arm, args.p_arm, bundle_dir)
    pipe = make_optimized_pipeline(bundle_dir=bundle_dir, device="cuda:0", load_pcore=True, compile_mode="")
    source_cache = load_cached_sources(pipe, tasks, args.batch_size)

    base90 = make_v35_schedule(0.90, ws_mul=P8_LOCKED_CFG["ws_mul"],
                               wc_mul=P8_LOCKED_CFG["wc_mul"], dtau0=P8_LOCKED_CFG["dtau0"])

    # Exp A: lambda_E x tau0
    lams = [0.70, 0.75] if args.smoke else [0.70, 0.75, 0.80]
    taus = [0.66] if args.smoke else [0.62, 0.66, 0.70]
    exp_a_cands = []
    for lam in lams:
        for t0 in taus:
            exp_a_cands.append({
                "name": f"A_lam{round(lam*100)}_t{round(t0*100)}",
                "lam": lam, "tau0": t0,
                "ws": base90["ws"], "wc": base90["wc"], "wsp": base90["wsp"],
                "rescale_phi": base90["rescale_phi"], "gamma": base90["gamma"],
                "w_mul": 1.0, "late_boost": 0.0,
            })
    res_a = run_and_score_subset(pipe, tasks, source_cache, epsilon, exp_a_cands, out_dir / "exp_a",
                                 args.batch_size, args.referee_batch)

    in_band = [v for v in res_a.values() if 0.60 <= v["all"]["dino_c"] <= 0.65]
    best_a = max(in_band, key=lambda v: v["all"]["bss"]) if in_band else min(
        res_a.values(), key=lambda v: abs(v["all"]["dino_c"] - 0.625) - 0.5 * v["all"]["bss"]
    )

    # Exp B: 2B style guidance
    b_specs = [("B_mul090", 0.90, 0.0), ("B_mul100", 1.00, 0.0)] if args.smoke else [
        ("B_mul090", 0.90, 0.0), ("B_mul100", 1.00, 0.0), ("B_mul110", 1.10, 0.0), ("B_late10", 1.00, 0.10)
    ]
    exp_b_cands = [{
        "name": bname, "lam": best_a["lam"], "tau0": best_a["tau0"],
        "ws": base90["ws"], "wc": base90["wc"], "wsp": base90["wsp"],
        "rescale_phi": base90["rescale_phi"], "gamma": base90["gamma"],
        "w_mul": w_mul, "late_boost": lb,
    } for bname, w_mul, lb in b_specs]
    res_b = run_and_score_subset(pipe, tasks, source_cache, epsilon, exp_b_cands, out_dir / "exp_b",
                                 args.batch_size, args.referee_batch)

    in_band_b = [v for v in res_b.values() if 0.58 <= v["all"]["dino_c"] <= 0.66]
    best_b = max(in_band_b or list(res_b.values()), key=lambda v: v["all"]["bss"])

    best_recipe = {
        "base90": base90,
        "lam_star": best_b["lam"],
        "tau0_star": best_b["tau0"],
        "d_lam": round(best_b["lam"] - float(base90["draft_lambda"]), 4),
        "d_tau0": round(best_b["tau0"] - float(base90["tau0"]), 4),
        "w_mul": best_b["w_mul"],
        "late_boost": best_b["late_boost"],
        "w_eff_trace": best_b["w_eff_trace"],
        "selected_from": best_b["name"],
        "subset_metrics": best_b["all"],
    }
    save_json(out_dir / "best_recipe.json", best_recipe)

    lines = ["# Stage 0 & 1: Schedule Audit & 2B Inference Search\n"]
    lines.append("## Experiment A (lambda_E x tau0)\n| Arm | lam | tau0 | C | S | Top-1 | LPIPS | BSS |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for v in res_a.values():
        a = v["all"]
        lines.append(f"| {v['name']} | {v['lam']:.2f} | {v['tau0']:.2f} | {a['dino_c']:.4f} | {a['dino_s']:.4f} | {a['csd_top1']*100:.2f}% | {a['lpips']:.4f} | **{a['bss']:.4f}** |")
    lines.append("\n## Experiment B (2B Guidance)\n| Arm | w_mul | late_boost | C | S | Top-1 | LPIPS | BSS |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for v in res_b.values():
        a = v["all"]
        lines.append(f"| {v['name']} | {v['w_mul']:.2f} | {v['late_boost']:.2f} | {a['dino_c']:.4f} | {a['dino_s']:.4f} | {a['csd_top1']*100:.2f}% | {a['lpips']:.4f} | **{a['bss']:.4f}** |")
    lines.append(f"\n**Selected Recipe**: `{best_b['name']}` (`lam={best_recipe['lam_star']}`, `tau0={best_recipe['tau0_star']}`, `d_lam={best_recipe['d_lam']}`, `d_tau0={best_recipe['d_tau0']}`, `w_mul={best_recipe['w_mul']}`, `late_boost={best_recipe['late_boost']}`)\n")
    (out_dir / "SCHEDULE_SEARCH_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("SCHEDULE SEARCH DONE ->", out_dir / "best_recipe.json")


if __name__ == "__main__":
    main()
