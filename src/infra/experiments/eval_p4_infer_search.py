"""Stage 2 of Round-4 8h plan: Independent 2B inference recipe search on P11_dc65_k8."""
from __future__ import annotations

import argparse
from pathlib import Path
import torch

from exp.deploy_v35 import P8_LOCKED_CFG
from exp.deploy_v35.eval_gate import _eval_eps_750
from exp.deploy_v35.pipeline import make_optimized_pipeline
from exp.v34_frontier.stage_a_startpoint import reconstruct_analytic_draft
from exp.v35_final import RawWriterV35
from exp.v35_final.common import make_v35_schedule
from src.eval.ablation.interventions import mean_prototype
from src.eval.measure import measure_batch
from src.eval.metrics import enrich_rows, summarize_rows
from src.eval.runner import summarize_measured_arm
from src.infra.experiments.eval_p1_2x2 import load_cached_sources, prepare_joint_bundle
from src.infra.experiments.eval_p3_schedule_search import integrate_2b_custom, stratified_subset, subset_metrics
from src.utils.runtime import read_json, save_json

ROOT = Path(__file__).resolve().parents[3]


def run_candidates(
    pipe, tasks: list[dict], source_cache: dict, epsilon: torch.Tensor,
    cands: list[dict], out_root: Path, batch_size: int, referee_batch: int,
) -> dict[str, dict]:
    raw_root, meas_root = out_root / "raw", out_root / "measured"
    pending = []
    for c in cands:
        name = c["name"]
        if (meas_root / name / "summary_arm.json").is_file():
            continue
        raw_dir = raw_root / name
        if not (raw_dir / "meta.json").is_file():
            writer = RawWriterV35(name, dec=None, device="cuda:0", raw_root=raw_root, expected_tasks=len(tasks))
            with torch.inference_mode():
                for offset in range(0, len(tasks), batch_size):
                    chunk = tasks[offset:offset + batch_size]
                    src_z = torch.stack([source_cache[t["source_rel_path"]]["z_s"] for t in chunk]).to("cuda:0")
                    c64 = torch.stack([source_cache[t["source_rel_path"]]["c64"] for t in chunk]).to("cuda:0")
                    layout = torch.stack([source_cache[t["source_rel_path"]]["g16"] for t in chunk]).to("cuda:0")
                    q32 = torch.stack([source_cache[t["source_rel_path"]]["q16"] for t in chunk]).to("cuda:0")
                    y16 = torch.stack([source_cache[t["source_rel_path"]]["y16"] for t in chunk]).to("cuda:0")
                    target = torch.tensor([t["target_style_id"] for t in chunk], device="cuda:0", dtype=torch.long)
                    eps = epsilon[offset:offset + batch_size].to("cuda:0")
                    ze = pipe._run_ecore(src_z, c64, q32, target, float(c["lam"]), eps)
                    ze_start = reconstruct_analytic_draft(ze, target, pipe.priors_a, mode="A3")
                    u_st = mean_prototype(layout, target, pipe.cnx_bank, "none")
                    latent, _ = integrate_2b_custom(
                        pipe, ze_start, eps, torch.zeros_like(y16), torch.zeros_like(q32), target, u_st,
                        tau0=float(c["tau0"]), ws=float(c["ws"]), wc=float(c["wc"]), wsp=float(c["wsp"]),
                        rescale_phi=float(c["rescale_phi"]), gamma=float(c["gamma"]),
                        w_mul=float(c["w_mul"]), late_boost=float(c["late_boost"]),
                    )
                    rgb = pipe._decode_s10(latent)
                    writer.write_batch(latent, chunk, rgb_override=rgb)
            writer.finalize(arm=name, holdout=False, schedule=c, fcfg=P8_LOCKED_CFG)
            print(f"GENERATED {name} ({len(tasks)} tasks)", flush=True)
        pending.append((raw_dir, meas_root / name, name))

    if pending:
        pairs = [(r, o) for r, o, _ in pending]
        raw_rows = measure_batch(pairs, device="cuda:0", write_png=False, limit=len(tasks), micro_batch=referee_batch)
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

    out = {}
    for c in cands:
        name = c["name"]
        s = read_json(meas_root / name / "summary_arm.json")
        out[name] = {**c, "summary": s, "all": subset_metrics(s)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e-arm", default="E00_pixel4_frozen")
    ap.add_argument("--p-arm", default="P11_dc65_k8")
    ap.add_argument("--output-dir", type=Path, default=Path("runs/p_temporal_dropout_8h_20261212/p11_infer_search"))
    ap.add_argument("--n-sources", type=int, default=40)  # 200 tasks
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--referee-batch", type=int, default=64)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = (ROOT / args.output_dir) if not args.output_dir.is_absolute() else args.output_dir
    if args.smoke:
        out_dir = ROOT / "runs/p4_infer_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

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

    def _mk(name: str, lam: float, tau0: float, w_mul: float, late_boost: float) -> dict:
        return {**base90, "name": name, "lam": lam, "tau0": tau0, "w_mul": w_mul, "late_boost": late_boost}

    if args.smoke:
        cands = [_mk("I00_base", 0.80, 0.70, 1.10, 0.00), _mk("I01_lam85", 0.85, 0.70, 1.10, 0.00)]
    else:
        cands = [
            _mk("I00_base", 0.80, 0.70, 1.10, 0.00),
            _mk("I01_lam85", 0.85, 0.70, 1.10, 0.00),
            _mk("I02_lam90", 0.90, 0.70, 1.10, 0.00),
            _mk("I03_t67", 0.80, 0.67, 1.10, 0.00),
            _mk("I04_t73", 0.80, 0.73, 1.10, 0.00),
            _mk("I05_w120", 0.80, 0.70, 1.20, 0.00),
            _mk("I06_w100", 0.80, 0.70, 1.00, 0.00),
            _mk("I07_late10", 0.80, 0.70, 1.10, 0.10),
            _mk("I08_late20", 0.80, 0.70, 1.10, 0.20),
        ]

    res1 = run_candidates(pipe, tasks, source_cache, epsilon, cands, out_dir / "stage2", args.batch_size, args.referee_batch)

    if not args.smoke:
        best_lam = max(["I00_base", "I01_lam85", "I02_lam90"], key=lambda k: res1[k]["all"]["bss"])
        best_tau = max(["I00_base", "I03_t67", "I04_t73"], key=lambda k: res1[k]["all"]["bss"])
        best_w = max(["I00_base", "I05_w120", "I06_w100"], key=lambda k: res1[k]["all"]["bss"])
        best_late = max(["I00_base", "I07_late10", "I08_late20"], key=lambda k: res1[k]["all"]["bss"])
        combos = [
            _mk("I09_combo1", res1[best_lam]["lam"], res1[best_tau]["tau0"], res1[best_w]["w_mul"], 0.00),
            _mk("I10_combo2", res1[best_lam]["lam"], res1[best_tau]["tau0"], res1[best_w]["w_mul"],
                res1[best_late]["late_boost"] if res1[best_late]["late_boost"] > 0 else 0.10),
        ]
        res2 = run_candidates(pipe, tasks, source_cache, epsilon, combos, out_dir / "stage2", args.batch_size, args.referee_batch)
        res1.update(res2)

    best = max(res1.values(), key=lambda v: v["all"]["bss"])
    best_recipe = {
        "name": best["name"],
        "lam_star": best["lam"],
        "tau0_star": best["tau0"],
        "d_lam": round(best["lam"] - float(base90["draft_lambda"]), 4),
        "d_tau0": round(best["tau0"] - float(base90["tau0"]), 4),
        "w_mul": best["w_mul"],
        "late_boost": best["late_boost"],
        "metrics_200": best["all"],
    }
    save_json(out_dir / "best_p11_recipe.json", best_recipe)

    lines = ["# Stage 2: P11 Independent 2B Inference Search (200-task)\n",
             "| Arm | lam | tau0 | w_mul | late_boost | C | S | Top-1 | LPIPS | BSS |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for v in res1.values():
        a = v["all"]
        lines.append(
            f"| {v['name']} | {v['lam']:.2f} | {v['tau0']:.2f} | {v['w_mul']:.2f} | {v['late_boost']:.2f} | "
            f"{a['dino_c']:.4f} | {a['dino_s']:.4f} | {a['csd_top1']*100:.2f}% | {a['lpips']:.4f} | **{a['bss']:.4f}** |"
        )
    lines.append(f"\n**Selected P11 Recipe**: `{best['name']}` (`lam={best_recipe['lam_star']}`, `tau0={best_recipe['tau0_star']}`, `w_mul={best_recipe['w_mul']}`, `late_boost={best_recipe['late_boost']}`)\n")
    (out_dir / "P11_INFER_SEARCH_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("P4 INFER SEARCH DONE ->", out_dir / "best_p11_recipe.json")


if __name__ == "__main__":
    main()
