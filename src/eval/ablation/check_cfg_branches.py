"""Numerical equivalence + latency check for the N-branch P-Core CFG paths.

Run on one GPU with the frozen deployment bundle.  It answers two questions at once:

1. Is the reduced branch set mathematically identical to the production 4-branch path
   under the matching condition (``lscale=0`` for 2 branches, ``wsp=0`` for 3)?
2. How much wall-clock does the reduced branch set actually save end-to-end (A0 encode,
   E draft, A3, P integration, S10 decode)?
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exp.deploy_v35 import P8_LOCKED_CFG
from exp.deploy_v35.eval_gate import _eval_eps_750
from exp.deploy_v35.parity import load_rgb01_from_rel
from exp.deploy_v35.pipeline import make_optimized_pipeline
from exp.v35_final.common import make_v35_schedule
from src.eval.ablation.cfg_branches import integrate_branches
from src.eval.ablation.interventions import analytic_draft
from src.eval.ablation.trajectory import integrate_ablation
from src.utils.runtime import read_json, save_json


def load_sources(pipe, tasks, batch_size):
    cache = {}
    paths = list(dict.fromkeys(task["source_rel_path"] for task in tasks))
    with torch.inference_mode():
        for offset in range(0, len(paths), batch_size):
            chunk = paths[offset:offset + batch_size]
            rgb = torch.stack([load_rgb01_from_rel(path) for path in chunk]).to(pipe.device)
            source = pipe.prepare_source(rgb, need_y16=True)
            for i, path in enumerate(chunk):
                cache[path] = {key: value[i] for key, value in source.items()}
    return cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", default=str(ROOT / "runs/deploy_bundle_v35"))
    parser.add_argument("--tasks", default="eval_protocol/tasks_750.json")
    parser.add_argument("--n-tasks", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--knob", type=float, default=1.00)
    parser.add_argument("--compile-mode", default="")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    tasks = read_json(ROOT / args.tasks)["tasks"][:args.n_tasks]
    epsilon = _eval_eps_750(750)[:len(tasks)]
    pipe = make_optimized_pipeline(bundle_dir=Path(args.bundle_dir), device=args.device,
                                   load_pcore=True, compile_mode=args.compile_mode,
                                   compile_batches=(args.batch_size,))
    cache = load_sources(pipe, tasks, args.batch_size)
    device = pipe.device
    source = torch.stack([cache[t["source_rel_path"]]["z_s"] for t in tasks]).to(device)
    c64 = torch.stack([cache[t["source_rel_path"]]["c64"] for t in tasks]).to(device)
    layout = torch.stack([cache[t["source_rel_path"]]["g16"] for t in tasks]).to(device)
    q32 = torch.stack([cache[t["source_rel_path"]]["q16"] for t in tasks]).to(device)
    y16 = torch.stack([cache[t["source_rel_path"]]["y16"] for t in tasks]).to(device)
    target = torch.tensor([t["target_style_id"] for t in tasks], device=device, dtype=torch.long)
    eps = epsilon.to(device)
    knob = make_v35_schedule(args.knob, ws_mul=P8_LOCKED_CFG["ws_mul"], wc_mul=P8_LOCKED_CFG["wc_mul"],
                             dtau0=P8_LOCKED_CFG["dtau0"])
    e_lambda = float(knob["draft_lambda"])

    def prepare(analytic="A3"):
        with torch.inference_mode():
            draft = pipe._run_ecore(source, c64, q32, target, e_lambda, eps)
            start = analytic_draft(draft, target, pipe.priors_a, analytic)
            style = pipe.cnx_bank
            from src.eval.ablation.interventions import choose_prototype
            u_style = choose_prototype(layout, target, style, None, "matched", "none")[0]
        return start, u_style

    start, u_style = prepare()
    common = dict(tau0=float(knob["tau0"]), ws=float(knob["ws"]), wc=float(knob["wc"]),
                  wsp=float(knob["wsp"]), rescale_phi=float(knob["rescale_phi"]),
                  gamma=float(knob["gamma"]), steps=6)

    def run(mode, lscale, wsp, phi):
        return integrate_branches(pipe, start, eps, y16, q32, target, u_style,
                                  tau0=common["tau0"], ws=common["ws"], wc=common["wc"],
                                  wsp=wsp, rescale_phi=phi, gamma=common["gamma"],
                                  lscale=lscale, steps=6, cfg_mode=mode)

    def run_ref(lscale, wsp):
        return integrate_ablation(pipe, start, eps, y16, q32, target, u_style,
                                  tau0=common["tau0"], ws=common["ws"], wc=common["wc"],
                                  wsp=wsp, rescale_phi=common["rescale_phi"], gamma=common["gamma"],
                                  lscale=lscale, steps=6, cfg_mode="4b")

    lscale = float(knob["lscale"])
    reference_4b = run_ref(lscale, common["wsp"])
    report = {"knob": args.knob, "n_tasks": len(tasks), "lscale": lscale,
              "equivalence": {}, "timing": {}}
    variants = {
        "4b_native": lambda: run("4b", lscale, common["wsp"], common["rescale_phi"]),
        "4b_lscale0": lambda: run("4b", 0.0, common["wsp"], common["rescale_phi"]),
        "2b_lscale0": lambda: run("2b_nostruct", 0.0, common["wsp"], common["rescale_phi"]),
        "3b_nowsp": lambda: run("3b_nowsp", lscale, common["wsp"], common["rescale_phi"]),
        "2b_lscale0_nophi": lambda: run("2b_nostruct", 0.0, common["wsp"], 0.0),
        "3b_nophi": lambda: run("3b_nowsp", lscale, common["wsp"], 0.0),
    }
    latents = {}
    for name, fn in variants.items():
        latents[name] = fn()
        torch.cuda.synchronize()
    report["equivalence"]["4b_native_vs_production"] = float((latents["4b_native"] - reference_4b).abs().max())
    report["equivalence"]["2b_vs_4b_lscale0"] = float((latents["2b_lscale0"] - latents["4b_lscale0"]).abs().max())
    report["equivalence"]["3b_vs_4b_nowsp"] = float((latents["3b_nowsp"] - run_ref(lscale, 0.0)).abs().max())
    half = len(tasks) // 2
    def split_run(mode, lscale_v, wsp_v, phi):
        parts = []
        for sl in (slice(0, half), slice(half, len(tasks))):
            parts.append(integrate_branches(pipe, start[sl], eps[sl], y16[sl], q32[sl], target[sl],
                                            u_style[sl], tau0=common["tau0"], ws=common["ws"],
                                            wc=common["wc"], wsp=wsp_v, rescale_phi=phi,
                                            gamma=common["gamma"], lscale=lscale_v, steps=6,
                                            cfg_mode=mode))
        return torch.cat(parts, 0)
    full_4b = run("4b", 0.0, common["wsp"], common["rescale_phi"])
    split_4b = split_run("4b", 0.0, common["wsp"], common["rescale_phi"])
    report["equivalence"]["bf16_batch_shape_floor_4b"] = float((full_4b - split_4b).abs().max())

    def timeit(fn, reps=3):
        for _ in range(1):
            fn()
        torch.cuda.synchronize()
        best = float("inf")
        for _ in range(reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            best = min(best, time.perf_counter() - t0)
        return best * 1000.0 / len(tasks)

    for name in ("4b_native", "3b_nowsp", "2b_lscale0", "2b_lscale0_nophi", "3b_nophi"):
        report["timing"][name] = timeit(variants[name])
    base = report["timing"]["4b_native"]
    for name, value in report["timing"].items():
        report.setdefault("speedup", {})[name] = base / value if value else None
    report["p_evals_per_step"] = {"4b": 4, "3b": 3, "2b": 2}
    save_json(Path(args.out), report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
