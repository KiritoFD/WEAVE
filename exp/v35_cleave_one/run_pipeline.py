"""End-to-end V35 CLEAVE-One automated pipeline runner for 3060:
Stages:
  1. prepare  : Curate WikiArt Open splits + precompute FP16 latent/Q32/1561-D/memmap caches.
  2. probe    : P0 standalone Style Encoder A/B/C probe + pretrain StyleEncoderC.
  3. train    : Train ablation ladder arms (O0 -> O1 -> O2 -> O3 [-> O4]) sequentially.
  4. eval     : Isolated referee evaluation on test750, Artist-OOD, Movement-OOD, Instance-Swap,
                Content-Swap, SG-25 + tau0 sweep on best arm.
"""
from __future__ import annotations

import argparse
import gc
import subprocess
import sys
import time
from pathlib import Path

import torch

from exp.v35_cleave_one import CKPT_DIR, MEAS_DIR, OUT
from src.utils.runtime import read_json, sanitize_cuda_env, save_json, utc


def _run_stage_subproc(module: str, args: list[str]) -> None:
    cmd = [sys.executable, "-m", module, *args]
    print(f"[Pipeline] >>> {' '.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, env=sanitize_cuda_env()).returncode
    if rc != 0:
        raise RuntimeError(f"Stage {module} failed with exit code {rc}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="O0,O1,O2,O3", help="Comma-separated arms to train and evaluate")
    ap.add_argument("--max-train", type=int, default=20000)
    ap.add_argument("--probe-steps", type=int, default=1200)
    ap.add_argument("--train-steps", type=int, default=0, help="Override steps per arm (0 = arm default)")
    ap.add_argument("--eval-tau0", type=float, default=0.50)
    ap.add_argument("--eval-steps", type=int, default=6)
    ap.add_argument("--skip-prepare", action="store_true")
    ap.add_argument("--skip-probe", action="store_true")
    ap.add_argument("--tau-sweep-best", action="store_true", default=True)
    a = ap.parse_args()
    sanitize_cuda_env()

    t_all = time.perf_counter()
    if not a.skip_prepare:
        _run_stage_subproc("exp.v35_cleave_one.prepare_data", ["--max-train", str(a.max_train)])

    if not a.skip_probe:
        _run_stage_subproc("exp.v35_cleave_one.probe_encoder", ["--steps", str(a.probe_steps)])

    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    leaderboard = []
    for arm in arms:
        train_args = ["--arm", arm]
        if a.train_steps > 0:
            train_args += ["--steps", str(a.train_steps)]
        _run_stage_subproc("exp.v35_cleave_one.train_pcore_oneshot", train_args)

        ckpt = CKPT_DIR / f"{arm}.pt"
        tag = f"{arm}_t{int(round(a.eval_tau0 * 100)):02d}"
        _run_stage_subproc(
            "exp.v35_cleave_one.eval_open",
            ["--ckpt", str(ckpt), "--tag", tag, "--tau0", str(a.eval_tau0), "--steps", str(a.eval_steps)],
        )
        rep = read_json(MEAS_DIR / f"{tag}_full_report.json")
        leaderboard.append(rep)
        save_json(OUT / "leaderboard.json", {"utc": utc(), "arms": leaderboard})

    if a.tau_sweep_best and leaderboard:
        best_arm = max(
            leaderboard,
            key=lambda r: r["test750_cross600"]["csd_top1"] + 0.5 * r["movement_ood"]["follow_2way"] + 0.3 * r["instance_swap"]["follow_2way"],
        )["arm"].split("_")[0]
        _run_stage_subproc(
            "exp.v35_cleave_one.eval_open",
            ["--ckpt", str(CKPT_DIR / f"{best_arm}.pt"), "--tag", best_arm, "--tau-sweep", "--steps", str(a.eval_steps)],
        )

    print(f"[Pipeline] ALL DONE in {(time.perf_counter()-t_all)/60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
