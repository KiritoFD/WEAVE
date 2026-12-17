"""Launch the paired S4 arm directly through the supervision training_arm path.

Bypasses tools/pure_clean_v6/train.py (uniform-only on this host) and uses the
same code path as tools/pred_bias/binary/train/train.py when pair_fraction=.25.

Usage:
    python -m tools.calligraphy_vae.launch_s4 --config tools/calligraphy_vae/configs/s4_dual_pair.json
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import torch
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--resume", type=Path, default=None,
                    help="checkpoint to resume from (e.g. checkpoints/0004000.pt)")
    args = ap.parse_args()
    from tools.pred_bias.binary.train.config import load_config
    from tools.posttrain_1203.supervision.train_arm import ArmConfig, run_std_envelope_arm

    config = load_config(args.config)
    run = Path(config.output)
    arm = "S4_clean7_pair"
    identity = dict(
        study=arm, arm=arm, config=asdict(config),
        sampling="weighted_pair25_v1",
        config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
        labels_sha256=hashlib.sha256(
            (Path(config.data_csv).parent / "corrections.csv").read_bytes()).hexdigest(),
        train_csv_size=Path(config.data_csv).stat().st_size,
        contract=dict(global_batch=config.batch, seed=config.seed, max_steps=config.max_steps),
    )
    identity.update(velocity_pair_gradient_ratio=0.25, std_alpha=0,
                    pair_calibration_interval=1, pair_start_step=100)
    spec = dict(arm=arm, kind="plain", initialization="scratch", source="",
                config=asdict(config), identity=identity, continues_identity=None,
                calibrate_gains=False, milestones=config.checkpoint_steps)
    if args.resume is not None:
        resume_ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        parent_identity = resume_ck.get("study_identity", resume_ck["matrix_identity"])
        spec["continues_identity"] = parent_identity
        spec["identity"] = json.loads(json.dumps(parent_identity))  # exact match for resume guard
        spec["config"] = json.loads(json.dumps(parent_identity["config"]))
        # Keep identity byte-identical to the checkpoint for the resume guard.
        # Extend the LR horizon beyond the pinned 10k config via a controlled restart.
        goal = int(config.max_steps)
        if goal > int(parent_identity["contract"]["max_steps"]):
            spec["schedule_restart"] = {
                "origin": int(resume_ck["train_steps"]) - 1,
                "horizon": goal - int(resume_ck["train_steps"]) + 1,
                "warmup": 1000, "peak_scale": 1.0,
            }
            spec["restart_base_lrs"] = [g["lr"] for g in resume_ck["opt"]["param_groups"]]
        spec["milestones"] = sorted(set(config.checkpoint_steps) | {goal})
    run.parent.mkdir(parents=True, exist_ok=True)
    path = run.parent / "spec.json"
    serialized = json.dumps(spec, indent=2)
    if path.exists() and json.loads(path.read_text()) != json.loads(serialized):
        raise ValueError(f"spec.json exists with different content: {path}")
    if not path.exists():
        path.write_text(serialized)
    run_std_envelope_arm(ArmConfig(
        arm_kind="std_envelope_pair", spec=str(path), run=str(run),
        resume=str(args.resume) if args.resume else "",
        stop=config.max_steps, std_alpha=0, pair_fraction=config.pair_fraction,
        velocity_pair_weight=1.0, velocity_pair_gradient_ratio=0.25))


if __name__ == "__main__":
    main()
