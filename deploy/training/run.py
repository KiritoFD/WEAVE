"""Queue matched E-Core RGB objective arms on the shared 3060 GPU."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import subprocess
import sys

from .snapshot import ROOT, write
from .train.config import TrainingConfig


def resolved(path: str) -> Path:
    value = Path(path).expanduser()
    return value if value.is_absolute() else ROOT / value


def run_eval(stage: str, out: Path, bundle: Path, arm: str, level: float) -> None:
    subprocess.run(
        [sys.executable, "-u", "-m", "deploy.training.evaluate", "--stage", stage,
         "--out", str(out), "--bundle", str(bundle), "--arm", arm, "--level", str(level)],
        cwd=ROOT, check=True,
    )


def report(config: TrainingConfig, out: Path, arms: tuple[str, ...]) -> None:
    import numpy as np

    tasks = json.loads((ROOT / "eval_protocol/tasks_750.json").read_text(encoding="utf-8-sig"))["tasks"]
    levels = {}
    source_names = sorted({task["source_stem"] for task in tasks})
    source_index = {source: index for index, source in enumerate(source_names)}
    draws = np.random.default_rng(config.bootstrap_seed).integers(
        len(source_names), size=(config.bootstrap_draws, len(source_names))
    )
    training = {
        arm: json.loads((out / "training" / arm / "report.json").read_text(encoding="utf-8"))
        for arm in arms
    }

    for level in config.eval_levels:
        saved = {
            arm: json.loads((out / "measured" / f"{arm}_l{round(level * 100):03d}" / "eval.json").read_text(encoding="utf-8"))
            for arm in arms
        }
        rows = {
            arm: {row["task_id"]: row for row in data["rows"]}
            for arm, data in saved.items()
        }
        absolute = {}
        for arm in arms:
            absolute[arm] = {}
            for subset, predicate in (
                ("cross600", lambda task: task["is_cross"]),
                ("same150", lambda task: not task["is_cross"]),
            ):
                selected = [rows[arm][task["task_id"]] for task in tasks if predicate(task)]
                absolute[arm][subset] = {
                    metric: float(np.mean([row[metric] for row in selected]))
                    for metric in ("dino_c", "dino_s", "target_top1", "lpips")
                }

        baseline = arms[0]
        paired = {}
        for arm in arms[1:]:
            paired[arm] = {}
            for metric, cross_only in (
                ("dino_c", True), ("dino_s", True), ("target_top1", True),
                ("lpips", True), ("same150_top1", False),
            ):
                key = "target_top1" if metric == "same150_top1" else metric
                by_source = [[] for _ in source_names]
                for task in tasks:
                    if bool(task["is_cross"]) != cross_only:
                        continue
                    task_id = task["task_id"]
                    delta = rows[arm][task_id][key] - rows[baseline][task_id][key]
                    by_source[source_index[task["source_stem"]]].append(float(delta))
                source_delta = np.array([np.mean(values) for values in by_source])
                bootstrap = source_delta[draws].mean(axis=1)
                paired[arm][metric] = {
                    "candidate_minus_rgb_no_swd": float(source_delta.mean()),
                    "source_bootstrap_95ci": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
                }
        levels[str(level)] = {"absolute_metrics": absolute, "paired_vs_rgb_no_swd": paired}

    write(out / "results.json", {
        "status": "complete",
        "baseline": arms[0],
        "levels": levels,
        "training": training,
        "scope": "paired by task_id; source-cluster bootstrap excludes training-seed variance",
    })


def queue(config: TrainingConfig, config_path: Path) -> None:
    import fcntl

    source = resolved(config.source)
    bundle = resolved(config.bundle)
    vgg = resolved(config.vgg)
    out = resolved(config.output)
    config_path = config_path.resolve()
    lock_path = ROOT / "runs/paper_evidence_r3/f1/queue.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    with lock_path.open("a") as lock:
        print("WAIT_GPU_LOCK", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        protocol = dataclasses.asdict(config)
        protocol["selected_arms"] = list(config.default_arms)
        protocol["match_contract"] = "each worker loads the shared step-zero state created by the first arm"
        write(out / "protocol.json", protocol)
        start = config.default_arms.index(config.resume_arm) if config.resume_arm else 0
        for arm in config.default_arms[start:]:
            write(out / "status.json", {"state": "running", "stage": "train", "arm": arm})
            subprocess.run(
                [sys.executable, "-u", str(ROOT / "deploy/training/train/train.py"),
                 "--config", str(config_path), "--worker", arm],
                cwd=ROOT, check=True,
            )
            write(out / "status.json", {"state": "running", "stage": "generate", "arm": arm})
            for level in config.eval_levels:
                run_eval("generate", out, bundle, arm, level)
                run_eval("measure", out, bundle, arm, level)
            write(out / "status.json", {"state": "complete", "stage": "measure", "arm": arm})
        report(config, out, config.default_arms)
        write(out / "status.json", {"state": "complete"})
