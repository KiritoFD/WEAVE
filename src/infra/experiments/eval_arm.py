"""Posthoc-average and Test750-score one online training arm."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch

from src.train.trajectory.posthoc import reconstruct

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT.parent / "assets_manifest.json"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_training_request(core: str, arm_root: Path, training_root: Path,
                              config: dict, cfg: dict) -> Path:
    status_path = arm_root / "status.json" if core == "P" else training_root / "status.json"
    status = json.loads(status_path.read_text())
    request = status["request"]
    request_core = request[core.lower()]
    if (status["status"] != "TRAINED" or request["seed"] != config["seed"]
            or request["run_name"] != config["run_name"]
            or any(request_core[key] != value for key, value in cfg.items()
                   if key in request_core)):
        raise ValueError(f"training status is not a completed seed{config['seed']} run: {status_path}")
    training_request = training_root / "evaluation_training_request.json"
    if training_request.exists():
        if json.loads(training_request.read_text()) != request:
            raise ValueError(f"training request receipt differs from completed status: {training_request}")
    else:
        training_request.write_text(json.dumps(request, indent=2) + "\n")
    return training_request


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--core", choices=("E", "P"), required=True)
    parser.add_argument("--phase", choices=("generate", "score", "all"), default="all")
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--output-name", help="Place generated evaluation artifacts in a fresh named directory")
    parser.add_argument("--report", type=Path, help="Write the command summary to a report file")
    args = parser.parse_args()
    training_config = ROOT / f"configs/training/{args.arm}.json"
    config = json.loads(training_config.read_text())
    arm_root = ROOT / config["output_dir"] / config["run_name"]
    seed = config["seed"]
    cfg = config[args.core.lower()]
    updates = cfg["updates"]
    training_root = (arm_root / "p" / args.arm if args.core == "P"
                     else arm_root / "e" / "ecore" / args.arm)
    online = training_root / "online.pt"
    if not online.is_file():
        raise FileNotFoundError(online)
    training_request = verified_training_request(args.core, arm_root, training_root, config, cfg)
    if cfg["updates"] != updates:
        raise ValueError("posthoc step must match the completed full schedule")
    beta = float(cfg["posthoc_beta"])
    weight_type = "online"
    eval_weights = [{"name": f"{args.arm}_online", "path": online.relative_to(ROOT).as_posix(),
        "sha256": sha(online), "weight_type": weight_type, "step": updates, "seed": seed,
        "training_request": training_request.relative_to(ROOT).as_posix(),
        "training_request_sha256": sha(training_request)}]
    if cfg["trajectory_interval"] > 0:
        derived = online.parent / "derived" / f"snapshot_ema_b{int(beta * 1000)}.pt"
        posthoc = reconstruct(online.parent, derived, beta=beta, step=updates)
        ema = torch.load(derived, map_location="cpu", weights_only=False)
        if args.core == "E":
            source = torch.load(online, map_location="cpu", weights_only=False)
            ema.update({key: source[key] for key in ("raw_stats", "priors", "arch", "nodino", "params")})
            torch.save(ema, derived)
        eval_weights.append({"name": f"{args.arm}_posthoc_ema", "path": derived.relative_to(ROOT).as_posix(),
            "sha256": sha(derived), "weight_type": "posthoc_snapshot_ema", "step": updates, "seed": seed,
            "training_request": training_request.relative_to(ROOT).as_posix(),
            "training_request_sha256": sha(training_request)})
    production = ROOT / "runs/deploy_bundle_v35"
    production_manifest = production / "manifest.json"
    manifest = json.loads(production_manifest.read_text())
    asset_manifest = json.loads(ASSETS.read_text())
    asset_sha = {item["name"]: item.get("sha256_actual", item.get("sha256_expected"))
                 for item in asset_manifest["assets"]}
    request = {"schema_version": 1, "component": args.core,
        "production_bundle": "runs/deploy_bundle_v35",
        "production_manifest_sha256": sha(production_manifest),
        "production_assets": {key: row["sha256"] for key, row in manifest["assets"].items()},
        "output_dir": ((arm_root / args.output_name) if args.output_name else (arm_root / "evaluation")).relative_to(ROOT).as_posix(),
        "checkpoints": eval_weights,
        "batch_size": 8, "referee_batch": 32, "compile_mode": "none",
        "referee_csd_fp16": False, "evaluation_input": "cached",
        "pipeline_mode": "full_E_to_P", "task_limit": 750,
        "resume_generated": False,
        "knobs": [1.00, 1.25] if args.screen else [.60, .85, 1.00, 1.25, 1.50],
        "e_knobs": [.75, 1.00] if args.screen else [.50, .75, .90, 1.00],
        "include_ep": args.core == "P" and not args.screen,
        "referee_files": {
            "runs/v6_r2/cache/tasks750_source_features.pt": asset_sha["source_features"],
            "eval_protocol/cache/references_v1_features.pt": asset_sha["eval_reference_features"]}}
    request_path = arm_root / "evaluation_request.json"
    request_path.write_text(json.dumps(request, indent=2) + "\n")
    command = [sys.executable, "-m", "src.eval.ablation.trained.runner",
               "--config", str(request_path), "--device", "cuda:0"]
    if args.phase == "generate":
        command.append("--generate-only")
    if args.phase == "score":
        command.append("--score-only")
    subprocess.run(command, cwd=ROOT, check=True)
    result = json.dumps({"arm": args.arm, "core": args.core, "online": str(online),
                         "posthoc": posthoc, "summary": str(arm_root / "evaluation/trained_summary.json")},
                        indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
