"""Run the frozen R6.1 P checkpoint curve without resuming training state."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
from hashlib import sha256
import json
from math import fsum
import os
from pathlib import Path
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.train.core.checkpoint import atomic_json


def task_file_sha256(path: Path) -> str:
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


@dataclass(frozen=True)
class Checkpoint:
    arm: str
    horizon: int
    micro: int
    step: int
    path: Path
    strengths: tuple[float, ...]
    source_tag: str
    reuse_evals: tuple[tuple[Path, float, str], ...] = ()

    @property
    def tag(self) -> str:
        return f"{self.arm}_h{self.horizon}_b256_m{self.micro}_step{self.step}_fixed996"

    @property
    def measured_tag(self) -> str:
        return self.source_tag


def summarize_point(path: Path, tasks: list[tuple[str, int, int]], strength: float, *,
                    expected_sha256: str | None = None) -> dict:
    from src.eval.pareto import composite_dino_lse

    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"reusable evaluation SHA-256 mismatch: {path}")
    measured = json.loads(raw)
    rows = measured["rows"]
    if [measured[key] for key in ("n_total", "n_cross", "n_same")] != [750, 600, 150]:
        raise ValueError(f"expected complete test750 evaluation: {path}")
    if [(row["task_id"], row["src_style_id"], row["tgt_style_id"]) for row in rows] != tasks:
        raise ValueError(f"task IDs, styles, or row order differ from frozen test750: {path}")
    if any(row["is_cross"] != (sid != tid) for row, (_, sid, tid) in zip(rows, tasks)):
        raise ValueError(f"cross/same labels differ from frozen task spec: {path}")
    cross, same = [row for row in rows if row["is_cross"]], [row for row in rows if not row["is_cross"]]
    mean_c = fsum(row["dino_c"] for row in cross) / 600
    mean_s = fsum(row["dino_s"] for row in cross) / 600
    return {
        "strength": strength, "eval_path": str(path), "eval_sha256": digest,
        "n_total": 750, "n_cross": 600, "n_same": 150,
        "cross600_dino_c": mean_c, "cross600_dino_s": mean_s,
        "cross600_composite_dino_lse": composite_dino_lse(mean_c, mean_s),
        "cross600_target_top1": fsum(row["target_top1"] for row in cross) / 600,
        "cross600_lpips": fsum(row["lpips"] for row in cross) / 600,
        "same150_dino_c": fsum(row["dino_c"] for row in same) / 150,
        "same150_target_top1": fsum(row["target_top1"] for row in same) / 150,
        "reused_formal": expected_sha256 is not None,
    }


def asset_path(source: Path, relative: str) -> Path:
    if relative.startswith("@asset/"):
        return (source.parent / relative.removeprefix("@asset/")).resolve()
    path = Path(relative)
    return path.resolve() if path.is_absolute() else (source / path).resolve()


def asset_glob(source: Path, pattern: str) -> list[str]:
    if pattern.startswith("@asset/"):
        return glob.glob(str(source.parent / pattern.removeprefix("@asset/")))
    return glob.glob(pattern) if Path(pattern).is_absolute() else glob.glob(str(source / pattern))


def checkpoint_plan(config: dict, source: Path, *, check_inputs: bool = False) -> tuple[list[Checkpoint], list[dict]]:
    if config["protocol"] != "v35_frozen_test750" or config["device"] != "cuda:0":
        raise ValueError("expected frozen V35 test750 on cuda:0")
    low, high, interval = config["dense_steps"]
    dense_steps = list(range(low, high + 1, interval))
    priority = config["priority_steps"]
    strengths = tuple(config["dense_strengths"])
    if not dense_steps or dense_steps[-1] != high or len(set(dense_steps)) != len(dense_steps):
        raise ValueError("invalid dense checkpoint grid")
    if len(set(priority)) != len(priority) or set(priority) - set(dense_steps):
        raise ValueError("priority checkpoints must be unique members of the dense grid")
    if not strengths or len(set(strengths)) != len(strengths) or set(strengths) - {0.6, 0.85, 1.0, 1.5}:
        raise ValueError("evaluation strengths must be unique frozen V35 values")

    dense_dir = source / config["dense_checkpoint_dir"]
    ordered_steps = priority + [step for step in dense_steps if step not in priority]
    checkpoints = [Checkpoint("P111", high, 256, step, dense_dir / f"{step}.pt", strengths,
                              f"P111_dense_fixed_996_step{step}") for step in ordered_steps]
    formal_dir = source / config["formal_arms_dir"]
    endpoints = config["formal_endpoints"]
    reusable = config["reusable_formal_evals"]
    for arm, endpoint in endpoints.items():
        folder = formal_dir / arm
        reuse = tuple((folder / "evaluation/p/measured" /
                       f"{arm}_fixed_996_{item['strength_tag']}" / "eval.json",
                       item["strength"], item["sha256"]) for item in reusable[arm])
        reuse += ((folder / "evaluation/p/measured" / f"{arm}_fixed_996_s100" / "eval.json",
                   1.0, endpoint["s100_eval_sha256"]),)
        checkpoints.append(Checkpoint(arm, endpoint["step"], 128, endpoint["step"],
                                      folder / "p" / arm / "fixed_996.pt", (0.85,),
                                      arm, reuse))
    for arm, steps in config["matched_steps"].items():
        horizon = endpoints[arm]["step"]
        for step in steps:
            if not 0 < step < horizon:
                raise ValueError(f"invalid matched step {arm}:{step}")
            checkpoints.append(Checkpoint(arm, horizon, 128, step,
                                          formal_dir / arm / "p" / arm / "checkpoints" / f"{step}.pt",
                                          (1.0,), arm))
    if len({str(item.path) for item in checkpoints}) != len(checkpoints):
        raise ValueError("duplicate checkpoint path")
    if len({item.tag for item in checkpoints if item.micro == 128}) != len([item for item in checkpoints if item.micro == 128]):
        raise ValueError("duplicate formal micro-128 checkpoint")
    if not check_inputs:
        return checkpoints, []
    unavailable = [{"checkpoint": item.tag, "path": str(item.path)}
                   for item in checkpoints if not item.path.is_file()]
    task_file = source / "eval_protocol/tasks_750.json"
    tasks = json.loads(task_file.read_text(encoding="utf-8-sig"))["tasks"]
    task_rows = [(task["task_id"], task["source_style_id"], task["target_style_id"]) for task in tasks]
    if len(task_rows) != 750 or len({row[0] for row in task_rows}) != 750 or sum(a != b for _, a, b in task_rows) != 600:
        raise ValueError(f"invalid frozen task set: {task_file}")
    if task_file_sha256(task_file) != config["tasks_sha256"]:
        unavailable.append({"path": str(task_file), "reason": "frozen test750 task SHA mismatch"})
    checked_reuse = set()
    for item in checkpoints:
        for path, strength, expected in item.reuse_evals:
            if path in checked_reuse:
                continue
            checked_reuse.add(path)
            if not path.is_file():
                unavailable.append({"checkpoint": item.tag, "path": str(path), "reason": "reusable evaluation missing"})
                continue
            try:
                summarize_point(path, task_rows, strength, expected_sha256=expected)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                unavailable.append({"checkpoint": item.tag, "path": str(path), "reason": str(error)})
    for relative, expected in config["reusable_eval_sha256"].items():
        path = source / relative
        if path in checked_reuse:
            continue
        if not path.is_file():
            unavailable.append({"path": str(path), "reason": "reusable evaluation missing"})
            continue
        arm = next(key for key in endpoints if f"/arms/{key}/" in f"/{relative}")
        strength = float(path.parent.name.rsplit("_s", 1)[1]) / 100
        try:
            summarize_point(path, task_rows, strength, expected_sha256=expected)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            unavailable.append({"checkpoint": arm, "path": str(path), "reason": str(error)})
    for relative, expected in config["source_module_sha256"].items():
        path = source / relative
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
            unavailable.append({"path": str(path), "reason": "frozen evaluation source SHA mismatch"})
    for relative in config["required_assets"]:
        asset = asset_path(source, relative)
        if not asset.is_file():
            unavailable.append({"path": str(asset), "reason": "required evaluation asset missing"})
    for pattern in config["required_asset_globs"]:
        matches = asset_glob(source, pattern)
        if not matches:
            unavailable.append({"path": pattern if Path(pattern).is_absolute() else str(source / pattern),
                                "reason": "required frozen model files missing"})
    return checkpoints, unavailable


def run_curve(source: Path, output_root: Path, config: dict, checkpoints: list[Checkpoint]) -> None:
    from exp.r4_recipe_tuning.schedule import frozen_final_schedule
    from exp.v35_final.common import eval_pcore_test750, load_pcore_v35
    from src.train.config import AssetPaths
    from src.utils.protocol import EVAL_SEED
    from src.utils.runtime import read_json

    output_root = output_root.resolve()
    output_root.relative_to((source / "runs/r6_1_zero_copy/checkpoint_curve").resolve())
    if any(parent.is_symlink() for parent in (output_root, *output_root.parents) if parent.exists()):
        raise ValueError("curve output root cannot be a symlink")
    task_file = source / "eval_protocol/tasks_750.json"
    task_rows = [(task["task_id"], task["source_style_id"], task["target_style_id"])
                 for task in read_json(task_file)["tasks"]]
    if task_file_sha256(task_file) != config["tasks_sha256"]:
        raise ValueError("test750 task file differs from the frozen curve config")
    configured_assets = AssetPaths().resolve(source)
    assets = {"eval_ecore_checkpoint": configured_assets["eval_ecore_checkpoint"],
              "s10": configured_assets["s10"]}
    required_paths = [asset_path(source, relative) for relative in config["required_assets"]]
    missing_assets = [str(path) for path in required_paths if not path.is_file()]
    for pattern in config["required_asset_globs"]:
        matches = asset_glob(source, pattern)
        if not matches:
            missing_assets.append(pattern if Path(pattern).is_absolute() else str(source / pattern))
    if missing_assets:
        raise FileNotFoundError(f"checkpoint curve evaluation assets missing: {missing_assets}")
    missing_asset_paths = [str(path) for path in assets.values() if not path.is_file()]
    if missing_asset_paths:
        raise FileNotFoundError(f"configured V35 evaluation assets missing: {missing_asset_paths}")
    cache_files = [path for path in required_paths if "cache" in path.parts]
    missing_caches = [str(path) for path in cache_files if not path.is_file()]
    if missing_caches:
        raise FileNotFoundError(f"refusing lazy CUDA cache rebuild; missing cached assets: {missing_caches}")
    source_hashes = {relative: sha256((source / relative).read_bytes()).hexdigest()
                     for relative in config["source_module_sha256"]}
    if source_hashes != config["source_module_sha256"]:
        raise ValueError("R6.1 evaluation source files differ from frozen hashes")
    protocol = {"name": config["protocol"], "seed": EVAL_SEED, "decoder": "S10", "same_bypass": False,
                "steps": 6, "solver": "dpm2m", "startpoint": "ecore_a3", "alpha": [1.0, 1.0],
                "tasks_sha256": config["tasks_sha256"], "source_module_sha256": source_hashes,
                "ecore_sha256": sha256(assets["eval_ecore_checkpoint"].read_bytes()).hexdigest(),
                "s10_sha256": sha256(assets["s10"].read_bytes()).hexdigest()}
    result_path = output_root / "checkpoint_curve.json"
    result = read_json(result_path) if result_path.is_file() else {"protocol": protocol, "checkpoints": []}
    if result["protocol"] != protocol:
        raise ValueError("existing curve result was produced with another protocol")
    output_root.mkdir(parents=True, exist_ok=True)
    lock = output_root / ".curve.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({"pid": os.getpid(), "started_utc": datetime.now().astimezone().isoformat()}))
    drafts = {}
    try:
        results_by_id = {record["id"]: record for record in result["checkpoints"]}
        result_order = [record["id"] for record in result["checkpoints"]]
        for item in checkpoints:
            weight_hash = sha256(item.path.read_bytes()).hexdigest()
            folder = output_root / item.tag
            manifest = folder / "checkpoint.json"
            frozen = {"checkpoint_path": str(item.path), "checkpoint_sha256": weight_hash,
                      "protocol": protocol, "schedule": {str(s): frozen_final_schedule(s) for s in item.strengths}}
            if manifest.is_file() and read_json(manifest) != frozen:
                raise ValueError(f"frozen curve checkpoint manifest mismatch: {manifest}")
            if not manifest.is_file():
                folder.parent.mkdir(parents=True, exist_ok=True)
                folder.mkdir(parents=True, exist_ok=False)
                atomic_json(manifest, frozen)
            points = {}
            for strength in item.strengths:
                eval_path = folder / "measured" / f"{item.tag}_s{round(strength * 100):03d}" / "eval.json"
                if eval_path.is_file():
                    points[strength] = summarize_point(eval_path, task_rows, strength)
            for path, strength, digest in item.reuse_evals:
                points[strength] = summarize_point(path, task_rows, strength, expected_sha256=digest)
            missing = tuple(strength for strength in item.strengths if strength not in points)
            if missing:
                model, _ = load_pcore_v35(item.path, device=config["device"])
                eval_pcore_test750(item.tag, model, knob_list=missing, eval_wrong=False,
                                   schedule_override=frozen_final_schedule, shared_drafts=drafts,
                                   output_root=folder, ecore_checkpoint=assets["eval_ecore_checkpoint"],
                                   s10_path=assets["s10"], device=config["device"])
                del model
                points.update({strength: summarize_point(
                    folder / "measured" / f"{item.tag}_s{round(strength * 100):03d}" / "eval.json",
                    task_rows, strength) for strength in missing})
            results_by_id[item.tag] = {"id": item.tag, "arm": item.arm, "step": item.step,
                                       "horizon": item.horizon, "batch_size": 256, "micro": item.micro,
                                       "ema": "fixed_996", "weight_sha256": weight_hash,
                                       "source_eval_tag": item.measured_tag,
                                       "points": [points[strength] for strength in sorted(points)]}
            if item.tag not in result_order:
                result_order.append(item.tag)
            result["checkpoints"] = [results_by_id[key] for key in result_order]
            atomic_json(result_path, result)
            print(json.dumps({"checkpoint": item.tag, "new_strengths": missing,
                              "point_count": len(points)}, ensure_ascii=False), flush=True)
    finally:
        lock.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, help="Frozen R6.1 checkout holding the run, caches and source files")
    parser.add_argument("--plan-only", action="store_true", help="Expand without probing GPU assets or writing files")
    parser.add_argument("--check-inputs", action="store_true", help="Read-only check of checkpoints and test750 results")
    args = parser.parse_args()
    source = (args.source_root or ROOT).resolve()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    evaluator_sha256 = sha256(Path(__file__).resolve().read_bytes()).hexdigest()
    if evaluator_sha256 != config["evaluator_sha256"]:
        raise ValueError("checkpoint evaluator differs from its frozen curve config")
    if not args.plan_only and source != ROOT.resolve():
        raise ValueError("run/check inputs from the frozen checkout containing this evaluator")
    checkpoints, missing = checkpoint_plan(config, source, check_inputs=args.check_inputs)
    if args.plan_only or args.check_inputs:
        print(json.dumps({"source_root": str(source), "new_points": sum(len(item.strengths) for item in checkpoints),
                          "reused_points": sum(len(item.reuse_evals) for item in checkpoints),
                          "missing_inputs": missing,
                          "checkpoints": [{"id": item.tag, "step": item.step, "micro": item.micro,
                                           "strengths": item.strengths, "path": str(item.path),
                                           "reused": [str(path) for path, _, _ in item.reuse_evals]}
                                          for item in checkpoints]}, indent=2))
        if args.check_inputs and missing:
            raise FileNotFoundError(f"checkpoint curve has {len(missing)} missing or invalid inputs")
        return
    if missing:
        raise FileNotFoundError(f"refusing to start curve with {len(missing)} missing or invalid inputs")
    run_curve(source, source / config["output_dir"], config, checkpoints)


if __name__ == "__main__":
    main()
