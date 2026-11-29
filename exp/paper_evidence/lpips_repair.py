"""Repair LPIPS on the original F1 pixels without loading generation/referee models.

Run ``python -m exp.paper_evidence.lpips_repair --dry-run`` first. The frozen
spec, original eval.json and raw batches are mandatory; this module never builds
or samples F1 assets. Only complete arms receive eval_lpips_v2.json. All other
evaluation fields and the original files are preserved.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path, PureWindowsPath
import re
import subprocess
import sys
from typing import Any

from .common import ROOT, read, rgb01, sha, write

F1_DIR = ROOT / "runs/paper_audit/f1_artist_holdout"
SPEC_NAME = "artist_holdout_750_spec.pt"
OUTPUT_NAME = "eval_lpips_v2.json"
PROVENANCE_NAME = "eval_lpips_v2.provenance.json"
STYLES = ("Early_Renaissance", "Impressionism", "Minimalism", "Rococo", "Ukiyo_e")
COUNTS = {"n_sources": 150, "n_tasks": 750, "n_unique_source_artists": 38}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _load_tensor_file(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing original F1 asset: {path}")
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def _stem(path: str) -> str:
    return PureWindowsPath(path).stem if "\\" in path else Path(path).stem


def _slug(value: str) -> str:
    return "-".join(str(value).strip().lower().replace("-", " ").replace("_", " ").split())


def _rgb_checked(tensor, count: int, label: str):
    import torch
    _require(isinstance(tensor, torch.Tensor), f"{label}: RGB tensor required")
    _require(tuple(tensor.shape) == (count, 3, 512, 512),
             f"{label}: expected ({count},3,512,512), got {tuple(tensor.shape)}")
    _require(tensor.dtype == torch.uint8, f"{label}: frozen rgb_u8 must be uint8")
    return tensor


def _pixel_sha(tensor) -> str:
    return hashlib.sha256(memoryview(tensor.contiguous().numpy()).cast("B")).hexdigest()


def _finite_json(value: Any, label: str) -> None:
    if isinstance(value, float):
        _require(math.isfinite(value), f"{label}: non-finite number")
    elif isinstance(value, dict):
        for key, item in value.items():
            _finite_json(item, f"{label}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _finite_json(item, f"{label}[{index}]")


def _legacy_lpips_paths(evaluation: dict) -> list[str]:
    """Find stale LPIPS aggregates outside rows; original F1 eval has none."""
    found = []

    def visit(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                field = f"{path}.{key}" if path else key
                if "lpips" in key.lower():
                    found.append(field)
                else:
                    visit(item, field)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]")

    visit({key: value for key, value in evaluation.items() if key != "rows"}, "")
    return found


@dataclass
class FrozenSpec:
    path: Path
    tasks: dict[str, dict]
    source_u8: Any
    manifest: dict


def validate_spec(path: Path | str) -> FrozenSpec:
    """Load only the supplied frozen selection; validate its original identity."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing original frozen F1 spec: {path}; no resampling is allowed")
    digest = sha(path)
    spec = _load_tensor_file(path)
    _require(isinstance(spec, dict), "F1 spec must be a dictionary")
    audit = spec.get("audit", {})
    for key, count in COUNTS.items():
        _require(audit.get(key) == count, f"F1 audit {key}: expected {count}")
    for key in ("overlap_train4400_artists", "overlap_v36_seen_artists",
                "overlap_test750_artists", "overlap_refs_artists", "overlap_pids"):
        _require(audit.get(key) == 0, f"F1 audit {key} must be zero")
    records, tasks = spec.get("selected_records"), spec.get("tasks")
    _require(isinstance(records, list) and len(records) == 150, "F1 requires 150 selected source records")
    _require(isinstance(tasks, list) and len(tasks) == 750, "F1 requires exactly 750 tasks")
    source_u8 = _rgb_checked(spec.get("src_u8"), 150, "spec.src_u8")
    by_id: dict[str, dict] = {}
    for task in tasks:
        _require(isinstance(task, dict), "F1 task must be a dictionary")
        task_id = task.get("task_id")
        _require(isinstance(task_id, str) and task_id not in by_id, f"Duplicate/invalid F1 task ID: {task_id}")
        by_id[task_id] = task
    sources, artists = [], set()
    for position, record in enumerate(records):
        _require(isinstance(record, dict), f"Source {position}: record required")
        _require(all(isinstance(record.get(key), str) and record[key]
                     for key in ("path", "art_slug", "artist", "style")),
                 f"Source {position}: path/artist/art_slug/style required")
        artist = record["art_slug"]
        _require(_slug(record["artist"]) == artist, f"Source {position}: artist/slug mismatch")
        _require(record["style"] not in STYLES, f"Source {position}: source movement must be outside Core5")
        stem = f"art_ho_{position:03d}__{artist}__{_stem(record['path'])}"
        artists.add(artist)
        for target, style in enumerate(STYLES):
            task_id = f"f1_{position * 5 + target:04d}"
            task = by_id.get(task_id, {})
            expected = {"source_pos": position, "source_stem": stem,
                        "source_artist": artist, "source_style": record["style"],
                        "source_style_id": 5, "target_style_id": target, "target_style": style}
            _require(all(task.get(key) == value for key, value in expected.items()),
                     f"{task_id}: frozen task/source/artist/target mapping mismatch")
            _require("is_cross" not in task or task["is_cross"] is True, f"{task_id}: expected a cross task")
        sources.append({"source_pos": position, "source_stem": stem, "source_artist": artist,
                        "source_path": record["path"], "pixels_sha256": _pixel_sha(source_u8[position])})
    _require(len(artists) == 38, f"F1 requires 38 artists, got {len(artists)}")
    movements = sorted({record["style"] for record in records})
    _require(audit.get("unique_source_movements") == movements, "Source movement audit mismatch")
    _require(sha(path) == digest, "Frozen spec changed while being loaded")
    manifest = {"spec": {"path": str(path), "sha256": digest}, "audit": copy.deepcopy(audit),
                "source_pixels": {"shape": list(source_u8.shape), "dtype": "uint8",
                                  "sha256": _pixel_sha(source_u8), "sources": sources}}
    return FrozenSpec(path, by_id, source_u8, manifest)


def _validate_eval(evaluation: dict, tasks: dict[str, dict], label: str) -> None:
    _require(isinstance(evaluation, dict), f"{label}: eval dictionary required")
    _finite_json(evaluation, label)
    legacy = _legacy_lpips_paths(evaluation)
    _require(not legacy, f"{label}: legacy LPIPS summary fields outside rows: {legacy}; "
             "original F1 eval is row-only. Recompute summaries separately from repaired rows")
    _require(all(evaluation.get(key) == value for key, value in
                 (("n_total", 750), ("n_cross", 750), ("n_same", 0))), f"{label}: expected Cross750 counts")
    rows = evaluation.get("rows")
    _require(isinstance(rows, list) and len(rows) == 750, f"{label}: exactly 750 eval rows required")
    seen = set()
    mapping = {"src_stem": "source_stem", "src_artist": "source_artist", "src_style": "source_style",
               "tgt_style": "target_style", "src_style_id": "source_style_id", "tgt_style_id": "target_style_id"}
    for row in rows:
        _require(isinstance(row, dict), f"{label}: row dictionary required")
        task_id = row.get("task_id")
        _require(task_id in tasks and task_id not in seen, f"{label}: invalid/duplicate eval task ID {task_id}")
        task = tasks[task_id]
        _require(all(row.get(key) == task[field] for key, field in mapping.items()),
                 f"{label}/{task_id}: eval identity does not match frozen spec")
        _require(row.get("is_cross") is True, f"{label}/{task_id}: is_cross must be true")
        for field in ("dino_s", "dino_c", "lpips", "target_top1", "target_margin", "dT"):
            _require(type(row.get(field)) in (int, float), f"{label}/{task_id}: numeric {field} required")
        _require(row.get("pred_class") in range(5), f"{label}/{task_id}: invalid predicted class")
        _require(row["target_top1"] in (0, 1), f"{label}/{task_id}: target_top1 must be 0 or 1")
        for field in ("style_scores_5", "clip_scores_5", "csd_scores_5"):
            values = row.get(field)
            _require(isinstance(values, list) and len(values) == 5
                     and all(type(v) in (int, float) for v in values),
                     f"{label}/{task_id}: five numeric {field} required")
        seen.add(task_id)
    _require(seen == set(tasks), f"{label}: eval task set differs from frozen spec")


def _batch_path(raw_dir: Path, filename: str) -> Path:
    _require(isinstance(filename, str) and filename, "Raw batch filename required")
    path = (raw_dir / filename).resolve()
    _require(path.is_relative_to(raw_dir.resolve()) and path != raw_dir.resolve(),
             f"Raw batch path escapes arm directory: {filename}")
    _require(path.is_file(), f"Missing original F1 raw batch: {path}")
    return path


def _validate_batch(payload: dict, ids: list[str], path: Path):
    _require(isinstance(payload, dict) and payload.get("ids") == ids, f"{path}: meta/payload IDs mismatch")
    return _rgb_checked(payload.get("rgb_u8"), len(ids), str(path))


def _code_manifest() -> dict:
    paths = (Path(__file__), Path(__file__).with_name("common.py"),
             ROOT / "exp/paper_audit/f1_artist_holdout.py", ROOT / "src/utils/features.py",
             ROOT / "src/utils/raw_io.py", ROOT / "src/utils/protocol.py")
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                  text=True, check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    import torch
    try:
        lpips_version = importlib.metadata.version("lpips")
    except importlib.metadata.PackageNotFoundError:
        lpips_version = None
    return {"git_head": revision, "python": sys.version.split()[0], "torch": torch.__version__,
            "lpips": lpips_version,
            "files": [{"path": str(p.resolve()), "sha256": sha(p)} for p in paths if p.is_file()]}


@dataclass
class ArmInputs:
    arm: str
    raw_dir: Path
    eval_path: Path
    evaluation: dict
    batches: list[dict]
    manifest: dict


def preflight_arm(spec: FrozenSpec, base: Path | str, arm: str) -> ArmInputs:
    """Validate every original pixel and ID on CPU; no LPIPS/CUDA initialization."""
    _require(bool(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", arm)), f"Invalid arm name: {arm}")
    base = Path(base).resolve()
    raw_dir, eval_path = base / "raw" / arm, base / "measured" / arm / "eval.json"
    meta_path = raw_dir / "meta.json"
    for path in (meta_path, eval_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing original F1 asset: {path}")
    meta_sha, eval_sha = sha(meta_path), sha(eval_path)
    meta, evaluation = read(meta_path), read(eval_path)
    _validate_eval(evaluation, spec.tasks, arm)
    _require(meta.get("kind") == "f1_artist_holdout" and meta.get("arm") == arm,
             f"{arm}: incorrect raw arm/kind")
    _require(meta.get("n_tasks") == 750 and meta.get("decoder") == "S10", f"{arm}: expected 750 S10 tasks")
    entries = meta.get("batches")
    _require(isinstance(entries, list) and entries, f"{arm}: raw batches required")
    seen, files, batches = set(), set(), []
    offset = 0
    for entry in entries:
        _require(isinstance(entry, dict), f"{arm}: raw batch entry required")
        ids = entry.get("ids")
        _require(isinstance(ids, list) and bool(ids) and all(isinstance(tid, str) for tid in ids),
                 f"{arm}: non-empty raw ID list required")
        _require(len(ids) == len(set(ids)) and not seen.intersection(ids), f"{arm}: duplicate raw task IDs")
        _require(set(ids).issubset(spec.tasks), f"{arm}: raw task IDs not in frozen spec")
        _require(entry.get("offset") == offset, f"{arm}: discontinuous raw batch offset")
        path = _batch_path(raw_dir, entry.get("file"))
        _require(path not in files, f"{arm}: duplicate raw batch file")
        digest = sha(path)
        _validate_batch(_load_tensor_file(path), ids, path)
        batches.append({"path": str(path), "sha256": digest, "ids": list(ids), "offset": offset})
        seen.update(ids)
        files.add(path)
        offset += len(ids)
    _require(offset == 750 and seen == set(spec.tasks), f"{arm}: incomplete original raw task set")
    _require(sha(meta_path) == meta_sha and sha(eval_path) == eval_sha, f"{arm}: metadata/eval changed during preflight")
    manifest = {"schema": "f1_lpips_v2", "arm": arm, **spec.manifest,
                "original_eval": {"path": str(eval_path), "sha256": eval_sha},
                "raw_meta": {"path": str(meta_path), "sha256": meta_sha},
                "raw_batches": batches, "code": _code_manifest(),
                "metric": {"name": "LPIPS", "net": "alex", "source": "frozen spec.src_u8",
                           "generated": "original raw rgb_u8", "input_range": "RGB01 -> [-1,1]",
                           "changed_fields": ["rows[*].lpips"],
                           "summary_policy": "Only rows are repaired; external original summaries retain legacy LPIPS",
                           "legacy_summary_paths": [str(base / "f1_summary.json"),
                                                    str(base.parent / "f1_summary.json")],
                           "v2_summary_source": OUTPUT_NAME + ":rows[*].lpips"}}
    return ArmInputs(arm, raw_dir, eval_path, evaluation, batches, manifest)


def replace_lpips(evaluation: dict, values: dict[str, float]) -> dict:
    """Keep row order/identity and every field except the LPIPS scalar."""
    ids = [row["task_id"] for row in evaluation["rows"]]
    _require(len(ids) == len(set(ids)) and set(ids) == set(values), "LPIPS replacement requires the exact eval ID set")
    _require(all(type(value) in (int, float) and math.isfinite(value) for value in values.values()),
             "LPIPS replacement values must be finite numbers")
    repaired = copy.deepcopy(evaluation)
    for row in repaired["rows"]:
        row["lpips"] = float(values[row["task_id"]])
    return repaired


def _model_sha(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        cpu = tensor.detach().cpu().contiguous()
        digest.update(f"{name}:{cpu.dtype}:{tuple(cpu.shape)}\n".encode())
        digest.update(memoryview(cpu.numpy()).cast("B"))
    return digest.hexdigest()


def _lpips_values(model, generated, source, device: str) -> list[float]:
    import torch
    generated01, source01 = rgb01(generated), rgb01(source)
    _require(generated01.shape == source01.shape, "LPIPS RGB pair shapes differ")
    with torch.no_grad():
        values = model(generated01.to(device) * 2 - 1, source01.to(device) * 2 - 1)
    _require(values.numel() == len(generated01) and bool(torch.isfinite(values).all()), "Invalid LPIPS output")
    return [float(value) for value in values.detach().cpu().reshape(-1)]


def _verify_unchanged(manifest: dict) -> None:
    for item in (manifest["spec"], manifest["original_eval"], manifest["raw_meta"],
                 *manifest["raw_batches"], *manifest["code"]["files"]):
        _require(sha(item["path"]) == item["sha256"], f"Input changed during LPIPS repair: {item['path']}")


def repair_arm(spec: FrozenSpec, inputs: ArmInputs, model, *, device: str,
               batch_size: int, model_sha: str, identity_lpips: float) -> Path:
    import torch
    _require(batch_size > 0, "Positive LPIPS batch size required")
    output = inputs.eval_path.with_name(OUTPUT_NAME)
    provenance = inputs.eval_path.with_name(PROVENANCE_NAME)
    _require(not output.exists(), f"Versioned output already exists; refusing to replace it: {output}")
    manifest = {**inputs.manifest, "status": "inputs_verified", "device": device,
                "batch_size": batch_size, "model_state_sha256": model_sha,
                "identity_lpips": identity_lpips, "started_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    # Persist the complete input/model digest before any repaired result is written.
    write(provenance, manifest)
    values: dict[str, float] = {}
    for entry in inputs.batches:
        path, ids = Path(entry["path"]), entry["ids"]
        pixels = _validate_batch(_load_tensor_file(path), ids, path)
        for start in range(0, len(ids), batch_size):
            group = ids[start:start + batch_size]
            source = torch.stack([spec.source_u8[spec.tasks[tid]["source_pos"]] for tid in group])
            scores = _lpips_values(model, pixels[start:start + len(group)], source, device)
            values.update(zip(group, scores))
    repaired = replace_lpips(inputs.evaluation, values)
    _validate_eval(repaired, spec.tasks, f"{inputs.arm}/repaired")
    _verify_unchanged(manifest)
    write(output, repaired)
    manifest.update(status="complete", completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    output={"path": str(output), "sha256": sha(output), "n_tasks": 750},
                    lpips_mean=sum(values.values()) / len(values))
    write(provenance, manifest)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=F1_DIR)
    parser.add_argument("--spec", type=Path, help="Original frozen F1 .pt; defaults to BASE/artist_holdout_750_spec.pt")
    parser.add_argument("--arm", action="append", help="Exact arm name; repeat to select multiple arms")
    parser.add_argument("--dry-run", action="store_true", help="Validate all original inputs on CPU without importing LPIPS")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args(argv)
    report: dict = {"mode": "preflight" if args.dry_run else "repair", "arms": {}, "errors": {}}
    try:
        _require(args.batch_size > 0, "--batch-size must be positive")
        spec = validate_spec(args.spec or args.base / SPEC_NAME)
        measured = args.base / "measured"
        arms = args.arm or (sorted(p.name for p in measured.iterdir() if p.is_dir() and (p / "eval.json").is_file())
                            if measured.is_dir() else [])
        _require(bool(arms) and len(arms) == len(set(arms)), "No distinct original measured F1 arms selected")
        verified = []
        for arm in arms:
            try:
                inputs = preflight_arm(spec, args.base, arm)
                verified.append(inputs)
                report["arms"][arm] = {"status": "inputs_verified", "n_tasks": 750, "n_sources": 150,
                                       "n_artists": 38, "n_raw_batches": len(inputs.batches),
                                       "spec_sha256": spec.manifest["spec"]["sha256"]}
            except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
                report["errors"][arm] = str(error)
        if not args.dry_run and verified:
            import lpips
            model = lpips.LPIPS(net="alex").eval().to(args.device)
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            source = spec.source_u8[:1]
            identity = _lpips_values(model, source, source, args.device)[0]
            _require(abs(identity) <= 1e-6, f"Identity LPIPS sanity check failed: {identity}")
            model_digest = _model_sha(model)
            for inputs in verified:
                try:
                    output = repair_arm(spec, inputs, model, device=args.device, batch_size=args.batch_size,
                                        model_sha=model_digest, identity_lpips=identity)
                    report["arms"][inputs.arm].update(status="complete", output=str(output))
                    print(f"[F1 LPIPS repaired] {inputs.arm}: 750 original tasks", file=sys.stderr, flush=True)
                except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
                    report["errors"][inputs.arm] = str(error)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError) as error:
        report["errors"]["preflight_or_model"] = str(error)
    report["status"] = "failed" if report["errors"] else ("preflight_complete" if args.dry_run else "complete")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    return 2 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
