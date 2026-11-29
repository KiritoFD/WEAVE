"""CPU paired statistics for recovered, original Artist-Holdout F1 task scores.

Requires the original frozen spec plus two explicitly selected complete 750-row
evaluations. It never selects sources or loads generation/referee models. LPIPS
requires legacy v2 repair provenance or a complete fresh unified contract. Missing
instance scores remain missing; instance comparisons also require matching
original-reference and evaluator hashes in the two input rows.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from .common import read, sha, write
from .lpips_repair import F1_DIR, OUTPUT_NAME, PROVENANCE_NAME, SPEC_NAME, FrozenSpec, validate_spec

BOOT = 2000
SEED = 20261129
METRICS = {
    "dino_c": "C",
    "dino_s": "Bank-S",
    "target_top1": "CSD Top-1",
    "lpips": "LPIPS",
    "inst_dino_s": "Inst-DINO-S",
    "inst_csd": "Inst-CSD",
}
IDENTITY_FIELDS = {
    "src_stem": "source_stem", "src_artist": "source_artist",
    "src_style": "source_style", "tgt_style": "target_style",
    "src_style_id": "source_style_id", "tgt_style_id": "target_style_id",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _hash_ids(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-fA-F]{64}", value))


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _fresh_evaluator(evaluation: dict, spec: FrozenSpec) -> str:
    """Bind actual fresh spec pixels/features to the common, model-hashed referee."""
    import torch
    from .f1_shared_protocol import (check_evaluation_contract, _tensor_record,
                                     _feature_record, validate_features)
    envelope = evaluation.get("evaluator_contract")
    evaluator_hash = check_evaluation_contract(envelope)
    _require("evaluator_hash" not in evaluation or evaluation["evaluator_hash"] == evaluator_hash,
             "Fresh evaluator_hash differs from its common envelope")
    inputs = evaluation.get("inputs", {})
    record = inputs.get("spec", {})
    _require(record.get("sha256") == spec.manifest["spec"]["sha256"]
             and Path(record.get("path", "")).resolve() == spec.path,
             "Fresh evaluation spec path/hash differs")
    common = envelope["contract"]["inputs"]
    _require(common["source_pixels"] == _tensor_record(spec.source_u8),
             "Fresh common source pixels differ from actual spec.src_u8")
    raw = torch.load(spec.path, map_location="cpu", weights_only=False)
    _require(raw.get("rebuild_contract", {}).get("schema") == "f1_fresh_rebuild_v1",
             "Fresh evaluation requires an original-RGB rebuilt spec")
    source_features = {key: _feature_record(raw[f"src_{key}"], 150, width, key)
                       for key, width in (("dino", 384), ("csd", 768))}
    refs = validate_features({key: raw[f"ref_{key}_original"]
                              for key in ("dino", "csd", "clip")}, 150)
    _require(source_features == common["source_features"]
             and refs == common["original_reference_features"],
             "Fresh common source/reference feature tensors differ from actual spec")
    _require(common["movement_clip_bank"] == _feature_record(raw["ref_clip"], 5, 512, "CLIP bank")
             and common["csd_prototypes"] == _feature_record(raw["csd_proto"], 5, 768, "CSD prototypes"),
             "Fresh common feature-bank tensors differ from actual spec")
    _require(sha(spec.path) == record["sha256"], "Fresh spec changed while validating features")
    return evaluator_hash


def load_scores(path: Path | str, spec: FrozenSpec) -> tuple[dict[str, dict], dict]:
    """Validate identity independently of optional metric availability."""
    import torch
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing existing F1 evaluation: {path}")
    digest = sha(path)
    evaluation = read(path)
    _require(isinstance(evaluation, dict), f"{path}: evaluation dictionary required")
    rows = evaluation.get("rows")
    _require(isinstance(rows, list) and len(rows) == 750, f"{path}: exactly 750 task rows required")
    # Older native eval has all three counters; score exports may omit them.
    for key, expected in (("n_total", 750), ("n_cross", 750), ("n_same", 0), ("n", 750)):
        _require(key not in evaluation or evaluation[key] == expected, f"{path}: inconsistent {key}")
    by_id = {}
    evaluator_hash = evaluation.get("evaluator_hash")
    evaluator_code = evaluation.get("evaluator_code_sha256")
    fresh = evaluation.get("schema") == "f1_unified_eval_v1"
    if fresh:
        evaluator_hash = _fresh_evaluator(evaluation, spec)
        raw_spec = torch.load(spec.path, map_location="cpu", weights_only=False)
        references = raw_spec["rebuild_contract"]["references"]
    for row in rows:
        _require(isinstance(row, dict), f"{path}: row dictionary required")
        task_id = row.get("task_id")
        _require(isinstance(task_id, str) and task_id in spec.tasks and task_id not in by_id,
                 f"{path}: unknown/duplicate task ID {task_id}")
        task = spec.tasks[task_id]
        _require(all(row.get(field) == task[source] for field, source in IDENTITY_FIELDS.items()),
                 f"{path}/{task_id}: source/artist/target mapping differs from frozen spec")
        _require(row.get("is_cross") is True, f"{path}/{task_id}: F1 requires all tasks to be cross")
        _require("source_pos" not in row or row["source_pos"] == task["source_pos"],
                 f"{path}/{task_id}: wrong source_pos")
        if fresh:
            _require(row.get("evaluator_hash") == evaluator_hash,
                     f"{path}/{task_id}: row/common evaluator hash differs")
            output_pixel = row.get("output_pixel_sha256")
            _require(_is_sha(output_pixel), f"{path}/{task_id}: output pixel hash missing")
            task_index = task["source_pos"] * 5 + task["target_style_id"]
            ref_index = row.get("ref_index")
            requested = row.get("run_target_style_id", task["target_style_id"])
            expected_ref_index = int(requested) * 30 + task_index % 30
            _require(ref_index == expected_ref_index and 0 <= ref_index < len(references),
                     f"{path}/{task_id}: reference index differs from original task order")
            ref = references[ref_index]
            _require(row.get("ref_id") == ref["stem"]
                     and row.get("ref_original_sha256") == ref["sha256"],
                     f"{path}/{task_id}: original reference identity differs from fresh spec")
        normalized = dict(row)
        if "evaluator_hash" not in normalized and _is_sha(evaluator_hash):
            normalized["evaluator_hash"] = evaluator_hash
        if "evaluator_code_sha256" not in normalized and isinstance(evaluator_code, dict):
            normalized["evaluator_code_sha256"] = evaluator_code
        by_id[task_id] = normalized
    _require(set(by_id) == set(spec.tasks), f"{path}: task set differs from frozen spec")
    _require(sha(path) == digest, f"Evaluation changed while being read: {path}")
    return by_id, {"path": str(path), "sha256": digest, "n_tasks": 750,
                   "task_ids_sha256": _hash_ids(sorted(by_id)),
                   "evaluation_schema": evaluation.get("schema"),
                   "evaluator_hash": evaluator_hash if fresh else None,
                   "summary_policy": "Only per-task rows are read; all input aggregate summaries are ignored"}


def _fresh_lpips_contract(path: Path, digest: str, spec: FrozenSpec,
                          evaluation: dict, provenance_path: Path | None) -> dict:
    import torch
    provenance_path = provenance_path or path.with_name("eval.provenance.json")
    result = {"status": "invalid", "provenance_path": str(provenance_path), "reason": None}
    try:
        evaluator_hash = _fresh_evaluator(evaluation, spec)
        lpips = evaluation.get("lpips_contract", {})
        shared = evaluation["evaluator_contract"]["contract"]
        _require(lpips.get("schema") == "f1_fresh_lpips_v1" and lpips.get("net") == "alex"
                 and lpips.get("input_range") == "RGB01 -> [-1,1]"
                 and lpips.get("n_tasks") == 750, "Fresh LPIPS metric contract differs")
        _require(lpips.get("model_state_sha256") == shared["models"]["lpips"]["sha256"],
                 "Fresh LPIPS model state differs from common referee")
        identity = lpips.get("identity_lpips")
        _require(_number(identity) and abs(identity) <= 1e-6, "Fresh LPIPS identity check invalid")
        _require(lpips.get("source_pixels") == shared["inputs"]["source_pixels"],
                 "Fresh LPIPS source pixels differ from common contract")
        inputs = evaluation.get("inputs", {})
        output_manifest = inputs.get("output_manifest", {})
        manifest_path = Path(output_manifest.get("path", "")).resolve()
        manifest_sha = output_manifest.get("sha256")
        _require(_is_sha(manifest_sha) and manifest_path.is_file()
                 and sha(manifest_path) == manifest_sha
                 and lpips.get("raw_output_manifest_sha256") == manifest_sha,
                 "Fresh LPIPS raw output manifest path/hash differs")
        manifest = read(manifest_path)
        _require(manifest.get("schema") == "f1_unified_output_manifest_v1"
                 and manifest.get("arm") == evaluation.get("arm")
                 and manifest.get("pixel_hash_layout") == "uint8 CHW RGB512"
                 and manifest.get("n_tasks") == 750
                 and manifest.get("spec_sha256") == spec.manifest["spec"]["sha256"],
                 "Fresh output manifest spec hash differs")
        entries = manifest.get("rows", [])
        _require(len(entries) == 750 and len({r.get("task_id") for r in entries}) == 750
                 and {r.get("task_id") for r in entries} == set(spec.tasks),
                 "Fresh output manifest does not preserve exact 750 task IDs")
        from .f1_score_unified import _reader, _pixel_sha
        get_pixels = _reader()
        checked = {}
        checked_sources = {}
        raw_spec = torch.load(spec.path, map_location="cpu", weights_only=False)
        expected_sources = raw_spec["rebuild_contract"]["sources"]
        expected_refs = raw_spec["rebuild_contract"]["references"]
        source_pixels = {i: _pixel_sha(spec.source_u8[i]) for i in range(150)}
        scored = {row["task_id"]: row for row in evaluation["rows"]}
        for entry in entries:
            task = spec.tasks[entry["task_id"]]
            source_pos = task["source_pos"]
            _require(entry.get("source_pos") == source_pos,
                     "Fresh output manifest source mapping differs")
            source = expected_sources[source_pos]
            _require(entry.get("source_path") == source["path"]
                     and entry.get("source_sha256") == source["sha256"],
                     "Fresh output manifest source identity differs from spec")
            if source["path"] not in checked_sources:
                source_path = Path(source["path"])
                checked_sources[source["path"]] = sha(source_path) if source_path.is_file() else None
            _require(checked_sources[source["path"]] == source["sha256"],
                     "Fresh original source file/hash differs from spec")
            output_file = Path(entry.get("output_path", "")).resolve()
            output_sha = entry.get("output_sha256")
            _require(_is_sha(output_sha) and _is_sha(entry.get("pixel_sha256"))
                     and output_file.is_file(), "Fresh output file/pixel hash missing")
            if str(output_file) not in checked:
                checked[str(output_file)] = sha(output_file)
            _require(checked[str(output_file)] == output_sha, "Fresh output file/hash differs")
            _require(entry.get("source_pixel_sha256_CHW") == source_pixels[task["source_pos"]],
                     "Fresh output manifest source pixels differ from actual spec")
            _require(_pixel_sha(get_pixels(entry)) == entry["pixel_sha256"]
                     and scored[entry["task_id"]].get("output_pixel_sha256") == entry["pixel_sha256"],
                     "Fresh output manifest/scored/actual pixel hashes differ")
            row = scored[entry["task_id"]]
            task_index = source_pos * 5 + task["target_style_id"]
            requested = int(row.get("run_target_style_id", task["target_style_id"]))
            ref_index = row.get("ref_index")
            _require(ref_index == requested * 30 + task_index % 30,
                     "Fresh row reference index differs from original task order")
            ref = expected_refs[ref_index]
            _require(row.get("ref_id") == ref["stem"]
                     and row.get("ref_original_sha256") == ref["sha256"],
                     "Fresh row reference identity differs from spec")
        _require(provenance_path.is_file(), "Fresh LPIPS evaluation provenance is missing")
        prov_sha = sha(provenance_path)
        provenance = read(provenance_path)
        output = provenance.get("output", {})
        _require(provenance.get("status") == "complete"
                 and provenance.get("schema") == "f1_unified_score_provenance_v1"
                 and Path(output.get("path", "")).resolve() == path
                 and output.get("sha256") == digest and output.get("n_tasks") == 750,
                 "Fresh LPIPS provenance output path/hash/count differs")
        _require(provenance.get("inputs") == inputs and provenance.get("evaluator_hash") == evaluator_hash,
                 "Fresh LPIPS provenance inputs/evaluator hash differs")
        code = provenance.get("code", {})
        code_files = code if isinstance(code, list) else code.get("files", [])
        _require(bool(code_files), "Fresh LPIPS code provenance is missing")
        for code in code_files:
            code_path = Path(code.get("path", ""))
            _require(_is_sha(code.get("sha256")) and code_path.is_file()
                     and sha(code_path) == code["sha256"], "Fresh LPIPS code file/hash differs")
        _require(sha(provenance_path) == prov_sha and sha(path) == digest
                 and sha(manifest_path) == manifest_sha, "Fresh LPIPS inputs changed while validating")
        result.update(status="valid", schema="f1_fresh_lpips_v1", reason=None, sha256=prov_sha,
                      model_state_sha256=lpips["model_state_sha256"], evaluator_hash=evaluator_hash)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        result["reason"] = str(error)
    return result


def lpips_contract(path: Path, digest: str, spec: FrozenSpec,
                   provenance_path: Path | None = None) -> dict:
    """Reject legacy LPIPS only; other metrics remain usable on the same rows."""
    evaluation = read(path)
    if evaluation.get("schema") == "f1_unified_eval_v1":
        return _fresh_lpips_contract(path, digest, spec, evaluation, provenance_path)
    provenance_path = provenance_path or path.with_name(PROVENANCE_NAME)
    result = {"status": "invalid", "provenance_path": str(provenance_path), "reason": None}
    try:
        _require(path.name == OUTPUT_NAME, f"LPIPS requires the versioned {OUTPUT_NAME}")
        _require(provenance_path.is_file(), "LPIPS v2 provenance is missing")
        prov_sha = sha(provenance_path)
        provenance = read(provenance_path)
        _require(provenance.get("schema") == "f1_lpips_v2" and provenance.get("status") == "complete",
                 "LPIPS provenance must have complete f1_lpips_v2 status")
        _require(Path(provenance.get("output", {}).get("path", "")).resolve() == path,
                 "LPIPS provenance output path differs")
        arm = path.parent.name
        base = path.parent.parent.parent
        _require(provenance.get("arm") == arm, "LPIPS provenance arm differs")
        _require(Path(provenance.get("original_eval", {}).get("path", "")).resolve()
                 == (path.parent / "eval.json").resolve(), "LPIPS provenance original eval path differs")
        _require(Path(provenance.get("raw_meta", {}).get("path", "")).resolve()
                 == (base / "raw" / arm / "meta.json").resolve(), "LPIPS provenance raw meta path differs")
        _require(provenance.get("spec", {}).get("sha256") == spec.manifest["spec"]["sha256"],
                 "LPIPS provenance frozen spec hash differs")
        _require(provenance.get("source_pixels") == spec.manifest["source_pixels"],
                 "LPIPS provenance source pixels/identity differ")
        _require(provenance.get("audit") == spec.manifest["audit"], "LPIPS provenance audit differs")
        output = provenance.get("output", {})
        _require(Path(output.get("path", "")).resolve() == path and path.is_file()
                 and sha(path) == digest, "LPIPS versioned output path/hash differs")
        _require(output.get("sha256") == digest and output.get("n_tasks") == 750,
                 "LPIPS provenance output hash/count differs")
        metric = provenance.get("metric", {})
        _require(metric.get("name") == "LPIPS" and metric.get("net") == "alex"
                 and metric.get("input_range") == "RGB01 -> [-1,1]"
                 and metric.get("changed_fields") == ["rows[*].lpips"], "LPIPS metric contract differs")
        identity = provenance.get("identity_lpips")
        _require(_number(identity) and abs(identity) <= 1e-6, "LPIPS identity check is missing/invalid")
        _require(_is_sha(provenance.get("model_state_sha256")), "LPIPS model state hash is missing/invalid")
        _require(_is_sha(provenance.get("original_eval", {}).get("sha256"))
                 and _is_sha(provenance.get("raw_meta", {}).get("sha256")), "LPIPS input hashes missing")
        git_head = provenance.get("code", {}).get("git_head")
        _require(git_head is None or (isinstance(git_head, str)
                 and bool(re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", git_head))),
                 "LPIPS source-code provenance hashes missing")
        for key in ("original_eval", "raw_meta"):
            evidence = provenance[key]
            evidence_path = Path(evidence["path"])
            _require(evidence_path.is_file() and sha(evidence_path) == evidence["sha256"],
                     f"LPIPS {key} file/hash mismatch")
        original_path = Path(provenance["original_eval"]["path"])
        original_eval = read(original_path)
        repaired_eval = read(path)
        original_rows = original_eval.get("rows", [])
        repaired_rows = repaired_eval.get("rows", [])
        _require(len(original_rows) == len(repaired_rows) == 750, "LPIPS original/output rows are incomplete")
        for old, new in zip(original_rows, repaired_rows):
            _require(old.get("task_id") == new.get("task_id")
                     and {k: v for k, v in old.items() if k != "lpips"}
                     == {k: v for k, v in new.items() if k != "lpips"},
                     "LPIPS v2 output changed fields beyond row LPIPS or reordered task IDs")
        raw_meta_path = Path(provenance["raw_meta"]["path"])
        raw_meta = read(raw_meta_path)
        _require(raw_meta.get("kind") == "f1_artist_holdout" and raw_meta.get("arm") == arm
                 and raw_meta.get("n_tasks") == 750 and raw_meta.get("decoder") == "S10",
                 "LPIPS raw meta identity/count/decoder differs")
        raw_entries = provenance.get("raw_batches", [])
        raw_ids = []
        meta_entries = raw_meta.get("batches", [])
        _require(len(raw_entries) == len(meta_entries), "LPIPS provenance/raw meta batch count differs")
        for batch, meta_entry in zip(raw_entries, meta_entries):
            _require(_is_sha(batch.get("sha256")), "LPIPS raw batch hash missing")
            ids = batch.get("ids")
            _require(isinstance(ids, list) and all(isinstance(tid, str) for tid in ids),
                     "LPIPS raw batch task IDs missing")
            batch_path = Path(batch.get("path", ""))
            expected_path = (raw_meta_path.parent / meta_entry.get("file", "")).resolve()
            _require(batch_path.resolve() == expected_path and batch.get("offset") == meta_entry.get("offset")
                     and ids == meta_entry.get("ids"), "LPIPS provenance/raw meta batch mapping differs")
            _require(batch_path.is_file() and sha(batch_path) == batch["sha256"],
                     "LPIPS raw batch file/hash mismatch")
            raw_ids.extend(ids)
        _require(len(raw_ids) == 750 and len(set(raw_ids)) == 750 and set(raw_ids) == set(spec.tasks),
                 "LPIPS provenance raw task set differs")
        code_files = provenance.get("code", {}).get("files", [])
        _require(len(code_files) >= 1, "LPIPS source-code provenance file hashes missing")
        for code in code_files:
            code_path = Path(code.get("path", ""))
            _require(_is_sha(code.get("sha256")) and code_path.is_file() and sha(code_path) == code["sha256"],
                     "LPIPS source-code file/hash mismatch")
        _require(sha(provenance_path) == prov_sha, "LPIPS provenance changed while read")
        result.update(status="valid", reason=None, sha256=prov_sha,
                      model_state_sha256=provenance["model_state_sha256"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        result["reason"] = str(error)
    return result


def _metric_value(row: dict, metric: str) -> tuple[float | None, str | None]:
    if metric not in row or row[metric] is None:
        return None, "missing"
    value = row[metric]
    if not _number(value):
        return None, "nonfinite_or_nonnumeric"
    if metric == "target_top1" and value not in (0, 1):
        return None, "top1_outside_0_or_1"
    return float(value), None


def _instance_contract(a: dict, b: dict) -> str | None:
    if not _is_sha(a.get("ref_original_sha256")) or not _is_sha(b.get("ref_original_sha256")):
        return "missing_original_reference_sha256"
    if a["ref_original_sha256"].lower() != b["ref_original_sha256"].lower():
        return "different_original_reference_sha256"
    if not a.get("ref_id") or not b.get("ref_id"):
        return "missing_reference_id"
    if a["ref_id"] != b["ref_id"]:
        return "different_reference_id"
    if "ref_canonical_rgb_sha256" in a or "ref_canonical_rgb_sha256" in b:
        if not (_is_sha(a.get("ref_canonical_rgb_sha256"))
                and a.get("ref_canonical_rgb_sha256") == b.get("ref_canonical_rgb_sha256")):
            return "different_or_missing_canonical_reference_pixel_sha256"
    evaluator_a = _row_evaluator_hash(a)
    evaluator_b = _row_evaluator_hash(b)
    if not _is_sha(evaluator_a) or not _is_sha(evaluator_b):
        return "missing_evaluator_hash"
    if evaluator_a.lower() != evaluator_b.lower():
        return "different_evaluator_hash"
    return None


def _row_evaluator_hash(row: dict) -> str | None:
    """Accept explicit row hash or the deterministic scorer-code manifest digest."""
    if _is_sha(row.get("evaluator_hash")):
        return row["evaluator_hash"]
    manifest = row.get("evaluator_code_sha256")
    if isinstance(manifest, dict) and manifest and all(_is_sha(v) for v in manifest.values()):
        packed = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(packed).hexdigest()
    return None


def _coverage(rows: dict[str, dict], ids: list[str], metric: str) -> tuple[dict, dict[str, float]]:
    values, missing, invalid = {}, [], {}
    for task_id in ids:
        value, reason = _metric_value(rows[task_id], metric)
        if reason == "missing":
            missing.append(task_id)
        elif reason:
            invalid[task_id] = reason
        else:
            values[task_id] = value
    return {"n_expected": 750, "n_present": 750 - len(missing), "n_finite": len(values),
            "n_missing": len(missing), "n_invalid": len(invalid),
            "missing_task_ids": missing, "invalid_task_ids": invalid}, values


def _interval(point: float, samples: np.ndarray) -> dict:
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"mean": float(point), "ci95": [float(low), float(high)]}


def _paired_bootstrap(a: np.ndarray, b: np.ndarray, labels: list[str], *, seed: int,
                      macro: bool = False) -> dict:
    """Duplicate cluster draws retain every task; macro averages clusters equally."""
    names, inverse = np.unique(np.asarray(labels, dtype=str), return_inverse=True)
    counts = np.bincount(inverse, minlength=len(names))
    sums_a = np.bincount(inverse, weights=a, minlength=len(names))
    sums_b = np.bincount(inverse, weights=b, minlength=len(names))
    draws = np.random.default_rng(seed).integers(0, len(names), size=(BOOT, len(names)))
    if macro:
        means_a, means_b = sums_a / counts, sums_b / counts
        sample_a, sample_b = means_a[draws].mean(1), means_b[draws].mean(1)
        point_a, point_b = means_a.mean(), means_b.mean()
    else:
        denominator = counts[draws].sum(1)
        sample_a, sample_b = sums_a[draws].sum(1) / denominator, sums_b[draws].sum(1) / denominator
        point_a, point_b = a.mean(), b.mean()
    result = {"n_tasks": len(a), "n_clusters": len(names), "bootstrap_draws": BOOT, "seed": seed,
              "resampling": "clusters with replacement; repeated draws retain multiplicity",
              "point_weighting": "equal cluster means" if macro else "equal tasks",
              "candidate": _interval(point_a, sample_a), "baseline": _interval(point_b, sample_b),
              "delta_candidate_minus_baseline": _interval(point_a - point_b, sample_a - sample_b)}
    delta = result["delta_candidate_minus_baseline"]
    delta["excludes_zero"] = bool(delta["ci95"][0] > 0 or delta["ci95"][1] < 0)
    return result


def compare(spec: FrozenSpec, candidate: dict[str, dict], baseline: dict[str, dict], *,
            candidate_lpips: dict, baseline_lpips: dict, seed: int = SEED) -> dict:
    ids = sorted(spec.tasks)
    _require(set(candidate) == set(baseline) == set(ids), "Statistics require the exact frozen 750 task IDs")
    sources = [spec.tasks[tid]["source_stem"] for tid in ids]
    artists = [spec.tasks[tid]["source_artist"] for tid in ids]
    _require(len(set(sources)) == 150 and len(set(artists)) == 38, "F1 requires 150 source clusters and 38 artist clusters")
    result = {}
    for metric, label in METRICS.items():
        coverage_a, values_a = _coverage(candidate, ids, metric)
        coverage_b, values_b = _coverage(baseline, ids, metric)
        paired = sorted(set(values_a) & set(values_b))
        excluded = {}
        gate_reason = None
        if metric == "lpips" and (candidate_lpips.get("status") != "valid" or baseline_lpips.get("status") != "valid"):
            gate_reason = "LPIPS requires valid legacy-v2 or fresh-unified provenance for both evaluations"
            excluded = {tid: "unverified_lpips_provenance" for tid in paired}
        elif metric.startswith("inst_"):
            excluded = {tid: reason for tid in paired
                        if (reason := _instance_contract(candidate[tid], baseline[tid]))}
        valid = [tid for tid in paired if tid not in excluded]
        item = {"label": label, "field": metric, "coverage": {"candidate": coverage_a, "baseline": coverage_b,
                "paired_finite": len(paired), "paired_valid": len(valid), "n_expected": 750,
                "excluded_task_reasons": excluded, "paired_valid_ids_sha256": _hash_ids(valid)},
                "status": "complete" if len(valid) == 750 else ("invalid" if gate_reason or excluded else "missing"),
                "reason": gate_reason or ("Full 750 valid paired values are required for formal F1 statistics" if len(valid) != 750 else None),
                "source_cluster": None, "artist_cluster": None, "artist_macro": None}
        if valid:
            a, b = np.asarray([values_a[tid] for tid in valid]), np.asarray([values_b[tid] for tid in valid])
            valid_sources = [spec.tasks[tid]["source_stem"] for tid in valid]
            valid_artists = [spec.tasks[tid]["source_artist"] for tid in valid]
            item["source_cluster"] = _paired_bootstrap(a, b, valid_sources, seed=seed)
            item["artist_cluster"] = _paired_bootstrap(a, b, valid_artists, seed=seed)
            present_artists = sorted(set(valid_artists))
            item["artist_cluster"]["n_artists_expected"] = 38
            item["artist_cluster"]["complete_38_artists"] = len(present_artists) == 38
            if len(present_artists) == 38:
                item["artist_macro"] = _paired_bootstrap(a, b, valid_artists, seed=seed, macro=True)
                item["artist_macro"]["per_artist"] = {
                    artist: {"n_sources": len({sources[i] for i, name in enumerate(artists) if name == artist}),
                         "n_tasks": valid_artists.count(artist),
                         "candidate": float(a[np.asarray(valid_artists) == artist].mean()),
                         "baseline": float(b[np.asarray(valid_artists) == artist].mean())}
                    for artist in present_artists}
        if len(valid) == 750:
            item["status"] = "complete"
            item["reason"] = None
        elif valid:
            item["status"] = "partial"
            item["reason"] = "Paired statistics use only the listed finite and contract-valid task intersection"
            if item["artist_macro"] is None:
                item["reason"] += "; artist-macro requires valid paired data for all 38 artists"
        result[metric] = item
    return {"n_tasks": 750, "n_cross": 750, "n_same": 0, "n_source_clusters": 150,
            "n_artist_clusters": 38, "task_ids_sha256": _hash_ids(ids), "metrics": result,
            "inference_note": "150 source clusters and 38 artist clusters; not 150 independent artists. "
                              "Artist-cluster CI retains task weighting; artist-macro gives each of 38 artists equal weight.",
            "missing_policy": "No metric imputation or inference from bank/prototype scores; "
                              "incomplete metrics have coverage only, no formal subset CI.",
            "instance_policy": "Paired instance scores require identical per-task original-reference SHA256, ref_id and evaluator SHA256"}


def run(*, spec_path: Path, candidate_eval: Path, baseline_eval: Path, output: Path,
        candidate_provenance: Path | None = None, baseline_provenance: Path | None = None,
        seed: int = SEED) -> dict:
    paths = [spec_path.resolve(), candidate_eval.resolve(), baseline_eval.resolve()]
    provenance_paths = [candidate_provenance or candidate_eval.with_name(PROVENANCE_NAME),
                        baseline_provenance or baseline_eval.with_name(PROVENANCE_NAME),
                        candidate_eval.with_name("eval.provenance.json"),
                        baseline_eval.with_name("eval.provenance.json")]
    _require(output.resolve() not in paths + [p.resolve() for p in provenance_paths], "Output must not replace any input")
    spec = validate_spec(spec_path)
    candidate, candidate_manifest = load_scores(candidate_eval, spec)
    baseline, baseline_manifest = load_scores(baseline_eval, spec)
    fresh_a = candidate_manifest["evaluation_schema"] == "f1_unified_eval_v1"
    fresh_b = baseline_manifest["evaluation_schema"] == "f1_unified_eval_v1"
    if fresh_a or fresh_b:
        _require(fresh_a and fresh_b and candidate_manifest["evaluator_hash"] == baseline_manifest["evaluator_hash"],
                 "Fresh comparisons require the same actual referee/input contract for both evaluations")
    candidate_contract = lpips_contract(candidate_eval.resolve(), candidate_manifest["sha256"], spec,
                                       candidate_provenance.resolve() if candidate_provenance else None)
    baseline_contract = lpips_contract(baseline_eval.resolve(), baseline_manifest["sha256"], spec,
                                      baseline_provenance.resolve() if baseline_provenance else None)
    fresh = candidate_manifest["evaluation_schema"] == baseline_manifest["evaluation_schema"] == "f1_unified_eval_v1"
    result = {"schema": "f1_paired_statistics_v1", "scope": (
                  "Fresh deterministically rebuilt F1; new outputs, not historical reproduction" if fresh
                  else "Original frozen F1 Artist-Holdout-750 only"),
              "status": "statistics_only", "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
              "bootstrap_draws": BOOT, "seed": seed,
              "inputs": {"spec": spec.manifest, "candidate": candidate_manifest, "baseline": baseline_manifest,
                         "candidate_lpips": candidate_contract, "baseline_lpips": baseline_contract},
              "code": {"path": str(Path(__file__).resolve()), "sha256": sha(Path(__file__)),
                       "validator_sha256": sha(Path(__file__).with_name("lpips_repair.py")), "numpy": np.__version__},
              **compare(spec, candidate, baseline, candidate_lpips=candidate_contract,
                        baseline_lpips=baseline_contract, seed=seed)}
    for item in (spec.manifest["spec"], candidate_manifest, baseline_manifest):
        _require(sha(item["path"]) == item["sha256"], f"Input changed during statistics: {item['path']}")
    for contract in (candidate_contract, baseline_contract):
        if contract["status"] == "valid":
            _require(sha(contract["provenance_path"]) == contract["sha256"], "LPIPS provenance changed during statistics")
    write(output, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=F1_DIR / SPEC_NAME)
    parser.add_argument("--candidate-eval", type=Path, required=True)
    parser.add_argument("--baseline-eval", type=Path, required=True)
    parser.add_argument("--candidate-provenance", type=Path)
    parser.add_argument("--baseline-provenance", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    try:
        result = run(spec_path=args.spec, candidate_eval=args.candidate_eval,
                     baseline_eval=args.baseline_eval, output=args.output,
                     candidate_provenance=args.candidate_provenance,
                     baseline_provenance=args.baseline_provenance, seed=args.seed)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, AttributeError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}, ensure_ascii=False), flush=True)
        return 2
    print(json.dumps({"status": result["status"], "output": str(args.output), "n_tasks": 750,
                      "n_source_clusters": 150, "n_artist_clusters": 38,
                      "metric_status": {metric: item["status"] for metric, item in result["metrics"].items()}},
                     ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
