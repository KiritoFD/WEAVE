"""CPU inventory and explicit raw-source C64/Q32 construction.

Availability describes current assets, not executor implementation or permission.
Inventory never initializes CUDA. The raw builder needs no S10 decoder.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any
import unicodedata

import torch

from exp.r4_recipe_tuning.checkpoint import atomic_torch_save, sha256_file
from exp.r4_recipe_tuning.config import RunConfig
from src.utils.runtime import REPO

STYLES = ("Early_Renaissance", "Impressionism", "Minimalism", "Rococo", "Ukiyo_e")
OPTIONAL_ARTIFACTS = {
    "raw_condition_cache": "runs/r4_recipe_tuning/assets/raw_condition_cache.pt",
    "raw_pixel_cache": "runs/r4_recipe_tuning/assets/raw_pixel_cache.pt",
    "endpoint_gradient_parity": "runs/r4_recipe_tuning/diagnostics/endpoint_gradient_parity.json",
}
E_TRAIN = ("ecore", "ccf_pool", "e_pool", "cnx_stiefel", "cnx_bank", "e_raw_stats", "s10", "convnext", "vgg")
P_TRAIN = ("pcore", "ccf_pool", "pool_c", "cnx_stiefel", "cnx_bank", "e_raw_stats", "s10", "convnext", "vgg")
E_EVAL = ("ecore", "s10", "test750_struct", "cnx_stiefel", "eval_sources", "tasks750")
P_EVAL = (*E_EVAL, "pcore", "cnx_bank", "analytic_priors")


def sha256_ids(ids: list[str]) -> str:
    return hashlib.sha256(json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def canonical_pid(name: str) -> str:
    return unicodedata.normalize("NFC", Path(str(name).replace("\\", "/")).stem.split("__")[-1]).casefold()


def build_train_rgb_map(ids: list[str], sid: torch.Tensor, root: Path = REPO) -> tuple[list[str | None], dict]:
    """Keep exact ordered training IDs and dataset identity; no cross-dataset guesses."""
    if len(ids) != len(sid):
        raise ValueError("train IDs and style rows differ")
    roots = {"d5": (root.parent / "train_512clean", root / "datasets/distinct5_512/train",
                    root / "datasets/distinct5_512/train_512clean"),
             "wikiart": (root / "datasets/wikiart_new_512",)}
    lookup, duplicates = {}, []
    for kind, bases in roots.items():
        for base in bases:
            for style_id, style in enumerate(STYLES):
                directory = base / style
                if not directory.is_dir():
                    continue
                for path in sorted(directory.iterdir()):
                    if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                        continue
                    key = (kind, style_id, canonical_pid(path.name))
                    previous = lookup.get(key)
                    if previous and Path(previous).parent == path.parent and Path(previous) != path:
                        duplicates.append({"key": list(key), "paths": [previous, str(path)]})
                    lookup.setdefault(key, str(path))
    # v28's manifest fallback preserves filename identity for numeric raw files.
    manifest, raw_root = root / "weights_local/wikiart_new_512/manifest.jsonl", root.parent / "data/wikiart"
    if manifest.is_file() and raw_root.is_dir():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            sub = "train/train" if row.get("provenance") == "official_train" else "test/test"
            path = raw_root / sub / f"{row['id']}.jpg"
            if path.is_file():
                lookup.setdefault(("wikiart", STYLES.index(row["style"]), canonical_pid(row["filename"])), str(path))
    mapped, missing, counts = [], [], Counter()
    for row, (sample_id, style_id) in enumerate(zip(ids, sid.tolist())):
        kind = sample_id.split("__", 1)[0]
        path = lookup.get((kind, int(style_id), canonical_pid(sample_id)))
        mapped.append(path)
        counts[kind if path else "missing"] += 1
        if path is None:
            missing.append({"row": row, "id": sample_id, "sid": int(style_id), "kind": kind})
    return mapped, {"rows": len(ids), "mapped": len(ids) - len(missing), "missing_count": len(missing),
                    "dataset_counts": dict(counts), "duplicate_keys": duplicates,
                    "missing_examples": missing[:20], "ids_sha256": sha256_ids(ids)}


def _shape(value: Any) -> dict:
    if torch.is_tensor(value):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {str(key): _shape(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return {"rows": len(value), "first_type": type(value[0]).__name__ if value else None}
    return {"type": type(value).__name__}


def cpu_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except RuntimeError as exc:
        if "mmap can only" not in str(exc):
            raise
        return torch.load(path, map_location="cpu", weights_only=False)


def configured_paths(root: Path) -> dict[str, Path]:
    return RunConfig.read(root / "docs/system/optimization/training/r4_config.json").assets.resolve(root)


def _offline_weight(root: Path, filename: str) -> Path:
    asset_root = Path(os.environ.get("WEAVE_ASSET_ROOT", str(root.parent)))
    eval_root = Path(os.environ.get("WEAVE_EVAL_CACHE_ROOT", str(asset_root / "eval_cache")))
    torch_root = Path(os.environ.get("TORCH_HOME", str(Path.home() / ".cache/torch")))
    weight_root = Path(os.environ.get("WEAVE_WEIGHTS_ROOT", str(root / "weights")))
    candidates = (torch_root / "hub/checkpoints" / filename, eval_root / "torch/hub/checkpoints" / filename,
                  weight_root / filename, root / "_tmp" / filename)
    return next((p for p in candidates if p.is_file()), candidates[1])


def _record(path: Path) -> dict:
    record = {"path": str(path), "exists": path.is_file(), "sha256_verified": False}
    if path.is_file():
        stat = path.stat()
        record.update(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, status="present_unvalidated")
    else:
        record["status"] = "missing"
    return record


def _validate(name: str, obj: Any) -> list[str]:
    required = {
        "ecore": ("ema", "raw_stats", "priors"), "pcore": ("ema",),
        "ccf_pool": ("train", "holdout", "luma_proj"), "test750_struct": ("c_64",),
        "e_pool": ("src", "tid", "same", "hiC", "hiS"),
        "pool_c": ("real_idx", "tid", "z_real", "z_syn", "z_fwd", "z_shuf", "c_64", "y_64"),
        "cnx_stiefel": ("W_stiefel_cnx", "train", "test750"),
        "cnx_bank": ("norm_417_all", "sub_raw417", "sub_scene", "core_idx_per_style"),
        "e_raw_stats": ("raw_stats",), "analytic_priors": ("P_Y", "P_C", "u_y", "mu_low_1d", "std_low_1d"),
        "raw_pixel_cache": ("pair_src", "pair_tid", "rgb", "provenance"),
    }
    errors = [f"missing field {key}" for key in required.get(name, ()) if not isinstance(obj, dict) or key not in obj]
    if errors:
        return errors
    if name == "ccf_pool":
        for split in ("train", "holdout"):
            rows = obj[split]
            for key in ("ids", "sid", "z", "c_64"):
                if key not in rows:
                    errors.append(f"{split} missing {key}")
            if not errors and len({len(rows[key]) for key in ("ids", "sid", "z", "c_64")}) != 1:
                errors.append(f"{split} row lengths differ")
    if name == "cnx_stiefel":
        if tuple(obj["W_stiefel_cnx"].shape) != (384, 32):
            errors.append("Stiefel frame is not 384x32")
        for split in ("train", "test750"):
            if "q32" not in obj[split]:
                errors.append(f"{split} missing q32")
    if name == "e_pool" and len({len(obj[key]) for key in required[name]}) != 1:
        errors.append("teacher pair row lengths differ")
    if name == "raw_pixel_cache":
        if tuple(obj["rgb"].shape[1:]) != (3, 512, 512) or len({len(obj[key]) for key in ("pair_src", "pair_tid", "rgb")}) != 1:
            errors.append("raw teacher RGB shape/pair rows differ")
        if not isinstance(obj["provenance"], dict):
            errors.append("raw teacher target provenance missing")
    return errors


def _pair_audit(train: dict, pairs: dict) -> dict:
    src, tid, same = pairs["src"].long(), pairs["tid"].long(), pairs["same"].bool()
    valid_src = bool(((src >= 0) & (src < len(train["ids"]))).all())
    valid_tid = bool(((tid >= 0) & (tid < 5)).all())
    report = {"rows": len(src), "source_indices_in_train_bounds": valid_src, "target_style_in_bounds": valid_tid,
              "same_count": int(same.sum()), "cross_count": int((~same).sum()), "target_counts": dict(Counter(tid.tolist())),
              "endpoints": {key: _shape(pairs[key]) for key in ("hiC", "hiS")},
              "semantics": "scaled latent teacher endpoints; source RGB is not raw pixel teacher target"}
    if valid_src and valid_tid:
        cells = torch.bincount(src * 5 + tid, minlength=len(train["ids"]) * 5).reshape(-1, 5)
        occupied = cells.sum(1) > 0
        report.update(unique_sources=int(occupied.sum()), targets_five_per_source=bool((cells[occupied] == 1).all()),
                      same_matches_train_source_style=bool(torch.equal(same, train["sid"][src] == tid)),
                      src_ids_sha256=sha256_ids([train["ids"][i] for i in src.tolist()]),
                      pair_index_sha256=hashlib.sha256(torch.stack((src, tid), 1).numpy().tobytes()).hexdigest())
    return report


def _find_k8_candidates(root: Path, values: dict) -> dict:
    """Bounded actual-file search; key presence alone never establishes membership."""
    found, terms = [], ("label", "member", "raw417", "raw_417", "col_27", "haar_6", "cnx_rgb_mean")
    for name in ("cnx_bank", "cnx_stiefel"):
        keys = [key for key in values.get(name, {}) if any(term in str(key).lower() for term in terms)]
        if keys:
            found.append({"asset": name, "keys": keys})
    for relative in ("runs/v32_nodino", "runs/v20/cache", "runs/v29_biglittle/cache", "runs/v34_frontier/cache", "runs/r4_recipe_tuning/assets"):
        base = root / relative
        if base.is_dir():
            for path in base.rglob("*"):
                if path.is_file() and len(path.relative_to(base).parts) <= 3 and any(t in path.name.lower() for t in terms):
                    candidate = {"path": str(path), "bytes": path.stat().st_size}
                    if path.suffix == ".pt" and path.stat().st_size < 32 * 1024 * 1024:
                        obj = cpu_load(path)
                        candidate.update(schema=_shape(obj), metadata={key: value for key, value in obj.items() if isinstance(value, (str, int, float))})
                    found.append(candidate)
    bank, old = values.get("cnx_bank", {}), root / "runs/v20/cache/core_knn_bank.pt"
    core_match = None
    if bank and old.is_file():
        old_core, core = cpu_load(old).get("core_idx_per_style", []), bank.get("core_idx_per_style", [])
        core_match = len(core) == len(old_core) == 5 and all(torch.equal(a.long(), b.long()) for a, b in zip(core, old_core))
    return {"candidate_assets": found, "identity_status": "unproven", "core_indices_match_v20_source": core_match,
            "core_rows_per_style": [len(x) for x in bank.get("core_idx_per_style", [])],
            "norm_417_dtype": str(bank["norm_417_all"].dtype) if bank else None,
            "note": "Original labels or fp32 raw features must pass centroid/scene audit; nearest prototypes do not prove old membership."}


def _arm_requirements(assets: dict, generated: dict, k8: dict) -> dict:
    result = {}
    def add(name, required, *, buildable=(), **extra):
        required = tuple(dict.fromkeys(required))
        missing = [key for key in required if not assets.get(key, {}).get("exists")]
        invalid = [key for key in required if assets.get(key, {}).get("status") == "invalid"]
        result[name] = {"required": list(required), "missing": missing, "invalid": invalid,
                        "availability": "missing" if missing else "invalid" if invalid else "present",
                        "buildable": list(buildable), **extra}
    add("R0-original-controls/R1-schedule", P_EVAL)
    add("R1-A3-hard/shrunk", (*P_EVAL, "ccf_pool", "old_core_indices"),
        special_identity=k8.get("identity_status", "unproven"), ordinary_training_affected=False)
    add("R2-P-F0/F1/F2/F3/F4/F5/J0/J1; R4-P-LR/Burn/Beta/EMA/Groups/Tail", (*P_TRAIN, *P_EVAL))
    add("R3-E-F0/Cap/StyleRamp/HuberRelax; R5-E-LR/Burn/Beta/EMA/Groups/Tail", (*E_TRAIN, *E_EVAL))
    add("R3/R5-E-F6b-S/D", (*E_TRAIN, *E_EVAL), diagnostic_required="endpoint_gradient_parity (style feature-target)",
        diagnostic_status=assets.get("endpoint_gradient_parity", {}).get("passed"),
        haar_target="original", endpoint_haar_parity_required=False)
    add("R3/R5-E-F6b-H/SH", (*E_TRAIN, *E_EVAL), diagnostic_required="independent Haar energy/RGB evidence; not the S arm gate")
    add("R3-E-raw50/raw100", (*E_TRAIN, *E_EVAL, "raw_condition_cache"),
        buildable=("raw_condition_cache",) if generated.get("raw_condition_cache", {}).get("rebuild_possible") else ())
    add("raw-condition-builder", ("ccf_pool", "cnx_stiefel", "convnext"),
        source_rgb=generated.get("raw_condition_cache", {}).get("row_mapping"), s10_required=False)
    add("R3-E-raw-pixel-target", (*E_TRAIN, "raw_pixel_cache"),
        teacher_target_contract="pair-indexed teacher RGB with endpoint/lambda provenance; source originals are not substitutes")
    for core, required in (("P", (*P_TRAIN, *P_EVAL)), ("E", (*E_TRAIN, *E_EVAL))):
        add(f"R4/R5-{core}-Muon", required, buildable=(f"{core.lower()}_muon_calibration",),
            calibration_required="recipe/init-matched shadow calibration JSON + checkpoint, computed from these same training assets",
            executor_status="outside asset inventory scope")
    add("R6-winner-extension/joint-eval", P_EVAL, runtime_artifacts=["selected winner checkpoints", "their objective training assets"],
        executor_status="outside asset inventory scope")
    return result


def inspect_assets(root: Path = REPO, *, load_caches: bool = False, train_index: Path | None = None,
                   audit_k8: bool = False, hash_limit_mib: int = 0) -> dict:
    root, values = root.resolve(), {}
    paths = configured_paths(root)
    paths.pop("cnx_root", None)  # Directory, not a missing file.
    paths.update({"analytic_priors": root / "runs/v34_frontier/cache/v34_analytic_priors.pt",
                  "old_core_indices": root / "runs/v20/cache/core_knn_bank.pt", "tasks750": root / "eval_protocol/tasks_750.json",
                  "convnext": _offline_weight(root, "convnext_tiny-983f1562.pth"), "vgg": _offline_weight(root, "vgg16-397923af.pth")})
    paths.update({key: root / value for key, value in OPTIONAL_ARTIFACTS.items() if key not in paths})
    report = {"schema_version": 2, "observed_utc": datetime.now(timezone.utc).isoformat(), "root": str(root),
              "assets": {key: _record(path) for key, path in paths.items()}, "pairs": {}, "generated_candidates": {},
              "gpu_builder_executed": False, "scope": "current filesystem only; local and remote reports remain separate",
              "diagnostic_asset_requirements": {
                  "teacher-bands": ["ccf_pool", "e_pool"],
                  "feature-parity": ["ecore", "ccf_pool", "e_pool", "cnx_stiefel", "s10", "vgg", "convnext"]},
              "decoder_contract": {"name": "S10", "scaled_latent": True, "post_quant_conv_once": True},
              "storage_contract": {"latent_scale": 0.18215, "source": "repository encoder/scaled-latent contract; not inferred from magnitudes",
                                   "c64_q32": "feature tensors; not latents or raw pixel teacher targets"}}
    for name, record in report["assets"].items():
        if record["exists"] and record.get("bytes", 0) <= hash_limit_mib * 1024 * 1024:
            record.update(sha256=sha256_file(paths[name]), sha256_verified=True)
    if load_caches:
        for name in ("ecore", "pcore", "s10", "ccf_pool", "test750_struct", "foundation", "eval_sources", "e_pool", "pool_c",
                     "cnx_stiefel", "cnx_bank", "e_raw_stats", "analytic_priors", "raw_condition_cache", "raw_pixel_cache"):
            if paths[name].is_file():
                try:
                    values[name] = cpu_load(paths[name])
                    record = report["assets"][name]
                    record.update(schema=_shape(values[name]), schema_errors=_validate(name, values[name]))
                    if isinstance(values[name], dict):
                        record["metadata"] = {key: value for key, value in values[name].items() if isinstance(value, (str, int, float, bool))}
                    record["status"] = "invalid" if record["schema_errors"] else "cpu_readable"
                except (RuntimeError, KeyError, ValueError, OSError) as exc:
                    report["assets"][name].update(status="invalid", load_error=f"{type(exc).__name__}: {exc}")
    if paths["endpoint_gradient_parity"].is_file():
        parity = json.loads(paths["endpoint_gradient_parity"].read_text(encoding="utf-8"))
        report["assets"]["endpoint_gradient_parity"].update(passed=bool(parity.get("passed")), scope=parity.get("scope"))
    train, origin = values.get("ccf_pool", {}).get("train"), "ccf_pool.train"
    if train is None and train_index is not None:
        index = json.loads(train_index.read_text(encoding="utf-8"))
        if sha256_ids(index["ids"]) != index["ids_sha256"]:
            raise ValueError("external train index ID hash mismatch")
        train = {"ids": index["ids"], "sid": torch.tensor(index["sid"], dtype=torch.long)}
        origin = {"external_train_index": str(train_index), "sha256": sha256_file(train_index),
                  "source_root": index.get("source_root"), "note": "mapping only; no claim that local cache exists"}
    if train is not None:
        ids = list(train["ids"])
        _, mapping = build_train_rgb_map(ids, train["sid"], root)
        report["pairs"]["train_split"] = {"rows": len(ids), "ids_sha256": sha256_ids(ids), "origin": origin,
                                           "style_counts": dict(Counter(train["sid"].tolist())), "rgb_mapping": mapping}
        report["generated_candidates"]["raw_condition_cache"] = {
            "rebuild_possible": mapping["missing_count"] == 0 and not mapping["duplicate_keys"] and
                                all(report["assets"][key]["exists"] for key in ("ccf_pool", "cnx_stiefel", "convnext")),
            "row_mapping": mapping, "device": "explicit CLI, CUDA or CPU", "s10_required": False, "basis_refit": False,
            "schema": {"ids": "exact ordered ccf_pool.train.ids", "c64": [len(ids), 4, 64, 64], "q32": [len(ids), 32, 16, 16]},
            "preprocessing": "v28 load_rgb_512_tensor; src.utils.structure.rgb_to_structure_64; v32 extract_gray_layout -> fp16 old cache boundary -> extract_cnx_q32(saved W)"}
        if "e_pool" in values and "z" in train:
            report["pairs"]["e_teacher_pool"] = _pair_audit(train, values["e_pool"])
        if "pool_c" in values and "z" in train:
            pool = values["pool_c"]
            idx, tid = pool["real_idx"].long(), pool["tid"].long()
            valid = bool(((idx >= 0) & (idx < len(ids))).all())
            report["pairs"]["pool_C"] = {"rows": len(idx), "real_indices_in_train_bounds": valid,
                "tid_matches_source_style": bool(valid and torch.equal(tid, train["sid"][idx])),
                "z_real_equals_train_latent_half": bool(valid and torch.equal(pool["z_real"], train["z"][idx].half())),
                "target_counts": dict(Counter(tid.tolist())), "teacher_semantics": "z_real is source; z_syn/z_fwd/z_shuf are distinct targets"}
        if "cnx_stiefel" in values:
            st = values["cnx_stiefel"]
            report["pairs"]["cnx_rows"] = {"train_rows_equal_ccf": len(st["train"]["q32"]) == len(ids),
                "saved_basis_sha256": basis_sha256(st["W_stiefel_cnx"]),
                "ordering_provenance": "build_cnx_assets._extract_split(ccf.train.z); CNX cache has no per-row IDs",
                "independent_id_identity_proven": False}
            if "raw_condition_cache" in values:
                report["assets"]["raw_condition_cache"].update(validate_raw_conditions(values["raw_condition_cache"], ids, st["W_stiefel_cnx"]))
    report["pairs"]["K8"] = _find_k8_candidates(root, values)
    if audit_k8 and "cnx_bank" in values and "cnx_stiefel" in values:
        from exp.r4_recipe_tuning.conditioning import MembershipMismatch, reconstruct_memberships
        try:
            _, evidence = reconstruct_memberships(values["cnx_bank"], values["cnx_stiefel"]["train"]["cnx_gray"])
            report["pairs"]["K8"].update(identity_status="prototype_audit_passed", membership_rebuild=evidence)
        except MembershipMismatch as exc:
            report["pairs"]["K8"].update(identity_status="unproven", membership_rebuild={"passed": False, "error": str(exc)})
    report["arm_requirements"] = _arm_requirements(report["assets"], report["generated_candidates"], report["pairs"]["K8"])
    return report


def basis_sha256(basis: torch.Tensor) -> str:
    return hashlib.sha256(basis.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()


def build_pool_synthetic_conditions(root: Path, output: Path, *, device="cuda:0", batch_size=16) -> dict:
    """Build paired synthetic-source Q32 with the exact existing CNX frame.

    This changes the conditioning side of F6 only. Targets remain z_real, and
    raw source RGB is never substituted for a synthetic teacher endpoint.
    """
    from exp.v32_nodino.cnx_layout import ConvNeXtTinyStage3Extractor, extract_cnx_q32
    from src.utils import decode_s10, load_s10_decoder
    paths=configured_paths(root)
    if output.exists():
        raise FileExistsError(f"refusing to replace paired synthetic Q32: {output}")
    pool=cpu_load(paths["pool_c"])
    st=cpu_load(paths["cnx_stiefel"])
    basis=st["W_stiefel_cnx"].float().contiguous()
    decoder=load_s10_decoder(device).to(torch.bfloat16).eval().requires_grad_(False)
    extractor=ConvNeXtTinyStage3Extractor(device=device).eval().requires_grad_(False)
    qs=[]
    with torch.no_grad():
        for start in range(0,len(pool["z_syn"]),batch_size):
            z=pool["z_syn"][start:start+batch_size].to(device).float()
            rgb=decode_s10(decoder,z,dtype=torch.bfloat16,batch=len(z),output_cpu=False).clamp(0,1)
            gray=extractor.extract_gray_layout(rgb).half()
            qs.append(extract_cnx_q32(gray,basis.to(device)).cpu().half())
    q=torch.cat(qs)
    real=st["train"]["q32"][pool["real_idx"].long()].float().flatten(1)
    cosine=torch.nn.functional.cosine_similarity(q.float().flatten(1),real).mean().item()
    cache={"q32":q,"real_idx":pool["real_idx"].cpu().long(),"tid":pool["tid"].cpu().long(),
           "basis_sha256":basis_sha256(basis),"pool_sha256":sha256_file(paths["pool_c"]),
           "preprocessing":{"source":"Pool C z_syn; S10 reconstruction; grayscale CNX FP16 then saved frame polar projection",
                            "same_targets":True,"basis_refit":False,"gray_cache_dtype":"float16"},
           "real_q32_mean_cosine":cosine}
    atomic_torch_save(output,cache)
    return {"output":str(output),"rows":len(q),"sha256":sha256_file(output),"q32_mean_cosine_vs_real":cosine}


def validate_raw_conditions(cache: dict, ids: list[str], basis: torch.Tensor) -> dict:
    errors = []
    if cache.get("ids") != ids or cache.get("basis_sha256") != basis_sha256(basis):
        errors.append("ordered IDs or saved basis hash mismatch")
    for key, shape in (("c64", (len(ids), 4, 64, 64)), ("q32", (len(ids), 32, 16, 16))):
        tensor = cache.get(key)
        if not torch.is_tensor(tensor) or tuple(tensor.shape) != shape or tensor.dtype != torch.float16:
            errors.append(f"invalid {key} shape/dtype")
    if cache.get("preprocessing", {}).get("gray_cache_dtype") != "float16":
        errors.append("missing old CNX fp16 cache boundary contract")
    return {"status": "invalid" if errors else "cpu_readable", "schema_errors": errors}


def build_raw_condition_cache(root: Path, output: Path, *, device: str = "cuda", batch_size: int = 16) -> dict:
    """Explicit original-source precompute; no decoder import, load, hash or dependency."""
    from exp.v32_nodino.cnx_layout import ConvNeXtTinyStage3Extractor, extract_cnx_q32
    from src.utils.structure import rgb_to_structure_64
    from exp.v28_unified.data_map import load_rgb_512_tensor
    root = root.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite raw condition cache: {output}")
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    paths = configured_paths(root)
    train = cpu_load(paths["ccf_pool"])["train"]
    ids, sid = list(train["ids"]), train["sid"]
    rgb_paths, mapping = build_train_rgb_map(ids, sid, root)
    if mapping["missing_count"] or mapping["duplicate_keys"]:
        raise ValueError(f"incomplete/ambiguous original RGB mapping: {mapping}")
    weight = _offline_weight(root, "convnext_tiny-983f1562.pth")
    if not weight.is_file():
        raise FileNotFoundError(f"offline ConvNeXt checkpoint missing: {weight}")
    basis = cpu_load(paths["cnx_stiefel"])["W_stiefel_cnx"].float().contiguous()
    extractor = ConvNeXtTinyStage3Extractor(device=device).eval().requires_grad_(False)
    all_c, all_q, image_hashes = [], [], []
    for start in range(0, len(ids), batch_size):
        chunk = [Path(p) for p in rgb_paths[start:start + batch_size]]
        rgb = load_rgb_512_tensor(chunk).to(device)
        with torch.no_grad():
            all_c.append(rgb_to_structure_64(rgb).cpu().half())
            # V32 saved grayscale features to fp16 BEFORE Q32 projection.
            gray = extractor.extract_gray_layout(rgb).half()
            all_q.append(extract_cnx_q32(gray, basis.to(device)).cpu().half())
        image_hashes.extend(sha256_file(p) for p in chunk)
    cache = {"ids": ids, "sid": sid.cpu(), "c64": torch.cat(all_c), "q32": torch.cat(all_q),
             "basis_sha256": basis_sha256(basis),
             "preprocessing": {"source": "ordered original RGB, exact dataset/sid/ID mapping", "input_size": [512, 512],
                               "rgb_loader": "exp.v28_unified.data_map.load_rgb_512_tensor (PIL RGB / BILINEAR square resize)",
                               "c64": "src.utils.structure.rgb_to_structure_64", "gray_layout": "v32 ConvNeXtTinyStage3Extractor.extract_gray_layout",
                               "gray_cache_dtype": "float16", "q32": "v32 extract_cnx_q32: saved W + centered polar SVD", "basis_refit": False},
             "provenance": {"train_ids_sha256": sha256_ids(ids), "source_paths": rgb_paths,
                            "source_file_sha256": image_hashes, "source_path_counts": mapping["dataset_counts"],
                            "basis_path": str(paths["cnx_stiefel"]), "convnext_sha256": sha256_file(weight)},
             "scale": "C64/Q32 features, not latent or teacher RGB"}
    validation = validate_raw_conditions(cache, ids, basis)
    if validation["schema_errors"]:
        raise ValueError(validation)
    atomic_torch_save(output, cache)
    return {"output": str(output), "rows": len(ids), "ids_sha256": sha256_ids(ids),
            "basis_sha256": cache["basis_sha256"], "mapping": mapping, "s10_used": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--load-caches", action="store_true")
    parser.add_argument("--train-index", type=Path, help="External audited IDs/sid JSON for source mapping only.")
    parser.add_argument("--export-train-index", type=Path)
    parser.add_argument("--audit-k8", action="store_true", help="CPU membership reconstruction and prototype audit.")
    parser.add_argument("--build-raw-conditions", action="store_true")
    parser.add_argument("--device", default="cuda", help="Only for explicit raw builder.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--hash-limit-mib", type=int, default=0, help="Hash files at most this size; larger files remain explicitly unverified.")
    args = parser.parse_args()
    torch.set_num_threads(args.cpu_threads)
    report = inspect_assets(args.root, load_caches=args.load_caches, train_index=args.train_index,
                            audit_k8=args.audit_k8, hash_limit_mib=args.hash_limit_mib)
    if args.export_train_index:
        train = cpu_load(configured_paths(args.root)["ccf_pool"])["train"]
        index = {"ids": list(train["ids"]), "sid": train["sid"].tolist(), "ids_sha256": sha256_ids(list(train["ids"])),
                 "source_root": str(args.root), "source_cache": str(configured_paths(args.root)["ccf_pool"]), "observed_utc": report["observed_utc"]}
        args.export_train_index.parent.mkdir(parents=True, exist_ok=True)
        with args.export_train_index.open("x", encoding="utf-8") as stream:
            json.dump(index, stream, ensure_ascii=False)
    if args.build_raw_conditions:
        report["raw_condition_build"] = build_raw_condition_cache(args.root, configured_paths(args.root)["raw_condition_cache"],
                                                                 device=args.device, batch_size=args.batch_size)
        report["gpu_builder_executed"] = str(args.device).startswith("cuda")
    payload = json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
