"""Common F1 referee identity; output drivers keep their provenance separately.

This module never loads a model or runs feature extraction. Call once with the
actual frozen FeatureStack and fresh spec, then attach the same envelope to each
core/SG/StyTr2 evaluation. Hashing model states copies one tensor to CPU at a time.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path

import numpy as np
import torch

from .common import ROOT, sha

SCHEMA = "f1_shared_feature_contract_v1"
STYLES = ("Early_Renaissance", "Impressionism", "Minimalism", "Rococo", "Ukiyo_e")
DIMENSIONS = {"dino": 384, "csd": 768, "clip": 512}


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _array(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def _tensor_record(value):
    tensor = value.detach() if torch.is_tensor(value) else torch.as_tensor(value)
    tensor = tensor.cpu().contiguous()
    metadata = {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
    raw = tensor.reshape(-1).view(torch.uint8).numpy()
    digest = hashlib.sha256()
    digest.update(json.dumps(metadata, sort_keys=True).encode())
    digest.update(memoryview(raw))
    return {**metadata, "sha256": digest.hexdigest()}


def _state_record(model):
    if model.training:
        raise ValueError("All shared referee models must be in eval mode")
    state = model.state_dict()
    if not state:
        raise ValueError("Cannot identify a referee from an empty state_dict")
    digest = hashlib.sha256()
    dtypes = {}
    for name in sorted(state):
        tensor = state[name]
        if not torch.is_tensor(tensor) or tensor.is_meta or tensor.is_sparse:
            raise ValueError(f"Unsupported referee state tensor: {name}")
        record = _tensor_record(tensor)
        digest.update(json.dumps([name, record], sort_keys=True).encode())
        dtypes[record["dtype"]] = dtypes.get(record["dtype"], 0) + tensor.numel()
    return {"sha256": digest.hexdigest(), "source": "actual_loaded_state_dict",
            "class": f"{type(model).__module__}.{type(model).__qualname__}",
            "n_tensors": len(state), "elements_by_dtype": dtypes}


def _feature_record(value, n, dimension, key):
    values = _array(value)
    if values.shape != (n, dimension) or values.dtype.kind != "f":
        raise ValueError(f"{key}: expected floating ({n},{dimension}) features")
    if not np.isfinite(values).all():
        raise ValueError(f"{key}: nonfinite features")
    norms = np.linalg.norm(values.astype(np.float64), axis=1)
    if not np.allclose(norms, 1., atol=1e-3, rtol=0):
        raise ValueError(f"{key}: features must be unit-normalized")
    return _tensor_record(value)


def validate_features(features, n):
    """Reject wrong feature dimensions, nonfinite or unnormalised embeddings."""
    return {key: _feature_record(features[key], n, dimension, key)
            for key, dimension in DIMENSIONS.items()}


def validate_output_u8(output):
    """Scorers must canonicalize once before sharing these exact RGB512 pixels."""
    if not torch.is_tensor(output) or output.dtype != torch.uint8:
        raise ValueError("Expected uint8 output pixels, without implicit range conversion")
    if output.ndim != 4 or tuple(output.shape[1:]) != (3, 512, 512) or not len(output):
        raise ValueError("Expected nonempty output [N,3,512,512]")
    return _tensor_record(output)


def _code_record(function):
    path = Path(inspect.getsourcefile(function)).resolve()
    try:
        name = path.relative_to(ROOT).as_posix()
    except ValueError:
        name = f"{function.__module__}:{path.name}"
    # Hash the executed wrapper, not unrelated CLI/exporter code in its file.
    return {"module": name,
            "callable_sha256": hashlib.sha256(inspect.getsource(function).encode()).hexdigest()}


def _reference_pixels(spec):
    from .f1_reference_contract import _canonical_rgb, _local_record_path
    references = spec["rebuild_contract"]["references"]
    if len(references) != 150:
        raise ValueError("Fresh F1 needs 150 ordered original reference records")
    records = []
    for index, row in enumerate(references):
        path = _local_record_path(row["path"])
        if sha(path) != row["sha256"]:
            raise ValueError(f"Original reference file changed: {index}")
        pixels = _canonical_rgb(path)
        if pixels.shape != (512, 512, 3) or pixels.dtype != np.uint8:
            raise ValueError("Canonical reference must be HWC uint8 RGB512")
        records.append({"index": index, "stem": row["stem"], "file_sha256": row["sha256"],
                        "rgb512_hwc_sha256": hashlib.sha256(pixels.tobytes()).hexdigest()})
    return records


def feature_contract(stack, spec):
    """Return actual common referee/input identity, excluding driver provenance.

    Stored features are accepted only from fresh original-RGB spec fields and
    checked for dimensions, finite values and unit norm. Their exact values are
    hashed; this does not claim an unrecorded historical model-state provenance.
    """
    from src.utils.features import FeatureStack
    if (not isinstance(stack, FeatureStack)
            or stack.extract.__func__ is not FeatureStack.extract
            or stack.lpips_vs.__func__ is not FeatureStack.lpips_vs):
        raise ValueError("Shared scoring requires the unmodified FeatureStack wrappers")
    if torch.is_autocast_enabled():
        raise ValueError("Construct/evaluate the common referee outside caller autocast")
    if spec.get("rebuild_contract", {}).get("schema") != "f1_fresh_rebuild_v1":
        raise ValueError("Require fresh original-RGB F1 spec, not legacy rendered references")
    sources = spec["src_u8"]
    source_pixels = validate_output_u8(sources)
    if len(sources) != 150:
        raise ValueError("Fresh F1 requires 150 exact source pixel tensors")
    tasks = spec["tasks"]
    if (len(tasks) != 750 or len({t["task_id"] for t in tasks}) != 750
            or {t["source_pos"] for t in tasks} != set(range(150))
            or len({t["source_artist"] for t in tasks}) != 38
            or any(not t.get("is_cross") for t in tasks)):
        raise ValueError("Fresh F1 needs 750 cross tasks / 150 sources / 38 artists")
    for i, task in enumerate(tasks):
        if (task["source_pos"] != i // 5 or task["target_style_id"] != i % 5
                or task["target_style"] != STYLES[i % 5]):
            raise ValueError("Fresh F1 source/target task order changed")
    source_features = {key: _feature_record(spec[f"src_{key}"], 150, dimension, key)
                       for key, dimension in (("dino", 384), ("csd", 768))}
    reference_features = validate_features(
        {key: spec[f"ref_{key}_original"] for key in DIMENSIONS}, 150)
    if not np.array_equal(_array(torch.cat(spec["ref_dino"])), _array(spec["ref_dino_original"])):
        raise ValueError("Movement DINO bank differs from original-RGB reference features")
    clip_bank = _feature_record(spec["ref_clip"], 5, 512, "movement CLIP bank")
    prototypes = _feature_record(spec["csd_proto"], 5, 768, "CSD prototypes")
    if not np.array_equal(_array(spec["csd_proto"]), np.asarray(stack.csd_prototypes)):
        raise ValueError("Fresh spec CSD prototypes differ from actual referee prototypes")
    models = {name: _state_record(getattr(stack, name)) for name in ("dino", "csd", "clip", "lpips")}
    from tools.legacy_utils.compute_dino_metrics import DINO_TRANSFORM
    code = {name: _code_record(function) for name, function in {
        "extract": FeatureStack.extract, "lpips": FeatureStack.lpips_vs,
        "dino": stack._ref.encode_dino, "csd": stack._ref.csd_model.feats_pils,
        "lpips_input": stack._ref.to_lpips_input}.items()}
    from .f1_reference_contract import _canonical_rgb
    code["reference_pixels"] = _code_record(_canonical_rgb)
    packages = {}
    for name in ("torch", "torchvision", "numpy", "Pillow", "transformers", "lpips", "clip-anytorch"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    payload = {"models": models, "code": code, "packages": packages,
        "precision": {"model_state_dtypes": {k: v["elements_by_dtype"] for k, v in models.items()},
                      "cuda_execution": str(stack.device).startswith("cuda"),
                      "dino_wrapper": "fp16 inputs and CUDA fp16 autocast; normalized float32 CLS",
                      "csd_wrapper": "actual model weight dtype; CUDA autocast; normalized float32 output",
                      "clip_wrapper": "CLIP processor + model.get_image_features; normalized float32",
                      "lpips_wrapper": "uint8/255 RGB01 then 2*x-1, no caller autocast",
                      "matmul_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                      "cudnn_tf32": bool(torch.backends.cudnn.allow_tf32),
                      "cuda_autocast_dtype": str(torch.get_autocast_dtype("cuda")),
                      "float32_matmul_precision": torch.get_float32_matmul_precision()},
        "preprocess": {"source": "exact spec.src_u8 CHW RGB512; no further resize/crop",
                       "output": "exact driver-canonicalized uint8 CHW RGB512; no evaluator resize/crop",
                       "reference": "original RGB; JPEG draft768; center square; BILINEAR512; uint8",
                       "dino_transform": str(DINO_TRANSFORM),
                       "csd_transform": str(stack._ref.csd_model.PREPROCESS),
                       "clip_processor": stack.clip_proc.image_processor.to_dict()},
        "inputs": {"source_pixels": source_pixels, "source_features": source_features,
                   "original_reference_pixels": _reference_pixels(spec),
                   "original_reference_features": reference_features,
                   "movement_clip_bank": clip_bank, "csd_prototypes": prototypes,
                   "tasks_sha256": _json_hash(tasks), "style_order": list(STYLES),
                   "stored_feature_origin": "fresh spec original RGB fields; exact tensor values hashed"}}
    return {"schema": SCHEMA, "evaluator_hash": _json_hash(payload), "contract": payload}


def check_evaluation_contract(actual, expected=None):
    """Verify envelope integrity and, when supplied, exact shared identity."""
    if (not isinstance(actual, dict) or actual.get("schema") != SCHEMA
            or set(actual) != {"schema", "evaluator_hash", "contract"}):
        raise ValueError("Missing/unsupported common F1 evaluator contract or embedded driver provenance")
    payload = actual.get("contract")
    if not isinstance(payload, dict) or set(payload) != {"models", "code", "packages", "precision", "preprocess", "inputs"}:
        raise ValueError("Common evaluator payload is incomplete or contains driver provenance")
    if actual.get("evaluator_hash") != _json_hash(payload):
        raise ValueError("Common evaluator_hash differs from its actual payload")
    for name in ("dino", "csd", "clip", "lpips"):
        model = payload["models"].get(name, {})
        if (model.get("source") != "actual_loaded_state_dict" or model.get("n_tensors", 0) < 1
                or len(model.get("sha256", "")) != 64
                or any(c not in "0123456789abcdef" for c in model["sha256"])):
            raise ValueError(f"Unverified referee state identity: {name}")
    inputs = payload["inputs"]
    if (inputs.get("source_pixels", {}).get("shape") != [150, 3, 512, 512]
            or inputs["source_pixels"].get("dtype") != "torch.uint8"
            or len(inputs.get("original_reference_pixels", [])) != 150
            or inputs.get("style_order") != list(STYLES)):
        raise ValueError("Common F1 pixel/ordered-style contract is incomplete")
    for group, dimensions, n in (("source_features", {"dino": 384, "csd": 768}, 150),
                                 ("original_reference_features", DIMENSIONS, 150)):
        for name, width in dimensions.items():
            record = inputs.get(group, {}).get(name, {})
            if record.get("shape") != [n, width] or len(record.get("sha256", "")) != 64:
                raise ValueError(f"Common F1 feature identity incomplete: {group}/{name}")
    if expected is not None:
        check_evaluation_contract(expected)
        if actual != expected:
            raise ValueError("F1 evaluations do not share the same feature/input contract")
    return actual["evaluator_hash"]
