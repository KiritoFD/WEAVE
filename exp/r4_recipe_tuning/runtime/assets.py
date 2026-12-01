"""Fail-closed R4.1 asset and model-contract preflight."""
from __future__ import annotations

from pathlib import Path

import torch

from exp.r4_recipe_tuning.config import RunConfig
from exp.r4_recipe_tuning.checkpoint import sha256_file
from src.utils.runtime import REPO


def inspect_assets(config: RunConfig, *, root: Path = REPO, load_large_caches: bool = False) -> dict:
    config.validate()
    report = {"root": str(root), "assets": {}, "blocking": [], "ready": False,
              "gpu": {"required_for_training": True}}
    paths = config.assets.resolve(root)
    required_assets = {"ecore", "pcore", "s10", "ccf_pool", "test750_struct", "eval_sources",
                       "cnx_stiefel", "cnx_bank", "e_raw_stats"}
    if config.profile != "original":
        required_assets |= {"foundation", "e_pool", "pool_c"}
    for name, path in paths.items():
        exists = path.exists()
        if not exists:
            report["assets"][name] = {"path": str(path), "exists": False}
            if name in required_assets:
                report["blocking"].append(f"missing:{name}")
            continue
        if path.is_file():
            report["assets"][name] = {"path": str(path), "exists": True,
                                      "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        else:
            children = sorted(p.name for p in path.iterdir() if p.is_file())
            report["assets"][name] = {"path": str(path), "exists": True, "files": children}
    # R4 must reuse the original CNX/Q32/K8 assets. A missing cache would call
    # the builder and launch extra GPU work; do not silently rebuild it here.
    for name in ("cnx_stiefel", "cnx_bank", "e_raw_stats"):
        path = paths.get(name, paths["cnx_root"] / {
            "cnx_stiefel": "cnx_stiefel_cache.pt", "cnx_bank": "k8_cnx417_bank.pt",
            "e_raw_stats": "ecore_raw_stats_cnx417.pt"}[name])
        if not path.is_file() and name in required_assets:
            report["blocking"].append(f"missing:{name}")
    if report["blocking"]:
        return report

    try:
        from exp.v28_unified.student_models import build_student_model
        from exp.v29_biglittle.pcore_model import PCoreSLFUNet

        e_ckpt = torch.load(paths["ecore"], map_location="cpu", weights_only=False)
        p_ckpt = torch.load(paths["pcore"], map_location="cpu", weights_only=False)
        if "ema" not in e_ckpt or "raw_stats" not in e_ckpt or "priors" not in e_ckpt:
            raise KeyError("E checkpoint must contain ema/raw_stats/priors")
        if "ema" not in p_ckpt:
            raise KeyError("P checkpoint must contain ema")
        e_model = build_student_model(e_ckpt.get("arch", "unet"), e_ckpt["raw_stats"].shape[-1], device="cpu")
        e_model.load_state_dict(e_ckpt["ema"], strict=True)
        p_cfg = p_ckpt.get("cfg") or {"base_dim": 208, "u_dim": 417, "cond_dim": 384}
        p_model = PCoreSLFUNet(base_dim=int(p_cfg["base_dim"]), u_dim=int(p_cfg["u_dim"]),
                              cond_dim=int(p_cfg["cond_dim"]), use_gamma=True, normalize_u=True)
        p_model.load_state_dict(p_ckpt["ema"], strict=True)
        report["checkpoint_contract"] = {
            "ecore_keys": sorted(e_ckpt), "ecore_params": sum(p.numel() for p in e_model.parameters()),
            "pcore_keys": sorted(p_ckpt), "pcore_params": sum(p.numel() for p in p_model.parameters()),
            "optimizer_state_present": {"ecore": "optimizer" in e_ckpt, "pcore": "optimizer" in p_ckpt},
            "warmstart_from_ema": True, "optimizer_reset": True,
        }
    except Exception as exc:
        report["blocking"].append(f"checkpoint_contract:{type(exc).__name__}:{exc}")
        return report

    if load_large_caches:
        names = ["ccf_pool", "test750_struct", "eval_sources", "cnx_stiefel", "cnx_bank", "e_raw_stats"]
        if config.profile != "original":
            names.extend(("foundation", "e_pool", "pool_c"))
        for name in names:
            if not paths[name].is_file():
                continue
            try:
                value = torch.load(paths[name], map_location="cpu", weights_only=False)
                report["assets"][name]["top_level_keys"] = sorted(value) if isinstance(value, dict) else None
                report["assets"][name]["tensor_summary"] = _tensor_summary(value)
                del value
            except Exception as exc:
                report["blocking"].append(f"cache_load:{name}:{type(exc).__name__}:{exc}")
    report["ready"] = not report["blocking"]
    return report


def _tensor_summary(value, prefix: str = "", depth: int = 0) -> dict:
    """Cheap cache schema evidence without printing tensor contents or data IDs."""
    if isinstance(value, torch.Tensor):
        return {prefix: {"shape": list(value.shape), "dtype": str(value.dtype)}}
    result = {}
    if isinstance(value, dict) and depth < 2:
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}".strip(".")
            result.update(_tensor_summary(child, child_prefix, depth + 1))
    return result
