"""Verify a final EMA export and initialize a fresh P training state."""
from __future__ import annotations

from pathlib import Path

import torch

from src.train.core.checkpoint import atomic_torch_save, sha256_file
from src.train.core.optim import clone_model_state
from src.train.core.support.r5_state import state_sha256


def validate_p_warmstart(path: Path | None, expected_sha256: str | None, recipe: dict | None,
                         r5_enabled: bool, online_only: bool, interval: int,
                         resume_path: Path | None, smoke_steps: int) -> None:
    if (path is None) != (expected_sha256 is None):
        raise ValueError("P warm-start requires both a weight path and its SHA-256")
    if path is not None and (not r5_enabled or not online_only or interval <= 0
                             or resume_path is not None or smoke_steps <= 0
                             or recipe["warmstart_source_sha256"] != expected_sha256):
        raise ValueError("P warm-start requires fresh isolated R5 smoke with matching recipe identity")


def load_legacy_p_warmstart(model, ema, path: Path | None, enabled: bool, label: str | None,
                            cfg: dict) -> tuple[Path | None, str | None, bool]:
    if path is not None:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        warm_cfg = payload.get("cfg", {})
        for key in ("base_dim", "u_dim", "cond_dim", "use_adapter"):
            if key in warm_cfg and warm_cfg[key] != cfg.get(key):
                raise ValueError(f"R4 P warm-start architecture mismatch for {key}: {warm_cfg[key]} != {cfg.get(key)}")
        model.load_state_dict(payload["ema"], strict=True)
        if ema is not None:
            ema.load_state_dict(payload["ema"], strict=True)
        return path, "external_ema", True
    if enabled and label in {"ema", "burn0", "online"}:
        from exp.v35_final import C2_V34_CKPT

        payload = torch.load(C2_V34_CKPT, map_location="cpu", weights_only=False)
        weights = payload["online"] if label == "online" else payload["ema"]
        model.load_state_dict(weights, strict=True)
        if ema is not None:
            ema.load_state_dict(weights, strict=True)
        return C2_V34_CKPT, label, True
    if label not in {None, "ema", "burn0", "online"}:
        raise ValueError(f"unsupported P initialization state: {label}")
    return None, None, False


def initialize_p_from_ema(model, ema, source: Path, expected_sha256: str,
                          step0_path: Path, seed: int, provenance: dict, cfg: dict) -> tuple[str, str]:
    source_sha256 = sha256_file(source)
    if source_sha256 != expected_sha256:
        raise ValueError(f"P warm-start SHA mismatch: {source}")
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if (payload["weight_type"] != "posthoc_snapshot_ema" or payload["step"] != 3500
            or payload["cfg"]["style_mode"] != "k8" or payload["cfg"]["analytic_mode"] != "A0"):
        raise ValueError("P warm-start must be the adopted step-3500 K8/A0 posthoc EMA")
    model.load_state_dict(payload["ema"], strict=True)
    if ema is not None:
        ema.load_state_dict(payload["ema"], strict=True)
    state = clone_model_state(model)
    state_sha = state_sha256(state)
    atomic_torch_save(step0_path, {"model": state, "step": 0, "seed": seed,
                       "state_sha256": state_sha, "provenance": provenance,
                       "warmstart_source_sha256": source_sha256, "config": cfg})
    return source_sha256, state_sha


def verify_resume_smoke(run_dir: Path, model, optimizer, sample_generator,
                        synthetic_q_generator, restore_rng_state) -> Path:
    from src.train.trajectory import load_resume

    payload, path = load_resume(run_dir)
    if (payload["core"] != "P" or payload["step"] <= 0
            or not isinstance(payload["optimizer"], dict)):
        raise ValueError("P smoke full-resume write/read verification failed")
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    sample_generator.set_state(payload["sample_generator"])
    synthetic_q_generator.set_state(payload["synthetic_q_generator"])
    restore_rng_state(payload["rng_state"])
    return path
