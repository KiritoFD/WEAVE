"""Pinned E recipes and their validation, preserved from the trainer."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from exp.v32_nodino import SEED_V32


R4_E_DEFAULTS = {
    "lr": 3.0e-5,
    "betas": (0.5, 0.99),
    "weight_decay": 1.5e-4,
    "ema_decay": 0.994,
    "eff_batch": 96,
    "micro": 32,
    "pixel_micro": 4,
    "burn_steps": 25,
    "warmup_steps": 50,
    "grad_clip": 1.5,
    "optimizer": "adamw",
    "provenance": {},
    "muon_relative_lr": None,
    "muon_mode": "relative_rms",
    "muon_scale": 1.0,
    "muon_calibration_path": None,
    "muon_momentum": 0.95,
    "muon_ns_steps": 5,
    "muon_weight_decay": 0.0,
    "input_domain": "rec",
    "raw_condition_cache": None,
    "raw_pixel_cache": None,
    "style_target": "interpolated",
    "raw_pixel_target": False,
    "mid_loss_type": "original",
    "pixel_cap_ratio": 0.0,
    "adv_weight": 0.0,
    "tail_swa": True,
    "tail_stride": 10,
    "raw_seed": 8118,
    "schedule": "constant",
    "schedule_steps": 500,
    "schedule_end_ratio": 0.1,
    "cosine_dose_match": False,
    "parameter_groups": None,
    "tail_start_after": None,
    "haar_target": "original",
    "teacher_pool_path": None,
}

R5_E_DEFAULTS = {
    "architecture": "unet", "source_gate_mode": "release", "spatial_route": True,
    "chroma_scale": 0.35, "noise_scale": 0.12,
    "teacher_pool_path": None, "teacher_pool_sha256": None, "priors_path": None,
    "teacher_pair_fraction": 1.0, "teacher_pair_seed": 20261130,
    "cache_root": None,
    "canonical_assets": False,
    "seed": SEED_V32,
    "run_seed": SEED_V32,
    "paired_rng": False,
    "lr": 4.5e-4, "betas": (0.5, 0.99), "weight_decay": 1.5e-4,
    "discriminator_lr": 2e-4, "discriminator_betas": (0.5, 0.99),
    "discriminator_weight_decay": 1e-4, "ema_decay": 0.994,
    "eff_batch": 96, "micro": 32, "pixel_micro": 4,
    "warmup_steps": 150, "min_lr_ratio": 0.08,
    "grad_clip": 1.5, "discriminator_grad_clip": 2.0,
    "pixel_weight": 0.38, "adv_weight": 0.05,
    "adv_start": 350, "adv_ramp": 300, "style_scale": 1.0,
    "optimizer": "adamw", "disable_patch_swd": False,
    "disable_moment_matching": False, "include_vgg_discriminator": True,
    "disable_gss": False, "disable_lcn": False,
    "include_gan_discriminator": True, "include_cnx_discriminator": True,
    "compute_dtype": "bf16", "channels_last": True, "fused_adamw": True,
    "compile_mode": "none", "cuda_graph": False, "r6_zero_copy": False,
    "ema_weights": (),
    "muon_momentum": 0.95, "muon_ns_steps": 5,
    "muon_weight_decay": 0.0, "muon_weight_decay_mode": "adamw_matched",
    "muon_mode": "relative_rms", "muon_scale": 1.0,
    "muon_control_lr": None, "muon_control_arm": "E00", "muon_calibration_path": None,
    "pixel_stratified": False,
    "pixel_sampling": "random",
    "posthoc_beta": .990,
}


def _r6_ema_specs(names: tuple[str, ...], base: str) -> tuple[dict, ...]:
    beta_by_name = {"fixed_990": .990, "fixed_992": .992, "fixed_994": .994,
                    "fixed_996": .996, "fixed_998": .998, "ramp_998": .998}
    specs = tuple({"name": name, "kind": "ramp" if name.startswith("ramp_") else "fixed",
                   "beta": beta_by_name[name]} for name in names)
    if specs and not any(spec["name"] == base and spec["kind"] == "fixed" for spec in specs):
        raise ValueError(f"R6 E EMA selection must retain {base}")
    return specs


def r4_e_recipe_sha256(recipe: Mapping[str, Any]) -> str:
    packed = json.dumps(dict(recipe), sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(packed).hexdigest()

def r5_e_control_recipe(recipe: Mapping[str, Any]) -> dict[str, Any]:
    """Return the exact E00 optimization/loss contract for an E Muon comparison."""
    result = dict(recipe)
    result.update(optimizer="adamw", style_scale=1.0, muon_scale=1.0,
                  muon_momentum=.95, muon_ns_steps=5, muon_mode="relative_rms",
                  muon_weight_decay=0.0, muon_weight_decay_mode="adamw_matched",
                  muon_calibration_path=None, muon_control_arm="E00", muon_control_lr=None)
    return result


def validate_r4_e_recipe(recipe: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate explicit warm-start controls without changing the legacy defaults."""
    values = dict(R4_E_DEFAULTS)
    if recipe:
        unknown = set(recipe) - set(values) - {"warmstart_ckpt"}
        if unknown:
            raise ValueError(f"unknown R4 E recipe fields: {sorted(unknown)}")
        values.update(recipe)
    if values["optimizer"] not in {"adamw", "muon_adamw"}:
        raise ValueError("R4 E optimizer must be adamw or muon_adamw")
    if values["input_domain"] not in {"rec", "raw50", "raw100"}:
        raise ValueError("R4 E input_domain must be rec, raw50, or raw100")
    if values["style_target"] not in {"interpolated", "endpoint_barycenter", "endpoint_sampled"}:
        raise ValueError("unsupported R4 E style_target")
    if values["mid_loss_type"] not in {"original", "style_ramp", "huber_relax", "lcn_relax"}:
        raise ValueError("unsupported R4 E mid_loss")
    if values["schedule"] not in {"constant", "cosine"}:
        raise ValueError("unsupported R4 E scheduler")
    if values["haar_target"] not in {"original", "barycenter", "smooth"}:
        raise ValueError("unsupported R4 E Haar target")
    if float(values["teacher_pair_fraction"]) not in {1.0, .5, .25, .1}:
        raise ValueError("teacher_pair_fraction must be 1, .5, .25, or .1")
    for name in ("eff_batch", "micro", "pixel_micro", "tail_stride"):
        if int(values[name]) <= 0:
            raise ValueError(f"R4 E {name} must be positive")
    if int(values["eff_batch"]) % int(values["micro"]):
        raise ValueError("R4 E eff_batch must be divisible by micro")
    if int(values["burn_steps"]) < 0 or int(values["warmup_steps"]) < 0:
        raise ValueError("R4 E burn_steps and warmup_steps cannot be negative")
    if float(values["lr"]) <= 0 or float(values["weight_decay"]) < 0:
        raise ValueError("R4 E learning rate must be positive and weight decay nonnegative")
    if not 0 <= float(values["ema_decay"]) < 1:
        raise ValueError("R4 E EMA decay must be in [0, 1)")
    if not 0 <= float(values["pixel_cap_ratio"]) <= 1:
        raise ValueError("R4 E pixel cap ratio must be in [0, 1]")
    if not 0 < float(values["grad_clip"]):
        raise ValueError("R4 E grad_clip must be positive")
    if len(values["betas"]) != 2 or any(not 0 <= float(beta) < 1 for beta in values["betas"]):
        raise ValueError("R4 E AdamW betas must be two values in [0,1)")
    if int(values["pixel_micro"]) > int(values["micro"]):
        raise ValueError("R4 E pixel_micro cannot exceed the latent microbatch")
    if float(values["adv_weight"]) != 0:
        raise ValueError("R4 E warm-start only supports the declared no-GAN recipe")
    if values["optimizer"] == "muon_adamw":
        calibration_path = recipe.get("muon_calibration_path") if recipe else None
        if values["muon_relative_lr"] is None or not calibration_path:
            raise ValueError("Muon requires a measured muon_relative_lr and its calibration artifact")
        calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
        if values["muon_mode"] not in {"relative_rms", "matched_shape"} or float(values["muon_scale"]) <= 0:
            raise ValueError("Muon requires a valid mode and positive scale")
        measured = (calibration.get("eta_global") if values["muon_mode"] == "matched_shape" else
                    calibration.get("eta_ref", calibration.get("muon_relative_lr")))
        if measured is None or not math.isclose(float(measured) * float(values["muon_scale"]),
                                               float(values["muon_relative_lr"]), rel_tol=1e-8):
            raise ValueError("Muon LR does not match calibration mode and scale")
    if values["input_domain"] != "rec" and not values["raw_condition_cache"]:
        raise ValueError("raw input domain requires a precomputed raw_condition_cache")
    if values["raw_pixel_target"] and not values["raw_pixel_cache"]:
        raise ValueError("raw_pixel_target needs an audited RGB target/teacher mapping cache")
    return values
