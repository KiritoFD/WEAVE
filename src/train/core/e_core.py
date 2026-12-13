"""Step 2A (~27 min train + 3m eval on 4090): Train 100% Zero-DINO 11.5M E-Core from scratch.
Uses Grayscale ConvNeXt-Tiny Stage-3 Stiefel Q32 + 417D (Oklab 27 + Haar 6 + RGB ConvNeXt-Stage3 mean 384).
Zero DINOv2 weights, caches, or features are touched.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from exp.v27_single.bare_q32 import load_cache
from exp.v28_unified import OUT as V28_OUT
from src.model.student import build_student_model
from src.train.core.duel import (
    ProjectedMultiScaleD,
    _DuelPerceptualCritic,
    _sample_duel_batch,
    relaxed_l1_weight,
)
from src.train.core.assets import load_adapt_cnx_training_assets, load_r5_cnx_training_assets, load_r5_test750_q32, load_cache as load_training_cache
from src.train.core.checkpoint import atomic_json, sha256_file as hash_file
from src.train.core.optim import muon_parameter_manifest
from src.train.core.training.data_sampling import _compute_targets
from src.train.core.training.data_sampling import MODE_PATTERN_2TIER, _sample_strengths_and_targets
from src.train.core.training.data_sampling import _sample_duel_batch
from exp.v19.aniso_teacher import latent_lcn_cost
from exp.v29_biglittle import atomic_save
from exp.v32_nodino import OUT, SEED_V32
from exp.v35_final import OUT as V35_OUT
from exp.v32_nodino.build_cnx_assets import build_or_load_cnx_assets
from src.utils.runtime import sanitize_cuda_env, save_json, seed_all, utc
from src.utils.structure import dwt2_haar
from src.train.core.support.r5_state import (
    move_shadows, state_sha256, update_shadow, validate_ema_specs,
    validate_explicit_resume, validate_resume_step,
)
from src.train.core.evaluation.e_core import evaluate_ecore_nodino
from src.train.profile import R6ProfileWindow
from src.train.core.support.paired_rng import derive_seed, generator, record_e_rng_trace
from src.train.core.support.e_checkpoint import initialize_from_adopted, load_adopted_checkpoint, resume_payload, save_smoke_resume, save_weights
from src.train.trajectory import (
    OnlineTrajectory, cpu_snapshot,
    load_resume as load_full_resume, save_resume as save_full_resume,
)
from src.train.core.support.architecture import (
    _latent_loss_ecore_r4, build_e_architecture, e_architecture_metadata,
)


from src.train.core.recipes.e_core import (
    R4_E_DEFAULTS, R5_E_DEFAULTS, _r6_ema_specs, r4_e_recipe_sha256,
    r5_e_control_recipe, validate_r4_e_recipe,
)


def select_teacher_pair_rows(pairs: Mapping[str, torch.Tensor], train_sid: torch.Tensor,
                             fraction: float = 1.0, seed: int = 20261130) -> tuple[torch.Tensor, dict]:
    """Keep complete source groups, stratified by source style; never relabel pairs."""
    if float(fraction) not in {1.0, .5, .25, .1}:
        raise ValueError("teacher_pair_fraction must be 1, .5, .25, or .1")
    src, tid = pairs["src"].cpu().long(), pairs["tid"].cpu().long()
    sid = train_sid.cpu().long()
    if len(src) != len(tid) or bool(((src < 0) | (src >= len(sid))).any()):
        raise ValueError("teacher source index bounds/length mismatch")
    if bool(((tid < 0) | (tid >= 5)).any()):
        raise ValueError("teacher target style out of bounds")
    sources = src.unique(sorted=True)
    cells = torch.bincount(src * 5 + tid, minlength=len(sid) * 5).reshape(-1, 5)
    if not bool((cells[sources] == 1).all()):
        raise ValueError("teacher pool must retain exactly five targets per source")
    if not torch.equal(pairs["same"].cpu().bool(), sid[src] == tid):
        raise ValueError("teacher same mask differs from source/target style identity")
    gen = torch.Generator().manual_seed(int(seed))
    selected, counts = [], {}
    for style in range(5):
        candidates = sources[sid[sources] == style]
        if not len(candidates):
            raise ValueError("teacher source pool must contain all five styles")
        count = max(1, int(len(candidates) * float(fraction)))
        selected.append(candidates[torch.randperm(len(candidates), generator=gen)[:count]])
        counts[str(style)] = count
    chosen = torch.cat(selected).sort().values
    rows = torch.isin(src, chosen).nonzero().flatten()
    return rows, {"fraction": float(fraction), "seed": int(seed), "sources": len(chosen),
                  "pairs": len(rows), "source_style_counts": counts,
                  "same_count": int(pairs["same"][rows].sum()),
                  "cross_count": int((~pairs["same"][rows].bool()).sum())}


def _sample_r6_duel_batch(pairs: dict, same_ids: torch.Tensor, cross_ids: torch.Tensor,
                          step: int, eff_batch: int, pixel_micro: int,
                          generator: torch.Generator, modes_pattern: torch.Tensor) -> tuple[torch.Tensor, ...]:
    device = same_ids.device
    prev_same, next_same = ((step - 1) * eff_batch) // 5, (step * eff_batch) // 5
    n_same = next_same - prev_same
    n_cross = eff_batch - n_same
    same_rows = same_ids[torch.randint(len(same_ids), (n_same,), device=device, generator=generator)]
    cross_rows = cross_ids[torch.randint(len(cross_ids), (n_cross,), device=device, generator=generator)]
    prev_cross = (step - 1) * eff_batch - prev_same
    modes = modes_pattern[torch.arange(prev_cross, prev_cross + n_cross, device=device)
                          % len(modes_pattern)]
    modes = modes[torch.randperm(n_cross, device=device, generator=generator)]
    cross_levels, cross_codes = _sample_strengths_and_targets(modes, n_cross, generator, "2tier")
    same_levels = torch.rand(n_same, device=device, generator=generator)
    same_codes = torch.zeros(n_same, dtype=torch.long, device=device)
    if pixel_micro > n_cross:
        raise ValueError("R6 E pixel microbatch cannot exceed cross-style sample count")
    cross_permutation = torch.randperm(n_cross, device=device, generator=generator)
    pixel_rows = cross_permutation[:pixel_micro]
    rest_cross = cross_permutation[pixel_micro:]
    rest_rows = torch.cat((cross_rows[rest_cross], same_rows))
    rest_levels = torch.cat((cross_levels[rest_cross], same_levels))
    rest_codes = torch.cat((cross_codes[rest_cross], same_codes))
    rest_order = torch.randperm(len(rest_rows), device=device, generator=generator)
    return (torch.cat((cross_rows[pixel_rows], rest_rows[rest_order])),
            torch.cat((cross_levels[pixel_rows], rest_levels[rest_order])),
            torch.cat((cross_codes[pixel_rows], rest_codes[rest_order])))


def _adversarial_weight_at_step(step: int, *, enabled: bool, weight: float,
                                start: int, ramp: int, override: float | None = None) -> float:
    if not enabled:
        return 0.0
    if override is not None:
        return float(override)
    return weight * max(0.0, min(1.0, (step - start) / ramp))


def blend_raw_conditions(
    reconstructed_c64: torch.Tensor,
    reconstructed_q32: torch.Tensor,
    raw_c64: torch.Tensor,
    raw_q32: torch.Tensor,
    *,
    domain: str,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select paired raw/reconstructed conditions per item; returns both tensors and raw mask."""
    if not (reconstructed_c64.shape == raw_c64.shape and reconstructed_q32.shape == raw_q32.shape):
        raise ValueError("raw and reconstructed condition cache shapes differ")
    if domain == "rec":
        mask = torch.zeros(len(raw_c64), dtype=torch.bool)
    elif domain == "raw100":
        mask = torch.ones(len(raw_c64), dtype=torch.bool)
    elif domain == "raw50":
        mask = torch.rand(len(raw_c64), generator=generator) < 0.5
    else:
        raise ValueError(f"unknown input domain: {domain}")
    mask_dev = mask.to(reconstructed_c64.device)
    c64 = torch.where(mask_dev[:, None, None, None], raw_c64.to(reconstructed_c64.device), reconstructed_c64)
    q32 = torch.where(mask_dev[:, None, None, None], raw_q32.to(reconstructed_q32.device), reconstructed_q32)
    return c64, q32, mask


def r4_e_endpoint_selection(
    codes: torch.Tensor,
    levels: torch.Tensor,
    same_mask: torch.Tensor,
    *,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    active = (codes == 3) & ~same_mask & (levels > 0.45) & (levels < 1.0)
    alpha = ((levels.float() - 0.45) / 0.55).clamp(0.0, 1.0)
    choices = (torch.rand(len(levels), generator=generator) < alpha.cpu()).to(levels.device)
    return active, alpha, choices


def _r4_e_backward(
    *,
    model: torch.nn.Module,
    critic,
    batch: dict,
    raw_stats: torch.Tensor,
    priors: dict,
    recipe: Mapping[str, Any],
    projection: tuple[torch.Tensor, ...],
) -> dict[str, torch.Tensor]:
    from src.train.core.objectives import cap_auxiliary_gradients, lcn_relax_scale, style_ramp
    parameters = [param for param in model.parameters() if param.requires_grad]
    for param in parameters:
        param.grad = None
    count = len(batch["source"])
    micro = int(recipe["micro"])
    pixel_count = min(int(recipe["pixel_micro"]), count)
    total_latent = torch.zeros((), device=batch["source"].device)
    total_pixel = torch.zeros_like(total_latent)
    cap_ratio = float(recipe["pixel_cap_ratio"])
    auxiliary = None
    for start in range(0, count, micro):
        stop = min(count, start + micro)
        sl = slice(start, stop)
        prediction = model(
            batch["source"][sl], batch["c64"][sl], batch["q32"][sl], batch["tid"][sl],
            batch["levels"][sl], raw_stats, priors, noise=batch["noise"][sl],
        )
        latent = _latent_loss_ecore_r4(
            prediction, batch["target"][sl], batch["levels"][sl], batch["same"][sl],
            str(recipe["mid_loss_type"]),
            {name: batch[name][sl] for name in
             ("endpoint_a", "endpoint_b", "endpoint_alpha", "endpoint_active")},
            str(recipe.get("haar_target", "original")),
        ) * ((stop - start) / count)
        if start == 0:
            pix = slice(0, pixel_count)
            levels = batch["levels"][pix]
            style_weights = (style_ramp(levels) if recipe["mid_loss_type"] == "style_ramp" else
                             torch.where(levels > 0.6, torch.full_like(levels, 1.8), torch.ones_like(levels)))
            lcn_weight = lcn_relax_scale(levels) if recipe["mid_loss_type"] == "lcn_relax" else 1.8
            extra = {}
            if recipe["style_target"] == "endpoint_sampled":
                active = batch["endpoint_active"][pix]
                chosen = torch.where(batch["endpoint_choices"][pix, None, None, None],
                                     batch["endpoint_b"][pix], batch["endpoint_a"][pix])
                extra = {"r4_endpoint_sample": chosen, "r4_bary_mask": active}
            elif recipe["style_target"] == "endpoint_barycenter":
                active, alpha = batch["endpoint_active"][pix], batch["endpoint_alpha"][pix]
                extra = {"r4_endpoint_a": batch["endpoint_a"][pix],
                         "r4_endpoint_b": batch["endpoint_b"][pix],
                         "r4_alpha": alpha, "r4_bary_mask": active}
            if recipe["raw_pixel_target"]:
                extra["r4_rgb_target"] = batch["raw_rgb_target"][pix]
            pixel, _, _, _ = critic.compute_pixel_and_struct(
                prediction[pix], batch["target"][pix], batch["source"][pix], batch["same"][pix],
                levels, projection, sample_weights=style_weights, w_gss=1.6, w_lcn=lcn_weight, **extra,
            )
            auxiliary = 0.38 * pixel
            total_pixel = auxiliary.detach()
            if cap_ratio > 0:
                latent.backward(retain_graph=True)
            else:
                (latent + auxiliary).backward()
                auxiliary = None
        else:
            latent.backward()
        total_latent = total_latent + latent.detach()
    scale = torch.ones((), device=batch["source"].device)
    if auxiliary is not None:
        main = [param.grad.detach().clone() if param.grad is not None else None for param in parameters]
        for param in parameters:
            param.grad = None
        auxiliary.backward()
        aux = [param.grad.detach() if param.grad is not None else None for param in parameters]
        gradients, scale = cap_auxiliary_gradients(main, aux, cap_ratio)
        for param, gradient in zip(parameters, gradients):
            param.grad = gradient
    norm = torch.nn.utils.clip_grad_norm_(parameters, float(recipe["grad_clip"]), error_if_nonfinite=True)
    return {"latent": total_latent, "pixel": total_pixel, "grad_norm": norm.detach(), "cap_scale": scale.detach()}


def _latent_loss_ecore(pred: torch.Tensor, tgt: torch.Tensor, lv: torch.Tensor, same_m: torch.Tensor) -> torch.Tensor:
    l1_ps = F.smooth_l1_loss(pred, tgt, beta=0.06, reduction="none").mean(dim=(1, 2, 3))
    l1_w = torch.where(same_m, torch.ones_like(lv), relaxed_l1_weight(lv, min_weight=0.14))
    fp, ft = dwt2_haar(pred), dwt2_haar(tgt)
    bands = sum(w * F.l1_loss(a, b) for w, a, b in zip((1.0, 1.0, 0.5), fp[1:], ft[1:]))
    return (l1_ps * l1_w).mean() + 0.20 * bands


def train_ecore_nodino(
    arm_name: str = "ECore_NoDINO",
    *,
    updates: int = 2800,
    eff_batch: int = 96,
    micro: int = 32,
    pixel_micro: int = 4,
    lr_g: float = 4.5e-4,
    lr_d: float = 2.0e-4,
    adam_betas: tuple[float, float] = (0.5, 0.99),
    discriminator_betas: tuple[float, float] = (0.5, 0.99),
    weight_decay: float = 1.5e-4,
    discriminator_weight_decay: float = 1.0e-4,
    ema_decay: float = 0.994,
    warmup_steps: int = 150,
    min_lr_ratio: float = 0.08,
    grad_clip: float = 1.5,
    discriminator_grad_clip: float = 2.0,
    pixel_weight: float = 0.38,
    adversarial_weight: float = 0.05,
    adversarial_start: int = 350,
    adversarial_ramp: int = 300,
    seed_offset: int = 0,
    r4_warmstart_ckpt: Path | None = None,
    r4_adv_weight: float = 0.0,
    r4_style_target: str = "interpolated",
    r4_pixel_cap_ratio: float = 0.0,
    r4_checkpoint_interval: int = 200,
    r4_enable_burn_in: bool = True,
    r4_output_root: Path | None = None,
    r4_recipe: Mapping[str, Any] | None = None,
    r4_eval_levels: tuple[float, ...] = (0.50, 0.60, 0.75),
    r4_evaluate: bool = True,
    r4_resume_from: Path | None = None,
    r4_calibration_only: bool = False,
    r4_calibration_path: Path | None = None,
    r4_calibration_init_ckpt: Path | None = None,
    r4_convnext_path: Path | None = None,
    r4_vgg16_path: Path | None = None,
    r4_s10_path: Path | None = None,
    output_root: Path | None = None,
    r5_recipe: Mapping[str, Any] | None = None,
    r5_ema_specs: tuple[dict, ...] | None = None,
    r5_init_path: Path | None = None,
    r5_provenance: Mapping[str, Any] | None = None,
    r5_checkpoint_interval: int = 200,
    r5_init_from_weights: Path | None = None,
    r5_init_from_weights_sha256: str | None = None,
    r7_online_only: bool = False,
    r7_trajectory_interval: int = 0,
    resume_interval_updates: int = 200,
    r5_resume_from: Path | None = None,
    r5_resume_slot: str = "latest",
    r5_should_stop=None,
    r5_muon_calibration: Mapping[str, Any] | None = None,
    r5_muon_scale: float = 1.0,
    r5_muon_control_lr: float | None = None,
    r5_muon_control_arm: str = "E00",
    convnext_path: Path | None = None,
    vgg16_path: Path | None = None,
    s10_path: Path | None = None,
    r4_should_stop=None,
    smoke_steps: int = 0,
    device: str = "cuda",
    r6_zero_copy: bool = False,
    compute_dtype: str = "bf16",
    channels_last: bool = True,
    fused_adamw: bool = True,
) -> dict:
    r4_output_root = output_root or r4_output_root
    r4_convnext_path = convnext_path or r4_convnext_path
    r4_vgg16_path = vgg16_path or r4_vgg16_path
    r4_s10_path = s10_path or r4_s10_path
    if len(adam_betas) != 2 or any(not 0 <= beta < 1 for beta in adam_betas):
        raise ValueError("E generator betas must be a pair in [0,1)")
    if len(discriminator_betas) != 2 or any(not 0 <= beta < 1 for beta in discriminator_betas):
        raise ValueError("E discriminator betas must be a pair in [0,1)")
    if min(weight_decay, discriminator_weight_decay, pixel_weight, adversarial_weight) < 0:
        raise ValueError("E weight decay and loss weights cannot be negative")
    if not 0 <= ema_decay < 1 or warmup_steps < 0 or not 0 <= min_lr_ratio <= 1:
        raise ValueError("invalid E EMA, warmup or minimum LR ratio")
    if min(grad_clip, discriminator_grad_clip) <= 0 or adversarial_start < 0 or adversarial_ramp <= 0:
        raise ValueError("invalid E clipping or adversarial schedule")
    if r4_calibration_only and r4_recipe is None:
        raise ValueError("E calibration requires an explicit full-objective R4 recipe")
    r5 = None
    if r5_recipe is not None:
        unknown = set(r5_recipe) - set(R5_E_DEFAULTS) - {"initialization", "warmstart_source_sha256"}
        if unknown:
            raise ValueError(f"unknown R5 E recipe fields: {sorted(unknown)}")
        r5 = {**R5_E_DEFAULTS, **dict(r5_recipe)}
        r5.setdefault("run_seed", int(r5["seed"]))
        if r5["pixel_sampling"] not in {"random", "stratified"}:
            raise ValueError("pixel_sampling must be random or stratified")
        if r5["pixel_sampling"] == "stratified" and r5["pixel_micro"] < 5:
            raise ValueError("stratified pixel sampling requires at least five samples")
        if r5["ema_weights"]:
            r5_ema_specs = _r6_ema_specs(tuple(r5["ema_weights"]), "fixed_994")
        if r5_provenance is not None and not isinstance(r5_provenance, Mapping):
            raise TypeError("R5 E provenance must be an object")
        recipe_provenance = r5.get("provenance", {})
        if r5_provenance is not None and recipe_provenance not in ({}, dict(r5_provenance)):
            raise ValueError("R5 E provenance argument disagrees with recipe provenance")
        r5["provenance"] = dict(r5_provenance if r5_provenance is not None else recipe_provenance)
        if any(not isinstance(key, str) or not isinstance(value, str)
               for key, value in r5["provenance"].items()):
            raise TypeError("R5 E provenance must map string names to string digests")
        if r5["optimizer"] not in {"adamw", "muon_adamw"}:
            raise ValueError(f"unsupported R5 optimizer: {r5['optimizer']}")
        for key in ("paired_rng", "disable_patch_swd", "disable_moment_matching", "include_vgg_discriminator", "disable_gss",
                    "disable_lcn", "include_gan_discriminator", "include_cnx_discriminator"):
            if not isinstance(r5[key], bool):
                raise TypeError(f"R5 E {key} must be a JSON boolean")
        if r5["optimizer"] == "muon_adamw" and (not r5["disable_patch_swd"]
                                                  or r5["muon_control_lr"] is None
                                                  or r5["muon_control_arm"] != "E00"):
            raise ValueError("R5 E Muon requires disable_patch_swd=True")
        if r5["optimizer"] == "muon_adamw" and (r5["disable_moment_matching"]
                                                  or not r5["include_vgg_discriminator"]):
            raise ValueError("R5 E Muon must preserve E00 moments and discriminator VGG features")
        if r6_zero_copy and r5["optimizer"] != "adamw":
            raise ValueError("R6 E requires AdamW")
        if r5["cuda_graph"]:
            raise ValueError("CUDA Graph replay is not implemented for randomized E training")
        if r5["compile_mode"] not in {"none", "model"}:
            raise ValueError("E compile_mode must be none or model")
        if (r5["compute_dtype"] not in {"bf16", "fp32"}
                or type(r5["channels_last"]) is not bool or type(r5["fused_adamw"]) is not bool
                or type(r5["r6_zero_copy"]) is not bool):
            raise TypeError("R5 E runtime options have invalid types")
        r6_zero_copy = bool(r5["r6_zero_copy"])
        compute_dtype = str(r5["compute_dtype"])
        channels_last = bool(r5["channels_last"])
        fused_adamw = bool(r5["fused_adamw"])
        if r6_zero_copy and not str(device).startswith("cuda"):
            raise ValueError("R6 E zero-copy requires CUDA")
        if r5["optimizer"] == "muon_adamw" and r5["muon_mode"] != "relative_rms":
            raise ValueError("R5 E Muon supports only relative_rms mode")
        if seed_offset != 0:
            raise ValueError("R5 shared seed=42 requires E seed_offset=0")
        if (r4_recipe is not None or r4_warmstart_ckpt is not None or r4_calibration_init_ckpt is not None
                or r4_calibration_only or r4_resume_from is not None):
            raise ValueError("R5 E forbids R4 warmstart, calibration and resume controls")
        for key in ("lr", "discriminator_lr", "eff_batch", "micro", "pixel_micro", "adv_ramp"):
            if float(r5[key]) <= 0:
                raise ValueError(f"R5 E {key} must be positive")
        if int(r5["eff_batch"]) % int(r5["micro"]) or int(r5["pixel_micro"]) > int(r5["micro"]):
            raise ValueError("R5 E effective batch / micro / pixel_micro contract invalid")
        if r5_init_path is None or (not r5_ema_specs and not r7_online_only) or r5_checkpoint_interval <= 0:
            raise ValueError("R5 E requires a shared scratch step0, EMA specs unless online-only, and checkpoint interval")
        if (r5_init_from_weights is None) != (r5_init_from_weights_sha256 is None):
            raise ValueError("E init_from_weights path and SHA-256 must be set together")
        if r5_init_from_weights is not None:
            if r6_zero_copy or r5["optimizer"] != "adamw" or r5["architecture"] != "unet":
                raise ValueError("E adopted-weight warm-start requires standard U-Net AdamW scratch training")
            if r5_resume_from is not None or r7_online_only:
                raise ValueError("E adopted-weight warm-start cannot be combined with resume or online-only mode")
            r5["initialization"] = {
                "kind": "adopted_ema_warm_start",
                "path": str(r5_init_from_weights),
                "sha256": r5_init_from_weights_sha256,
                "new_optimizer": True,
                "new_discriminator": True,
            }
        if r7_online_only and (resume_interval_updates < 0 or r7_trajectory_interval <= 0):
            raise ValueError("online resume interval must be nonnegative and trajectory interval positive")
        lr_g, lr_d = float(r5["lr"]), float(r5["discriminator_lr"])
        weight_decay, discriminator_weight_decay = float(r5["weight_decay"]), float(r5["discriminator_weight_decay"])
        adam_betas, discriminator_betas = tuple(r5["betas"]), tuple(r5["discriminator_betas"])
        ema_decay, warmup_steps = float(r5["ema_decay"]), int(r5["warmup_steps"])
        min_lr_ratio, grad_clip = float(r5["min_lr_ratio"]), float(r5["grad_clip"])
        discriminator_grad_clip, pixel_weight = float(r5["discriminator_grad_clip"]), float(r5["pixel_weight"])
        adversarial_weight, adversarial_start, adversarial_ramp = float(r5["adv_weight"]), int(r5["adv_start"]), int(r5["adv_ramp"])
        eff_batch, micro, pixel_micro = int(r5["eff_batch"]), int(r5["micro"]), int(r5["pixel_micro"])
        if (len(adam_betas) != 2 or len(discriminator_betas) != 2
                or any(not 0 <= beta < 1 for beta in (*adam_betas, *discriminator_betas))
                or min(weight_decay, discriminator_weight_decay, pixel_weight, adversarial_weight,
                       float(r5["style_scale"]), adversarial_start) < 0
                or min(grad_clip, discriminator_grad_clip) <= 0 or warmup_steps < 0
                or not 0 <= min_lr_ratio <= 1):
            raise ValueError("R5 E optimization/loss controls are invalid")
        if not r7_online_only:
            r5_ema_specs = validate_ema_specs(r5_ema_specs, base_name="fixed_994", base_beta=ema_decay)
        elif r5_ema_specs or r6_zero_copy:
            raise ValueError("online-only E requires no EMA, positive trajectory interval and scratch path")
        if r7_online_only and r5_resume_from is not None:
            raise ValueError("online-only E uses its run-local full-resume manifest")
        if r7_online_only and resume_interval_updates > 0 and (resume_interval_updates != r5_checkpoint_interval):
            raise ValueError("E full-resume interval is frozen in checkpoint_interval")
        validate_explicit_resume(r5_resume_from, smoke_steps=smoke_steps)
        r5["updates"] = updates
    recipe = None
    if r4_warmstart_ckpt is not None or r4_recipe is not None:
        candidate = dict(R4_E_DEFAULTS)
        candidate.update({
            "lr": R4_E_DEFAULTS["lr"] if lr_g == 4.5e-4 else lr_g,
            "eff_batch": eff_batch, "micro": micro, "pixel_micro": pixel_micro,
            "style_target": r4_style_target, "pixel_cap_ratio": r4_pixel_cap_ratio,
            "adv_weight": r4_adv_weight,
            "burn_steps": R4_E_DEFAULTS["burn_steps"] if r4_enable_burn_in else 0,
        })
        if r4_recipe is not None:
            candidate.update(r4_recipe)
        recipe = validate_r4_e_recipe(candidate)
    # An R5/adapt recipe carries the trainer kwargs; only the R4 dict has these keys.
    if recipe is not None and "style_target" in recipe:
        eff_batch = int(recipe["eff_batch"])
        micro = int(recipe["micro"])
        pixel_micro = int(recipe["pixel_micro"])
        lr_g = float(recipe["lr"])
        r4_adv_weight = float(recipe["adv_weight"])
        r4_style_target = str(recipe["style_target"])
        r4_pixel_cap_ratio = float(recipe["pixel_cap_ratio"])
    sanitize_cuda_env()
    paired_rng = r5 is not None and r5["paired_rng"]
    train_seed = int(r5["seed"]) if paired_rng else SEED_V32 + int(seed_offset)
    if r5 is not None and r7_online_only:
        train_seed = int(r5["run_seed"])
    seed_all(train_seed + 10)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if str(device).startswith("cuda"):
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)

    if r5_should_stop is not None and r5_should_stop() and not smoke_steps:
        raise InterruptedError("E execution deadline reached before initialization")

    output_root = r4_output_root or V35_OUT
    run_dir = output_root / "ecore" / arm_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = run_dir / f"{arm_name}_final.pt"
    rep_p = run_dir / "arm_report.json"
    resume_p = run_dir / "resume.pt"
    if smoke_steps == 0 and recipe is None and r5 is None and (ckpt_p.exists() or resume_p.exists()):
        raise FileExistsError(f"V35 E run already has weights/state: {run_dir}; choose a new run_name")

    adapt_dataset = r5 is not None and bool(r5["teacher_pool_path"])
    adapt_root = Path(r5["cache_root"]) if adapt_dataset else None
    assets = (load_r5_cnx_training_assets(core="E", canonical_assets=True)
              if r5 is not None and r5["canonical_assets"] else
              load_adapt_cnx_training_assets(adapt_root / "runs/v32_nodino/cache", core="E")
              if adapt_root is not None else load_r5_cnx_training_assets(core="E")
              if r5 is not None else build_or_load_cnx_assets(device=device))
    if r5_should_stop is not None and r5_should_stop() and not smoke_steps:
        raise InterruptedError("E execution deadline reached after asset loading")
    stiefel, ec_a = assets["stiefel"], assets.get("ec_stats")
    q32_tr = stiefel["train"]["q32"]
    q32_750 = None
    raw_stats = ec_a["raw_stats"].to(device).float() if ec_a is not None else load_cache(
        "runs/v32_nodino/cache/ecore_raw_stats_cnx417.pt")["raw_stats"].to(device).float()

    v18_path = adapt_root / "runs/v18/cache/ccf_pool_cache.pt" if adapt_root is not None else "runs/v18/cache/ccf_pool_cache.pt"
    v18 = load_training_cache(v18_path) if r5 is not None else load_cache(v18_path)
    tr = v18["train"]
    warm_contract = None
    start_contract_path = r4_calibration_init_ckpt or r4_warmstart_ckpt
    if recipe is not None and start_contract_path is None and r5 is None:
        start_contract_path = OUT / "ecore/ECore_NoDINO/ECore_NoDINO_final.pt"
    if r5 is not None:
        start_contract_path = None
    adopted_contract = None
    if r5_init_from_weights is not None:
        adopted_contract, raw_stats, priors = load_adopted_checkpoint(
            r5_init_from_weights, r5_init_from_weights_sha256, raw_stats.shape[-1], device)
    elif start_contract_path is not None:
        warm_contract = torch.load(start_contract_path, map_location="cpu", weights_only=False)
        required = {"ema", "raw_stats", "priors"}
        if not required.issubset(warm_contract):
            raise ValueError(f"R4 E warm-start missing checkpoint fields: {sorted(required - set(warm_contract))}")
        raw_stats = warm_contract["raw_stats"].to(device).float()
        priors = {key: value.to(device).float() for key, value in warm_contract["priors"].items()}
    elif r5 is not None and r5["priors_path"]:
        priors_path = (adapt_root / "runs/deploy_bundle_v35/a3_priors.pt"
                       if adapt_root is not None else Path(r5["priors_path"]))
        priors = torch.load(priors_path, map_location="cpu", weights_only=False)
        priors = {key: priors[key].to(device).float() for key in ("P_Y", "P_C", "mu_c", "std_c")}
    else:
        foundation = load_cache("runs/v19/cache/v19_foundation.pt")
        priors = {k: foundation["priors"][k].to(device).float() for k in ("P_Y", "P_C", "mu_c", "std_c")}
        del foundation

    disable_patch_swd = r5["disable_patch_swd"] if r5 is not None else False
    disable_moment_matching = r5["disable_moment_matching"] if r5 is not None else False
    disable_gss = r5["disable_gss"] if r5 is not None else False
    disable_lcn = r5["disable_lcn"] if r5 is not None else False
    include_gan_discriminator = r5["include_gan_discriminator"] if r5 is not None else True
    include_vgg_discriminator = r5["include_vgg_discriminator"] if r5 is not None else True
    include_cnx_discriminator = r5["include_cnx_discriminator"] if r5 is not None else True
    luma_projection = ({key: value.to(device).float() for key, value in v18["luma_proj"].items()}
                       if r6_zero_copy else v18["luma_proj"])
    gan_weight = r4_adv_weight if r4_warmstart_ckpt is not None else adversarial_weight
    gan_active = include_gan_discriminator and gan_weight > 0
    pixel_vgg_active = not disable_patch_swd and include_vgg_discriminator
    include_vgg_discriminator = gan_active and include_vgg_discriminator
    include_cnx_discriminator = gan_active and include_cnx_discriminator
    pixel_objective = not disable_patch_swd or not disable_moment_matching or not disable_gss
    rgb_objective = pixel_objective or gan_active
    if r6_zero_copy:
        if recipe is not None or r4_warmstart_ckpt is not None or r4_calibration_only:
            raise ValueError("R6 E zero-copy does not support R4 paths")
        if not disable_patch_swd:
            raise ValueError("R6 E zero-copy requires Patch-SWD to be disabled")
    critic = (_DuelPerceptualCritic(
        luma_projection, device=device, convnext_path=r4_convnext_path,
        vgg16_path=r4_vgg16_path, s10_path=r4_s10_path, share_frozen_features=True,
        disable_patch_swd=disable_patch_swd,
        disable_moment_matching=disable_moment_matching,
        disable_gss=disable_gss,
        include_vgg_discriminator=include_vgg_discriminator,
        include_cnx_discriminator=include_cnx_discriminator,
        include_pixel_vgg=pixel_vgg_active or not disable_moment_matching,
        disable_lcn=r6_zero_copy or disable_lcn,
        precision="bfloat16" if compute_dtype == "bf16" else "float32",
        luma_projection=luma_projection,
    ) if rgb_objective else None)
    if paired_rng and not disable_patch_swd:
        pg_cnx = generator(train_seed, "e_cnx_projection", device=device)
        for name in ("p_rgb", "p_s1", "p_s2", "p_s3"):
            basis = getattr(critic.swd_ext, name)
            w = torch.randn(basis.shape, device=device, generator=pg_cnx)
            basis.copy_(w / w.norm(dim=0, keepdim=True).clamp_min(1e-8))
    teacher_recipe = r5 if r5 is not None else recipe
    if adapt_dataset:
        teacher_path = Path(r5["teacher_pool_path"])
        if not teacher_path.is_absolute():
            teacher_path = Path(r5["cache_root"]) / teacher_path
    elif teacher_recipe is not None and teacher_recipe["teacher_pool_path"]:
        teacher_path = Path(teacher_recipe["teacher_pool_path"])
    else:
        teacher_path = V28_OUT / "pools/pool_V22_clean.pt"
    if teacher_recipe is not None and teacher_recipe["teacher_pool_path"] and teacher_recipe["teacher_pool_sha256"]:
        if hash_file(teacher_path) != teacher_recipe["teacher_pool_sha256"]:
            raise ValueError("teacher pool byte hash does not match declared teacher_pool_sha256")
    pairs = torch.load(teacher_path, map_location="cpu", weights_only=False)
    if r5 is not None and r5["teacher_pool_sha256"] is None:
        r5["teacher_pool_sha256"] = hash_file(teacher_path)
    pair_count = len(pairs["src"])
    full_cross_ids = (~pairs["same"].bool()).nonzero().flatten()
    if critic is not None and not disable_moment_matching:
        critic.set_moment_scale(pairs["hiS"][full_cross_ids[::125][:48]])
    pair_manifest = {"fraction": 1.0, "seed": None, "sources": len(pairs["src"].unique()),
                     "pairs": len(pairs["src"])}
    if r5 is not None:
        selected_rows, pair_manifest = select_teacher_pair_rows(
            pairs, tr["sid"], float(r5["teacher_pair_fraction"]), int(r5["teacher_pair_seed"]))
        pairs = {key: (value[selected_rows] if torch.is_tensor(value) and value.ndim > 0 and
                       len(value) == pair_count
                       else value) for key, value in pairs.items()}
    same_ids = pairs["same"].nonzero().flatten()
    cross_ids = (~pairs["same"]).nonzero().flatten()

    if r5 is not None:
        init_devices = [torch.device(device).index or 0] if str(device).startswith("cuda") else []
        with torch.random.fork_rng(devices=init_devices):
            init_seed = derive_seed(train_seed, "e_init_g") if paired_rng else 420042
            torch.manual_seed(init_seed)
            if str(device).startswith("cuda"):
                torch.cuda.manual_seed_all(init_seed)
            model = build_e_architecture(r5["architecture"], raw_stats.shape[-1], device=device,
                                         source_gate_mode=r5["source_gate_mode"], spatial_route=r5["spatial_route"],
                                         chroma_scale=r5["chroma_scale"], noise_scale=r5["noise_scale"])
    else:
        model = build_student_model("unet", raw_stats.shape[-1], device=device)
    if start_contract_path is not None:
        warm = warm_contract
        if warm.get("arch", "unet") != "unet" or int(warm.get("raw_stats", raw_stats).shape[-1]) != int(raw_stats.shape[-1]):
            raise ValueError("R4 E warm-start checkpoint contract mismatch")
        model.load_state_dict(warm["ema"], strict=True)
    num_params = sum(p.numel() for p in model.parameters())
    if r6_zero_copy and channels_last:
        model.to(memory_format=torch.channels_last)
    elif not channels_last:
        model.to(memory_format=torch.contiguous_format)
    autocast_dtype = torch.bfloat16 if compute_dtype == "bf16" else torch.float32
    if r6_zero_copy:
        pairs = {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
                 for key, value in pairs.items()}
        tr = {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
              for key, value in tr.items()}
        if channels_last:
            tr["z"] = tr["z"].contiguous(memory_format=torch.channels_last)
            tr["c_64"] = tr["c_64"].contiguous(memory_format=torch.channels_last)
        q32_tr = q32_tr.to(device, non_blocking=True)
        raw_stats = raw_stats.to(device, non_blocking=True)
        priors = {key: value.to(device, non_blocking=True) for key, value in priors.items()}
        same_ids = pairs["same"].nonzero().flatten()
        cross_ids = (~pairs["same"].bool()).nonzero().flatten()
    ema = None if r5 is not None else copy.deepcopy(model).eval().requires_grad_(False)
    if start_contract_path is not None:
        if ema is not None:
            ema.load_state_dict(model.state_dict(), strict=True)
        del warm_contract
    disc_seed = (derive_seed(train_seed, "e_init_d") if paired_rng else
                 420343 if r5 is not None else train_seed + 303)
    if r6_zero_copy or paired_rng:
        with torch.random.fork_rng(devices=[torch.device(device).index or 0]):
            torch.manual_seed(disc_seed)
            torch.cuda.manual_seed_all(disc_seed)
            disc = (None if not gan_active else ProjectedMultiScaleD(
                seed=disc_seed, include_vgg=include_vgg_discriminator,
                include_cnx=include_cnx_discriminator).to(device))
    else:
        disc = (None if not gan_active
                else ProjectedMultiScaleD(seed=disc_seed, include_vgg=include_vgg_discriminator,
                                          include_cnx=include_cnx_discriminator).to(device))
    if r5 is not None and r5_init_from_weights is not None:
        init_sha = initialize_from_adopted(adopted_contract, r5_init_path, model, disc,
            seed=train_seed, recipe=r5, provenance=r5["provenance"],
            expected_sha256=r5_init_from_weights_sha256)
        r5_candidate_init_sha = init_sha
    elif r5 is not None and r5_init_path.is_file():
        init_check = torch.load(r5_init_path, map_location="cpu", weights_only=False)
        if not r6_zero_copy and state_sha256(init_check["g"], init_check.get("d") or {}) != init_check.get("state_sha256"):
            raise ValueError("E scratch step0 digest does not match its G/D tensors")
        model.load_state_dict(init_check["g"], strict=True)
        if disc is not None:
            if init_check.get("d") is None:
                raise ValueError("E Muon step0 is missing the shared discriminator tensors")
            # Architecture arms may drop a discriminator head; keep only the tensors this
            # discriminator actually owns so the shared step0 stays reusable.
            d_state = {k: v for k, v in init_check["d"].items() if k in disc.state_dict()}
            disc.load_state_dict(d_state, strict=True)
        del init_check
    if r6_zero_copy and r5["compile_mode"] == "model":
        model.forward = torch.compile(model.forward, dynamic=False)
    if r6_zero_copy:
        opt_g = torch.optim.AdamW(model.parameters(), lr=lr_g, betas=adam_betas,
                                  weight_decay=weight_decay, fused=fused_adamw)
    elif r5 is not None and r5["optimizer"] == "muon_adamw":
        from src.train.core.optim import build_r5_muon_optimizer
        if r5_muon_control_lr is None or not math.isfinite(r5_muon_scale) or r5_muon_scale <= 0:
            raise ValueError("R5 E Muon needs the E00 LR and a positive registered scale")
        control_recipe = r5_e_control_recipe(r5)
        muon_recipe = {**dict(r5), "muon_control_lr": float(r5_muon_control_lr),
                       "muon_control_arm": r5_muon_control_arm}
        opt_g, calibration = build_r5_muon_optimizer(
            model, core="E", control_arm=r5_muon_control_arm, init_sha256=r5_candidate_init_sha,
            control_lr=float(r5_muon_control_lr), candidate_recipe=muon_recipe,
            scale=r5_muon_scale, betas=tuple(r5["betas"]),
            weight_decay=float(r5["weight_decay"]), momentum=float(r5["muon_momentum"]),
            ns_steps=int(r5["muon_ns_steps"]),
            weight_decay_mode=str(r5["muon_weight_decay_mode"]))
        calibration["reference_recipe"] = control_recipe
        r5["muon_calibration"] = calibration
        r5["muon_control_arm"] = r5_muon_control_arm
        r5["muon_control_lr"] = float(r5_muon_control_lr)
        r5["muon_scale"] = float(r5_muon_scale)
        atomic_json(run_dir / "param_groups.json", calibration["parameter_groups"])
        atomic_json(run_dir / "recipe.json", r5)
    elif recipe is not None:
        if recipe["optimizer"] == "muon_adamw":
            raise ValueError("R4 E Muon requires its original measured calibration contract")
        from src.train.core.optim import build_optimizer
        opt_g = build_optimizer(
            model, kind=str(recipe["optimizer"]), lr=lr_g, betas=tuple(recipe["betas"]),
            weight_decay=float(recipe["weight_decay"]), muon_relative_lr=recipe.get("muon_relative_lr"),
            muon_mode=recipe["muon_mode"], muon_momentum=float(recipe["muon_momentum"]),
            muon_ns_steps=int(recipe["muon_ns_steps"]),
            muon_weight_decay=float(recipe["muon_weight_decay"]),
            muon_weight_decay_mode=str(recipe["muon_weight_decay_mode"]),
            parameter_group_multipliers=recipe.get("parameter_groups"))
    else:
        opt_g = torch.optim.AdamW(model.parameters(), lr=lr_g, betas=adam_betas,
                                  weight_decay=weight_decay, fused=fused_adamw)
    opt_d = None if disc is None else torch.optim.AdamW(
        disc.parameters(), lr=lr_d, betas=discriminator_betas,
        weight_decay=discriminator_weight_decay, fused=fused_adamw)
    gen = (generator(train_seed, "e_sample", device=device if r6_zero_copy else "cpu") if paired_rng else
           torch.Generator(device=device if r6_zero_copy else "cpu").manual_seed(train_seed + 33))
    r6_modes_pattern = MODE_PATTERN_2TIER.to(device) if r6_zero_copy else None
    init_sha = None
    r5_candidate_init_sha = None
    recipe_sha = None
    atomic_torch_save = capture_rng_state = restore_rng_state = sha256_file = None
    ema_shadows = None
    start_step = 0
    if r5 is not None:
        from src.train.core.checkpoint import (
            atomic_torch_save as _atomic_torch_save,
            capture_rng_state as _capture_rng_state,
            restore_rng_state as _restore_rng_state,
            sha256_file as _sha256_file,
        )
        atomic_torch_save, capture_rng_state = _atomic_torch_save, _capture_rng_state
        restore_rng_state, sha256_file = _restore_rng_state, _sha256_file
        recipe_sha = None if r6_zero_copy else r4_e_recipe_sha256(r5)
        if r6_zero_copy and r5["seed"] != train_seed:
            raise ValueError("R6 E manifest seed must match the trainer seed")
        if not r5_init_path.is_file() and r5["optimizer"] == "muon_adamw":
            raise FileNotFoundError("E Muon requires the existing E00 G/D random step0 artifact")
        if r5_init_path.is_file():
            initial = torch.load(r5_init_path, map_location="cpu", weights_only=False)
            if initial.get("step") != 0 or initial.get("seed") != train_seed:
                raise ValueError("E init artifact is not random step0")
            if not r6_zero_copy and initial.get("provenance", {}) != dict(r5["provenance"]):
                raise ValueError("R5 E shared step0 provenance mismatch")
            if set(initial["g"]) != set(model.state_dict()) or (disc is not None and not r6_zero_copy
                                                                  and set(initial["d"]) != set(disc.state_dict())):
                raise ValueError("R5 E shared step0 architecture mismatch")
            model.load_state_dict(initial["g"], strict=True)
            if disc is not None:
                if initial["d"] is None:
                    raise ValueError("E shared GAN init is missing discriminator weights")
                disc.load_state_dict(initial["d"], strict=True)
            if r6_zero_copy and initial["seed"] != train_seed:
                raise ValueError("R6 E shared G/D step0 seed mismatch")
            init_sha = None if r6_zero_copy else initial["state_sha256"]
            r5_candidate_init_sha = init_sha
            if not r6_zero_copy and state_sha256(model.state_dict(), disc.state_dict() if disc is not None else {}) != init_sha:
                raise ValueError("R5 E shared step0 state hash mismatch")
        elif not r5_init_path.is_file():
            init_sha = None if r6_zero_copy else state_sha256(model.state_dict(), disc.state_dict() if disc is not None else {})
            atomic_torch_save(r5_init_path, {"g": model.state_dict(), "d": disc.state_dict() if disc is not None else None,
                                              "seed": train_seed, "step": 0,
                                              **e_architecture_metadata(r5),
                                              **({} if r6_zero_copy else {"state_sha256": init_sha,
                                                                          "provenance": dict(r5["provenance"])})})
        r5_candidate_init_sha = init_sha
        if not r6_zero_copy:
            atomic_json(run_dir / "recipe.json", r5)
        ema_shadows = ([{"spec": dict(spec), "state": {key: value.detach().clone()
                         for key, value in model.state_dict().items()}} for spec in r5_ema_specs
                        if spec.get("name") != "fixed_994"] if not r7_online_only else [])
        base_ema_state = ({key: value.detach().clone() for key, value in model.state_dict().items()}
                          if not r7_online_only else None)
        r5_candidate_init_sha = init_sha
        resume_path = Path(r5_resume_from) if r5_resume_from else run_dir / "resume.pt"
        if resume_path.is_file() and smoke_steps == 0 and not r7_online_only:
            resume = torch.load(resume_path, map_location="cpu", weights_only=False)
            if ((not r6_zero_copy and resume.get("init_sha256") != init_sha) or resume.get("recipe") != r5
                    or (not r6_zero_copy and resume.get("recipe_sha256") != recipe_sha)
                    or resume.get("ema_specs") != list(r5_ema_specs)
                    or resume.get("pair_selection") != pair_manifest):
                raise ValueError("R5 E resume initialization/recipe/EMA/pair mismatch")
            model.load_state_dict(resume["model"], strict=True)
            if disc is not None: disc.load_state_dict(resume["disc"], strict=True)
            opt_g.load_state_dict(resume["opt_g"])
            if opt_d is not None: opt_d.load_state_dict(resume["opt_d"])
            ema_shadows = move_shadows(resume["ema_shadows"], device)
            expected = [spec for spec in r5_ema_specs if spec["name"] != "fixed_994"]
            if [item["spec"] for item in ema_shadows] != expected:
                raise ValueError("R5 E resume EMA shadow states do not match specifications")
            base_ema_state = {key: value.to(device) for key, value in resume["base_ema_state"].items()}
            start_step = validate_resume_step(resume["step"], updates)
            gen.set_state(resume["sampler_rng"])
            restore_rng_state(resume["rng_state"])
            if r6_zero_copy and "r6_rng" in resume:
                torch.cuda.set_rng_state(resume["r6_rng"], device)
        if r7_online_only and resume_interval_updates > 0 and (run_dir / "resume" / "manifest.json").is_file():
            resume, _ = load_full_resume(run_dir, r5_resume_slot)
            if (resume["core"] != "E" or resume["init_sha256"] != init_sha
                    or resume["recipe"] != r5 or resume["pair_selection"] != pair_manifest
                    or resume["run_seed"] != int(train_seed)):
                raise ValueError("E online resume initialization/recipe/teacher-pair mismatch")
            model.load_state_dict(resume["model"], strict=True)
            if disc is not None:
                disc.load_state_dict(resume["disc"], strict=True)
            opt_g.load_state_dict(resume["opt_g"])
            if opt_d is not None:
                opt_d.load_state_dict(resume["opt_d"])
            start_step = validate_resume_step(resume["step"], updates)
            gen.set_state(resume["sampler_generator"])
            restore_rng_state(resume["rng_state"])
        elif r7_online_only and resume_interval_updates > 0 and resume_path.is_file() and resume_path.stat().st_size:
            raise FileExistsError(f"online-only E run contains a legacy resume: {resume_path}")
    TailSWA = None
    if r5 is not None or recipe is not None:
        from src.train.core.checkpoint import (
            atomic_torch_save as _atomic_torch_save, capture_rng_state as _capture_rng_state,
            restore_rng_state as _restore_rng_state, sha256_file as _sha256_file,
        )
        atomic_torch_save, capture_rng_state = _atomic_torch_save, _capture_rng_state
        restore_rng_state, sha256_file = _restore_rng_state, _sha256_file
    trajectory = (OnlineTrajectory(run_dir, model, core="E", interval=r7_trajectory_interval,
                    metadata={"recipe": r5, "init_sha256": init_sha,
                              "posthoc_beta": float(r5["posthoc_beta"]),
                              **e_architecture_metadata(r5), "nodino": True, "params": num_params},
                    resume_step=start_step)
                  if r7_online_only and r7_trajectory_interval > 0 else None)
    if r5 is not None:
        recipe_sha = r4_e_recipe_sha256(r5)
    elif recipe is not None:
        from src.train.core.optim import TailSWA as _TailSWA
        TailSWA = _TailSWA
        init_sha = sha256_file(start_contract_path) if start_contract_path else None
        recipe_sha = r4_e_recipe_sha256(recipe)
    target_steps = smoke_steps if smoke_steps > 0 else updates
    r6_profile = R6ProfileWindow(device)
    tail_swa = (TailSWA(start_after=(target_steps // 2 if recipe["tail_start_after"] is None else int(recipe["tail_start_after"])), stride=int(recipe["tail_stride"]))
                if recipe is not None and r5 is None and bool(recipe["tail_swa"]) and smoke_steps == 0 else None)
    raw_gen = torch.Generator().manual_seed(train_seed + int(recipe["raw_seed"])) if r5 is None and recipe is not None else None
    raw_c64_all = raw_q32_all = None
    if recipe is not None and r5 is None and recipe["input_domain"] != "rec":
        raw_cache = torch.load(Path(recipe["raw_condition_cache"]), map_location="cpu", weights_only=False)
        cache_ids = list(raw_cache["ids"])
        if cache_ids != list(tr["ids"]):
            raise ValueError("raw condition cache train IDs/order do not match ccf_pool_cache train split")
        raw_c64_all = raw_cache["c64"].cpu()
        raw_q32_all = raw_cache["q32"].cpu()
        if len(raw_c64_all) != len(tr["ids"]) or len(raw_q32_all) != len(tr["ids"]):
            raise ValueError("raw condition cache row count mismatch")
        if raw_c64_all.shape[1:] != tr["c_64"].shape[1:] or raw_q32_all.shape[1:] != q32_tr.shape[1:]:
            raise ValueError("raw condition cache tensor shape mismatch")
        basis_bytes = stiefel["W_stiefel_cnx"].detach().cpu().float().contiguous().numpy().tobytes()
        basis_sha = hashlib.sha256(basis_bytes).hexdigest()
        if raw_cache.get("basis_sha256") != basis_sha:
            raise ValueError("raw condition cache fixed CNX/Stiefel basis hash mismatch")
        if not isinstance(raw_cache.get("preprocessing"), dict):
            raise ValueError("raw condition cache must declare preprocessing metadata")
    resume_source = r4_resume_from or resume_p
    if r5 is None and recipe is not None and resume_source.exists() and smoke_steps == 0:
        resume = torch.load(resume_source, map_location="cpu", weights_only=False)
        prior_recipe = dict(resume.get("recipe") or {})
        prior_sha = r4_e_recipe_sha256(prior_recipe)
        prior_recipe.setdefault("muon_mode", "relative_rms")
        prior_recipe.setdefault("muon_scale", 1.0)
        prior_recipe.setdefault("cosine_dose_match", False)
        if (resume.get("init_sha256") != init_sha or prior_recipe != recipe
                or resume.get("recipe_sha256") not in {recipe_sha, prior_sha}):
            raise ValueError("R4 E resume init/recipe hash mismatch")
        if resume.get("pair_selection") != pair_manifest:
            raise ValueError("R4 E resume teacher-pair selection/index hash mismatch")
        model.load_state_dict(resume.get("model", resume.get("online")), strict=True)
        ema.load_state_dict(resume["ema"], strict=True)
        opt_g.load_state_dict(resume["optimizer"])
        gen.set_state(resume["sampler_rng"])
        if raw_gen is not None and resume.get("raw_sampler_rng") is not None:
            raw_gen.set_state(resume["raw_sampler_rng"])
        if tail_swa is not None:
            if resume.get("tail_swa") is None:
                raise ValueError("R4 E resume is missing configured TailSWA state")
            tail_swa.load_state_dict(resume["tail_swa"])
        restore_rng_state(resume["rng_state"])
        start_step = int(resume["step"])
    elif r5 is None and recipe is None and resume_p.exists():
        raise ValueError("V35 E resume state exists; restart with a fresh run_name to preserve the declared initialization")

    if r5 is not None and start_step == 0:
        runtime_seed = derive_seed(train_seed, "e_global") % (2 ** 32) if paired_rng else 1043
        if r6_zero_copy:
            torch.manual_seed(runtime_seed)
            torch.cuda.manual_seed_all(runtime_seed)
        else:
            seed_all(runtime_seed)
    target_steps = smoke_steps if smoke_steps > 0 else updates
    t0 = time.monotonic()
    raw_pixel_rgb = None
    if recipe is not None and r5 is None and recipe["raw_pixel_target"]:
        pixel_cache = torch.load(Path(recipe["raw_pixel_cache"]), map_location="cpu", weights_only=False)
        if not torch.equal(pixel_cache["pair_src"].long(), pairs["src"].long()):
            raise ValueError("raw pixel target cache source pair IDs/order mismatch")
        if not torch.equal(pixel_cache["pair_tid"].long(), pairs["tid"].long()):
            raise ValueError("raw pixel target cache target-style IDs/order mismatch")
        raw_pixel_rgb = pixel_cache["rgb"]
        if len(raw_pixel_rgb) != len(pairs["src"]) or raw_pixel_rgb.ndim != 4 or raw_pixel_rgb.shape[1] != 3:
            raise ValueError("raw pixel target cache must be [pairs,3,H,W]")
        if raw_pixel_rgb.shape[-2:] != (512, 512):
            raise ValueError("raw pixel target cache must match the audited 512x512 RGB preprocessing")
        if not isinstance(pixel_cache.get("provenance"), dict):
            raise ValueError("raw pixel target cache must include source/target provenance metadata")

    def make_r4_batch(step_number: int, sampler, raw_sampler, stream: int) -> dict:
        ids, levels, codes = _sample_duel_batch(pairs, same_ids, cross_ids, step_number, eff_batch, pixel_micro, sampler)
        source_ids = pairs["src"][ids]
        source = tr["z"][source_ids].to(device).float()
        levels, codes = levels.to(device), codes.to(device)
        same = pairs["same"][ids].to(device)
        endpoint_a = pairs["hiC"][ids].to(device).float()
        endpoint_b = pairs["hiS"][ids].to(device).float()
        target = _compute_targets(source, endpoint_a, None, endpoint_b, levels, codes, "2tier")
        target = torch.where(same[:, None, None, None], source, target)
        c64, q32 = tr["c_64"][source_ids].to(device).float(), q32_tr[source_ids].to(device).float()
        if r5 is None and recipe is not None and recipe["input_domain"] != "rec":
            c64, q32, _ = blend_raw_conditions(c64, q32, raw_c64_all[source_ids].to(device).float(),
                                               raw_q32_all[source_ids].to(device).float(),
                                               domain=recipe["input_domain"], generator=raw_sampler)
        endpoint_gen = torch.Generator().manual_seed(train_seed + 17000 + stream * 1000000 + step_number)
        active, alpha, choices = r4_e_endpoint_selection(codes, levels, same, generator=endpoint_gen)
        noise_gen = torch.Generator(device=device).manual_seed(train_seed + 20000 + stream * 1000000 + step_number)
        batch = {"ids": ids, "source": source, "target": target, "levels": levels, "codes": codes,
                 "c64": c64, "q32": q32, "tid": pairs["tid"][ids].to(device), "same": same,
                 "endpoint_a": endpoint_a, "endpoint_b": endpoint_b,
                 "endpoint_active": active, "endpoint_alpha": alpha, "endpoint_choices": choices,
                 "noise": torch.randn(source.shape, device=device, dtype=source.dtype, generator=noise_gen)}
        if raw_pixel_rgb is not None:
            rgb = raw_pixel_rgb[ids].to(device)
            batch["raw_rgb_target"] = rgb.float().div(255.0) if rgb.dtype == torch.uint8 else rgb.float()
        return batch

    def r4_projection(step_number: int, stream: int):
        projection_gen = torch.Generator(device=device).manual_seed(train_seed + 7000 + stream * 1000000 + step_number)
        return tuple(torch.linalg.qr(torch.randn(channels, 64, device=device, generator=projection_gen),
                                     mode="reduced").Q for channels in (64, 128, 256))

    def save_resume(step_number: int) -> None:
        if r5 is not None and r7_online_only and resume_interval_updates > 0:
            return save_full_resume(run_dir, {
                "core": "E", "step": int(step_number), "init_sha256": init_sha,
                "run_seed": int(train_seed), "request_seed": int(r5["seed"]),
                "recipe": r5, "pair_selection": pair_manifest,
                "schedule": {"lr_g": lr_g, "lr_d": lr_d, "warmup_steps": warmup_steps,
                             "updates": updates},
                "model": model.state_dict(), "disc": disc.state_dict() if disc is not None else None,
                "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict() if opt_d is not None else None,
                "sampler_generator": gen.get_state(), "rng_state": capture_rng_state(),
            })
        if r5 is not None and not r7_online_only:
            if r6_zero_copy and r5_should_stop is not None and r5_should_stop():
                raise InterruptedError("E execution deadline reached before checkpoint serialization")
            atomic_torch_save(run_dir / "resume.pt", resume_payload(
                model=model, disc=disc, opt_g=opt_g, opt_d=opt_d, ema_shadows=ema_shadows,
                base_ema_state=base_ema_state, ema_specs=r5_ema_specs, step=step_number,
                init_sha=init_sha, recipe_sha=recipe_sha, recipe=r5, pair_manifest=pair_manifest,
                sampler=gen, zero_copy=r6_zero_copy, device=device))
            return
        atomic_torch_save(resume_p, {
            "model": model.state_dict(), "ema": ema.state_dict(), "optimizer": opt_g.state_dict(),
            "step": step_number, "init_sha256": init_sha, "recipe_sha256": recipe_sha,
            "sampler_rng": gen.get_state(), "rng_state": capture_rng_state(),
            "raw_sampler_rng": raw_gen.get_state() if raw_gen is not None else None,
            "recipe": recipe, "pair_selection": pair_manifest,
            "tail_swa": tail_swa.state_dict() if tail_swa is not None else None,
        })

    if r4_calibration_only and recipe is not None:
        from src.train.core.optim import calibrate_muon_relative_lr
        def calibration_batches(stream):
            sampler = torch.Generator().manual_seed(train_seed + (71117 if stream == "burn" else 81117))
            raw_sampler = torch.Generator().manual_seed(train_seed + (71118 if stream == "burn" else 81118))
            return ((i, make_r4_batch(i, sampler, raw_sampler, 3))
                    for i in range(1, max(20, int(recipe["burn_steps"])) + 1))
        def calibration_backward(shadow, optimizer, payload):
            if r4_should_stop is not None and r4_should_stop():
                raise InterruptedError("E deadline reached during calibration")
            i, batch = payload
            metrics = _r4_e_backward(model=shadow, critic=critic, batch=batch, raw_stats=raw_stats,
                                     priors=priors, recipe=recipe, projection=r4_projection(i, 3))
            return metrics["latent"] + metrics["pixel"]
        calibration = calibrate_muon_relative_lr(
            model, batch_factory=calibration_batches, backward_step=calibration_backward, lr=lr_g,
            betas=tuple(recipe["betas"]), weight_decay=float(recipe["weight_decay"]),
            burn_steps=int(recipe["burn_steps"]), steps=20, grad_clip_norm=None,
            parameter_group_multipliers=recipe["parameter_groups"])
        calibration.update({"recipe": recipe, "init_sha256": init_sha, "full_objective": True})
        if r4_calibration_path is None:
            raise ValueError("calibration-only requires an explicit artifact path")
        atomic_torch_save(r4_calibration_path.with_suffix(".pt"), calibration)
        r4_calibration_path.write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")
        return calibration

    if r4_adv_weight != 0.0:
        raise NotImplementedError("R4 E GAN requires a restored same-run discriminator checkpoint")
    if recipe is not None and r4_enable_burn_in and int(recipe["burn_steps"]) > 0 and start_step == 0:
        from src.train.core.optim import zero_lr_moments_burn_in

        burn_gen = torch.Generator().manual_seed(train_seed + 8117)

        burn_raw_gen = torch.Generator().manual_seed(train_seed + 18117)

        def burn_batches():
            for batch_i in range(1, int(recipe["burn_steps"]) + 1):
                yield batch_i, make_r4_batch(batch_i, burn_gen, burn_raw_gen, 1)

        def burn_backward(payload):
            if r4_should_stop is not None and r4_should_stop():
                raise InterruptedError("E deadline reached during burn-in")
            batch_number, batch = payload
            opt_g.zero_grad(set_to_none=True)
            metrics = _r4_e_backward(model=model, critic=critic, batch=batch, raw_stats=raw_stats,
                                     priors=priors, recipe=recipe, projection=r4_projection(batch_number, 1))
            return metrics["latent"] + metrics["pixel"]

        zero_lr_moments_burn_in(model, opt_g, burn_batches(), burn_backward, steps=int(recipe["burn_steps"]))

    dose_multiplier = 1.0
    if recipe is not None and recipe["schedule"] == "cosine" and recipe["cosine_dose_match"]:
        from src.train.core.optim import matched_cosine_peak
        dose_multiplier = matched_cosine_peak(lr_g, int(recipe["schedule_steps"]),
            int(recipe["warmup_steps"]), float(recipe["schedule_end_ratio"])) / lr_g
    for step in range(start_step + 1, target_steps + 1):
        r6_profile.maybe_start(step)
        if not smoke_steps and r5_should_stop is not None and r5_should_stop():
            save_resume(step - 1)
            raise InterruptedError(f"E deadline reached before update {step}; resume is saved")
        if recipe is not None and r5 is None:
            from src.train.core.optim import schedule_multiplier
            lr_mult = schedule_multiplier(step, warmup_steps=int(recipe["warmup_steps"]),
                schedule=recipe["schedule"], schedule_steps=int(recipe["schedule_steps"]),
                end_ratio=float(recipe["schedule_end_ratio"]))
            lr_mult *= dose_multiplier
        elif r4_warmstart_ckpt is not None:
            lr_mult = min(1.0, step / 50.0)
        elif step <= warmup_steps:
            lr_mult = step / max(1, warmup_steps)
        else:
            frac = float(step - warmup_steps) / float(max(1, updates - warmup_steps))
            lr_mult = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for pg in opt_g.param_groups:
            pg["lr"] = lr_g * lr_mult
        if r5 is not None and r5["optimizer"] == "muon_adamw":
            from src.train.core.optim import set_lr_multiplier
            set_lr_multiplier(opt_g, lr_mult * lr_g / float(r5_muon_control_lr))
        if opt_d is not None:
            for pg in opt_d.param_groups:
                pg["lr"] = lr_d * lr_mult

        if recipe is not None and r5 is None:
            from src.train.core.optim import set_lr_multiplier, update_ema
            set_lr_multiplier(opt_g, lr_mult)
            batch = make_r4_batch(step, gen, raw_gen, 2)
            r4_metrics = _r4_e_backward(model=model, critic=critic, batch=batch, raw_stats=raw_stats,
                                        priors=priors, recipe=recipe, projection=r4_projection(step, 2))
            opt_g.step()
            update_ema(ema, model, float(recipe["ema_decay"]))
            if tail_swa is not None:
                tail_swa.update(model, step)
            if step == 1 or step % 100 == 0 or step == target_steps:
                dt = (time.monotonic() - t0) / step
                print(f"[{arm_name}] {step:4d}/{target_steps} lat={float(r4_metrics['latent']):.4f} "
                      f"pix={float(r4_metrics['pixel']):.4f} gn={float(r4_metrics['grad_norm']):.2f} "
                      f"cap={float(r4_metrics['cap_scale']):.3f} ({dt:.3f}s/st)", flush=True)
            if smoke_steps == 0 and step % max(1, int(r4_checkpoint_interval)) == 0 and step < target_steps:
                save_resume(step)
            if smoke_steps == 0 and r4_should_stop is not None and bool(r4_should_stop()):
                save_resume(step)
                raise InterruptedError(f"R4 E stop requested after durable update {step}")
            continue

        if paired_rng:
            gen = generator(train_seed, "e_sample", step, device=device if r6_zero_copy else "cpu")
            noise_gen = generator(train_seed, "e_noise", step, device=device)
        if r6_zero_copy:
            all_idx, all_l, all_tc = _sample_r6_duel_batch(
                pairs, same_ids, cross_ids, step, eff_batch, pixel_micro, gen, r6_modes_pattern)
            proj = ()
        else:
            sampling = ("stratified" if r5 is not None and r5["pixel_sampling"] == "stratified"
                        else "random")
            all_idx, all_l, all_tc = _sample_duel_batch(pairs, same_ids, cross_ids, step, eff_batch,
                pixel_micro, gen, pixel_sampling=sampling)
            pg_s = (generator(train_seed, "e_projection", step, device=device) if paired_rng else
                    torch.Generator(device=device).manual_seed(train_seed + 7000 + step))
            proj = tuple(torch.linalg.qr(torch.randn(c, 64, device=device, generator=pg_s), mode="reduced").Q
                         for c in (64, 128, 256))

        opt_g.zero_grad(set_to_none=True)
        tot_lat = torch.zeros((), device=device)
        tot_pix = torch.zeros((), device=device)
        tot_adv = torch.zeros((), device=device)
        cached_real_rgb = cached_fake_rgb = cached_tid = cached_ramp = None
        r4_aux_loss = None

        for st in range(0, eff_batch, micro):
            stop = min(eff_batch, st + micro)
            bi = all_idx[st:stop]
            b_l = all_l[st:stop] if r6_zero_copy else all_l[st:stop].to(device)
            b_tc = all_tc[st:stop] if r6_zero_copy else all_tc[st:stop].to(device)
            si = pairs["src"][bi]
            zs = tr["z"][si].float() if r6_zero_copy else tr["z"][si].to(device).float()
            c64b = tr["c_64"][si].float() if r6_zero_copy else tr["c_64"][si].to(device).float()
            q32b = q32_tr[si].float() if r6_zero_copy else q32_tr[si].to(device).float()
            if r6_zero_copy and channels_last:
                zs = zs.contiguous(memory_format=torch.channels_last)
                c64b = c64b.contiguous(memory_format=torch.channels_last)
                q32b = q32b.contiguous(memory_format=torch.channels_last)
            tidb = pairs["tid"][bi] if r6_zero_copy else pairs["tid"][bi].to(device)
            same_m = pairs["same"][bi] if r6_zero_copy else pairs["same"][bi].to(device)
            hi_c = pairs["hiC"][bi].float() if r6_zero_copy else pairs["hiC"][bi].to(device).float()
            hi_s = pairs["hiS"][bi].float() if r6_zero_copy else pairs["hiS"][bi].to(device).float()
            tgt = _compute_targets(zs, hi_c, None, hi_s, b_l, b_tc, "2tier")
            tgt = torch.where(same_m[:, None, None, None], zs, tgt)

            with torch.autocast("cuda", dtype=autocast_dtype, enabled=str(device).startswith("cuda") and compute_dtype == "bf16"):
                noise = (torch.randn(zs.shape, device=device, dtype=zs.dtype, generator=noise_gen)
                         if paired_rng else torch.randn_like(zs))
                pred = model(zs, c64b, q32b, tidb, b_l, raw_stats, priors, noise=noise)
            if r5 is not None or recipe is None:
                l_lat = _latent_loss_ecore(pred, tgt, b_l, same_m)
            else:
                l_lat = _latent_loss_ecore_r4(pred, tgt, b_l, same_m, recipe["mid_loss_type"],
                                             {"endpoint_a": pairs["hiC"][bi].to(device).float(),
                                              "endpoint_b": pairs["hiS"][bi].to(device).float(),
                                              "endpoint_alpha": ((b_l.float() - 0.45) / 0.55).clamp(0, 1),
                                              "endpoint_active": (b_tc == 3) & (~same_m) &
                                                                (b_l > 0.45) & (b_l < 1.0)},
                                             recipe["haar_target"])
            if r6_zero_copy and not disable_lcn:
                cross = (~same_m).float() * (b_l > 0.15).float()
                lcn = latent_lcn_cost(pred, zs, luma_projection["w"], luma_projection["b"])
                l_lat = l_lat + 1.8 * (cross * lcn).mean()
            w_slice = (stop - st) / float(eff_batch)

            if st == 0 and rgb_objective:
                sl_p = slice(0, pixel_micro)
                sw = torch.where(b_l[sl_p] > 0.6, torch.full_like(b_l[sl_p], 1.8), torch.ones_like(b_l[sl_p]))
                bary_kwargs = {}
                if r5 is None and r4_style_target == "endpoint_barycenter":
                    mid = (b_tc[sl_p] == 3) & (~same_m[sl_p]) & (b_l[sl_p] > 0.45) & (b_l[sl_p] < 1.0)
                    alpha = ((b_l[sl_p] - 0.45) / 0.55).clamp(0.0, 1.0) * mid.float()
                    endpoint_a = pairs["hiC"][bi[sl_p]].to(device).float()
                    endpoint_b = pairs["hiS"][bi[sl_p]].to(device).float()
                    bary_kwargs = {"r4_endpoint_a": endpoint_a, "r4_endpoint_b": endpoint_b, "r4_alpha": alpha}
                l_pix, rgb_p, rgb_r, _ = critic.compute_pixel_and_struct(
                    pred[sl_p], tgt[sl_p], zs[sl_p], same_m[sl_p], b_l[sl_p], proj,
                    sample_weights=sw, w_gss=1.6, w_lcn=0.0 if r6_zero_copy else 1.8,
                    return_real_rgb=gan_active,
                    style_scale=float(r5["style_scale"]) if r5 is not None else 1.0,
                    disable_patch_swd=bool(r5["disable_patch_swd"]) if r5 is not None else False, **bary_kwargs,
                )
                ramp = ((b_l[sl_p] - 0.35) / 0.40).clamp(0.0, 1.0) * (~same_m[sl_p]).float()
                adv_w = _adversarial_weight_at_step(
                    step, enabled=gan_active, weight=adversarial_weight,
                    start=adversarial_start, ramp=adversarial_ramp,
                    override=r4_adv_weight if r4_warmstart_ckpt is not None else None,
                )
                if adv_w > 0.0:
                    for p in disc.parameters():
                        p.requires_grad_(False)
                    d_fake = disc(critic.extract_d_feats(rgb_p), tidb[sl_p])
                    for p in disc.parameters():
                        p.requires_grad_(True)
                    l_adv = -(ramp * d_fake).mean()
                    tot_adv = l_adv.detach()
                else:
                    l_adv = torch.zeros((), device=device)
                if r5 is None and r4_pixel_cap_ratio > 0.0:
                    (w_slice * l_lat).backward(retain_graph=True)
                    r4_aux_loss = pixel_weight * l_pix + adv_w * l_adv
                else:
                    (w_slice * l_lat + pixel_weight * l_pix + adv_w * l_adv).backward()
                tot_pix = (pixel_weight * l_pix).detach()
                if gan_active:
                    cached_real_rgb, cached_fake_rgb = rgb_r.detach(), rgb_p.detach()
                    cached_tid, cached_ramp = tidb[sl_p].detach(), ramp.detach()
            else:
                (w_slice * l_lat).backward()
            tot_lat += (w_slice * l_lat).detach()

        if r4_aux_loss is not None:
            from src.train.core.objectives import cap_auxiliary_gradients
            params = [p for p in model.parameters() if p.requires_grad]
            main_grads = [p.grad.detach().clone() if p.grad is not None else None for p in params]
            for p in params:
                p.grad = None
            r4_aux_loss.backward()
            aux_grads = [p.grad.detach().clone() if p.grad is not None else None for p in params]
            merged, cap_scale = cap_auxiliary_gradients(main_grads, aux_grads, r4_pixel_cap_ratio)
            for p, grad in zip(params, merged):
                p.grad = grad
            r4_cap_scale = float(cap_scale.detach().cpu())
        else:
            r4_cap_scale = 1.0

        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=False)
        if r5 is not None and r5["optimizer"] == "muon_adamw":
            from src.train.core.optim import set_lr_multiplier
            set_lr_multiplier(opt_g, lr_mult * lr_g / float(r5_muon_control_lr))
        opt_g.step()
        if r5 is None:
            from src.train.core.optim import update_ema
            update_ema(ema, model, ema_decay)

        if opt_d is not None:
            opt_d.zero_grad(set_to_none=True)
        d_val = 0.0
        if r6_zero_copy and opt_d is not None and cached_ramp is not None:
            for parameter in model.parameters():
                parameter.grad = None
            d_real = disc(critic.extract_d_feats(cached_real_rgb), cached_tid)
            d_fk = disc(critic.extract_d_feats(cached_fake_rgb), cached_tid)
            l_d = (cached_ramp * (F.relu(1.0 - d_real) + F.relu(1.0 + d_fk))).mean()
            l_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), discriminator_grad_clip, error_if_nonfinite=False)
            opt_d.step()
            d_val = l_d.detach()
        elif opt_d is not None and cached_ramp is not None and float(cached_ramp.sum().item()) > 0.0:
            d_real = disc(critic.extract_d_feats(cached_real_rgb), cached_tid)
            d_fk = disc(critic.extract_d_feats(cached_fake_rgb), cached_tid)
            l_d = (cached_ramp * (F.relu(1.0 - d_real) + F.relu(1.0 + d_fk))).mean()
            l_d.backward()
            for parameter in model.parameters():
                parameter.grad = None
            torch.nn.utils.clip_grad_norm_(disc.parameters(), discriminator_grad_clip)
            opt_d.step()
            d_val = l_d.detach()

        if r5 is not None and not r7_online_only:
            with torch.no_grad():
                # The original fixed_994 track is the base shadow, kept once.
                update_shadow(base_ema_state, model, float(r5["ema_decay"]))
                for item in ema_shadows:
                    spec, state = item["spec"], item["state"]
                    beta = (float(spec["beta"]) if spec["kind"] == "fixed"
                            else min(float(spec["beta"]), max(0.0, 1.0 - 2.0 / step)))
                    update_shadow(state, model, beta)
        if trajectory is not None:
            trajectory.save(model, step)
        if r5 is not None and not r7_online_only and not r6_zero_copy and smoke_steps == 0 and step in ({2000, 2800, updates} if updates >= 4000 else {1400, 2000, updates}):
            atomic_torch_save(run_dir / f"milestone_{step:05d}_fixed994.pt", {
                "ema": {key: value.detach().cpu() for key, value in base_ema_state.items()},
                "raw_stats": raw_stats.detach().cpu(),
                "priors": {key: value.detach().cpu() for key, value in priors.items()},
                "step": step, "params": num_params, **e_architecture_metadata(r5), "nodino": True,
                "weight_type": "fixed_994", **({} if r6_zero_copy else {"init_sha256": init_sha}),
                "recipe": r5})
        if not r6_zero_copy and (step == 1 or step % 400 == 0 or step == target_steps):
            dt = (time.monotonic() - t0) / max(1, step - start_step)
            print(f"[{arm_name}] {step:4d}/{target_steps} lat={float(tot_lat):.4f} pix={float(tot_pix):.4f} adv={float(tot_adv):.3f} D={float(d_val):.3f} gn={float(gn):.2f} ({dt:.3f}s/st)", flush=True)
        if paired_rng and (step == 1 or step % 400 == 0 or step == target_steps):
            record_e_rng_trace(run_dir, train_seed, step, all_idx, all_l, all_tc, noise)
        if r7_online_only and step % 100 == 0:
            atomic_json(run_dir / "train_progress.json", {
                "arm": arm_name, "step": step, "updates": target_steps,
                "elapsed_sec": time.monotonic() - t0,
                "seconds_per_update": (time.monotonic() - t0) / max(1, step - start_step),
                "peak_memory_gb": torch.cuda.max_memory_allocated(device) / 1024**3,
                "status": "RUNNING"})
        r6_profile.step()
        stop_requested = bool((r5_should_stop is not None and r5_should_stop()) or
                              (r4_should_stop is not None and r4_should_stop()))
        if r6_zero_copy and smoke_steps == 0 and (step % r5_checkpoint_interval == 0 or stop_requested):
            torch.cuda.synchronize(device)
            save_resume(step)
        elif r5 is not None and not r7_online_only and smoke_steps == 0 and (step % r5_checkpoint_interval == 0 or stop_requested):
            save_resume(step)
        elif r5 is None and smoke_steps == 0 and ((step % r4_checkpoint_interval == 0 and step < target_steps) or stop_requested):
            save_resume(step)
        if r7_online_only and resume_interval_updates > 0 and smoke_steps == 0 and (step % resume_interval_updates == 0 or stop_requested):
            save_resume(step)
            atomic_json(run_dir / "train_progress.json", {"arm": arm_name, "step": step,
                        "updates": target_steps, "status": "STOP_REQUESTED" if stop_requested else "RUNNING"})
        if stop_requested and smoke_steps == 0:
            if r7_online_only and resume_interval_updates == 0:
                raise InterruptedError(f"E interrupted after update {step}; no full resume is configured")
            if r5 is None and step % r4_checkpoint_interval != 0:
                save_resume(step)
            raise InterruptedError(f"E interrupted after update {step}; resume is saved")

    if r5_should_stop is not None and r5_should_stop() and not smoke_steps and not r7_online_only:
        raise InterruptedError("E execution deadline reached before final checkpoint")
    vram_gb = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
               if str(device).startswith("cuda") else 0.0)
    elapsed_min = round((time.monotonic() - t0) / 60.0, 2)
    if r5 is not None and smoke_steps > 0:
        verified_resume_path = save_smoke_resume(
            run_dir, core="E", step=target_steps, init_sha=init_sha, run_seed=train_seed,
            request_seed=r5["seed"], recipe=r5, pair_manifest=pair_manifest,
            updates=updates, lr_g=lr_g, lr_d=lr_d, warmup_steps=warmup_steps,
            model=model, disc=disc, opt_g=opt_g, opt_d=opt_d, sampler=gen,
            rng_state=capture_rng_state)
        del model, opt_g, opt_d, disc, ema
        gc.collect()
        torch.cuda.empty_cache()
        return {"arm": arm_name, "updates": target_steps,
                **({} if r6_zero_copy else {"init_sha256": init_sha}),
                "train_min": elapsed_min, "peak_vram_gb": round(vram_gb, 3),
                "resume": str(verified_resume_path), "resume_sha256": hash_file(verified_resume_path),
                "status": "SMOKE"}
    if r5 is not None and r7_online_only and smoke_steps == 0:
        final_resume = save_resume(target_steps) if resume_interval_updates > 0 else None
        if trajectory is not None:
            trajectory.save(model, target_steps, force=True)
        state = cpu_snapshot(model.state_dict())
        atomic_torch_save(run_dir / "online.pt", {"ema": state, "raw_stats": cpu_snapshot(raw_stats),
            "priors": cpu_snapshot(priors), "step": target_steps, "params": num_params,
            **e_architecture_metadata(r5), "nodino": True, "weight_type": "online",
            "init_sha256": init_sha, "recipe": r5})
        del model, opt_g, opt_d, disc, ema
        gc.collect(); torch.cuda.empty_cache()
        return {"arm": arm_name, "updates": target_steps, "ckpt": str(run_dir / "online.pt"),
                "weight_type": "online", "status": "TRAINED",
                **({"resume": str(final_resume)} if final_resume else {}),
                "train_min": elapsed_min,
                "peak_vram_gb": round(vram_gb, 3)}
    if r5 is not None and not r7_online_only and smoke_steps == 0:
        atomic_torch_save(run_dir / "resume_final.pt", resume_payload(
            model=model, disc=disc, opt_g=opt_g, opt_d=opt_d, ema_shadows=ema_shadows,
            base_ema_state=base_ema_state, ema_specs=r5_ema_specs, step=target_steps,
            init_sha=init_sha, recipe_sha=recipe_sha, recipe=r5, pair_manifest=pair_manifest,
            sampler=gen, zero_copy=r6_zero_copy, device=device))
        if not r6_zero_copy:
            recipe_sha = r4_e_recipe_sha256(r5)
            atomic_json(run_dir / "recipe.json", r5)
            atomic_json(run_dir / "muon_manifest.json", {
                "optimizer": r5["optimizer"], "disable_patch_swd": r5["disable_patch_swd"],
                "disable_moment_matching": r5["disable_moment_matching"],
                "include_vgg_discriminator": r5["include_vgg_discriminator"],
                "control_arm": r5["muon_control_arm"],
                "control_lr": r5["muon_control_lr"], "scale": r5["muon_scale"],
                "parameter_groups": muon_parameter_manifest(model) if r5["optimizer"] == "muon_adamw" else None})
        ema_names = save_weights(run_dir, model=model, base_ema_state=base_ema_state,
            ema_shadows=ema_shadows, names=r5["ema_weights"], raw_stats=raw_stats, priors=priors,
            step=target_steps, params=num_params, init_sha=init_sha, recipe=r5, zero_copy=r6_zero_copy)
        del model, opt_g, opt_d, disc, ema
        gc.collect(); torch.cuda.empty_cache()
        return {"arm": arm_name, "updates": target_steps,
                **({} if r6_zero_copy else {"init_sha256": init_sha}),
                "train_min": elapsed_min, "peak_vram_gb": round(vram_gb, 3),
                "ema_weights": ema_names,
                "resume": str(run_dir / "resume_final.pt"), "status": "TRAINED"}
    if r5 is not None:
        del model, opt_g, opt_d, disc, ema
        gc.collect()
        torch.cuda.empty_cache()
        return {"arm": arm_name, "updates": target_steps,
                "init_sha256": init_sha, "status": "SMOKE"}
    zs_t = tr["z"][:2].to(device).float()
    with torch.no_grad():
        id_out = ema(zs_t, tr["c_64"][:2].to(device).float(), q32_tr[:2].to(device).float(),
                     torch.tensor([0, 4], device=device), torch.zeros(2, device=device), raw_stats, priors, noise=torch.randn_like(zs_t))
    id_err = float((id_out - zs_t).abs().max().item())

    r4_final = {}
    if recipe is not None and r5 is None and smoke_steps == 0:
        from src.train.core.optim import clone_model_state
        ema_state = clone_model_state(ema)
        online_state = clone_model_state(model)
        full_state_path = run_dir / f"{arm_name}_full_state.pt"
        atomic_torch_save(full_state_path, {
            "online": online_state, "ema": ema_state, "optimizer": opt_g.state_dict(),
            "step": target_steps, "sampler_rng": gen.get_state(),
            "rng_state": capture_rng_state(),
            "raw_sampler_rng": raw_gen.get_state() if raw_gen is not None else None,
            "init_sha256": init_sha, "recipe_sha256": recipe_sha, "recipe": recipe,
            "pair_selection": pair_manifest,
            "tail_swa": tail_swa.state_dict() if tail_swa is not None else None,
            "raw_stats": raw_stats.detach().cpu(),
            "priors": {key: value.detach().cpu() for key, value in priors.items()}, "arch": "unet",
        })
        atomic_save({"ema": ema_state, "raw_stats": raw_stats.detach().cpu(),
                             "priors": {key: value.detach().cpu() for key, value in priors.items()},
                             "step": target_steps, "params": num_params, "arch": "unet", "nodino": True,
                             "r4_recipe": recipe, "r4_recipe_sha256": recipe_sha,
                             "pair_selection": pair_manifest}, ckpt_p)
        online_path = run_dir / f"{arm_name}_online.pt"
        atomic_save({"ema": online_state, "raw_stats": raw_stats.detach().cpu(),
                     "priors": {key: value.detach().cpu() for key, value in priors.items()},
                     "step": target_steps, "params": num_params, "arch": "unet", "nodino": True,
                     "r4_recipe": recipe, "r4_recipe_sha256": recipe_sha,
                     "pair_selection": pair_manifest, "weight_type": "online"}, online_path)
        r4_final = {"online_ckpt": str(full_state_path), "final_resume": str(full_state_path),
                    "online_weight_ckpt": str(online_path),
                    "tail_swa_count": tail_swa.count if tail_swa else 0}
        r4_final["pair_selection"] = pair_manifest
        if tail_swa is not None and tail_swa.count:
            tail_state = tail_swa.averaged_state(model)
            tail_path = run_dir / f"{arm_name}_tail_swa.pt"
            atomic_save({"ema": tail_state, "raw_stats": raw_stats.detach().cpu(),
                                   "priors": {key: value.detach().cpu() for key, value in priors.items()},
                                   "step": target_steps, "params": num_params, "arch": "unet", "nodino": True,
                                   "r4_recipe": recipe, "r4_recipe_sha256": recipe_sha,
                                   "pair_selection": pair_manifest,
                                   "tail_swa": tail_swa.state_dict()}, tail_path)
            r4_final["tail_swa_ckpt"] = str(tail_path)

    if smoke_steps == 0:
        del critic, disc, model, opt_g, opt_d
    gc.collect()
    torch.cuda.empty_cache()

    if smoke_steps > 0:
        del ema
        torch.cuda.empty_cache()
        return {"arm": arm_name, "params": num_params, "peak_vram_gb": round(vram_gb, 3), "elapsed_min": elapsed_min, "lambda_zero_max_abs": id_err}

    if adapt_dataset:
        q32_750, test_struct = None, None
    else:
        q32_750 = load_r5_test750_q32(canonical_assets=bool(r5 and r5["canonical_assets"])) if recipe is not None else None
        test_struct = load_training_cache("runs/v18/cache/test750_struct_cache.pt")
    if r5 is None and recipe is None:
        atomic_save({"ema": {key: value.detach().cpu() for key, value in ema.state_dict().items()},
                     "raw_stats": raw_stats.cpu(), "priors": {k: v.cpu() for k, v in priors.items()},
                     "step": target_steps, "params": num_params, "arch": "unet", "nodino": True}, ckpt_p)
    levels = (evaluate_ecore_nodino(ema, raw_stats, priors, test_struct, q32_750, tag=arm_name,
                                    levels=tuple(r4_eval_levels) if recipe is not None else (0.40, 0.60, 0.75, 1.00),
                                    device=device, output_root=output_root)
              if r4_evaluate and test_struct is not None else {})
    rep = {
        "updated_utc": utc(),
        "arm": arm_name,
        "params": num_params,
        "train_min": elapsed_min,
        "peak_vram_gb": round(vram_gb, 3),
        "lambda_zero_max_abs": id_err,
        "ckpt": str(ckpt_p),
        "levels": levels,
        "pair_selection": pair_manifest,
        **r4_final,
    }
    save_json(rep_p, rep)
    if resume_p.exists():
        resume_p.unlink()
    print(f"[{arm_name} DONE] train={elapsed_min}m vram={vram_gb:.2f}GB -> {rep_p}", flush=True)
    del ema
    gc.collect()
    torch.cuda.empty_cache()
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Zero-DINO E-Core (11.5M UnifiedHybridUNet)")
    ap.add_argument("--updates", type=int, default=2800)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    train_ecore_nodino(updates=args.updates, smoke_steps=(6 if args.smoke else 0), device=args.device)


if __name__ == "__main__":
    main()
