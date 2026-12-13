"""Shared V34 training, continuous style-instance cache, diversity probe, and evaluation helpers.

Maintains 100% Zero-DINO AST hygiene during training and inference.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from src.train.core.checkpoint import atomic_json, atomic_torch_save, capture_rng_state, restore_rng_state, sha256_file
from src.train.trajectory import (
    OnlineTrajectory, cpu_snapshot,
    load_resume as load_full_resume, save_resume as save_full_resume,
)
from src.train.core.support.r5_state import (
    restore_fixed_ema, state_sha256, update_shadow, validate_ema_specs,
    validate_explicit_resume, validate_resume_step,
)
from src.train.core.support.paired_rng import derive_seed, generator as paired_generator
from src.train.core.support.paired_p_sampling import (
    p_step_generators, paired_y16_augmentation, paired_p_indices, record_p_rng_trace,
)
from src.train.core.support.architecture import load_source32_cache, load_p_inherited_init
from src.train.core.optim import (
    TailSWA,
    build_optimizer,
    build_r5_muon_optimizer,
    calibrate_muon_relative_lr,
    muon_parameter_manifest,
    clone_model_state,
    matched_cosine_peak,
    schedule_multiplier,
    set_lr_multiplier,
    split_muon_and_adamw,
    zero_lr_moments_burn_in,
)
from src.train.core.training.p_step import (
    run_pcore_train_step, sample_analytic_bridge_segment,
)
from src.train.profile import R6ProfileWindow
from src.train.core.inference.p_model import build_pcore_v34
from src.train.core.inference.p_style import build_or_load_style_instances
from exp.v20.slf_flow import coarse_y16_lcn, project_latent_y16_lcn
from exp.v27_single.bare_q32 import load_cache
from exp.v28_unified.student_models import build_student_model
from exp.v29_biglittle import POOL_C_PATH, atomic_save
from exp.v32_nodino.build_cnx_assets import build_or_load_cnx_assets
from src.train.core.assets import load_adapt_cnx_training_assets, load_r5_cnx_training_assets, load_cache as load_training_cache
from exp.v33_semantic_control.assets import build_or_load_q64_hi32_cache, build_or_load_s2_pert_cache
from exp.v34_frontier import SEED_V34, V32_ECORE_CKPT
from exp.v34_frontier.stage_a_startpoint import build_or_load_analytic_priors, reconstruct_analytic_draft
from src.train.core.p_conditions import (
    load_pool_conditions, load_synthetic_q32,
)
from src.train.core.support.pcore_helpers import (
    _HighTEndpointSWDCritic,
    _blur_or_drop_y16,
    _build_style_counts,
    r5_cold_start_muon_calibration,
)
from src.utils.runtime import sanitize_cuda_env, seed_all, vram_total_gb




def _train_pcore_v34_impl(
    arm_name: str,
    run_dir: Path,
    *,
    base_dim: int = 144,
    cond_dim: int = 320,
    style_mode: str = "k8",      # "k8" | "inst_417" | "inst_1101"
    use_adapter: bool = False,   # True => SemanticControlAdapter (V33 S2)
    analytic_mode: str = "A0",   # "A0" | "A1" | "A2" | "A3" (optional target blend on E-Core / analytic start)
    updates: int = 3500,
    lr: float = 3.0e-4,
    batch_size: int = 128,
    micro_batch: int | None = None,
    p_betas: tuple[float, float] = (0.9, 0.99),
    p_weight_decay: float = 1.0e-4,
    p_ema_decay: float = 0.996,
    p_warmup_steps: int = 200,
    p_min_lr: float = 2.0e-5,
    p_grad_clip: float = 1.0,
    checkpoint_interval: int = 500,
    seed_offset: int = 0,
    r4_warmstart_ckpt: Path | None = None,
    r4_swd_policy: str = "first6",
    r4_swd_jacobian_power: float = 0.0,
    r4_y16_full_batch: bool = False,
    r4_y_mode: str = "src",
    r4_checkpoint_interval: int = 200,
    r4_enable_burn_in: bool = False,
    r4_enable_tail_swa: bool = False,
    r4_retain_resume_count: int = 2,
    r4_initial_state_label: str | None = None,
    r4_output_root: Path | None = None,
    r4_pool_c_path: Path | None = None,
    r4_convnext_path: Path | None = None,
    r4_vgg16_path: Path | None = None,
    r4_s10_path: Path | None = None,
    r4_raw_stats_path: Path | None = None,
    r4_enabled: bool = False,
    r4_optimizer: str | None = None,
    r4_lr: float | None = None,
    r4_betas: tuple[float, float] | None = None,
    r4_weight_decay: float | None = None,
    r4_burn_steps: int = 25,
    r4_warmup_steps: int = 50,
    r4_warmup_mode: str = "linear",
    r4_ema_decay: float = 0.996,
    r4_micro: int | None = None,
    r4_muon_relative_lr: float | None = None,
    r4_muon_calibration: dict[str, Any] | None = None,
    r4_muon_mode: str = "relative_rms",
    r4_muon_scale: float = 1.0,
    r4_schedule: str = "constant",
    r4_schedule_steps: int | None = None,
    r4_schedule_end_ratio: float = 0.1,
    r4_cosine_dose_match: bool = False,
    r4_time_sampling_mode: str = "uniform",
    r4_time_high_fraction: float = 0.8,
    r4_swd_period: int = 2,
    r4_swd_sample_micro: int | None = None,
    r4_swd_min_tau: float = 0.60,
    r4_pixel_cap_ratio: float = 0.25,
    r4_swd_rotate_groups: bool = False,
    r4_pool_c_fraction: float = 0.15,
    r4_paired_rng: bool = False,
    r4_seed: int = 42,
    r4_pool_synthetic_q_cache: str | Path | None = None,
    r4_pool_synthetic_q_fraction: float = 0.0,
    r4_coarse_noise_power: float = 2.0,
    r4_parameter_groups: dict[str, float] | None = None,
    r4_tail_start_after: int | None = None,
    r4_resume_from: Path | None = None,
    r4_calibration_only: bool = False,
    r4_calibration_path: Path | None = None,
    r4_should_stop=None,
    r5_init_path: Path | None = None,
    r5_warmstart_path: Path | None = None,
    r5_warmstart_sha256: str | None = None,
    r5_recipe: dict[str, Any] | None = None,
    r5_provenance: dict[str, Any] | None = None,
    r5_ema_specs: tuple[dict, ...] | None = None,
    r5_disable_y16: bool = False,
    r5_y16_coefficient: float = 0.10,
    r5_shared_init_provenance: dict[str, Any] | None = None,
    y16_input: bool = True,
    q32_input: bool = True,
    source32_adapter: bool = False,
    source32_input: bool = True,
    source32_cache_path: Path | None = None,
    r5_y16_full_batch: bool = False,
    r5_swd_policy: str = "first6",
    r5_pixel_cap_ratio: float = 0.25,
    r5_optimizer: str = "adamw",
    r5_muon_calibration: dict[str, Any] | None = None,
    r5_muon_control_lr: float | None = None,
    r5_muon_control_arm: str = "P00",
    r5_muon_scale: float = 1.0,
    r5_checkpoint_interval: int = 200,
    r5_resume_from: Path | None = None,
    r5_resume_slot: str = "latest",
    r5_should_stop=None,
    disable_s10_swd: bool = False,
    r6_zero_copy: bool = False,
    disable_y16: bool = False,
    r6_compute_dtype: str = "bf16",
    r6_channels_last: bool = True,
    r6_fused_adamw: bool = True,
    r6_compile_mode: str = "none",
    r6_cuda_graph: bool = False,
    r6_archive_checkpoints: bool = False,
    r7_online_only: bool = False,
    r7_trajectory_interval: int = 0,
    resume_interval_updates: int = 200,
    drop_content_prob: float = 0.30,
    drop_content_t_slope: float = 0.0,
    swd_cond_mode: str = "content_only",
    style_instance_prob: float = 0.75,
    style_bank_mode: str = "k8",
    smoke_steps: int = 0,
    device: str = "cuda",
) -> dict[str, Any]:
    """Train a V34 arm with shared data, updates, and loss objective."""
    sanitize_cuda_env()
    seed_all(derive_seed(r4_seed, "p_runtime") % (2**32) if r4_paired_rng else
             int(r5_recipe.get("run_seed", SEED_V34 + seed_offset)) if r5_recipe and r7_online_only else
             SEED_V34 + seed_offset)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if str(device).startswith("cuda"):
        # Memory-stat reset does not initialize CUDA in a fresh worker.
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    if r5_should_stop is not None and r5_should_stop() and not smoke_steps:
        raise InterruptedError("P execution deadline reached before initialization")

    if not 0.0 <= float(r4_pool_c_fraction) <= 1.0:
        raise ValueError("r4_pool_c_fraction must be in [0,1]")
    if not 0.0 <= float(r4_pool_synthetic_q_fraction) <= 1.0:
        raise ValueError("r4_pool_synthetic_q_fraction must be in [0,1]")
    if float(r4_pool_synthetic_q_fraction) > 0 and not r4_pool_synthetic_q_cache:
        raise ValueError("synthetic Q32 replacement requires r4_pool_synthetic_q_cache")
    if float(r4_coarse_noise_power) <= 0:
        raise ValueError("coarse noise power must be positive")
    if not 0.0 <= float(drop_content_prob) <= 1.0:
        raise ValueError("P drop_content_prob must be in [0,1]")
    if not 0.0 <= float(style_instance_prob) <= 1.0:
        raise ValueError("P style_instance_prob must be in [0,1]")
    if style_bank_mode not in {"k8", "k1"}:
        raise ValueError("P style_bank_mode must be k8 or k1")

    r5_enabled = r5_init_path is not None
    if r5_enabled and r5_recipe is not None:
        expected_run_seed = int(r5_recipe.get("run_seed", 42))
        if expected_run_seed != int(r4_seed):
            raise ValueError("P caller seed differs from the frozen R5 recipe run_seed")
    if r5_warmstart_path is not None:
        from src.train.core.warmstart.weights import validate_p_warmstart
        validate_p_warmstart(r5_warmstart_path, r5_warmstart_sha256, r5_recipe, r5_enabled,
                             r7_online_only, resume_interval_updates, r5_resume_from, smoke_steps)
    elif r5_warmstart_sha256 is not None:
        raise ValueError("P warm-start requires both a weight path and its SHA-256")
    if source32_adapter and (not r5_enabled or not r5_init_path.is_file()):
        raise FileNotFoundError("pure32 C3 requires the baseline arm's immutable shared step0")
    if not r4_paired_rng and r4_seed != 42 and not r7_online_only:
        raise ValueError("non-42 P recipes must declare the paired RNG policy")
    if r4_paired_rng and (not r5_enabled or style_mode != "k8" or use_adapter or analytic_mode != "A0"):
        raise ValueError("paired P RNG requires the scratch K8/A0 architecture")
    if r6_zero_copy and (not r5_enabled or not str(device).startswith("cuda")):
        raise ValueError("R6 zero-copy requires scratch initialization and a CUDA device")
    if r6_zero_copy and not disable_s10_swd:
        raise ValueError("R6 zero-copy training requires S10 SWD disabled")
    if r6_compute_dtype not in {"bf16", "fp32"}:
        raise ValueError("R6 P compute_dtype must be bf16 or fp32")
    if r6_compile_mode not in {"none", "model"} or r6_cuda_graph:
        raise ValueError("R6 P supports eager or full-model compile; CUDA graphs are unsupported")
    if r6_archive_checkpoints and not r6_zero_copy:
        raise ValueError("R6 checkpoint archiving requires zero-copy training")
    if r7_online_only and (not r5_enabled or r6_zero_copy or r7_trajectory_interval <= 0 or r6_archive_checkpoints):
        raise ValueError("online-only requires non-R6 scratch and positive trajectory interval")
    if resume_interval_updates < 0 or (r7_online_only and r7_trajectory_interval <= 0):
        raise ValueError("full resume interval must be nonnegative and online trajectory interval positive")
    if r6_zero_copy and (style_mode != "k8" or use_adapter or analytic_mode != "A0"
                         or r4_pool_synthetic_q_fraction != 0 or r4_pool_c_fraction != .15):
        raise ValueError("R6 zero-copy is defined for K8/A0 with the fixed Pool C recipe")
    if r5_enabled:
        if ((not r5_ema_specs and not r7_online_only) or r5_checkpoint_interval <= 0 or r4_warmstart_ckpt is not None
                or r4_initial_state_label is not None or r4_enable_burn_in or r4_enable_tail_swa):
            raise ValueError("R5 P requires scratch EMA/resume settings; R4 warmstart/burn/tail are forbidden")
        if r5_optimizer == "muon_adamw" and not disable_s10_swd:
            raise ValueError("R5 P Muon requires disable_s10_swd=True")
        if r5_optimizer == "muon_adamw" and (r5_muon_control_lr is None or not math.isfinite(r5_muon_control_lr)
                                               or r5_muon_scale <= 0):
            raise ValueError("R5 P Muon requires its AdamW control LR and positive scale")
        if r5_optimizer == "muon_adamw" and r5_resume_from is None:
            raise ValueError("P Muon continuation requires the AdamW control's exact optimizer/RNG state")
        if r6_zero_copy and r5_optimizer != "adamw":
            raise ValueError("R6 zero-copy currently requires AdamW")
        if micro_batch is None:
            raise ValueError("R5 P requires an explicit fixed microbatch; hardware tiering is not part of the recipe")
        if seed_offset != 0 and not r7_online_only:
            raise ValueError("R5 independent RNG seed is carried in r4_seed; seed_offset must be zero")
        if r5_swd_policy not in {"first6", "uniform6"} or not 0 <= r5_pixel_cap_ratio <= 1:
            raise ValueError("invalid R5 P SWD policy or auxiliary ratio")
        if r5_provenance is not None and not isinstance(r5_provenance, dict):
            raise TypeError("R5 P provenance must be a JSON object")
        if any(not isinstance(key, str) or not isinstance(value, str)
               for key, value in (r5_provenance or {}).items()):
            raise TypeError("R5 P provenance must map string names to string digests")
        if style_mode != "k8" or use_adapter or analytic_mode != "A0":
            raise ValueError("R5 P fixes the V35 K8 architecture and A0 training bridge")
        if not r7_online_only:
            r5_ema_specs = validate_ema_specs(r5_ema_specs, base_name="fixed_996", base_beta=p_ema_decay)
        validate_explicit_resume(r5_resume_from, smoke_steps=smoke_steps)
    r4_enabled = bool((r4_enabled or r4_warmstart_ckpt is not None or r4_initial_state_label is not None
                      or r4_optimizer is not None or r4_lr is not None or r4_betas is not None
                      or r4_weight_decay is not None or r4_micro is not None or r4_y16_full_batch
                      or r4_y_mode != "src" or r4_swd_policy != "first6" or r4_swd_jacobian_power != 0.0
                      or r4_enable_burn_in or r4_enable_tail_swa or r4_time_sampling_mode != "uniform"
                      or r4_swd_period != 2 or r4_swd_min_tau != .60 or r4_swd_sample_micro is not None
                      or r4_pixel_cap_ratio != .25 or r4_pool_c_fraction != .15
                      or r4_pool_synthetic_q_fraction != 0 or r4_coarse_noise_power != 2.0)) and not r5_enabled
    if r4_time_sampling_mode not in {"uniform", "high80", "high_tail20"}:
        raise ValueError(f"unsupported R4 P time sampling mode: {r4_time_sampling_mode}")
    if len(p_betas) != 2 or any(not 0 <= beta < 1 for beta in p_betas):
        raise ValueError("P AdamW betas must be a pair in [0,1)")
    if p_weight_decay < 0 or not 0 <= p_ema_decay < 1:
        raise ValueError("invalid P weight decay or EMA decay")
    if p_warmup_steps < 0 or not 0 <= p_min_lr <= lr or p_grad_clip <= 0:
        raise ValueError("invalid P warmup, minimum LR or gradient clip")
    if not 0 < r4_time_high_fraction < 1 or r4_swd_period <= 0 or r4_swd_sample_micro is not None and r4_swd_sample_micro < 2:
        raise ValueError("invalid R4 P sampling controls")
    if r4_optimizer not in (None, "adamw", "muon_adamw"):
        raise ValueError(f"unsupported R4 P optimizer: {r4_optimizer}")
    if r4_warmup_mode not in ("linear", "constant"):
        raise ValueError(f"unsupported R4 P warmup mode: {r4_warmup_mode}")
    if r4_burn_steps < 0 or r4_warmup_steps < 0:
        raise ValueError("R4 burn/warmup steps must be nonnegative")
    if checkpoint_interval <= 0 or r4_checkpoint_interval <= 0 or r4_retain_resume_count <= 0:
        raise ValueError("R4 checkpoint interval and retention must be positive")
    if r4_enabled and (style_mode != "k8" or use_adapter or analytic_mode != "A0"):
        raise ValueError("R4 recipe tuning fixes K8, no adapter, and A0 training; legacy research modes remain separate")
    if r4_enabled and r4_optimizer == "muon_adamw":
        if not r4_muon_calibration or r4_muon_relative_lr is None:
            raise ValueError("R4 Muon is BLOCKED until shadow calibration supplies eta_ref evidence")
        if r4_muon_mode not in {"relative_rms", "matched_shape"} or r4_muon_scale <= 0:
            raise ValueError("R4 Muon requires a valid mode and positive scale")
        eta_ref = float(r4_muon_calibration.get("eta_global" if r4_muon_mode == "matched_shape" else "eta_ref", -1.0))
        expected_eta = eta_ref * r4_muon_scale
        if eta_ref <= 0 or not math.isclose(expected_eta, float(r4_muon_relative_lr), rel_tol=1e-9):
            raise ValueError("R4 Muon rate must match its declared calibration mode and scale")
        calibration_sha = r4_muon_calibration.get("artifact_sha256")
        if not calibration_sha or len(str(calibration_sha)) != 64:
            raise ValueError("R4 Muon calibration artifact must include its SHA256")
    if not r4_enabled and (r4_enable_burn_in or r4_enable_tail_swa):
        r4_enable_burn_in = False
        r4_enable_tail_swa = False
    r4_enable_burn_in = bool(r4_enabled and r4_enable_burn_in and r4_burn_steps > 0)
    r4_enable_tail_swa = bool(r4_enabled and r4_enable_tail_swa)
    if r4_output_root is not None:
        run_dir = Path(r4_output_root) / arm_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if r6_archive_checkpoints and any((run_dir / "checkpoints").glob("*.pt")):
        raise FileExistsError(f"numbered checkpoints already exist in {run_dir / 'checkpoints'}; choose a fresh run name")
    ckpt_p = run_dir / f"{arm_name}_final.pt"
    resume_p = run_dir / (f"{arm_name}_resume.pt" if not r4_enabled
                         else f"{arm_name}_r4_resume.pt")
    if not r4_enabled and not r5_enabled and smoke_steps == 0 and (ckpt_p.exists() or resume_p.exists()):
        raise FileExistsError(f"V35 P run already has weights/state: {run_dir}; choose a new run_name")

    adapt_root = Path(r5_recipe["cache_root"]) if r5_enabled and r5_recipe and "cache_root" in r5_recipe else None
    assets = (load_adapt_cnx_training_assets(adapt_root / "runs/v32_nodino/cache", core="P")
              if adapt_root is not None else load_r5_cnx_training_assets(
                  core="P", canonical_assets=bool(r5_recipe and r5_recipe["canonical_assets"])) if r5_enabled
              else build_or_load_cnx_assets(device=device))
    if r5_should_stop is not None and r5_should_stop() and not smoke_steps:
        raise InterruptedError("P execution deadline reached after asset loading")
    if r5_enabled and r5_recipe is not None:
        r4_pool_c_fraction = float(r5_recipe["pool_c_fraction"])
    stiefel, cnx_bank = assets["stiefel"], assets["bank"]
    norm417_all = cnx_bank["norm_417_all"]
    sub_raw417 = cnx_bank["sub_raw417"]
    core_cls = [ci.long() for ci in cnx_bank["core_idx_per_style"]]
    q16_all = stiefel["train"]["q32"]
    if r6_zero_copy:
        q16_all = q16_all.to(device)
    inst_cache = (build_or_load_style_instances(
        device=device, convnext_path=r4_convnext_path, s10_path=r4_s10_path,
    ) if style_mode != "k8" else None)
    if inst_cache is not None:
        u_inst_all = inst_cache[style_mode]  # (4400, 417) or (4400, 1101)
        knn8_all = inst_cache["knn8"]
        u_dim = int(u_inst_all.shape[1])
    else:
        u_inst_all, knn8_all, u_dim = None, None, 417

    q64_cache = build_or_load_q64_hi32_cache(device=device) if use_adapter else None
    q32_hi_all = q64_cache["train"]["q32_hi"] if q64_cache is not None else None
    source32_provenance = None
    pert_vars = build_or_load_s2_pert_cache(n_variants=2, device=device)["variants"] if use_adapter else None

    v18_path = adapt_root / "runs/v18/cache/ccf_pool_cache.pt" if adapt_root is not None else "runs/v18/cache/ccf_pool_cache.pt"
    v18 = load_training_cache(v18_path, mmap=True) if r5_enabled else load_cache(v18_path)
    tr = v18["train"]
    w_luma = v18["luma_proj"]["w"].to(device).float()
    b_luma = v18["luma_proj"]["b"].to(device).float()
    z_all = tr["z"]
    if source32_adapter:
        if use_adapter or not r4_paired_rng:
            raise ValueError("pure32 C3 requires paired R5 with the canonical P architecture")
        q32_hi_all, source32_provenance = load_source32_cache(source32_cache_path, len(z_all))
    sid_all = tr["sid"].long()
    if r6_zero_copy:
        z_all = z_all.to(device)
        sid_all = sid_all.to(device)
        y16_all = coarse_y16_lcn(tr["y_64"].float()).half().to(device)
        norm417_all = norm417_all.to(device)
        sub_raw417 = sub_raw417.to(device)
        core_cls = [indices.to(device) for indices in core_cls]
    else:
        y16_all = coarse_y16_lcn(tr["y_64"].float()).half()
    k1_bank = sub_raw417.float().mean(dim=1) if style_bank_mode == "k1" else None
    all_cls = [(sid_all == style).nonzero(as_tuple=True)[0] for style in range(5)]

    pool_c, pc_y16, pc_zreal, pc_y16_real, pc_tid, pc_ridx, pc_q16, pc_q32_hi = load_pool_conditions(
        r4_pool_c_path or POOL_C_PATH, r4_pool_c_fraction, batch_size=batch_size, z=z_all, y16=y16_all,
        q16=q16_all, q32_hi=q32_hi_all, y_mode=r4_y_mode, w_luma=w_luma, b_luma=b_luma,
        coarse_y=coarse_y16_lcn, project_y=project_latent_y16_lcn, device=device if r6_zero_copy else "cpu")
    if r6_zero_copy:
        pc_y16 = pc_y16.to(device)
        pc_zreal = pc_zreal.to(device)
        pc_q16 = pc_q16.to(device)
        pc_tid = pc_tid.to(device)
        pc_ridx = pc_ridx.to(device)
        if pc_y16_real is not None:
            pc_y16_real = pc_y16_real.to(device)
        del pool_c
        if r6_channels_last:
            z_all = z_all.contiguous(memory_format=torch.channels_last)
            pc_zreal = pc_zreal.contiguous(memory_format=torch.channels_last)
            y16_all = y16_all.contiguous(memory_format=torch.channels_last)
            q16_all = q16_all.contiguous(memory_format=torch.channels_last)
            pc_y16 = pc_y16.contiguous(memory_format=torch.channels_last)
            pc_q16 = pc_q16.contiguous(memory_format=torch.channels_last)
    synthetic_q32, synthetic_q_sha = None, None
    if r4_pool_synthetic_q_fraction > 0:
        if pool_c is None or r4_pool_synthetic_q_cache is None:
            raise ValueError("synthetic Q32 replacement requires explicit Pool C and cache")
        synthetic_q32, synthetic_q_sha = load_synthetic_q32(
            Path(r4_pool_synthetic_q_cache), pool_c, q16_all[:len(pc_tid)], r4_pool_c_path or POOL_C_PATH)
        if q32_hi_all is not None:
            raise ValueError("synthetic Q32 replacement does not support adapter q32_hi inputs")

    swd_critic = None if disable_s10_swd else _HighTEndpointSWDCritic(
        device=device, convnext_path=r4_convnext_path, vgg16_path=r4_vgg16_path,
        s10_path=r4_s10_path, need_decoder=True)
    if swd_critic is not None:
        swd_critic.set_moment_scale(torch.cat([z_all[ci[:10]] for ci in core_cls], dim=0))

    ecore_tr, raw_stats_tr, priors_ec_tr, priors_a_tr, c64_tr = None, None, None, None, None
    if analytic_mode != "A0":
        ec_sv = torch.load(r4_raw_stats_path or V32_ECORE_CKPT, map_location="cpu", weights_only=False)
        raw_stats_tr = ec_sv["raw_stats"].to(device).float()
        priors_ec_tr = {k: v.to(device).float() for k, v in ec_sv["priors"].items()}
        ecore_tr = build_student_model(ec_sv.get("arch", "unet"), raw_stats_tr.shape[-1], device=device).eval().requires_grad_(False)
        ecore_tr.load_state_dict(ec_sv["ema"], strict=True)
        priors_a_tr = build_or_load_analytic_priors(priors_ec_tr)
        c64_tr = tr["c_64"]

    if r5_enabled:
        seed_all(derive_seed(r4_seed, "p_generator_init") % (2**32) if r4_paired_rng else int(r4_seed))
    model, cfg = build_pcore_v34(
        base_dim=base_dim,
        u_dim=u_dim,
        cond_dim=cond_dim,
        use_adapter=use_adapter,
        device=device,
        y16_input=y16_input, q32_input=q32_input,
        source32_adapter=source32_adapter, source32_input=source32_input,
    )
    cfg.update({"style_mode": style_mode, "analytic_mode": analytic_mode, "updates": updates})
    cfg["disable_s10_swd"] = bool(disable_s10_swd)
    if source32_adapter:
        cfg["source32_provenance"] = source32_provenance
    if r4_paired_rng:
        cfg.update(seed=r4_seed, paired_rng=True, rng_contract="sha256_stream_step_pool_prefix_v2")
    model.train().requires_grad_(True)
    ema = None if r7_online_only else copy.deepcopy(model).eval().requires_grad_(False)
    if r6_zero_copy and r6_channels_last:
        model.to(memory_format=torch.channels_last)
        if ema is not None:
            ema.to(memory_format=torch.channels_last)
    if r6_zero_copy and r6_compile_mode == "model":
        model.forward = torch.compile(model.forward, dynamic=False)
    if not r4_enabled:
        cfg["initialization"] = "random_step0"

    if hasattr(model, "coarse_noise_power"):
        model.coarse_noise_power = float(r4_coarse_noise_power)
        if ema is not None:
            ema.coarse_noise_power = 2.0
    init_path = None
    init_sha = None
    from src.train.core.warmstart.weights import load_legacy_p_warmstart
    init_path, r4_initial_state_label, initialized_r4 = load_legacy_p_warmstart(
        model, ema, r4_warmstart_ckpt, r4_enabled, r4_initial_state_label, cfg)
    r5_init_sha = None
    if r5_enabled:
        if r5_warmstart_path is not None:
            from src.train.core.warmstart.weights import initialize_p_from_ema
            actual_sha256, r5_init_sha = initialize_p_from_ema(
                model, ema, r5_warmstart_path, r5_warmstart_sha256,
                r5_init_path, int(r4_seed), dict(r5_provenance or {}), cfg)
            cfg["initialization"] = "external_ema_warmstart"
            cfg["warmstart_source_sha256"] = actual_sha256
        elif r6_zero_copy and arm_name == "P111":
            initial_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            atomic_save({"model": initial_state, "step": 0, "seed": r4_seed if r4_paired_rng else 42,
                         "config": cfg}, r5_init_path)
        elif r6_zero_copy:
            initial = torch.load(r5_init_path, map_location="cpu", weights_only=False)
            if initial.get("step") != 0 or initial.get("seed") != (r4_seed if r4_paired_rng else 42):
                raise ValueError("R6 P shared init is not random step0")
            if r4_paired_rng and initial["config"]["paired_rng"] is not True:
                raise ValueError("paired P RNG cannot reuse a legacy step0")
            if set(initial["model"]) != set(model.state_dict()):
                raise ValueError("R6 P shared init architecture mismatch")
            model.load_state_dict(initial["model"], strict=True)
            if ema is not None:
                ema.load_state_dict(initial["model"], strict=True)
        elif r5_init_path.is_file():
            initial = torch.load(r5_init_path, map_location="cpu", weights_only=False)
            if initial.get("step") != 0 or initial.get("seed") != int(r4_seed):
                raise ValueError("R5 P shared init is not random step0")
            if r4_paired_rng and initial["config"]["paired_rng"] is not True:
                raise ValueError("paired P RNG cannot reuse a legacy step0")
            if not r6_zero_copy and initial.get("provenance", {}) != dict(r5_shared_init_provenance or r5_provenance or {}):
                raise ValueError("R5 P shared step0 provenance mismatch")
            if set(initial["model"]) != set(model.state_dict()) and not source32_adapter:
                raise ValueError("R5 P shared init architecture mismatch")
            if not r6_zero_copy and state_sha256(initial["model"]) != initial.get("state_sha256"):
                raise ValueError("R5 P shared step0 state hash mismatch")
            if source32_adapter:
                load_p_inherited_init(model, initial["model"])
                if ema is not None:
                    ema.load_state_dict(model.state_dict(), strict=True)
                cfg["shared_parent_init_sha256"] = initial["state_sha256"]
                r5_init_sha = state_sha256(model.state_dict())
                atomic_save({"model": clone_model_state(model), "state_sha256": r5_init_sha,
                             "parent_state_sha256": initial["state_sha256"], "step": 0,
                             "seed": int(r4_seed), "config": cfg}, run_dir / "architecture_step0.pt")
            else:
                model.load_state_dict(initial["model"], strict=True)
                if ema is not None:
                    ema.load_state_dict(initial["model"], strict=True)
                r5_init_sha = None if r6_zero_copy else initial["state_sha256"]
        elif r5_optimizer == "muon_adamw":
            raise FileNotFoundError("P Muon requires the control run's immutable random step0; it will not create a new one")
        else:
            initial_state = clone_model_state(model)
            r5_init_sha = None if r6_zero_copy else state_sha256(initial_state)
            atomic_save({"model": initial_state, "step": 0, "seed": int(r4_seed),
                         **({} if r6_zero_copy else {"state_sha256": r5_init_sha}),
                         "provenance": dict(r5_shared_init_provenance or r5_provenance or {}),
                         "config": cfg}, r5_init_path)
        if r5_warmstart_path is None:
            cfg["initialization"] = "shared_random_step0"
        if not r6_zero_copy:
            cfg["initialization_sha256"] = r5_init_sha
    r5_shadows = ([{"spec": dict(spec), "state": {key: value.detach().clone()
                    for key, value in model.state_dict().items()}} for spec in r5_ema_specs
                   if spec.get("name") != "fixed_996"]
                  if r5_enabled and not r7_online_only else None)
    if r7_online_only:
        r5_shadows = []
    if initialized_r4:
        init_sha = sha256_file(init_path)
        cfg["r4_initial_state"] = r4_initial_state_label
        cfg["r4_optimizer_reset"] = True
    if r4_enabled and not initialized_r4 and not r5_enabled:
        raise ValueError("R4 P requires an explicit EMA warm-start source")
    if r4_enabled:
        opt = build_optimizer(
            model, kind=r4_optimizer or "adamw", lr=(lr if r4_lr is None else r4_lr),
            betas=r4_betas or (0.9, 0.99),
            weight_decay=(1.0e-4 if r4_weight_decay is None else r4_weight_decay),
            muon_relative_lr=r4_muon_relative_lr,
            muon_mode=r4_muon_mode,
            parameter_group_multipliers=r4_parameter_groups,
        )
    elif r5_enabled and r5_optimizer not in {"adamw", "muon_adamw"}:
        raise ValueError(f"unsupported R5 optimizer: {r5_optimizer}")
    opt = None
    cfg["optimizer"] = r5_optimizer if r5_enabled else (r4_optimizer or "adamw")
    params_list = list(model.parameters())
    recipe = None
    if r4_enabled or r5_enabled:
        runtime_recipe = {}
        if r5_enabled and r7_online_only:
            if r5_recipe.get("run_seed") is None:
                raise ValueError("online resume recipe must declare run_seed")
            runtime_recipe = {"micro": int(r4_micro or micro_batch), "fused_adamw": bool(r6_fused_adamw),
                              "channels_last": bool(r6_channels_last), "precision": r6_compute_dtype,
                              "swd_policy": r5_swd_policy, "disable_s10_swd": bool(disable_s10_swd),
                              "loss":"pooled_swd_phuber_y16_v35",
                              "run_seed": int(r5_recipe.get("run_seed", r4_seed)),
                              "posthoc_beta": float(r5_recipe.get("posthoc_beta", .996))}
        recipe = ({"initialization": "shared_random_step0",
                  "seed": int(r5_recipe.get("seed", r4_seed)) if r5_recipe else int(r4_seed),
                  "run_seed": int(r5_recipe.get("run_seed", r4_seed)) if r5_recipe else int(r4_seed),
                  **({"paired_rng": True, "rng_contract": "sha256_stream_step_pool_prefix_v2"} if r4_paired_rng else {}),
                  "y16_full_batch": r5_y16_full_batch, "swd_policy": r5_swd_policy,
                  "drop_content_prob": float(drop_content_prob),
                  "drop_content_t_slope": float(drop_content_t_slope),
                  "swd_cond_mode": str(swd_cond_mode),
                  "style_instance_prob": float(style_instance_prob),
                  "style_bank_mode": style_bank_mode,
                  "pixel_cap_ratio": r5_pixel_cap_ratio, "disable_s10_swd": bool(disable_s10_swd),
                  "updates": updates,
                  "lr": lr, "betas": list(p_betas), "weight_decay": p_weight_decay,
                  "ema": list(r5_ema_specs or ()), "posthoc_beta": float(r5_recipe.get("posthoc_beta", .996)) if r5_recipe else .996,
                  "fused_adamw": bool(r6_fused_adamw),
                  **runtime_recipe,
                  "duration_variant": updates,
                  "warmup": p_warmup_steps, "min_lr": p_min_lr,
                  "effective_batch": batch_size, "micro": r4_micro or micro_batch or 64,
                  "disable_y16": bool(r5_disable_y16),
                  "y16_coefficient": float(r5_y16_coefficient),
                  "pool_fraction": r4_pool_c_fraction, "grad_clip": p_grad_clip,
                  "ema_decay": p_ema_decay, "optimizer": r5_optimizer,
                  "muon_control_arm": r5_muon_control_arm,
                  **({} if r6_zero_copy else {"muon_calibration_sha256": (
                      r5_muon_calibration.get("artifact_sha256") if r5_muon_calibration else None)}),
                  "muon_calibration": r5_muon_calibration,
                  "muon_control_lr": r5_muon_control_lr,
                  "muon_scale": float(r5_muon_scale),
                  "muon_momentum": float(runtime_recipe.get("muon_momentum", .95)),
                  "muon_ns_steps": int(runtime_recipe.get("muon_ns_steps", 5)),
                  "muon_mode": str(runtime_recipe.get("muon_mode", "relative_rms")),
                  "muon_weight_decay": float(runtime_recipe.get("muon_weight_decay", 0.0)),
                  "muon_weight_decay_mode": str(runtime_recipe.get("muon_weight_decay_mode", "adamw_matched")),
                  "full_loss_contract": runtime_recipe.get("loss", "fixed_r5_production_objective"),
                  "runtime_micro": int(r4_micro or micro_batch or 64),
                  "fused_adamw": bool(r6_fused_adamw),
                  "channels_last": bool(r6_channels_last),
                  "compute_dtype": r6_compute_dtype,
                  "run_seed": int(r5_recipe.get("run_seed", r4_seed)) if r5_recipe else int(r4_seed),
                  **runtime_recipe,
                  **({} if r6_zero_copy else {"provenance": dict(r5_provenance or {})})}
                 if r5_enabled else {"warmstart_sha256": init_sha, "initial_state": r4_initial_state_label or "external_ema",
                  "swd_policy": r4_swd_policy, "swd_jacobian_power": r4_swd_jacobian_power,
                  "y16_full_batch": r4_y16_full_batch, "y_mode": r4_y_mode,
                  "optimizer": r4_optimizer or "adamw", "lr": lr if r4_lr is None else r4_lr,
                  "betas": list(r4_betas or (0.9, 0.99)),
                  "weight_decay": 1e-4 if r4_weight_decay is None else r4_weight_decay,
                  "burn_steps": r4_burn_steps if r4_enable_burn_in else 0,
                  "warmup_steps": r4_warmup_steps, "warmup_mode": r4_warmup_mode,
                  "ema_decay": r4_ema_decay, "batch_size": batch_size, "micro": r4_micro,
                  "seed_offset": seed_offset,
                  "tail_swa": r4_enable_tail_swa, "muon_relative_lr": r4_muon_relative_lr,
                  "muon_mode": r4_muon_mode, "muon_scale": r4_muon_scale,
                  "muon_calibration": r4_muon_calibration,
                  "schedule": r4_schedule, "schedule_steps": r4_schedule_steps or updates,
                  "schedule_end_ratio": r4_schedule_end_ratio, "parameter_groups": r4_parameter_groups,
                  "cosine_dose_match": r4_cosine_dose_match,
                  "time_sampling_mode": r4_time_sampling_mode, "time_high_fraction": r4_time_high_fraction,
                  "swd_period": r4_swd_period, "swd_sample_micro": r4_swd_sample_micro,
                  "swd_rotate_groups": r4_swd_rotate_groups,
                  "swd_min_tau": r4_swd_min_tau, "pixel_cap_ratio": r4_pixel_cap_ratio,
                  "pool_c_fraction": r4_pool_c_fraction,
                  "pool_synthetic_q_fraction": r4_pool_synthetic_q_fraction,
                  "pool_synthetic_q_cache": str(r4_pool_synthetic_q_cache) if r4_pool_synthetic_q_cache else None,
                  "pool_synthetic_q_sha256": synthetic_q_sha,
                  "coarse_noise_power": r4_coarse_noise_power,
                  "tail_start_after": r4_tail_start_after if r4_tail_start_after is not None else updates // 2})
        if not y16_input or not q32_input or source32_adapter:
            recipe.update(y16_input=y16_input, q32_input=q32_input,
                          source32_adapter=source32_adapter, source32_input=source32_input,
                          source32_provenance=source32_provenance,
                          architecture_contract="p_projected_q32_y16_mask_pure32_v1")
        atomic_json(run_dir / "recipe.json", recipe)
        if r7_online_only:
            resume_contract_path = run_dir / "resume_contract.json"
            if resume_contract_path.exists():
                resume_contract = json.loads(resume_contract_path.read_text())
                if resume_contract["recipe"] != recipe or resume_contract["run_seed"] != int(r4_seed):
                    raise ValueError("P resume contract differs from the frozen recipe/run seed")
            else:
                atomic_json(run_dir / "resume_contract.json", {"core": "P", "recipe": recipe,
                    "request_seed": int(r4_seed), "run_seed": int(r4_seed),
                    "horizon": int(updates), "fused_adamw": bool(r6_fused_adamw)})

    if r5_enabled and r5_optimizer == "muon_adamw" and not (run_dir / "param_groups.json").is_file():
        calibration = r5_muon_calibration or r5_cold_start_muon_calibration(
            model, init_sha256=r5_init_sha,
            control_recipe={**recipe, "optimizer": "adamw"})
        r5_muon_layer_rates = {name: float(value) * r5_muon_scale
                               for name, value in calibration["layer_update_relative_rms"].items()}
        opt = build_optimizer(
            model, kind="muon_adamw", lr=lr, betas=p_betas, weight_decay=p_weight_decay,
            muon_relative_lr=min(r5_muon_layer_rates.values()),
            muon_layer_relative_lrs=r5_muon_layer_rates,
            muon_momentum=float(recipe["muon_momentum"]), ns_steps=int(recipe["muon_ns_steps"]),
            muon_weight_decay_mode=str(recipe["muon_weight_decay_mode"]),
            muon_control_lr=float(r5_muon_control_lr))
        recipe["muon_calibration"] = calibration
        recipe["muon_layer_rates"] = r5_muon_layer_rates
        recipe["muon_control_arm"] = r5_muon_control_arm
        recipe["muon_control_lr"] = float(r5_muon_control_lr)
        recipe["muon_scale"] = float(r5_muon_scale)
        atomic_json(run_dir / "param_groups.json", muon_parameter_manifest(model))
        atomic_json(run_dir / "recipe.json", recipe)

    if r5_enabled and r5_optimizer == "muon_adamw":
        if (not disable_s10_swd or r5_muon_control_lr is None
                or r5_muon_control_arm not in {"P00", "P01"}
                or not math.isfinite(r5_muon_scale) or r5_muon_scale <= 0):
            raise ValueError("R5 P Muon requires SWD-off, its AdamW control LR and a positive scale")
        candidate_recipe = {**recipe, "muon_control_lr": float(r5_muon_control_lr),
                            "muon_control_arm": r5_muon_control_arm}
        candidate_recipe = {**candidate_recipe, "optimizer": "muon_adamw"}
        if r6_zero_copy:
            raise ValueError("R6 zero-copy does not support the Muon calibration hash contract")
        opt, calibration = build_r5_muon_optimizer(
            model, core="P", control_arm=r5_muon_control_arm, init_sha256=r5_init_sha,
            control_lr=float(r5_muon_control_lr), candidate_recipe=candidate_recipe,
            scale=r5_muon_scale, betas=p_betas, weight_decay=p_weight_decay,
            momentum=float(recipe["muon_momentum"]), ns_steps=int(recipe["muon_ns_steps"]),
            weight_decay_mode=str(recipe["muon_weight_decay_mode"]))
        recipe["muon_calibration"] = calibration
        recipe["muon_layer_rates"] = calibration["layer_update_relative_rms"]
        recipe["muon_calibration_sha256"] = hashlib.sha256(json.dumps(
            calibration, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        recipe["muon_control_arm"] = r5_muon_control_arm
        recipe["muon_control_lr"] = float(r5_muon_control_lr)
        recipe["muon_scale"] = float(r5_muon_scale)
        atomic_json(run_dir / "param_groups.json", calibration["parameter_groups"])
        atomic_json(run_dir / "recipe.json", recipe)
    elif r5_enabled and r7_online_only:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=p_betas,
                                weight_decay=p_weight_decay, fused=r6_fused_adamw)
    elif opt is None:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=p_betas,
                                weight_decay=p_weight_decay, fused=True)

    def current_training_recipe():
        if r4_enabled or r5_enabled:
            return recipe
        return {"legacy": True, "base_dim": base_dim, "cond_dim": cond_dim,
                "style_mode": style_mode, "use_adapter": use_adapter,
                "analytic_mode": analytic_mode, "updates": updates, "lr": lr,
                "batch_size": batch_size, "seed_offset": seed_offset}

    start_step = 0
    resume_state = None
    sample_rng_state = None
    resume_source = r4_resume_from or resume_p
    if r5_enabled:
        resume_p = run_dir / "resume.pt"
        resume_source = Path(r5_resume_from) if r5_resume_from else resume_p
    if resume_source.exists() and smoke_steps == 0 and not r7_online_only:
        r_sv = torch.load(resume_source, map_location="cpu", weights_only=False)
        resume_state = r_sv
        if r5_enabled:
            if ((not r6_zero_copy and r_sv.get("init_sha256") != r5_init_sha)
                    or (r6_zero_copy and r_sv.get("r6_recipe") != recipe)
                    or (not r6_zero_copy and r_sv.get("r5_recipe") != recipe)):
                raise ValueError("R5 P resume initialization or recipe mismatch")
            if r_sv.get("ema_specs") != list(r5_ema_specs):
                raise ValueError("R5 P resume EMA specification mismatch")
            if "ema_shadows" not in r_sv or not isinstance(r_sv.get("opt"), dict):
                raise ValueError("R5 P resume lacks EMA or optimizer continuation state")
            fixed = next((item for item in r_sv["ema_shadows"]
                          if item.get("spec", {}).get("name") == "fixed_996"), None)
            if fixed is None and not isinstance(r_sv.get("ema"), dict):
                raise ValueError("R5 P resume lacks fixed_996 state")
        elif r4_enabled and r_sv.get("init_sha256") != init_sha:
            raise ValueError("R4 P resume initialization checkpoint hash mismatch")
        prior_recipe = dict(r_sv.get("r4_recipe") or {})
        prior_recipe.setdefault("muon_mode", "relative_rms")
        prior_recipe.setdefault("muon_scale", 1.0)
        prior_recipe.setdefault("cosine_dose_match", False)
        if r4_enabled and not r5_enabled and prior_recipe != recipe:
            raise ValueError("R4 P resume recipe mismatch")
        if not r4_enabled and not r5_enabled and "training_recipe" in r_sv and r_sv["training_recipe"] != current_training_recipe():
            raise ValueError("legacy P resume recipe mismatch")
        model.load_state_dict(r_sv["model"], strict=True)
        if ema is not None:
            restore_fixed_ema(ema, r_sv, name="fixed_996") if r5_enabled else ema.load_state_dict(r_sv["ema"], strict=True)
        if r6_zero_copy and "r6_sample_rng" in r_sv:
            sample_rng_state = r_sv["r6_sample_rng"]
        else:
            sample_rng_state = None
        if r5_enabled and isinstance(r_sv["opt"], dict) and r_sv["opt"].get("kind") == "muon_adamw":
            opt.load_state_dict(r_sv["opt"])
        elif isinstance(opt, torch.optim.Optimizer):
            opt.load_state_dict(r_sv["opt"])
        elif isinstance(r_sv["opt"], dict) and "state" in r_sv["opt"] and "param_groups" in r_sv["opt"]:
            # PyTorch maps optimizer state to its current parameter ordering.
            # The AdamW subset differs in Muon mode, so remap by serialized
            # model parameter order and reject any matrix moments moved to Muon.
            old_opt = r_sv["opt"]
            named = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
            if len(old_opt["param_groups"]) != 1 or len(old_opt["param_groups"][0]["params"]) != len(named):
                raise ValueError("P continuation only remaps uniform-AdamW snapshots matching the model ordering")
            old_named_state = {name: old_opt["state"][param_id]
                               for (name, _), param_id in zip(named, old_opt["param_groups"][0]["params"])
                               if param_id in old_opt["state"]}
            muon_params, adam_params, muon_names = split_muon_and_adamw(model)
            if any(name in old_named_state for name in muon_names):
                raise ValueError("P Muon continuation cannot reinterpret stored AdamW matrix moments")
            old_adamw = torch.optim.AdamW(model.parameters())
            old_adamw.load_state_dict(old_opt)
            old_state_by_name = {name: old_adamw.state[param] for name, param in named
                                 if param in old_adamw.state}
            opt.adamw.state.update({param: old_state_by_name[name]
                                    for name, param in named
                                    if name in old_state_by_name and param in adam_params})
            del old_adamw
        else:
            opt.load_state_dict(r_sv["opt"])
        start_step = validate_resume_step(r_sv["step"], updates) if r5_enabled else int(r_sv["step"])
        if (r4_enabled or r5_enabled) and r_sv.get("rng_state"):
            restore_rng_state(r_sv["rng_state"])
        if r6_zero_copy and "r6_rng" in r_sv:
            torch.cuda.set_rng_state(r_sv["r6_rng"], device)
            sample_rng_state = r_sv["r6_sample_rng"]
        if r5_enabled:
            if ((not r6_zero_copy and r_sv.get("init_sha256") != r5_init_sha)
                    or (r6_zero_copy and r_sv.get("r6_recipe") != recipe)
                    or r_sv.get("ema_specs") != list(r5_ema_specs)
                    or (not r6_zero_copy and r_sv.get("r5_recipe") != recipe)):
                raise ValueError("R5 P resume init/recipe/EMA mismatch")
            r5_shadows = r_sv["ema_shadows"]
            for item in r5_shadows:
                item["state"] = {key: value.to(device) for key, value in item["state"].items()}
            expected = [spec for spec in r5_ema_specs if spec["name"] != "fixed_996"]
            if [item["spec"] for item in r5_shadows] != expected:
                raise ValueError("R5 P resume EMA shadow states do not match specifications")
    selected_micro = r4_micro if r4_enabled and r4_micro is not None else micro_batch
    micro = batch_size if selected_micro is None else selected_micro
    if micro <= 0 or batch_size % micro:
        raise ValueError("microbatch must be positive and divide batch_size")
    accum = batch_size // micro
    swd_micro = (6 if base_dim <= 224 else 3) if vram_total_gb(device) > 13.5 else 2
    torch.cuda.empty_cache()
    if str(device).startswith("cuda"):
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)

    n_pc = round(batch_size * float(r4_pool_c_fraction))
    if r6_zero_copy and n_pc == 0:
        raise ValueError("R6 P zero-copy requires the configured Pool C fraction")
    n_self = batch_size - n_pc
    self_counts = _build_style_counts(n_self)
    paired_full_counts = _build_style_counts(batch_size) if r4_paired_rng else None
    paired_common_pool_count = max(n_pc, round(batch_size * .15), round(batch_size * .25))
    paired_common_counts = (_build_style_counts(batch_size - paired_common_pool_count)
                            if r4_paired_rng else None)
    run_rng_seed = int(r5_recipe.get("run_seed", r4_seed)) if r7_online_only and r5_recipe else int(r4_seed)
    synthetic_q_generator = torch.Generator(device=device if r6_zero_copy else "cpu").manual_seed(
        (run_rng_seed + 61771) if r7_online_only else (SEED_V34 + seed_offset + 61771))
    sample_generator = torch.Generator(device=device).manual_seed(
        (run_rng_seed + 420042) if r7_online_only else (SEED_V34 + seed_offset + 420042))
    if sample_rng_state is not None:
        sample_generator.set_state(sample_rng_state)
    if r7_online_only and resume_interval_updates > 0:
        if resume_source.is_file():
            raise FileExistsError(f"online-only run contains a legacy resume: {resume_source}")
        resume_manifest = run_dir / "resume" / "manifest.json"
        if resume_manifest.is_file():
            resume_state, _ = load_full_resume(run_dir, r5_resume_slot)
            if (resume_state["core"] != "P" or resume_state["recipe"] != recipe
                    or resume_state["init_sha256"] != r5_init_sha
                    or resume_state["run_seed"] != run_rng_seed):
                raise ValueError("P online resume initialization or recipe mismatch")
            model.load_state_dict(resume_state["model"], strict=True)
            opt.load_state_dict(resume_state["optimizer"])
            start_step = validate_resume_step(resume_state["step"], updates)
            sample_generator.set_state(resume_state["sample_generator"])
            synthetic_q_generator.set_state(resume_state["synthetic_q_generator"])
            restore_rng_state(resume_state["rng_state"])
        print(f"[{arm_name}] Resuming from step {start_step}/{updates}", flush=True)
    trajectory = (OnlineTrajectory(run_dir, model, core="P", interval=r7_trajectory_interval,
                   metadata={"recipe": recipe, "init_sha256": r5_init_sha, "cfg": cfg,
                             "posthoc_beta": recipe["posthoc_beta"]}, resume_step=start_step)
                  if r7_online_only and r7_trajectory_interval > 0 else None)
    if r5_enabled and start_step == 0:
        if r4_paired_rng:
            seed_all(derive_seed(r4_seed, "p_training_global") % (2**32))
        elif r6_zero_copy:
            torch.manual_seed(1042)
            torch.cuda.manual_seed_all(1042)
        else:
            seed_all(int(r5_recipe.get("run_seed", r4_seed)) if r5_recipe else int(r4_seed))
    target_steps = smoke_steps if smoke_steps > 0 else updates
    t0 = time.monotonic()
    r6_profile = R6ProfileWindow(device)

    def _save_resume(completed_step: int, *, final: bool = False,
                     target_model=model, target_ema=ema, target_opt=opt):
        if r7_online_only:
            return save_full_resume(run_dir, {
                "core": "P", "step": int(completed_step), "recipe": recipe,
                "init_sha256": r5_init_sha, "run_seed": int(r4_seed),
                "runtime_recipe": r5_recipe, "schedule": {"lr_peak": lr, "lr_floor": p_min_lr,
                                                      "warmup_steps": p_warmup_steps, "updates": updates},
                "model": target_model.state_dict(), "optimizer": target_opt.state_dict(),
                "sample_generator": sample_generator.get_state(),
                "synthetic_q_generator": synthetic_q_generator.get_state(),
                "rng_state": capture_rng_state(),
            })
        if r6_zero_copy and r5_should_stop is not None and r5_should_stop() and not final:
            raise InterruptedError("P execution deadline reached before checkpoint serialization")
        if r6_archive_checkpoints:
            checkpoint_dir = run_dir / "checkpoints"
            checkpoint_dir.mkdir(exist_ok=True)
            destination = checkpoint_dir / f"{completed_step}.pt"
            atomic_torch_save(destination, {
                "ema": {key: value.detach().cpu() for key, value in target_ema.state_dict().items()},
                "cfg": cfg, "step": int(completed_step), "weight_type": "fixed_996",
                "initialization": "random_step0", "recipe": recipe,
            })
            return destination
        payload = {"model": target_model.state_dict(), "ema": target_ema.state_dict(),
                   "opt": target_opt.state_dict(),
                   "step": int(completed_step), "cfg": cfg}
        if r6_zero_copy:
            payload.update({"r6_recipe": recipe, "ema_specs": list(r5_ema_specs),
                            "ema_shadows": r5_shadows, "rng_state": capture_rng_state(),
                            "r6_sample_rng": sample_generator.get_state(),
                            "r6_rng": torch.cuda.get_rng_state(device)})
        if r4_enabled and not r6_zero_copy:
            payload.update({"init_sha256": init_sha, "r4_recipe": recipe,
                            "tail_swa": tail_swa.state_dict() if tail_swa is not None else None,
                            "rng_state": capture_rng_state(),
                            "burn_completed": start_step > 0 or not r4_enable_burn_in or burn_report is not None})
        if r5_enabled and not r6_zero_copy:
            payload.update({"init_sha256": r5_init_sha, "r5_recipe": recipe,
                            "ema_specs": list(r5_ema_specs), "ema_shadows": r5_shadows,
                            "rng_state": capture_rng_state()})
        destination = run_dir / f"{arm_name}_final_resume.pt" if final else resume_p
        atomic_save(payload, destination)
        if r4_enabled and not final:
            snapshot_path = run_dir / f"{arm_name}_resume_step{completed_step:06d}.pt"
            atomic_save(payload, snapshot_path)
            snapshots = sorted(run_dir.glob(f"{arm_name}_resume_step*.pt"))
            for old_path in snapshots[:-max(1, r4_retain_resume_count)]:
                old_path.unlink(missing_ok=True)
        return destination

    tail_swa = TailSWA(start_after=recipe["tail_start_after"], stride=10) if r4_enabled and r4_enable_tail_swa else None
    burn_report = None
    if tail_swa is not None and resume_state is not None and resume_state.get("tail_swa") is not None:
        tail_swa.load_state_dict(resume_state["tail_swa"])
    if ((r4_enable_burn_in or r4_calibration_only) and not r5_enabled and initialized_r4
            and r4_initial_state_label != "burn0" and smoke_steps == 0 and start_step == 0):

        burn_gen = torch.Generator().manual_seed(SEED_V34 + seed_offset + 9181)

        def _build_train_batch(step_num: int, generator: torch.Generator):
            pools_burn = core_cls if (step_num % 5 != 0) else all_cls
            idx_self_burn = torch.cat([ci[torch.randint(0, len(ci), (cnt,), generator=generator)]
                                       for ci, cnt in zip(pools_burn, self_counts)], dim=0)
            p_pick_burn = (torch.randint(0, len(pc_tid), (n_pc,), generator=generator)
                           if n_pc else torch.empty(0, dtype=torch.long))
            z1_burn = torch.cat([z_all[idx_self_burn], pc_zreal[p_pick_burn]], dim=0).to(device).float()
            tid_burn = torch.cat([sid_all[idx_self_burn], pc_tid[p_pick_burn]], dim=0).to(device)
            q16_burn = torch.cat([q16_all[idx_self_burn], pc_q16[p_pick_burn]], dim=0).to(device).float()
            y16_burn = torch.cat([y16_all[idx_self_burn], pc_y16[p_pick_burn]], dim=0).to(device).float()
            y16_target_burn = y16_burn.clone() if r4_y_mode == "real" else y16_burn
            if r4_y_mode == "real" and n_pc:
                y16_target_burn[-n_pc:] = pc_y16_real[p_pick_burn].to(device).float()
            real_burn = torch.cat([idx_self_burn, pc_ridx[p_pick_burn]], dim=0)
            if style_mode == "k8":
                u_ex_burn = norm417_all[real_burn].to(device).float()
                sub_k = torch.randint(0, 8, (batch_size,), generator=generator)
                u_sub_burn = sub_raw417[tid_burn.cpu(), sub_k].to(device).float()
                u_burn = torch.where((torch.rand(batch_size, 1, generator=generator) < 0.75).to(device), u_ex_burn, u_sub_burn)
            else:
                raise NotImplementedError("R4 P burn-in currently requires the fixed K8 style contract")
            q16_burn = q16_burn + 0.06 * torch.randn(q16_burn.shape, generator=generator).to(device)
            q16_burn = q16_burn - q16_burn.mean(dim=(2, 3), keepdim=True)
            if n_pc and synthetic_q32 is not None:
                from src.train.core.p_conditions import replace_synthetic_q32
                q16_burn[-n_pc:] = replace_synthetic_q32(
                    q16_burn[-n_pc:], synthetic_q32[p_pick_burn],
                    r4_pool_synthetic_q_fraction, generator=generator).to(device).float()
            ds_burn = torch.rand(batch_size, generator=generator) < 0.15
            dc_burn = torch.rand(batch_size, generator=generator) < 0.30
            ls_burn = torch.where(dc_burn, torch.zeros(batch_size), 0.25 + 0.75 * torch.rand(batch_size, generator=generator))
            ga_burn = torch.where(torch.rand(batch_size, generator=generator) < 0.40,
                                  torch.ones(batch_size), 0.15 + 0.85 * torch.rand(batch_size, generator=generator))
            yaug_burn, clean_burn = _blur_or_drop_y16(y16_burn, drop_prob=0.40)
            z0_burn = torch.randn(z1_burn.shape, generator=generator).to(device)
            from src.train.core.p_conditions import sample_train_tau
            tau_burn = sample_train_tau(batch_size, r4_time_sampling_mode, generator=generator,
                                        high_fraction=r4_time_high_fraction).to(device)
            zt_burn = (1 - tau_burn).view(-1, 1, 1, 1) * z0_burn + tau_burn.view(-1, 1, 1, 1) * z1_burn
            return {"z1": z1_burn, "y16": y16_target_burn, "y16_aug": yaug_burn, "clean": clean_burn,
                    "q16": q16_burn, "tid": tid_burn, "u": u_burn, "tau": tau_burn, "zt": zt_burn,
                    "target_v": z1_burn - z0_burn, "ds": ds_burn.to(device), "dc": dc_burn.to(device),
                    "lscale": ls_burn.to(device), "gamma": ga_burn.to(device),
                    "is_pool_c": torch.cat([torch.zeros(n_self, dtype=torch.bool), torch.ones(n_pc, dtype=torch.bool)]).to(device),
                    "generator": generator, "step": step_num}

        def _burn_backward(batch, target_model=model, target_opt=opt, target_ema=ema,
                           target_swd_critic=swd_critic):
            if r4_should_stop is not None and r4_should_stop():
                raise InterruptedError("P deadline reached during burn/calibration")
            burn_rng = batch["generator"]
            with torch.random.fork_rng(devices=[torch.device(device).index or 0] if str(device).startswith("cuda") else []):
                burn_seed = SEED_V34 + seed_offset + 100000 + int(torch.randint(2**30, (), generator=burn_rng))
                torch.manual_seed(burn_seed)
                if str(device).startswith("cuda"):
                    torch.cuda.manual_seed_all(burn_seed)
                result = run_pcore_train_step(
                    model=target_model, opt=target_opt, ema=target_ema,
                    params_list=list(target_model.parameters()), swd_critic=target_swd_critic,
                    w_luma=w_luma, b_luma=b_luma, z1=batch["z1"], zt=batch["zt"],
                    target_v=batch["target_v"], y16=batch["y16"], y16_aug=batch["y16_aug"],
                    y16_clean_m=batch["clean"], q16_aug=batch["q16"], tid=batch["tid"], u_in=batch["u"],
                    tau=batch["tau"], ds=batch["ds"], dc=batch["dc"], lscale=batch["lscale"],
                    gamma_b=batch["gamma"], micro=micro, accum=accum, swd_micro=swd_micro,
                    step=batch["step"],
                    seed_base=SEED_V34 + seed_offset + batch["step"], use_adapter=use_adapter, q32_hi_aug=None,
                    r4_y16_full_batch=r4_y16_full_batch, r4_is_pool_c=batch["is_pool_c"],
                    r4_y_mode=r4_y_mode, r4_swd_policy=(r5_swd_policy if r5_enabled else r4_swd_policy),
                    y16_coefficient=r5_y16_coefficient,
                    r4_swd_jacobian_power=r4_swd_jacobian_power,
                    r4_swd_min_tau=r4_swd_min_tau, r4_pixel_cap_ratio=r4_pixel_cap_ratio,
                    r4_swd_sample_micro=r4_swd_sample_micro, r4_swd_period=r4_swd_period,
                    r4_swd_rotate_groups=r4_swd_rotate_groups,
                    r4_perform_optimizer_step=False, r4_update_ema=False,
                    r4_active=True, device=device,
                )
                return result[0]

        if r4_calibration_only:
            def batch_factory(stream):
                generator = torch.Generator().manual_seed(SEED_V34 + seed_offset + (71119 if stream == "burn" else 81119))
                return (_build_train_batch(i, generator) for i in range(1, max(r4_burn_steps, 20) + 1))
            calibration = calibrate_muon_relative_lr(
                model, batch_factory=batch_factory,
                backward_step=lambda shadow, shadow_opt, batch: _burn_backward(batch, shadow, shadow_opt),
                lr=lr if r4_lr is None else r4_lr, betas=r4_betas or (0.9, 0.99),
                weight_decay=1e-4 if r4_weight_decay is None else r4_weight_decay,
                burn_steps=r4_burn_steps, steps=20, grad_clip_norm=None,
                parameter_group_multipliers=r4_parameter_groups)
            calibration.update({"recipe": recipe, "init_sha256": init_sha, "full_objective": True})
            if r4_calibration_path is None:
                raise ValueError("calibration-only requires an explicit artifact path")
            atomic_save(calibration, r4_calibration_path.with_suffix(".pt"))
            calibration["artifact_sha256"] = sha256_file(r4_calibration_path.with_suffix(".pt"))
            atomic_json(r4_calibration_path, calibration)
            return calibration

        # Keep every implicit augmentation draw in a separate burn-in stream,
        # including Y16 blur/drop which does not accept an explicit Generator.
        with torch.random.fork_rng(devices=[torch.device(device).index or 0] if str(device).startswith("cuda") else []):
            torch.manual_seed(SEED_V34 + seed_offset + 9181)
            if str(device).startswith("cuda"):
                torch.cuda.manual_seed_all(SEED_V34 + seed_offset + 9181)
            burn_report = zero_lr_moments_burn_in(
                model, opt, (_build_train_batch(i, burn_gen) for i in range(1, r4_burn_steps + 1)),
                _burn_backward, steps=r4_burn_steps,
            )
        print(f"[{arm_name}] zero-LR moments burn-in={burn_report}", flush=True)

    print(
        f"[{arm_name}] Start train | params={cfg['total_params']/1e6:.2f}M (pcore={cfg['pcore_params']/1e6:.2f}M, ctrl={cfg['ctrl_params']/1e6:.2f}M) "
        f"| style={style_mode} | adapter={use_adapter} | analytic={analytic_mode} | micro={micro}x{accum}",
        flush=True,
    )

    dose_multiplier = 1.0
    if r4_enabled and r4_schedule == "cosine" and r4_cosine_dose_match:
        dose_lr = lr if r4_lr is None else r4_lr
        dose_multiplier = matched_cosine_peak(dose_lr, r4_schedule_steps or updates,
            0 if r4_warmup_mode == "constant" else r4_warmup_steps, r4_schedule_end_ratio) / dose_lr
    for step in range(start_step + 1, target_steps + 1):
        r6_profile.maybe_start(step)
        if not smoke_steps and r5_should_stop is not None and r5_should_stop():
            _save_resume(step - 1)
            raise InterruptedError(f"P deadline reached before optimizer update {step}")
        if r4_enabled:
            base_lr = lr if r4_lr is None else r4_lr
            multiplier = schedule_multiplier(
                step, warmup_steps=0 if r4_warmup_mode == "constant" else r4_warmup_steps,
                schedule=r4_schedule, schedule_steps=r4_schedule_steps or updates, end_ratio=r4_schedule_end_ratio)
            multiplier *= dose_multiplier
            set_lr_multiplier(opt, multiplier)
            cur_lr = base_lr * multiplier
        elif step <= p_warmup_steps:
            cur_lr = lr * (step / max(1, p_warmup_steps))
        else:
            frac = (step - p_warmup_steps) / float(max(1, updates - p_warmup_steps))
            cur_lr = p_min_lr + 0.5 * (lr - p_min_lr) * (1.0 + math.cos(math.pi * frac))
        if r5_enabled and r5_optimizer == "muon_adamw":
            from src.train.core.optim import set_lr_multiplier
            set_lr_multiplier(opt, cur_lr / lr)
        elif not r4_enabled:
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

        pools = core_cls if (step % 5 != 0) else all_cls
        if r4_paired_rng:
            data_rng, style_rng, aug_rng, drop_rng, noise_rng, tau_rng, swd_rng = p_step_generators(
                r4_seed, step, device=device, data_device=device if r6_zero_copy else "cpu")
            synthetic_q_generator = paired_generator(r4_seed, "p_synthetic_q", step)
        else:
            data_rng = sample_generator if r6_zero_copy else None
            style_rng = drop_rng = noise_rng = tau_rng = data_rng
            aug_rng = None
            swd_rng = torch.Generator(device=device if r6_zero_copy else "cpu").manual_seed(4200000 + step)
        if r6_zero_copy:
            idx_self = torch.cat([ci[torch.randint(0, len(ci), (cnt,), device=device, generator=data_rng)]
                                  for ci, cnt in zip(pools, self_counts)], dim=0)
            p_pick = (torch.randint(0, len(pc_tid), (n_pc,), device=device, generator=data_rng)
                      if n_pc else torch.empty(0, dtype=torch.long, device=device))
            tid = torch.cat([sid_all[idx_self], pc_tid[p_pick]], dim=0)
            real_indices = torch.cat([idx_self, pc_ridx[p_pick]], dim=0)
            z1 = torch.cat([z_all[idx_self], pc_zreal[p_pick]], dim=0).float()
            q16 = torch.cat([q16_all[idx_self], pc_q16[p_pick]], dim=0).float()
        elif r4_paired_rng:
            idx_self = paired_p_indices(pools, batch_size, n_pc, r4_seed, step, device="cpu",
                                        full_counts=paired_full_counts, common_counts=paired_common_counts,
                                        self_counts=self_counts)
            p_pick = (torch.randint(len(pc_tid), (n_pc,), generator=paired_generator(r4_seed, "p_pool_c", step))
                      if n_pc else torch.empty(0, dtype=torch.long))
            z1 = torch.cat([z_all[idx_self], pc_zreal[p_pick]], dim=0).to(device, non_blocking=True).float()
            tid_cpu = torch.cat([sid_all[idx_self], pc_tid[p_pick]], dim=0)
            tid = tid_cpu.to(device, non_blocking=True)
            q16 = torch.cat([q16_all[idx_self], pc_q16[p_pick]], dim=0).to(device, non_blocking=True).float()
            real_indices = torch.cat([idx_self, pc_ridx[p_pick]], dim=0)
        else:
            idx_self = torch.cat([ci[torch.randint(0, len(ci), (cnt,), generator=data_rng)] for ci, cnt in zip(pools, self_counts)], dim=0)
            p_pick = (torch.randint(0, len(pc_tid), (n_pc,), generator=data_rng) if n_pc else torch.empty(0, dtype=torch.long))
            z1 = torch.cat([z_all[idx_self], pc_zreal[p_pick]], dim=0).to(device, non_blocking=True).float()
            tid_cpu = torch.cat([sid_all[idx_self], pc_tid[p_pick]], dim=0)
            tid = tid_cpu.to(device, non_blocking=True)
            q16 = torch.cat([q16_all[idx_self], pc_q16[p_pick]], dim=0).to(device, non_blocking=True).float()
            real_indices = torch.cat([idx_self, pc_ridx[p_pick]], dim=0)
        if n_pc and synthetic_q32 is not None:
            from src.train.core.p_conditions import replace_synthetic_q32
            q16[-n_pc:] = replace_synthetic_q32(q16[-n_pc:], synthetic_q32[p_pick],
                                                r4_pool_synthetic_q_fraction,
                                                generator=synthetic_q_generator).to(device).float()
        y16 = torch.cat([y16_all[idx_self], pc_y16[p_pick]], dim=0)
        is_pool_c = torch.cat([torch.zeros(len(idx_self), dtype=torch.bool, device=device),
                               torch.ones(len(p_pick), dtype=torch.bool, device=device)])
        if not r6_zero_copy:
            y16 = y16.to(device, non_blocking=True).float()
        y16_target = y16.clone() if r4_y_mode == "real" else y16
        if r4_y_mode == "real" and n_pc:
            y16_target[-n_pc:] = pc_y16_real[p_pick].float()
        elif r4_y_mode not in {"src", "skip_pool", "real"}:
            raise ValueError(f"unknown R4 P Y16 mode: {r4_y_mode}")
        if style_mode == "k8":
            u_ex = norm417_all[real_indices].to(device, non_blocking=True).float()
            sub_k = torch.randint(0, 8, (batch_size,), device=device,
                                  generator=style_rng)
            if style_bank_mode == "k1" and r6_zero_copy:
                u_sub = k1_bank[tid].float()
            elif style_bank_mode == "k1":
                u_sub = k1_bank[tid_cpu].to(device, non_blocking=True).float()
            elif r6_zero_copy:
                u_sub = sub_raw417[tid, sub_k].float()
            else:
                u_sub = sub_raw417[tid_cpu, sub_k.cpu()].to(device, non_blocking=True).float()
            u_in = torch.where(torch.rand(batch_size, 1, device=device,
                                          generator=style_rng) < float(style_instance_prob),
                               u_ex, u_sub)
        else:
            assert u_inst_all is not None and knn8_all is not None
            u_self = u_inst_all[real_indices].to(device, non_blocking=True).float()
            nbr_pick = torch.randint(0, 8, (batch_size,), device=device if r6_zero_copy else "cpu",
                                     generator=sample_generator if r6_zero_copy else None)
            u_nbr = u_inst_all[knn8_all[real_indices, nbr_pick]].to(device, non_blocking=True).float()
            w_mix = torch.distributions.Beta(3.0, 1.0).sample((batch_size, 1)).to(device).clamp(0.50, 1.0)
            u_blend = w_mix * u_self + (1.0 - w_mix) * u_nbr
            use_pure = (torch.rand(batch_size, 1, device=device,
                                   generator=sample_generator if r6_zero_copy else None) < 0.50)
            u_in = torch.where(use_pure, u_self, u_blend)

        if use_adapter:
            assert q32_hi_all is not None and pert_vars is not None
            q32_hi = torch.cat([q32_hi_all[idx_self], pc_q32_hi[p_pick]], dim=0).to(device, non_blocking=True).float()
            p_mask = torch.rand(batch_size, device=device if r6_zero_copy else "cpu",
                                generator=sample_generator if r6_zero_copy else None) < 0.30
            if bool(p_mask.any()) and not r6_zero_copy:
                p_pos = p_mask.nonzero().flatten()
                r_ids = real_indices[p_pos]
                v_pick = pert_vars[int(step % len(pert_vars))]
                q16[p_pos.to(device)] = v_pick["q16"][r_ids].to(device, non_blocking=True).float()
                q32_hi[p_pos.to(device)] = v_pick["q32_hi"][r_ids].to(device, non_blocking=True).float()
                y16[p_pos.to(device)] = v_pick["y16"][r_ids].to(device, non_blocking=True).float()
            q32_hi_aug = q32_hi + 0.05 * torch.randn_like(q32_hi)
            q32_hi_aug = q32_hi_aug - q32_hi_aug.mean(dim=(2, 3), keepdim=True)
        else:
            q32_hi_aug = None
        if source32_adapter:
            q32_hi_aug = torch.cat([q32_hi_all[idx_self], pc_q32_hi[p_pick]], 0).to(device).float()

        q16_noise = (torch.randn(q16.shape, device=device, dtype=q16.dtype, generator=aug_rng)
                     if r4_paired_rng else torch.randn_like(q16))
        q16_aug = q16 + 0.06 * q16_noise
        q16_aug = q16_aug - q16_aug.mean(dim=(2, 3), keepdim=True)
        y16_aug, y16_clean_m = (paired_y16_augmentation(y16, aug_rng) if r4_paired_rng
                               else _blur_or_drop_y16(y16, drop_prob=0.40))

        ds = torch.rand(batch_size, device=device, generator=drop_rng) < 0.15
        _u_dc = torch.rand(batch_size, device=device, generator=drop_rng)
        dc = _u_dc < float(drop_content_prob)
        _lscale_raw = 0.25 + 0.75 * torch.rand(batch_size, device=device, generator=drop_rng)
        lscale = torch.where(dc, torch.zeros(batch_size, device=device), _lscale_raw)
        gamma_b = torch.where(
            torch.rand(batch_size, device=device, generator=drop_rng) < 0.40,
            torch.ones(batch_size, device=device),
            0.15 + 0.85 * torch.rand(batch_size, device=device,
                                      generator=drop_rng),
        )

        z0 = torch.randn(z1.shape, device=device, dtype=z1.dtype,
                         generator=noise_rng)
        from src.train.core.p_conditions import sample_train_tau
        tau = sample_train_tau(batch_size, r4_time_sampling_mode if r4_enabled else "uniform",
                               device=device, high_fraction=r4_time_high_fraction,
                               generator=tau_rng)
        if float(drop_content_t_slope) != 0.0:
            _p_dc = (float(drop_content_prob) + float(drop_content_t_slope) * tau).clamp(0.0, 1.0)
            dc = _u_dc < _p_dc
            lscale = torch.where(dc, torch.zeros(batch_size, device=device), _lscale_raw)
        zt = (1.0 - tau).view(batch_size, 1, 1, 1) * z0 + tau.view(batch_size, 1, 1, 1) * z1
        target_v = z1 - z0

        if ecore_tr is not None and priors_a_tr is not None and c64_tr is not None:
            # Incorporate Stage A3 analytic starting distribution for 35% of non-drop_content samples
            a_mask = (torch.rand(batch_size, device=device) < 0.35) & (~dc)
            if bool(a_mask.any()):
                a_pos = a_mask.nonzero().flatten()
                with torch.no_grad():
                    # Pair structure from painting i with random cross-painting start colors
                    perm_j = torch.randint(0, len(z_all), (len(a_pos),))
                    z_src_cross = z_all[perm_j].to(device).float()
                    c64_a = c64_tr[real_indices[a_pos.cpu()]].to(device).float()
                    q16_a = stiefel["train"]["q32"][real_indices[a_pos.cpu()]].to(device).float()
                    lam_a = 0.65 + 0.25 * torch.rand(len(a_pos), device=device)
                    ze_a = ecore_tr(
                        z_src_cross, c64_a, q16_a, tid[a_pos], lam_a,
                        raw_stats_tr, priors_ec_tr, noise=torch.randn_like(z_src_cross),
                    )
                    ze_mod = reconstruct_analytic_draft(ze_a, tid[a_pos], priors_a_tr, mode=analytic_mode)
                tau0_a = 0.60 + 0.20 * torch.rand(len(a_pos), device=device)
                s_a = torch.rand(len(a_pos), device=device)
                tau_br, zt_br, tv_br = sample_analytic_bridge_segment(z1[a_pos], z0[a_pos], ze_mod, tau0_a, s_a)
                tau[a_pos] = tau_br
                zt[a_pos] = zt_br
                target_v[a_pos] = tv_br

        step_stats = {}
        phuber_acc, st_acc, pix_val, gn = run_pcore_train_step(
            model=model, opt=opt, ema=ema, params_list=params_list, swd_critic=swd_critic,
            w_luma=w_luma, b_luma=b_luma,
            z1=z1, zt=zt, target_v=target_v,
            y16=y16_target, y16_aug=y16_aug, y16_clean_m=y16_clean_m, q16_aug=q16_aug,
            tid=tid, u_in=u_in, tau=tau, ds=ds, dc=dc, lscale=lscale, gamma_b=gamma_b,
            micro=micro, accum=accum, swd_micro=swd_micro, step=step,
            seed_base=(derive_seed(r4_seed, "p_loss_projection") if r4_paired_rng
                       else SEED_V34 + seed_offset if r4_enabled else SEED_V34),
            use_adapter=use_adapter, q32_hi_aug=q32_hi_aug, device=device,
            r4_y16_full_batch=(r5_y16_full_batch if r5_enabled else r4_y16_full_batch), r4_is_pool_c=is_pool_c,
            r4_y_mode=r4_y_mode, r4_swd_policy=(r5_swd_policy if r5_enabled else r4_swd_policy),
            y16_coefficient=r5_y16_coefficient,
            r4_swd_jacobian_power=r4_swd_jacobian_power,
            r4_swd_min_tau=r4_swd_min_tau,r4_pixel_cap_ratio=(r5_pixel_cap_ratio if r5_enabled else r4_pixel_cap_ratio),
            r4_swd_sample_micro=r4_swd_sample_micro,r4_swd_period=r4_swd_period,
            r4_swd_rotate_groups=r4_swd_rotate_groups,
            swd_cond_mode=swd_cond_mode,
            r4_ema_decay=r4_ema_decay if r4_enabled else p_ema_decay,
            grad_clip=1.0 if r4_enabled else p_grad_clip,
            r4_active=r4_enabled or r5_enabled,
            pixel_generator=swd_rng, training_stats=step_stats,
            disable_s10_swd=disable_s10_swd, disable_y16=disable_y16,
            r4_update_ema=not r7_online_only, defer_metric_sync=r5_enabled,
            compute_dtype=r6_compute_dtype if r6_zero_copy else "bf16",
        )
        if r5_enabled and not r7_online_only:
            with torch.no_grad():
                for item in r5_shadows:
                    spec, shadow = item["spec"], item["state"]
                    beta = (float(spec["beta"]) if spec["kind"] == "fixed" else
                            min(float(spec["beta"]), max(0.0, 1.0 - 2.0 / step)))
                    update_shadow(shadow, model, beta)
        if tail_swa is not None:
            tail_swa.update(model, step)
        if trajectory is not None and smoke_steps == 0:
            trajectory.save(model, step)
        r6_profile.step()
        if not r6_zero_copy and (step == 1 or step % 400 == 0 or step == target_steps):
            if r4_paired_rng:
                record_p_rng_trace(run_dir, r4_seed, step, {
                    "self_indices": idx_self, "common_self_indices": idx_self[:batch_size - round(batch_size * .15)],
                    "pool_pick": p_pick, "real_indices": real_indices, "target_style": tid,
                    "style_417": u_in, "style_subcluster": sub_k, "tau": tau, "noise": z0,
                    "common_target_style": tid[:batch_size - round(batch_size * .15)],
                    "common_style_417": u_in[:batch_size - round(batch_size * .15)],
                    "common_y16_aug": y16_aug[:batch_size - round(batch_size * .15)],
                    "common_q32_aug": q16_aug[:batch_size - round(batch_size * .15)],
                    "q32_aug": q16_aug, "y16_aug": y16_aug, "y16_clean_mask": y16_clean_m,
                    "drop_style": ds, "drop_content": dc, "layout_scale": lscale, "gamma": gamma_b,
                    **({"source32": q32_hi_aug} if source32_adapter else {}),
                }, {**step_stats, "policy": r5_swd_policy, "disabled": disable_s10_swd,
                    "pool_c_fraction": r4_pool_c_fraction,
                    **({"y16_input": y16_input, "q32_input": q32_input,
                        "source32_adapter": source32_adapter, "source32_input": source32_input}
                       if not y16_input or not q32_input or source32_adapter else {})}, batch_size=batch_size)
            dt = (time.monotonic() - t0) / max(1, step - start_step)
            print(
                f"[{arm_name}] {step:4d}/{target_steps} phuber={float(phuber_acc):.4f} st={float(st_acc):.4f} "
                f"pix={float(pix_val):.4f} gn={float(gn):.2f} ({dt:.3f}s/st)",
                flush=True,
            )
            with (run_dir / "cond_diag.jsonl").open("a", encoding="utf-8") as _df:
                _full = float((~dc & ~ds).float().mean().item())
                _sonly = float((dc & ~ds).float().mean().item())
                _conly = float((~dc & ds).float().mean().item())
                _uncond = float((dc & ds).float().mean().item())
                _df.write(json.dumps({
                    "step": int(step), "dc": float(dc.float().mean().item()),
                    "ds": float(ds.float().mean().item()), "tau_mean": float(tau.mean().item()),
                    "full": _full, "style_only": _sonly, "content_only": _conly, "uncond": _uncond,
                    "phuber": float(phuber_acc), "st": float(st_acc), "pix": float(pix_val), "gn": float(gn),
                    "swd_cond_mode": str(swd_cond_mode),
                    "pixel_cap_ratio": float(r5_pixel_cap_ratio if r5_enabled else r4_pixel_cap_ratio),
                    "swd_n_content": int(step_stats.get("swd_n_content", 0)),
                    "swd_n_style": int(step_stats.get("swd_n_style", 0)),
                    "main_grad_norm": float(step_stats.get("main_grad_norm", 0.0)),
                    "pixel_grad_norm": float(step_stats.get("pixel_grad_norm", 0.0)),
                    "pixel_scale": float(step_stats.get("pixel_scale", 0.0)),
                }) + "\n")
        if r7_online_only and step % 100 == 0:
            atomic_json(run_dir / "train_progress.json", {
                "arm": arm_name, "step": step, "updates": target_steps,
                "elapsed_sec": time.monotonic() - t0,
                "seconds_per_update": (time.monotonic() - t0) / max(1, step - start_step),
                "peak_memory_gb": torch.cuda.max_memory_allocated(device) / 1024**3,
                "status": "RUNNING"})

        active_checkpoint_interval = r4_checkpoint_interval if r4_enabled else checkpoint_interval
        stop_requested = bool((r5_should_stop is not None and r5_should_stop()) or
                              (r4_should_stop is not None and r4_should_stop()))
        if r6_zero_copy and smoke_steps == 0 and r6_archive_checkpoints and (
                step % r5_checkpoint_interval == 0 or stop_requested):
            torch.cuda.synchronize(device)
            _save_resume(step)
            atomic_json(run_dir / "train_progress.json", {"arm": arm_name, "step": step,
                        "updates": target_steps,
                        "status": "STOP_REQUESTED" if stop_requested else "RUNNING"})
        elif r6_zero_copy and smoke_steps == 0 and (step % r5_checkpoint_interval == 0 or stop_requested):
            torch.cuda.synchronize(device)
            _save_resume(step)
            atomic_json(run_dir / "train_progress.json", {"arm": arm_name, "step": step,
                        "updates": target_steps, "status": "STOP_REQUESTED" if stop_requested else "RUNNING"})
        elif r5_enabled and r7_online_only and resume_interval_updates > 0 and smoke_steps == 0 and (step % resume_interval_updates == 0 or stop_requested):
            _save_resume(step)
            atomic_json(run_dir / "train_progress.json", {"arm": arm_name, "step": step,
                        "updates": target_steps, "status": "STOP_REQUESTED" if stop_requested else "RUNNING"})
        elif r5_enabled and not r7_online_only and smoke_steps == 0 and (step % r5_checkpoint_interval == 0 or stop_requested):
            _save_resume(step)
            atomic_json(run_dir / "train_progress.json", {"arm": arm_name, "step": step,
                        "updates": target_steps, "status": "STOP_REQUESTED" if stop_requested else "RUNNING"})
        elif not r5_enabled and smoke_steps == 0 and ((step % active_checkpoint_interval == 0 and step < target_steps) or stop_requested):
            _save_resume(step)
            if r4_enabled:
                atomic_json(run_dir / "train_progress.json", {"arm": arm_name, "step": step,
                           "updates": target_steps, "elapsed_sec": time.monotonic() - t0,
                           "grad_norm": float(gn), "phuber": float(phuber_acc), "y16": float(st_acc), "swd": float(pix_val),
                           "status": "STOP_REQUESTED" if stop_requested else "RUNNING"})
        if stop_requested and smoke_steps == 0:
            if r7_online_only and resume_interval_updates == 0:
                raise InterruptedError(f"P interrupted after update {step}; no full resume is configured")
            if r7_online_only and resume_interval_updates > 0 and step % resume_interval_updates != 0:
                _save_resume(step)
            elif r5_enabled and not r7_online_only and not r6_archive_checkpoints and step % r5_checkpoint_interval != 0:
                _save_resume(step)
            raise InterruptedError(f"P arm stopped safely after optimizer step {step}; resume saved to {resume_p}")

    vram_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3) if str(device).startswith("cuda") else 0.0
    tot_gb = vram_total_gb(device)
    print(f"[{arm_name}] Peak VRAM = {vram_gb:.2f} / {tot_gb:.1f} GB ({(100.0 * vram_gb / tot_gb) if tot_gb > 0 else 0:.1f}%)", flush=True)
    elapsed_min = round((time.monotonic() - t0) / 60.0, 2)
    if smoke_steps > 0:
        resume_path = None
        if r7_online_only and resume_interval_updates > 0:
            resume_path = _save_resume(target_steps, final=True)
            from src.train.core.warmstart.weights import verify_resume_smoke
            checked_path = verify_resume_smoke(
                run_dir, model, opt, sample_generator, synthetic_q_generator, restore_rng_state)
            if checked_path != resume_path:
                raise ValueError("P smoke resumed an unexpected checkpoint")
        del model, opt, swd_critic, ema
        torch.cuda.empty_cache()
        return {"arm": arm_name, "cfg": cfg, "run_dir": str(run_dir),
                "peak_vram_gb": round(vram_gb, 3), "elapsed_min": elapsed_min,
                **({"full_resume": str(resume_path), "full_resume_reloaded": True}
                   if resume_path else {})}

    if r5_should_stop is not None and r5_should_stop() and not r7_online_only:
        raise InterruptedError("P execution deadline reached before final online weights")
    if r7_online_only:
        final_resume = _save_resume(target_steps, final=True) if resume_interval_updates > 0 else None
        if trajectory is not None:
            trajectory.save(model, target_steps, force=True)
        state = cpu_snapshot(model.state_dict())
        atomic_torch_save(run_dir / "online.pt", {"ema": state, "cfg": cfg, "step": target_steps,
                          "weight_type": "online", "recipe": recipe, "init_sha256": r5_init_sha})
        atomic_json(run_dir / "train_progress.json", {"arm": arm_name, "step": target_steps,
                    "updates": target_steps, "status": "TRAINED"})
        return {"arm": arm_name, "updates": target_steps, "checkpoint": str(run_dir / "online.pt"),
                "weight_type": "online", "status": "TRAINED",
                **({"resume": str(final_resume)} if final_resume else {}),
                "train_min": elapsed_min, "peak_vram_gb": round(vram_gb, 3)}
    if not r7_online_only:
        final_resume = _save_resume(target_steps, final=True)
    if r5_enabled:
        if r6_archive_checkpoints:
            for spec in r5_ema_specs:
                shadow = ema.state_dict() if spec["name"] == "fixed_996" else next(
                    item["state"] for item in r5_shadows if item["spec"]["name"] == spec["name"])
                atomic_torch_save(run_dir / f"{spec['name']}.pt", {
                    "ema": {key: value.detach().cpu() for key, value in shadow.items()},
                    "cfg": cfg, "step": target_steps, "weight_type": spec["name"],
                    "initialization": "random_step0", "recipe": recipe,
                })
            atomic_json(run_dir / "train_progress.json", {"arm": arm_name, "step": target_steps,
                        "updates": target_steps, "status": "TRAINED"})
            return {"arm": arm_name, "updates": target_steps,
                    "checkpoint": str(final_resume), "train_min": elapsed_min,
                    "peak_vram_gb": round(vram_gb, 3), "status": "TRAINED"}
        if r6_zero_copy:
            torch.cuda.synchronize(device)
        for spec in r5_ema_specs:
            if spec.get("name") == "fixed_996":
                shadow = ema.state_dict()
            else:
                shadow = next(item["state"] for item in r5_shadows if item["spec"]["name"] == spec["name"])
            atomic_torch_save(run_dir / f"{spec['name']}.pt", {
                "ema": {key: value.detach().cpu() for key, value in shadow.items()},
                "cfg": cfg, "step": target_steps, "weight_type": spec["name"],
                "initialization": "random_step0",
                **({} if r6_zero_copy else {"initialization_sha256": r5_init_sha}),
                "recipe": recipe})
        atomic_torch_save(run_dir / "online.pt", {"ema": {key: value.detach().cpu() for key, value in model.state_dict().items()}, "cfg": cfg,
            "step": target_steps, "weight_type": "online",
            **({} if r6_zero_copy else {"initialization_sha256": r5_init_sha}),
            "recipe": recipe})
        atomic_json(run_dir / "train_progress.json", {"arm": arm_name, "step": target_steps,
                    "updates": target_steps, "status": "TRAINED"})
        return {"arm": arm_name, "updates": target_steps,
                **({} if r6_zero_copy else {"initialization_sha256": r5_init_sha}),
                "train_min": elapsed_min, "peak_vram_gb": round(vram_gb, 3),
                "resume": str(final_resume), "status": "TRAINED"}
    r4_final_artifacts = {}
    if r4_enabled:
        atomic_save({"ema": clone_model_state(model), "cfg": cfg, "step": target_steps,
                     "weight_type": "online", "r4_recipe": recipe}, run_dir / f"{arm_name}_online.pt")
    tail_path = None
    if tail_swa is not None and tail_swa.count:
        tail_path = run_dir / f"{arm_name}_tailswa.pt"
        atomic_save({"ema": tail_swa.averaged_state(model), "cfg": cfg, "step": target_steps,
                     "weight_type": "tail_swa", "r4_recipe": recipe,
                     "tail_swa_meta": {"start_after": tail_swa.start_after, "stride": tail_swa.stride,
                                       "count": tail_swa.count, "last_step": tail_swa.last_step}}, tail_path)
    ema_state = clone_model_state(ema) if r4_enabled else ema.state_dict()
    atomic_save({
        "ema": ema_state,
        "cfg": cfg,
        "step": target_steps,
        "train_min": elapsed_min,
        "peak_vram_gb": round(vram_gb, 3),
        "nodino": True,
        **({"r4_recipe": recipe, "weight_type": "ema"} if r4_enabled else {}),
    }, ckpt_p)
    if resume_p.exists():
        resume_p.unlink()
    del model, opt, swd_critic, ema
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "arm": arm_name,
        "ckpt": str(ckpt_p),
        "run_dir": str(run_dir),
        "cfg": cfg,
        "train_min": elapsed_min,
        "peak_vram_gb": round(vram_gb, 3),
        "resume": str(final_resume),
        **({"tail_swa": str(tail_path) if tail_path else None,
            "online": str(run_dir / f"{arm_name}_online.pt")} if r4_enabled else {}),
    }


from src.train.core.recipes.p_core import train_pcore_v35


# Archived V34/R4 modules retain their historical function name.
train_pcore_v34 = _train_pcore_v34_impl
