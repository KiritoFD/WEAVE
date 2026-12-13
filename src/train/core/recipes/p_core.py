"""Stable V35 P adapter; the implementation stays in core.p_core."""
from __future__ import annotations

from pathlib import Path
from typing import Any

def train_pcore_v35(
    arm_name: str,
    run_dir: Path,
    *,
    updates: int = 3500,
    lr: float = 3.0e-4,
    batch_size: int = 128,
    micro: int | None = None,
    betas: tuple[float, float] = (0.9, 0.99),
    weight_decay: float = 1.0e-4,
    ema_decay: float = 0.996,
    warmup_steps: int = 200,
    min_lr: float = 2.0e-5,
    grad_clip: float = 1.0,
    seed_offset: int = 0,
    checkpoint_interval: int = 500,
    pool_c_path: Path | None = None,
    pool_c_fraction: float = .15,
    paired_rng: bool = False,
    seed: int = 42,
    disable_s10_swd: bool = True,
    convnext_path: Path | None = None,
    vgg16_path: Path | None = None,
    s10_path: Path | None = None,
    r5_recipe: dict[str, Any] | None = None,
    r5_ema_specs: tuple[dict, ...] | None = None,
    shared_init_provenance: dict[str, Any] | None = None,
    r5_init_path: Path | None = None,
    r5_warmstart_path: Path | None = None,
    r5_warmstart_sha256: str | None = None,
    provenance: dict[str, Any] | None = None,
    r5_muon_calibration: dict[str, Any] | None = None,
    r5_muon_control_lr: float | None = None,
    r5_muon_control_arm: str = "P00",
    r5_muon_scale: float = 1.0,
    r5_resume_from: Path | None = None,
    r5_resume_slot: str = "latest",
    r5_checkpoint_interval: int = 200,
    r5_should_stop=None,
    smoke_steps: int = 0,
    device: str = "cuda",
    disable_y16: bool = False,
    y16_input: bool = True,
    q32_input: bool = True,
    source32_adapter: bool = False,
    source32_input: bool = True,
    source32_cache_path: Path | None = None,
    r6_zero_copy: bool = False,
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
    r4_seed: int = 42,
    r4_paired_rng: bool = False,
) -> dict[str, Any]:
    """Stable V35 P API; translate clean recipe options into the legacy core once."""
    from src.train.core.p_core import _train_pcore_v34_impl

    values = dict(r5_recipe or {})
    allowed = {"updates", "lr", "batch_size", "eff_batch", "micro", "betas", "weight_decay", "ema_decay", "cache_root",
               "warmup_steps", "min_lr", "grad_clip", "y16_full_batch", "swd_policy",
               "pixel_cap_ratio", "optimizer", "muon_mode", "muon_relative_lr", "muon_momentum",
               "muon_ns_steps", "muon_weight_decay", "muon_weight_decay_mode",
               "muon_scale", "muon_calibration_sha256", "muon_calibration", "muon_control_lr",
               "muon_control_arm", "provenance", "paired_rng", "seed", "run_seed", "pool_c_fraction",
        "resume_interval_updates", "posthoc_beta", "y16_coefficient",
        "drop_content_prob", "drop_content_t_slope", "swd_cond_mode", "style_instance_prob", "style_bank_mode",
        "canonical_assets", "initialization", "warmstart_source_sha256"}
    if set(values) - allowed:
        raise ValueError(f"unknown R5 P recipe fields: {sorted(set(values) - allowed)}")
    if values and r5_init_path is None:
        raise ValueError("R5 P recipe requires its shared random step0 path")
    if provenance is not None and not isinstance(provenance, dict):
        raise TypeError("R5 P provenance must be a JSON object")
    recipe_provenance = values.get("provenance")
    if provenance is not None and recipe_provenance is not None and provenance != recipe_provenance:
        raise ValueError("R5 P provenance argument disagrees with recipe provenance")
    r5_provenance = dict(provenance if provenance is not None else (recipe_provenance or {}))
    if any(not isinstance(key, str) or not isinstance(value, str) for key, value in r5_provenance.items()):
        raise TypeError("R5 P provenance must map string names to string digests")
    if "updates" in values and int(values["updates"]) != updates:
        raise ValueError("R5 P recipe updates must match the full training schedule")
    optimizer = str(values.get("optimizer", "adamw"))
    if optimizer not in {"adamw", "muon_adamw"}:
        raise ValueError(f"unsupported R5 optimizer: {optimizer}")
    if values.get("muon_mode", "relative_rms") != "relative_rms":
        raise ValueError("R5 Muon supports only relative_rms mode")
    if optimizer == "muon_adamw" and (not values.get("muon_calibration") or values.get("muon_control_lr") is None):
        raise ValueError("R5 Muon requires resolved parameter rates and the control LR")
    if "batch_size" in values and "eff_batch" in values:
        raise ValueError("R5 P specify only batch_size or eff_batch")
    lr = float(values.get("lr", lr))
    batch_size = int(values.get("batch_size", values.get("eff_batch", batch_size)))
    micro = values.get("micro", micro)
    betas = tuple(values.get("betas", betas))
    weight_decay = float(values.get("weight_decay", weight_decay))
    ema_decay = float(values.get("ema_decay", ema_decay))
    warmup_steps = int(values.get("warmup_steps", warmup_steps))
    min_lr = float(values.get("min_lr", min_lr))
    grad_clip = float(values.get("grad_clip", grad_clip))
    if "paired_rng" in values:
        paired_rng = bool(values["paired_rng"])
    if "seed" in values:
        seed = int(values["seed"])
    if "run_seed" in values:
        r4_seed = int(values["run_seed"])
    elif not paired_rng:
        r4_seed = int(seed)
    pool_c_fraction = float(values.get("pool_c_fraction", pool_c_fraction))
    drop_content_prob = float(values.get("drop_content_prob", drop_content_prob))
    drop_content_t_slope = float(values.get("drop_content_t_slope", drop_content_t_slope))
    swd_cond_mode = str(values.get("swd_cond_mode", swd_cond_mode))
    style_instance_prob = float(values.get("style_instance_prob", style_instance_prob))
    style_bank_mode = str(values.get("style_bank_mode", style_bank_mode))
    if not 0.0 <= drop_content_prob <= 1.0:
        raise ValueError("P drop_content_prob must be in [0,1]")
    if not 0.0 <= style_instance_prob <= 1.0:
        raise ValueError("P style_instance_prob must be in [0,1]")
    if style_bank_mode not in {"k8", "k1"}:
        raise ValueError("P style_bank_mode must be k8 or k1")
    return _train_pcore_v34_impl(
        arm_name,
        run_dir,
        base_dim=208,
        cond_dim=384,
        style_mode="k8",
        style_bank_mode=style_bank_mode,
        use_adapter=False,
        y16_input=y16_input, q32_input=q32_input,
        source32_adapter=source32_adapter, source32_input=source32_input,
        source32_cache_path=source32_cache_path,
        analytic_mode="A0",
        updates=updates,
        lr=lr,
        batch_size=batch_size,
        micro_batch=micro,
        p_betas=betas,
        p_weight_decay=weight_decay,
        p_ema_decay=ema_decay,
        p_warmup_steps=warmup_steps,
        p_min_lr=min_lr,
        p_grad_clip=grad_clip,
        seed_offset=seed_offset,
        checkpoint_interval=checkpoint_interval,
        r4_pool_c_path=pool_c_path,
        r4_pool_c_fraction=pool_c_fraction,
        r4_paired_rng=paired_rng or r4_paired_rng,
        r4_seed=(seed if paired_rng else r4_seed),
        disable_s10_swd=disable_s10_swd,
        r4_convnext_path=convnext_path,
        r4_vgg16_path=vgg16_path,
        r4_s10_path=s10_path,
        r5_recipe=values if values else None,
        r5_init_path=r5_init_path,
        r5_warmstart_path=r5_warmstart_path,
        r5_warmstart_sha256=r5_warmstart_sha256,
        r5_provenance=r5_provenance,
        r5_ema_specs=r5_ema_specs,
        r5_shared_init_provenance=shared_init_provenance,
        r5_y16_full_batch=bool(values.get("y16_full_batch", False)),
        r5_disable_y16=disable_y16,
        r5_y16_coefficient=float(values.get("y16_coefficient", .10)),
        r5_swd_policy=str(values.get("swd_policy", "first6")),
        r5_pixel_cap_ratio=float(values.get("pixel_cap_ratio", .25)),
        r5_optimizer=optimizer,
        r5_muon_calibration=r5_muon_calibration,
        r5_muon_control_lr=values.get("muon_control_lr"),
        r5_muon_control_arm=str(values.get("muon_control_arm", "P00")),
        r5_muon_scale=r5_muon_scale,
        r5_resume_from=r5_resume_from,
        r5_resume_slot=r5_resume_slot,
        r5_checkpoint_interval=r5_checkpoint_interval,
        r5_should_stop=r5_should_stop,
        r6_zero_copy=r6_zero_copy,
        r6_compute_dtype=r6_compute_dtype,
        r6_channels_last=r6_channels_last,
        r6_fused_adamw=r6_fused_adamw,
        r6_compile_mode=r6_compile_mode,
        r6_cuda_graph=r6_cuda_graph,
        r6_archive_checkpoints=r6_archive_checkpoints,
        r7_online_only=r7_online_only,
        r7_trajectory_interval=r7_trajectory_interval,
        resume_interval_updates=resume_interval_updates,
        drop_content_prob=drop_content_prob,
        drop_content_t_slope=drop_content_t_slope,
        swd_cond_mode=swd_cond_mode,
        style_instance_prob=style_instance_prob,
        smoke_steps=smoke_steps,
        device=device,
    )
