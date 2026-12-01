"""JSON configuration for the E-Core pixel objective study."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ObjectiveArm:
    disable_pixel_level: bool
    disable_patch_swd: bool
    disable_moment_matching: bool
    disable_gss: bool
    gan_enabled: bool


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    schema: str
    updates: int
    seed: int
    generator_seed: int
    discriminator_seed: int
    train_rng_seed: int
    effective_batch: int
    micro: int
    pixel_micro: int
    lr: float
    discriminator_lr: float
    betas: tuple[float, float]
    weight_decay: float
    discriminator_weight_decay: float
    ema_decay: float
    warmup: int
    minimum_lr_ratio: float
    generator_grad_clip: float
    discriminator_grad_clip: float
    pixel_weight: float
    gan_weight: float
    gan_start: int
    gan_ramp: int
    w_mom: float
    w_vgg_swd: float
    w_cnx_swd: float
    w_gss: float
    w_lcn: float
    checkpoint_interval: int
    eval_levels: tuple[float, ...]
    bootstrap_seed: int
    bootstrap_draws: int
    default_arms: tuple[str, ...]
    objective_arms: dict[str, ObjectiveArm]
    source: str
    bundle: str
    vgg: str
    output: str
    assets: dict[str, str]
    resume_arm: str | None = None


def load_config(path: Path) -> TrainingConfig:
    fields = json.loads(path.read_text(encoding="utf-8-sig"))
    fields["betas"] = tuple(fields["betas"])
    fields["eval_levels"] = tuple(fields["eval_levels"])
    fields["default_arms"] = tuple(fields["default_arms"])
    fields["objective_arms"] = {name: ObjectiveArm(**arm) for name, arm in fields["objective_arms"].items()}
    return TrainingConfig(**fields)
