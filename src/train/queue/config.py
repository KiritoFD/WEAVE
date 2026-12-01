"""Frozen experiment contracts and explicit candidate configuration."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
import json

from src.utils.runtime import REPO


@dataclass(frozen=True)
class AssetPaths:
    ecore: str = "runs/v32_nodino/ecore/ECore_NoDINO/ECore_NoDINO_final.pt"
    pcore: str = "runs/v34_frontier/stage_c/C2_44m_q32/C2_44m_q32_final.pt"
    s10: str = "deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt"
    ccf_pool: str = "runs/v18/cache/ccf_pool_cache.pt"
    test750_struct: str = "runs/v18/cache/test750_struct_cache.pt"
    foundation: str = "runs/v19/cache/v19_foundation.pt"
    e_pool: str = "runs/v28_unified/pools/pool_V22_clean.pt"
    pool_c: str = "runs/v28_unified/pools/pool_C.pt"
    cnx_root: str = "runs/v32_nodino/cache"
    eval_sources: str = "runs/v9_local_4070/cache/n2c_z.pt"
    cnx_stiefel: str = "runs/v32_nodino/cache/cnx_stiefel_cache.pt"
    cnx_bank: str = "runs/v32_nodino/cache/k8_cnx417_bank.pt"
    e_raw_stats: str = "runs/v32_nodino/cache/ecore_raw_stats_cnx417.pt"
    raw_condition_cache: str = "runs/r4_recipe_tuning/assets/raw_condition_cache.pt"
    raw_pixel_cache: str = "runs/r4_recipe_tuning/assets/raw_pixel_cache.pt"

    def resolve(self, root: Path = REPO) -> dict[str, Path]:
        return {key: root / value for key, value in asdict(self).items()}


@dataclass(frozen=True)
class RunConfig:
    # `original` is a one-field rollback: retain original checkpoints and run
    # only the frozen legacy schedule control. Candidate weights always live
    # in a separate R4 output tree and are never promoted automatically.
    profile: str = "r4_candidate"
    switches: dict[str, bool] = field(default_factory=lambda: {
        "continuous_schedule": True,
        "p_a3_router": False,
        "p_full_batch_y16": True,
        "p_swd_sampling": True,
        "p_endpoint_jacobian": True,
        "e_endpoint_barycenter": True,
        "e_raw_pixel_target": False,
        "e_pixel_gradient_cap": True,
        "e_mid_lambda_weight": True,
        "p_warmstart_training": True,
        "e_warmstart_training": True,
        "optimizer_tuning": True,
        "zero_lr_burn_in": True,
        "tail_swa": True,
        "muon": True,
    })
    wall_hours: float = 16.0
    device: str = "cuda:0"
    gpu_min_free_mib: int = 20480
    gpu_max_utilization_pct: int = 5
    seed: int = 20261129
    output_dir: str = "runs/r4_recipe_tuning"
    eval_levels_e: tuple[float, ...] = (0.50, 0.60, 0.75)
    eval_levels_p: tuple[float, ...] = (0.60, 0.85, 1.25)
    eval_levels_r1: tuple[float, ...] = (1.05, 1.15, 1.30, 1.35)
    eval_batch: int = 24
    p_updates: int = 600
    e_updates: int = 500
    p_batch: int = 128
    p_micro: int = 64
    e_batch: int = 96
    e_micro: int = 32
    e_pixel_micro: int = 4
    safety_reserve_min: float = 25.0
    checkpoint_interval_steps: int = 200
    retain_resume_count: int = 2
    burn_steps: int = 25
    warmup_steps: int = 50
    grad_clip_p: float = 1.0
    grad_clip_e: float = 1.5
    p_lr: float = 1.5e-5
    p_betas: tuple[float, float] = (0.9, 0.99)
    p_weight_decay: float = 1e-4
    p_ema_decay: float = 0.996
    e_lr: float = 3e-5
    e_betas: tuple[float, float] = (0.5, 0.99)
    e_weight_decay: float = 1.5e-4
    e_ema_decay: float = 0.994
    p_optimizer: str = "adamw"
    p_muon_calibration_path: str = "runs/r4_recipe_tuning/calibration/p_muon.json"
    e_optimizer: str = "adamw"
    e_muon_calibration_path: str = "runs/r4_recipe_tuning/calibration/e_muon.json"
    p_swd_policy: str = "first6"
    p_swd_jacobian_power: float = 0.0
    p_y_mode: str = "src"
    e_texture_target: str = "interpolated"
    e_pixel_cap_ratio: float = 0.0
    enable_burn_in: bool = True
    enable_tail_swa: bool = True
    assets: AssetPaths = field(default_factory=AssetPaths)

    def validate(self) -> None:
        if self.profile not in {"original", "r4_candidate"}:
            raise ValueError(f"unsupported profile: {self.profile}")
        if not isinstance(self.switches, dict) or any(not isinstance(v, bool) for v in self.switches.values()):
            raise ValueError("switches must be a mapping of names to booleans")
        if self.wall_hours <= 0 or self.eval_batch <= 0:
            raise ValueError("wall_hours and eval_batch must be positive")
        if self.gpu_min_free_mib <= 0 or not 0 <= self.gpu_max_utilization_pct <= 100:
            raise ValueError("GPU free-memory threshold must be positive and utilization threshold in [0,100]")
        if self.p_swd_policy not in {"first6", "random6", "stratified6"}:
            raise ValueError(f"unsupported SWD policy: {self.p_swd_policy}")
        if self.p_y_mode not in {"src", "skip_pool", "real"}:
            raise ValueError(f"unsupported P Y16 mode: {self.p_y_mode}")
        if self.e_texture_target not in {"interpolated", "endpoint_barycenter"}:
            raise ValueError(f"unsupported E texture target: {self.e_texture_target}")
        if not 0 <= self.p_swd_jacobian_power <= 1:
            raise ValueError("P SWD Jacobian power must be in [0, 1]")
        if self.p_micro <= 0 or self.e_micro <= 0 or self.e_pixel_micro <= 0:
            raise ValueError("microbatch sizes must be positive")
        if self.p_updates <= 0 or self.e_updates <= 0 or self.checkpoint_interval_steps <= 0:
            raise ValueError("update count and checkpoint interval must be positive")
        if self.safety_reserve_min < 0 or self.safety_reserve_min * 60 >= self.wall_hours * 3600:
            raise ValueError("safety reserve must be nonnegative and shorter than the run budget")
        if not self.eval_levels_e or not self.eval_levels_p or not self.eval_levels_r1:
            raise ValueError("all formal evaluation level lists must be nonempty")
        if any(level <= 0 for level in (*self.eval_levels_e, *self.eval_levels_p, *self.eval_levels_r1)):
            raise ValueError("evaluation levels must be positive")
        if self.p_optimizer not in {"adamw", "muon_adamw"} or self.e_optimizer not in {"adamw", "muon_adamw"}:
            raise ValueError("optimizer must be adamw or muon_adamw")
        if self.p_batch % self.p_micro or self.e_batch % self.e_micro:
            raise ValueError("effective batch must be divisible by microbatch")

    def write(self, path: Path) -> None:
        self.validate()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def read(cls, path: Path) -> "RunConfig":
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["assets"] = {key: value for key, value in raw.get("assets", {}).items()
                          if key in {item.name for item in fields(AssetPaths)}}
        raw["assets"] = AssetPaths(**raw.get("assets", {}))
        for key in ("p_betas", "e_betas", "eval_levels_e", "eval_levels_p", "eval_levels_r1"):
            if key in raw:
                raw[key] = tuple(raw[key])
        result = cls(**raw)
        result.validate()
        return result
