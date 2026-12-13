"""Validated JSON configuration for the original V35 E/P training paths."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import math
from pathlib import Path
import os


@dataclass(frozen=True)
class AssetPaths:
    eval_ecore_checkpoint: str = "runs/v32_nodino/ecore/ECore_NoDINO/ECore_NoDINO_final.pt"
    s10: str = "deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt"
    pool_c: str = "runs/v28_unified/pools/pool_C.pt"
    convnext: str = "@asset/eval_cache/torch/hub/checkpoints/convnext_tiny-983f1562.pth"
    vgg16: str = "@asset/eval_cache/torch/hub/checkpoints/vgg16-397923af.pth"
    source32_cache: str = "runs/v33_semantic_control/cache/v33_q64_hi32_cache.pt"

    def resolve(self, root: Path) -> dict[str, Path]:
        import paths
        torch_home = Path(os.environ.get("TORCH_HOME", "").strip() or Path.home() / ".cache/torch")
        def resolve_weight(value: str) -> Path:
            filename = value[len("@weights/"):]
            candidates = (Path(paths.eval_cache_root()) / "torch/hub/checkpoints" / filename,
                          torch_home / "hub/checkpoints" / filename)
            return next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
        return {key: (resolve_weight(value) if value.startswith("@weights/")
                      else Path(paths.resolve_config_path(value)) if value.startswith("@asset/")
                      else Path(value) if Path(value).is_absolute() else root / value)
                for key, value in asdict(self).items()}

    def validate(self) -> None:
        if any(not isinstance(value, str) or not value for value in asdict(self).values()):
            raise TypeError("asset paths must be nonempty JSON strings")


@dataclass(frozen=True)
class PCoreConfig:
    updates: int = 3500
    lr: float = 3e-4
    batch_size: int = 128
    micro: int | None = None
    betas: tuple[float, float] = (0.9, 0.99)
    weight_decay: float = 1e-4
    ema_decay: float = 0.996
    warmup_steps: int = 200
    min_lr: float = 2e-5
    grad_clip: float = 1.0
    seed_offset: int = 200
    checkpoint_interval: int = 500
    archive_checkpoints: bool = False
    # Ablation switch: skip the high-t S10/VGG/ConvNeXt image-space SWD branch.
    disable_s10_swd: bool = True
    optimizer: str = "adamw"
    muon_calibration_path: str | None = None
    muon_control_arm: str = "P00"
    muon_control_lr: float | None = None
    muon_scale: float = 1.0
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    muon_mode: str = "relative_rms"
    muon_weight_decay_mode: str = "adamw_matched"
    y16_full_batch: bool = False
    disable_y16: bool = False
    y16_coefficient: float = 0.10
    y16_input: bool = True
    q32_input: bool = True
    source32_adapter: bool = False
    source32_input: bool = True
    swd_policy: str = "first6"
    pixel_cap_ratio: float = 0.25
    compute_dtype: str = "bf16"
    channels_last: bool = True
    fused_adamw: bool = True
    compile_mode: str = "none"
    cuda_graph: bool = False
    r6_zero_copy: bool = False
    paired_rng: bool = False
    run_seed: int | None = None
    pool_c_fraction: float = 0.15
    ema_weights: tuple[str, ...] = ()
    online_only: bool = False
    trajectory_interval: int = 0
    resume_interval_updates: int = 200
    posthoc_beta: float = 0.996
    drop_content_prob: float = 0.30
    drop_content_t_slope: float = 0.0
    swd_cond_mode: str = "content_only"
    style_instance_prob: float = 0.75
    style_bank_mode: str = "k8"
    canonical_assets: bool = False
    init_from_weights: str | None = None
    init_from_weights_sha256: str | None = None

    def validate(self) -> None:
        _validate_optimization(self)
        if not 0 <= self.posthoc_beta < 1:
            raise ValueError("posthoc_beta must be in [0,1)")
        if (isinstance(self.drop_content_prob, bool)
                or not isinstance(self.drop_content_prob, (int, float))
                or not math.isfinite(self.drop_content_prob)
                or not 0 <= self.drop_content_prob <= 1):
            raise ValueError("P drop_content_prob must be finite and in [0,1]")
        if (isinstance(self.style_instance_prob, bool)
                or not isinstance(self.style_instance_prob, (int, float))
                or not math.isfinite(self.style_instance_prob)
                or not 0 <= self.style_instance_prob <= 1):
            raise ValueError("P style_instance_prob must be finite and in [0,1]")
        if (isinstance(self.drop_content_t_slope, bool)
                or not isinstance(self.drop_content_t_slope, (int, float))
                or not math.isfinite(self.drop_content_t_slope)):
            raise ValueError("P drop_content_t_slope must be finite")
        if not isinstance(self.style_bank_mode, str) or self.style_bank_mode not in {"k8", "k1"}:
            raise ValueError("P style_bank_mode must be k8 or k1")
        if type(self.canonical_assets) is not bool:
            raise TypeError("P canonical_assets must be a JSON boolean")
        _validate_warmstart(self.init_from_weights, self.init_from_weights_sha256, "P")
        if not isinstance(self.swd_cond_mode, str) or self.swd_cond_mode not in {"content_only", "split_3_3", "style_only_6"}:
            raise ValueError("P swd_cond_mode must be content_only, split_3_3, or style_only_6")
        if self.online_only and self.ema_weights:
            raise ValueError("online-only P cannot maintain EMA weights")
        if self.resume_interval_updates < 0 or self.online_only and self.trajectory_interval <= 0:
            raise ValueError("P resume interval must be nonnegative; online trajectory interval must be positive")
        if self.run_seed is not None and (type(self.run_seed) is not int or self.run_seed < 0):
            raise ValueError("P run_seed must be a nonnegative integer")
        if not isinstance(self.disable_s10_swd, bool):
            raise TypeError("P disable_s10_swd must be a JSON boolean")
        if not isinstance(self.y16_full_batch, bool):
            raise TypeError("P y16_full_batch must be a JSON boolean")
        if not isinstance(self.disable_y16, bool):
            raise TypeError("P disable_y16 must be a JSON boolean")
        if not math.isfinite(self.y16_coefficient) or self.y16_coefficient < 0:
            raise ValueError("P y16_coefficient must be finite and nonnegative")
        if any(type(value) is not bool for value in
               (self.y16_input, self.q32_input, self.source32_adapter, self.source32_input)):
            raise TypeError("P architecture switches must be JSON booleans")
        if not self.source32_adapter and not self.source32_input:
            raise ValueError("source32_input=false requires the matched pure32 adapter")
        if self.r6_zero_copy and (not self.y16_input or not self.q32_input or self.source32_adapter):
            raise ValueError("C3 architecture arms require the R5 scratch path")
        if type(self.archive_checkpoints) is not bool:
            raise TypeError("P archive_checkpoints must be a JSON boolean")
        if self.optimizer not in {"adamw", "muon_adamw"}:
            raise ValueError("unsupported P optimizer")
        if self.muon_calibration_path is not None and not isinstance(self.muon_calibration_path, str):
            raise TypeError("P muon_calibration_path must be a string")
        if self.muon_control_lr is not None and (not math.isfinite(self.muon_control_lr) or self.muon_control_lr <= 0):
            raise ValueError("P muon_control_lr must be finite and positive")
        if self.optimizer == "muon_adamw" and self.muon_control_lr is None:
            raise ValueError("P Muon requires a declared control LR")
        if not math.isfinite(self.muon_scale) or self.muon_scale <= 0:
            raise ValueError("P muon_scale must be finite and positive")
        if self.optimizer == "muon_adamw" and not self.disable_s10_swd:
            raise ValueError("R5 P Muon arms must keep S10 SWD disabled")
        if self.optimizer == "muon_adamw" and self.muon_control_arm not in {"P00", "P01"}:
            raise ValueError("P Muon control must be P00 or P01")
        if not isinstance(self.muon_control_arm, str) or not self.muon_control_arm:
            raise TypeError("P muon_control_arm must name an AdamW control arm")
        if (not 0 < self.muon_momentum < 1 or self.muon_ns_steps <= 0
                or self.muon_mode != "relative_rms"
                or self.muon_weight_decay_mode not in {"none", "adamw_matched"}):
            raise ValueError("invalid P Muon momentum, Newton-Schulz steps or decay mode")
        if self.swd_policy not in {"first6", "uniform6"} or not 0 <= self.pixel_cap_ratio <= 1:
            raise ValueError("invalid P SWD policy or pixel_cap_ratio")
        if self.micro is not None and (self.micro <= 0 or self.batch_size % self.micro):
            raise ValueError("P micro must be positive and divide batch_size")
        if not 0 <= self.min_lr <= self.lr:
            raise ValueError("P min_lr must be between zero and lr")
        if self.compute_dtype not in {"bf16", "fp32"} or self.compile_mode not in {"none", "model", "regional"}:
            raise ValueError("invalid P runtime precision or compile mode")
        if any(type(value) is not bool for value in (self.channels_last, self.fused_adamw, self.cuda_graph, self.r6_zero_copy, self.paired_rng)):
            raise TypeError("P runtime switches must be JSON booleans")
        if not 0 <= self.pool_c_fraction <= 1:
            raise ValueError("P pool_c_fraction must be in [0,1]")
        if self.paired_rng and self.r6_zero_copy:
            raise ValueError("paired RNG requires the R5 scratch path")
        if self.ema_weights and (len(self.ema_weights) != 6 or "fixed_996" not in self.ema_weights):
            raise ValueError("P EMA contract must select six tracks including fixed_996")


@dataclass(frozen=True)
class ECoreConfig:
    architecture: str = "unet"
    source_gate_mode: str = "release"
    spatial_route: bool = True
    chroma_scale: float = 0.35
    noise_scale: float = 0.12
    teacher_pool_path: str | None = None
    teacher_pool_sha256: str | None = None
    priors_path: str | None = None
    teacher_pair_fraction: float = 1.0
    teacher_pair_seed: int = 20261130
    updates: int = 2800
    lr: float = 4.5e-4
    discriminator_lr: float = 2e-4
    batch_size: int = 96
    micro: int = 32
    pixel_micro: int = 4
    betas: tuple[float, float] = (0.5, 0.99)
    discriminator_betas: tuple[float, float] = (0.5, 0.99)
    weight_decay: float = 1.5e-4
    discriminator_weight_decay: float = 1e-4
    ema_decay: float = 0.994
    warmup_steps: int = 150
    min_lr_ratio: float = 0.08
    grad_clip: float = 1.5
    discriminator_grad_clip: float = 2.0
    pixel_weight: float = 0.38
    adversarial_weight: float = 0.05
    adversarial_start: int = 350
    adversarial_ramp: int = 300
    seed_offset: int = 0
    optimizer: str = "adamw"
    muon_calibration_path: str | None = None
    muon_control_arm: str = "E00"
    muon_control_lr: float | None = None
    muon_scale: float = 1.0
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    muon_mode: str = "relative_rms"
    muon_weight_decay_mode: str = "adamw_matched"
    disable_patch_swd: bool = False
    disable_moment_matching: bool = False
    include_vgg_discriminator: bool = True
    disable_gss: bool = False
    disable_lcn: bool = False
    include_gan_discriminator: bool = True
    include_cnx_discriminator: bool = True
    canonical_assets: bool = False
    style_scale: float = 1.0
    checkpoint_interval: int = 200
    compute_dtype: str = "bf16"
    channels_last: bool = True
    fused_adamw: bool = True
    compile_mode: str = "none"
    cuda_graph: bool = False
    r6_zero_copy: bool = False
    paired_rng: bool = False
    run_seed: int = 42
    ema_weights: tuple[str, ...] = ()
    online_only: bool = False
    trajectory_interval: int = 0
    resume_interval_updates: int = 200
    posthoc_beta: float = 0.990
    pixel_stratified: bool = False
    init_from_weights: str | None = None
    init_from_weights_sha256: str | None = None

    def validate(self) -> None:
        _validate_optimization(self)
        _validate_warmstart(self.init_from_weights, self.init_from_weights_sha256, "E")
        if not 0 <= self.posthoc_beta < 1:
            raise ValueError("posthoc_beta must be in [0,1)")
        if type(self.pixel_stratified) is not bool:
            raise TypeError("pixel_stratified must be boolean")
        if self.architecture not in {"unet", "flat_matched"}:
            raise ValueError("C2 architecture must be unet or the matched16 flat")
        if not 0.0 <= self.chroma_scale <= 1.0 or not 0.0 <= self.noise_scale <= 1.0:
            raise ValueError("E chroma_scale/noise_scale must be in [0,1]")
        if self.teacher_pool_path is not None and not isinstance(self.teacher_pool_path, str):
            raise TypeError("teacher_pool_path must be a string or null")
        if self.teacher_pool_sha256 is not None and not isinstance(self.teacher_pool_sha256, str):
            raise TypeError("teacher_pool_sha256 must be a string or null")
        if self.priors_path is not None and not isinstance(self.priors_path, str):
            raise TypeError("priors_path must be a string or null")
        if type(self.canonical_assets) is not bool:
            raise TypeError("E canonical_assets must be a JSON boolean")
        if self.source_gate_mode not in {"release", "locked", "off"} or type(self.spatial_route) is not bool:
            raise ValueError("invalid E gate or route contract")
        if self.architecture == "flat_matched" and (self.source_gate_mode != "release" or not self.spatial_route):
            raise ValueError("the matched flat arm uses the full external E input contract")
        if self.r6_zero_copy and (self.architecture != "unet" or self.source_gate_mode != "release" or not self.spatial_route):
            raise ValueError("C2 architecture arms require the R5 scratch path")
        if self.optimizer not in {"adamw", "muon_adamw"} or self.style_scale < 0:
            raise ValueError("invalid E optimizer or style_scale")
        if self.muon_calibration_path is not None and not isinstance(self.muon_calibration_path, str):
            raise TypeError("E muon_calibration_path must be a string")
        if self.muon_control_lr is not None and (not math.isfinite(self.muon_control_lr) or self.muon_control_lr <= 0):
            raise ValueError("E muon_control_lr must be finite and positive")
        if self.optimizer == "muon_adamw" and self.muon_control_lr is None:
            raise ValueError("E Muon requires a declared control LR")
        if not math.isfinite(self.muon_scale) or self.muon_scale <= 0:
            raise ValueError("E muon_scale must be finite and positive")
        if self.optimizer == "muon_adamw" and not self.disable_patch_swd:
            raise ValueError("R5 E Muon arms must keep Patch-SWD disabled")
        if self.optimizer == "muon_adamw" and (self.disable_moment_matching or not self.include_vgg_discriminator):
            raise ValueError("R5 E Muon must preserve E00 moment matching and VGG discriminator objectives")
        if self.optimizer == "muon_adamw" and self.muon_control_arm != "E00":
            raise ValueError("E Muon control must be E00")
        if not isinstance(self.muon_control_arm, str) or not self.muon_control_arm:
            raise TypeError("E muon_control_arm must name an AdamW control arm")
        if (not 0 < self.muon_momentum < 1 or self.muon_ns_steps <= 0
                or self.muon_mode != "relative_rms"
                or self.muon_weight_decay_mode not in {"none", "adamw_matched"}):
            raise ValueError("invalid E Muon momentum, Newton-Schulz steps or decay mode")
        if (not isinstance(self.disable_patch_swd, bool)
                or not isinstance(self.disable_moment_matching, bool)
                or not isinstance(self.include_vgg_discriminator, bool)
                or not isinstance(self.disable_gss, bool)
                or not isinstance(self.disable_lcn, bool)
                or not isinstance(self.include_gan_discriminator, bool)
                or not isinstance(self.include_cnx_discriminator, bool)
                or any(type(value) is not bool for value in
                       (self.channels_last, self.fused_adamw, self.cuda_graph, self.r6_zero_copy, self.paired_rng))):
            raise TypeError("E loss and discriminator switches must be JSON booleans")
        if self.paired_rng and self.r6_zero_copy:
            raise ValueError("paired RNG requires the R5 scratch path")
        if self.ema_weights and (len(self.ema_weights) != 6 or "fixed_994" not in self.ema_weights):
            raise ValueError("E EMA contract must select six tracks including fixed_994")
        if self.online_only and self.ema_weights:
            raise ValueError("online-only E cannot maintain EMA weights")
        if self.resume_interval_updates < 0 or self.online_only and self.trajectory_interval <= 0:
            raise ValueError("E resume interval must be nonnegative; online trajectory interval must be positive")
        if self.micro <= 0 or self.batch_size % self.micro or not 0 < self.pixel_micro <= self.micro:
            raise ValueError("E batch must divide into microbatches; pixel_micro must fit micro")
        if self.discriminator_lr <= 0 or self.discriminator_weight_decay < 0:
            raise ValueError("invalid E discriminator learning rate or weight decay")
        if len(self.discriminator_betas) != 2 or any(not 0 <= b < 1 for b in self.discriminator_betas):
            raise ValueError("invalid E discriminator betas")
        if not 0 <= self.min_lr_ratio <= 1 or self.discriminator_grad_clip <= 0:
            raise ValueError("invalid E LR floor or discriminator gradient clip")
        if min(self.pixel_weight, self.adversarial_weight, self.adversarial_start) < 0 or self.adversarial_ramp <= 0:
            raise ValueError("invalid E pixel/adversarial weights or ramp")
        if self.compute_dtype not in {"bf16", "fp32"} or self.compile_mode not in {"none", "model", "regional"}:
            raise ValueError("invalid E runtime precision or compile mode")
        if any(type(value) is not bool for value in (self.channels_last, self.fused_adamw, self.cuda_graph)):
            raise TypeError("E runtime switches must be JSON booleans")


def _validate_optimization(config) -> None:
    if type(config.online_only) is not bool or type(config.trajectory_interval) is not int:
        raise TypeError("online_only must be boolean and trajectory_interval must be integer")
    if config.trajectory_interval < 0:
        raise ValueError("trajectory_interval must be nonnegative")
    if config.online_only and config.ema_weights:
        raise ValueError("online-only training cannot maintain EMA tracks")
    integer_fields = {"updates", "batch_size", "micro", "pixel_micro", "warmup_steps",
                      "seed_offset", "checkpoint_interval", "adversarial_start", "adversarial_ramp",
                      "muon_ns_steps"}
    for key, value in asdict(config).items():
        if key in integer_fields and value is not None and type(value) is not int:
            raise TypeError(f"{key} must be a JSON integer")
        values = value if isinstance(value, (list, tuple)) else (value,)
        if any(isinstance(v, (int, float)) and not math.isfinite(v) for v in values):
            raise ValueError(f"non-finite training option: {key}")
    if min(config.updates, config.batch_size, config.lr, config.grad_clip) <= 0:
        raise ValueError("updates, batch_size, lr and grad_clip must be positive")
    if config.warmup_steps < 0 or config.weight_decay < 0 or not 0 <= config.ema_decay < 1:
        raise ValueError("invalid warmup, weight decay or EMA")
    if len(config.betas) != 2 or any(not 0 <= beta < 1 for beta in config.betas):
        raise ValueError("AdamW betas must be a pair in [0,1)")
    if config.checkpoint_interval <= 0:
        raise ValueError("checkpoint_interval must be positive")


def _validate_warmstart(path: str | None, sha256: str | None, core: str) -> None:
    if (path is None) != (sha256 is None):
        raise ValueError(f"{core} init_from_weights and init_from_weights_sha256 must be set together")
    if path is not None:
        if not isinstance(path, str) or not path:
            raise TypeError(f"{core} init_from_weights must be a nonempty path")
        if (not isinstance(sha256, str) or len(sha256) != 64
                or any(char not in "0123456789abcdef" for char in sha256)):
            raise ValueError(f"{core} init_from_weights_sha256 must be a lowercase SHA-256")


def _parse(cls, payload):
    if not isinstance(payload, dict):
        raise TypeError(f"{cls.__name__} must be a JSON object")
    values = dict(payload)
    if cls is ECoreConfig and "disable_swd" in values:
        if "disable_patch_swd" in values:
            raise ValueError("use only disable_patch_swd; disable_swd is a legacy alias")
        values["disable_patch_swd"] = values.pop("disable_swd")
    unknown = set(values) - {item.name for item in fields(cls)}
    if unknown:
        raise ValueError(f"unknown {cls.__name__} fields: {sorted(unknown)}")
    for name in ("betas", "discriminator_betas", "ema_weights"):
        if name in values:
            values[name] = tuple(values[name])
    result = cls(**values)
    if hasattr(result, "validate"):
        result.validate()
    return result


@dataclass(frozen=True)
class TrainingRequest:
    run_name: str
    cores: tuple[str, ...] = ("P",)
    device: str = "cuda:0"
    output_dir: str = "runs/training"
    evaluate: bool = True
    smoke_steps: int = 0
    schema_version: int = 1
    scratch: bool = False
    seed: int = 42
    eval_weights: tuple[str, ...] = ()
    eval_levels: tuple[float, ...] = ()
    provenance: dict[str, str] = field(default_factory=dict)
    shared_init_dir: str | None = None
    shared_init_provenance: dict[str, str] | None = None
    p: PCoreConfig = field(default_factory=PCoreConfig)
    e: ECoreConfig = field(default_factory=ECoreConfig)
    assets: AssetPaths = field(default_factory=AssetPaths)

    def validate(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported configuration schema_version")
        if not self.run_name or self.run_name in {".", ".."} or any(c in self.run_name for c in "/\\"):
            raise ValueError("run_name must be a nonempty path-safe name")
        if not self.cores or len(set(self.cores)) != len(self.cores) or set(self.cores) - {"E", "P"}:
            raise ValueError("cores must contain E and/or P without duplicates")
        if not isinstance(self.evaluate, bool) or self.smoke_steps < 0 or not self.device or not self.output_dir:
            raise ValueError("invalid evaluation, smoke, device or output settings")
        if type(self.smoke_steps) is not int or type(self.seed) is not int or not isinstance(self.scratch, bool):
            raise TypeError("smoke_steps/seed must be integers and scratch must be boolean")
        paired = all((self.e if core == 'E' else self.p).paired_rng for core in self.cores)
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        if self.scratch and self.shared_init_dir is not None and self.seed != 42 and not paired:
            raise ValueError("R5 shared scratch initialization currently requires seed=42")
        if not self.scratch and (self.e.paired_rng or self.p.paired_rng or self.p.pool_c_fraction != .15):
            raise ValueError("paired RNG and Pool C ablations require scratch=true")
        if any((self.p if core == "P" else self.e).online_only for core in self.cores) and not self.scratch:
            raise ValueError("online-only training requires scratch=true")
        for core, config in (("P", self.p), ("E", self.e)):
            if config.init_from_weights is not None and (core not in self.cores or not self.scratch):
                raise ValueError(f"{core} init_from_weights requires that core and scratch=true")
        if not self.scratch and (self.e.architecture != "unet" or self.e.source_gate_mode != "release"
                                 or not self.e.spatial_route or not self.p.y16_input
                                 or not self.p.q32_input or self.p.source32_adapter):
            raise ValueError("C2/C3 architecture arms require scratch=true")
        if any(not isinstance(name, str) or not name or any(c in name for c in '/\\.')
               for name in self.eval_weights):
            raise ValueError("eval_weights must contain path-safe weight names")
        if any(type(level) not in (int, float) or not math.isfinite(level) or level <= 0
               for level in self.eval_levels):
            raise ValueError("eval_levels must be finite positive numbers")
        if not isinstance(self.provenance, dict) or any(
                not isinstance(key, str) or not isinstance(value, str) for key, value in self.provenance.items()):
            raise TypeError("provenance must map string names to string digests")
        if self.shared_init_dir is not None and (not isinstance(self.shared_init_dir, str) or not self.shared_init_dir):
            raise TypeError("shared_init_dir must be a nonempty repository-relative path")
        if self.shared_init_provenance is not None and (
                not isinstance(self.shared_init_provenance, dict)
                or any(not isinstance(k, str) or not isinstance(v, str)
                       for k, v in self.shared_init_provenance.items())):
            raise TypeError("shared_init_provenance must map strings to strings")
        if not self.scratch:
            active = set(self.cores)
            if (("P" in active and (self.p.optimizer != "adamw"
                                    or self.p.y16_full_batch or self.p.swd_policy != "first6"
                                    or self.p.pixel_cap_ratio != .25 or self.p.muon_calibration_path))
                    or ("E" in active and (self.e.optimizer != "adamw" or self.e.disable_patch_swd
                                           or self.e.disable_moment_matching or not self.e.include_vgg_discriminator
                                           or self.e.style_scale != 1 or self.e.muon_calibration_path
                                           or self.e.muon_control_lr is not None))):
                raise ValueError("R5 recipe options require scratch=true")
        self.p.validate()
        self.e.validate()
        self.assets.validate()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "TrainingRequest":
        if not isinstance(payload, dict):
            raise TypeError("configuration root must be a JSON object")
        values = dict(payload)
        unknown = set(values) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"unknown training fields: {sorted(unknown)}")
        values["p"] = _parse(PCoreConfig, values.get("p", {}))
        values["e"] = _parse(ECoreConfig, values.get("e", {}))
        values["assets"] = _parse(AssetPaths, values.get("assets", {}))
        values["cores"] = tuple(values.get("cores", ("P",)))
        values["eval_weights"] = tuple(values.get("eval_weights", ()))
        values["eval_levels"] = tuple(values.get("eval_levels", ()))
        result = cls(**values)
        result.validate()
        return result
