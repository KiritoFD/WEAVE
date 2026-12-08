"""Matched C2/C3 architecture and inherited initialization contracts."""
from __future__ import annotations

from typing import Mapping
import torch
import torch.nn.functional as F
from src.train.core.duel import relaxed_l1_weight


def build_e_architecture(architecture, stats_dim, *, device, source_gate_mode, spatial_route,
                         chroma_scale: float = 0.35, noise_scale: float = 0.12):
    from src.model.student import build_student_model
    model = build_student_model(architecture, stats_dim, device=device)
    model.source_gate_mode = source_gate_mode
    model.spatial_route = spatial_route
    model.chroma_scale = float(chroma_scale)
    model.noise_scale = float(noise_scale)
    return model


def e_architecture_metadata(recipe):
    architecture = recipe.get("architecture", "unet")
    return {"arch": architecture, "architecture_contract": {
        "input_contract": "e16_z0_luma_gate_c64_gate_noise_v1",
        "source_gate_mode": recipe.get("source_gate_mode", "release"),
        "spatial_route": recipe.get("spatial_route", True),
        "chroma_scale": recipe.get("chroma_scale", .35),
        "noise_scale": recipe.get("noise_scale", .12),
        "topology": architecture}}


def load_source32_cache(path, count):
    cache = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    q32 = cache["train"]["q32_hi"]
    if q32.shape != (count, 32, 32, 32) or cache["W_hi32"].shape != (384, 32):
        raise ValueError("source32 cache shape/basis does not match training rows")
    from src.train.core.checkpoint import sha256_file
    return q32, {"cache_sha256": sha256_file(path),
                 "preprocessing": "S10_BF16_decode_clamp01_gray512_ConvNeXtStage3_32x32",
                 "basis": "train4400_hi512_PCA32_then_Stiefel",
                 "pool_c_mapping": "real_idx_into_train4400",
                 "augmentation": "none"}


def load_p_inherited_init(model, initial_state):
    """Only the zero-initialized pure32 adapter may be absent from a shared step0."""
    state = model.state_dict()
    added = set(state) - set(initial_state)
    if set(initial_state) - set(state) or added != {"source32_adapter.weight", "source32_adapter.bias"}:
        raise ValueError("P inherited step0 mismatch outside the pure32 adapter")
    if any(torch.count_nonzero(state[key]) for key in added):
        raise ValueError("P pure32 new layers must initialize to zero")
    model.load_state_dict({**state, **initial_state}, strict=True)


def _latent_loss_ecore_r4(
    pred: torch.Tensor,
    tgt: torch.Tensor,
    lv: torch.Tensor,
    same_m: torch.Tensor,
    mid_loss: str,
    batch: Mapping[str, torch.Tensor] | None = None,
    haar_target: str = "original",
) -> torch.Tensor:
    from src.train.core.objectives import endpoint_haar_loss

    if mid_loss == "original":
        latent = F.smooth_l1_loss(pred, tgt, beta=0.06, reduction="none").mean(dim=(1, 2, 3))
        latent = (latent * torch.where(same_m, torch.ones_like(lv),
                                       relaxed_l1_weight(lv, min_weight=0.14))).mean()
    else:
        latent = F.smooth_l1_loss(pred, tgt, beta=0.06, reduction="none").mean(dim=(1, 2, 3))
        l1_w = torch.where(same_m, torch.ones_like(lv), relaxed_l1_weight(lv, min_weight=0.14))
        if mid_loss == "huber_relax":
            from src.train.core.objectives import huber_relax_weight
            l1_w = l1_w * torch.where(same_m, torch.ones_like(lv), huber_relax_weight(lv))
        latent = (latent * l1_w).mean()
    if mid_loss != "original" and mid_loss not in {"style_ramp", "huber_relax", "lcn_relax"}:
        raise ValueError(f"unsupported R4 E middle loss: {mid_loss}")
    if haar_target == "original":
        bands = endpoint_haar_loss(pred, tgt, mode="original")
    else:
        if batch is None:
            raise ValueError("non-original E Haar target requires endpoint batch tensors")
        bands = endpoint_haar_loss(pred, tgt, batch["endpoint_a"], batch["endpoint_b"],
                                   batch["endpoint_alpha"], batch["endpoint_active"], mode=haar_target)
    return latent + 0.20 * bands

