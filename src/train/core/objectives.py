"""Pure R4.1 objective, sampler, and gradient-contract helpers."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def select_pixel_indices(
    eligible: torch.Tensor,
    target_style: torch.Tensor,
    is_pool_c: torch.Tensor,
    *,
    policy: str,
    generator: torch.Generator,
    limit: int = 6,
) -> torch.Tensor:
    """Select eligible unique indices; stratified policy covers styles and Pool C first."""
    eligible = eligible.bool().flatten().cpu()
    target_style = target_style.long().flatten().cpu()
    is_pool_c = is_pool_c.bool().flatten().cpu()
    if not (eligible.numel() == target_style.numel() == is_pool_c.numel()):
        raise ValueError("eligibility/style/Pool C arrays must have equal length")
    candidates = eligible.nonzero(as_tuple=True)[0]
    k = min(int(limit), int(candidates.numel()))
    if k <= 0:
        return torch.empty(0, dtype=torch.long)
    if policy == "first6":
        return candidates[:k]
    if policy in {"random6", "uniform6"}:
        order = torch.randperm(len(candidates), generator=generator)[:k]
        return candidates[order]
    if policy != "stratified6":
        raise ValueError(f"unknown SWD sampling policy: {policy}")

    chosen: list[int] = []
    pool_candidates = candidates[is_pool_c[candidates]]
    if len(pool_candidates):
        chosen.append(int(pool_candidates[torch.randint(len(pool_candidates), (), generator=generator)]))
    styles = torch.unique(target_style[candidates[~is_pool_c[candidates]]]).tolist()
    # Randomize style coverage order each update while keeping one slot for Pool C.
    if styles:
        style_order = torch.randperm(len(styles), generator=generator).tolist()
        for pos in style_order:
            if len(chosen) >= k:
                break
            style = styles[pos]
            group = candidates[(target_style[candidates] == style) & ~is_pool_c[candidates]]
            if len(group):
                chosen.append(int(group[torch.randint(len(group), (), generator=generator)]))
    remaining = candidates[~torch.isin(candidates, torch.tensor(chosen, dtype=torch.long))]
    if len(chosen) < k and len(remaining):
        order = torch.randperm(len(remaining), generator=generator)[: k - len(chosen)]
        chosen.extend(remaining[order].tolist())
    return torch.tensor(chosen[:k], dtype=torch.long)


def full_batch_y16_loss(
    y_hat: torch.Tensor,
    y_target: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    is_pool_c: torch.Tensor | None = None,
    pool_mode: str = "src",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full-effective-batch masked per-image L1 and its explicit denominator."""
    mask = valid_mask.bool().flatten()
    if pool_mode not in {"src", "skip_pool", "real"}:
        raise ValueError(f"unknown Pool C Y16 mode: {pool_mode}")
    if pool_mode == "skip_pool":
        if is_pool_c is None:
            raise ValueError("skip_pool requires is_pool_c")
        mask = mask & ~is_pool_c.bool().flatten().to(mask.device)
    per_image = (y_hat.float() - y_target.float()).abs().mean(dim=tuple(range(1, y_hat.ndim)))
    denominator = mask.float().sum().clamp_min(1.0)
    return (per_image * mask.float()).sum() / denominator, denominator


def endpoint_with_jacobian_compensation(
    zt: torch.Tensor,
    velocity: torch.Tensor,
    tau: torch.Tensor,
    *,
    power: float,
    clamp: float = 5.5,
) -> torch.Tensor:
    """Keep endpoint forward/clamp bit-identical while scaling only its velocity Jacobian."""
    if power < 0 or power > 1:
        raise ValueError("Jacobian compensation power must be in [0, 1]")
    v = velocity.float()
    d = (1.0 - tau.float()).view(-1, 1, 1, 1)
    x = zt.float() + d * v
    if power == 0:
        return x.clamp(-clamp, clamp)
    a = d * (0.20 / d.clamp_min(0.05)).pow(float(power))
    return (x.detach() + a * (v - v.detach())).clamp(-clamp, clamp)


def high_frequency_energy_deficit(a: torch.Tensor, b: torch.Tensor, alpha: torch.Tensor) -> dict[str, torch.Tensor]:
    """Exact squared-energy interpolation identity, computed per sample/channel/band tensor."""
    if a.shape != b.shape:
        raise ValueError("endpoint tensors must have identical shapes")
    w = alpha.float().reshape(-1, *([1] * (a.ndim - 1)))
    mixed = a.float().lerp(b.float(), w)
    e0 = a.float().square().mean(dim=tuple(range(2, a.ndim))) if a.ndim >= 4 else a.float().square().flatten(1).mean(1)
    e1 = b.float().square().mean(dim=tuple(range(2, b.ndim))) if b.ndim >= 4 else b.float().square().flatten(1).mean(1)
    em = mixed.square().mean(dim=tuple(range(2, mixed.ndim))) if mixed.ndim >= 4 else mixed.square().flatten(1).mean(1)
    cross = (a.float() - b.float()).square().mean(dim=tuple(range(2, a.ndim))) if a.ndim >= 4 else (a.float() - b.float()).square().flatten(1).mean(1)
    w_scalar = alpha.float().reshape(-1, *([1] * (e0.ndim - 1)))
    rhs = (1 - w_scalar) * e0 + w_scalar * e1 - w_scalar * (1 - w_scalar) * cross
    return {"energy_mix": em, "energy_identity": rhs, "deficit": w_scalar * (1 - w_scalar) * cross,
            "centered_corr": _centered_correlation(a, b)}


def _centered_correlation(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aa, bb = a.float().flatten(1), b.float().flatten(1)
    aa, bb = aa - aa.mean(1, keepdim=True), bb - bb.mean(1, keepdim=True)
    return (aa * bb).mean(1) / (aa.square().mean(1).sqrt() * bb.square().mean(1).sqrt()).clamp_min(1e-12)


def barycentric_endpoint_loss(loss_a: torch.Tensor, loss_b: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Per-example endpoint texture-loss barycenter; inputs may be scalar or per-example."""
    if loss_a.shape != loss_b.shape:
        raise ValueError("endpoint losses must have the same shape")
    w = alpha.to(device=loss_a.device, dtype=loss_a.dtype).reshape(-1, *([1] * (loss_a.ndim - 1)))
    if loss_a.ndim and loss_a.shape[0] != w.shape[0]:
        raise ValueError("alpha batch does not match per-example endpoint losses")
    return (1 - w) * loss_a + w * loss_b


def barycentric_band_rms(a: torch.Tensor, b: torch.Tensor, alpha: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-example/per-channel RMS target from endpoint energy barycenter."""
    if a.shape != b.shape or a.ndim < 3:
        raise ValueError("expected same-shaped [B,C,...] band tensors")
    dims = tuple(range(2, a.ndim))
    e0 = a.float().square().mean(dim=dims)
    e1 = b.float().square().mean(dim=dims)
    w = alpha.float().reshape(-1, 1)
    return ((1 - w) * e0 + w * e1 + eps).sqrt()


def band_rms_loss(pred: torch.Tensor, target_rms: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    dims = tuple(range(2, pred.ndim))
    pred_rms = (pred.float().square().mean(dim=dims) + eps).sqrt()
    return (pred_rms - target_rms.float()).abs().mean()


def endpoint_haar_loss(
    pred: torch.Tensor, target: torch.Tensor,
    endpoint_a: torch.Tensor | None = None, endpoint_b: torch.Tensor | None = None,
    alpha: torch.Tensor | None = None, active_mask: torch.Tensor | None = None,
    *, mode: str = "original", eps: float = 1e-8,
) -> torch.Tensor:
    """Haar L1 or mode3-interior endpoint energy RMS, before the outer .20.

    Same tasks, endpoints and all samples outside ``active_mask`` keep the
    original loss. Endpoint targets are frozen; only prediction gets gradients.
    ``smooth`` gates the new target by 4*alpha*(1-alpha).
    """
    from src.utils.structure import dwt2_haar

    if mode not in {"original", "barycenter", "smooth"}:
        raise ValueError(f"unsupported Haar target mode: {mode}")
    if pred.shape != target.shape or pred.ndim != 4:
        raise ValueError("Haar prediction and target must share [B,C,H,W] shape")
    bands_pred = dwt2_haar(pred.float())[1:]
    bands_target = dwt2_haar(target.detach().float())[1:]
    if mode == "original":
        return sum(weight * F.l1_loss(p, t)
                   for weight, p, t in zip((1.0, 1.0, 0.5), bands_pred, bands_target))
    if any(value is None for value in (endpoint_a, endpoint_b, alpha, active_mask)):
        raise ValueError("endpoint Haar requires both endpoints, alpha and active_mask")
    if endpoint_a.shape != pred.shape or endpoint_b.shape != pred.shape:
        raise ValueError("Haar endpoint tensors must match prediction shape")
    weight = alpha.detach().to(device=pred.device, dtype=torch.float32).flatten()
    active = active_mask.to(device=pred.device, dtype=torch.bool).flatten()
    if len(weight) != len(pred) or len(active) != len(pred):
        raise ValueError("Haar endpoint alpha/mask batch does not match prediction")
    if not bool(torch.isfinite(weight).all()) or bool(((weight < 0) | (weight > 1)).any()):
        raise ValueError("Haar endpoint alpha must be finite in [0,1]")
    active = active & (weight > 0) & (weight < 1)
    if not bool(active.any()):
        return sum(w * F.l1_loss(p, t)
                   for w, p, t in zip((1.0, 1.0, 0.5), bands_pred, bands_target))
    bands_a = dwt2_haar(endpoint_a.detach().float())[1:]
    bands_b = dwt2_haar(endpoint_b.detach().float())[1:]
    loss = pred.new_zeros((), dtype=torch.float32)
    for band_weight, p, t, a, b in zip((1.0, 1.0, 0.5), bands_pred, bands_target, bands_a, bands_b):
        original = (p - t).abs().mean(dim=(1, 2, 3))
        target_rms = barycentric_band_rms(a, b, weight, eps=eps)
        pred_rms = (p.square().mean(dim=(2, 3)) + eps).sqrt()
        bary = (pred_rms - target_rms).abs().mean(dim=1)
        replacement = (original.lerp(bary, 4 * weight * (1 - weight))
                       if mode == "smooth" else bary)
        loss = loss + band_weight * torch.where(active, replacement, original).mean()
    return loss


def style_ramp(levels: torch.Tensor) -> torch.Tensor:
    return 1.0 + 0.8 * ((levels.float() - 0.40) / 0.20).clamp(0.0, 1.0)


def huber_relax_weight(levels: torch.Tensor, original_weight: torch.Tensor | None = None) -> torch.Tensor:
    bump = (1.0 - (levels.float() - 0.60).abs() / 0.20).clamp(0.0, 1.0)
    base = torch.ones_like(bump) if original_weight is None else original_weight.float()
    return base * (1.0 - 0.35 * bump)


def lcn_relax_scale(levels: torch.Tensor) -> torch.Tensor:
    bump = (1.0 - (levels.float() - 0.60).abs() / 0.20).clamp(0.0, 1.0)
    return 1.8 - 0.6 * bump


def cap_auxiliary_gradients(main_grads: list[torch.Tensor | None], aux_grads: list[torch.Tensor | None], ratio: float) -> tuple[list[torch.Tensor | None], torch.Tensor]:
    """Return main + only-downscaled auxiliary grads and device-side applied scale."""
    if len(main_grads) != len(aux_grads) or ratio < 0:
        raise ValueError("gradient lists must align and ratio must be nonnegative")
    device = next((g.device for g in main_grads + aux_grads if g is not None), torch.device("cpu"))
    main_sq = torch.zeros((), dtype=torch.float32, device=device)
    aux_sq = torch.zeros_like(main_sq)
    for gm, ga in zip(main_grads, aux_grads):
        if gm is not None:
            main_sq = main_sq + gm.detach().float().square().sum()
        if ga is not None:
            aux_sq = aux_sq + ga.detach().float().square().sum()
    scale = torch.minimum(torch.ones_like(main_sq), float(ratio) * main_sq.sqrt() / aux_sq.sqrt().clamp_min(1e-6))
    merged = []
    for gm, ga in zip(main_grads, aux_grads):
        if gm is None and ga is None:
            merged.append(None)
        elif gm is None:
            merged.append(ga * scale.to(dtype=ga.dtype))
        elif ga is None:
            merged.append(gm)
        else:
            merged.append(gm + scale.to(dtype=ga.dtype) * ga)
    return merged, scale
