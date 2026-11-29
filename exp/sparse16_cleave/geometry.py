"""Per-image block selection and bounded latent corrections."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def rms(x: torch.Tensor) -> torch.Tensor:
    return x.float().square().flatten(1).mean(1).sqrt()


def block_scores(g: torch.Tensor, mode: str, *, block: int = 4,
                 c64: torch.Tensor | None = None,
                 task_seeds: list[int] | None = None) -> torch.Tensor:
    """Return independent [B, number_of_blocks] priorities."""
    b, c, h, w = g.shape
    gb = g.float().reshape(b, c, h // block, block, w // block, block)
    energy = gb.square().sum((1, 3, 5))
    if mode == "pixel_energy":
        return g.float().square().sum(1).flatten(1)
    if mode in {"dense", "block_energy"}:
        return energy.flatten(1)
    if mode == "random":
        if task_seeds is None:
            task_seeds = list(range(b))
        rows = []
        for seed in task_seeds:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            rows.append(torch.rand(energy.shape[1:], generator=gen))
        return torch.stack(rows).to(g.device).flatten(1)
    if mode == "shuffle":
        return energy.flatten(1)
    if mode in {"homogeneous", "fixed_ratio", "original_quadratic"}:
        a = energy.sqrt()
        unit = gb / energy.sqrt().clamp_min(1e-12)[:, None, :, None, :, None]
        # Local proxy curvature of the fixed block-unit candidate under within-block edges.
        dx = unit[:, :, :, 1:, :, :] - unit[:, :, :, :-1, :, :]
        dy = unit[:, :, :, :, :, 1:] - unit[:, :, :, :, :, :-1]
        curvature = .1 + dx.square().sum((1, 3, 5)) + dy.square().sum((1, 3, 5))
        if c64 is not None:
            edge = ((c64[:, 2:3].float() + 1) * .5).clamp(0, 1)
            weight = 1 + 2 * edge
            wb = weight.reshape(b, 1, h // block, block, w // block, block)
            curvature = curvature * (unit.square() * wb).sum((1, 3, 5)).clamp_min(.1)
        if mode == "fixed_ratio":
            return (a / curvature.sqrt()).flatten(1)
        if mode == "original_quadratic":
            return (curvature.reciprocal()).flatten(1)
        return (a / curvature.sqrt()).flatten(1)
    raise ValueError(f"unknown gate: {mode}")


def make_gate(g: torch.Tensor, mode: str, *, fraction: float = .25,
              feather: str = "nearest", block: int = 4,
              c64: torch.Tensor | None = None,
              task_seeds: list[int] | None = None) -> torch.Tensor:
    b, _, h, w = g.shape
    if mode == "dense":
        return torch.ones((b, 1, h, w), device=g.device)
    if mode == "pixel_energy":
        score = block_scores(g, mode, block=block, c64=c64, task_seeds=task_seeds)
        k = min(h*w, max(1, round(h*w*fraction)))
        idx = score.topk(k, dim=1, largest=True, sorted=False).indices
        return torch.zeros_like(score).scatter_(1, idx, 1.).reshape(b, 1, h, w)
    score = block_scores(g, mode, block=block, c64=c64, task_seeds=task_seeds)
    n = score.shape[1]
    k = min(n, max(1, round(n * fraction)))
    idx = score.topk(k, dim=1, largest=True, sorted=False).indices
    mask = torch.zeros_like(score).scatter_(1, idx, 1.).reshape(b, 1, h // block, w // block)
    if feather == "nearest":
        return F.interpolate(mask, size=(h, w), mode="nearest")
    if feather == "bilinear":
        return F.interpolate(mask, size=(h, w), mode="bilinear", align_corners=False)
    if feather == "gaussian":
        x = F.interpolate(mask, size=(h, w), mode="nearest")
        kernel = torch.tensor([1., 2., 1.], device=g.device) / 4
        k2 = (kernel[:, None] * kernel[None, :]).view(1, 1, 3, 3)
        return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), k2)
    raise ValueError(feather)


def apply_budget(z: torch.Tensor, z0: torch.Tensor, proposal: torch.Tensor,
                 dose: float, *, total_dose: float | None = None,
                 rho_scale: float = 1., update_sign: float = 1.) -> torch.Tensor:
    p = proposal.float()
    p_rms = rms(p).clamp_min(1e-12).view(-1, 1, 1, 1)
    step = p * (float(dose) / p_rms) * float(update_sign)
    out = z.float() + step
    delta = out - z0.float()
    cap = float(dose if total_dose is None else total_dose) * rho_scale
    scale = (cap / rms(delta).clamp_min(1e-12)).clamp(max=1.).view(-1, 1, 1, 1)
    return (z0.float() + delta * scale).detach()


def margin(logits: torch.Tensor, tid: torch.Tensor) -> torch.Tensor:
    onehot = F.one_hot(tid.long(), 5).bool()
    others = logits.float().masked_fill(onehot, torch.finfo(torch.float32).min)
    return logits.float().gather(1, tid[:, None]).squeeze(1) - torch.logsumexp(others, 1)

