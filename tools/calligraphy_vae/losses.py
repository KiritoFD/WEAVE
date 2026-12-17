"""CalliVAE losses: ink-balanced reconstruction, edge, masked writer CE,
same-char pair margin, KL (elementwise-mean convention)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def to01(x: torch.Tensor) -> torch.Tensor:
    return (x.float() + 1.0) * 0.5


def ink_balanced_charbonnier(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """pred/target in [-1,1] (1ch or 3ch replicated). Ink = target<0."""
    p = to01(pred)
    t = to01(target)
    err = torch.sqrt((p - t) ** 2 + 1e-6)
    ink = t < 0.5
    loss_ink = err[ink].mean() if bool(ink.any()) else err.new_zeros(())
    loss_bg = err[~ink].mean() if bool((~ink).any()) else err.new_zeros(())
    return 0.5 * loss_ink + 0.5 * loss_bg


def _sobel_mag(x01: torch.Tensor) -> torch.Tensor:
    kx = x01.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3).contiguous()
    gx = F.conv2d(x01, kx, padding=1)
    gy = F.conv2d(x01, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


def edge_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L1 on Sobel gradient magnitude at scales 256/128/64. Inputs [-1,1] 1ch."""
    p = to01(pred)
    t = to01(target)
    total = p.new_zeros(())
    for factor in (1, 2, 4):
        if factor > 1:
            ps = F.avg_pool2d(p, factor)
            ts = F.avg_pool2d(t, factor)
        else:
            ps, ts = p, t
        total = total + F.l1_loss(_sobel_mag(ps), _sobel_mag(ts))
    return total / 3.0


def kl_elem(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    per = 0.5 * (logvar.float().exp() + mean.float().pow(2) - 1.0 - logvar.float())
    return per.mean()


def masked_writer_ce(logits: torch.Tensor, writer: torch.Tensor, script: torch.Tensor,
                     allowed: torch.Tensor) -> torch.Tensor:
    """CE restricted to writers valid for each sample's script.

    allowed: (2, num_writers) bool -- row 0 = kai writers, row 1 = xing writers.
    """
    mask = allowed.to(logits.device)[script]
    masked = logits.masked_fill(~mask, -1e4)
    return F.cross_entropy(masked.float(), writer)


def pair_margin_loss(logits: torch.Tensor, writer_a: torch.Tensor,
                     writer_b: torch.Tensor) -> torch.Tensor:
    """Same-char/same-script pair margin on writer logits.

    Rows are interleaved pairs (a0,b0,a1,b1,...) within this microbatch.
    m = (q_a^wa - q_a^wb) - (q_b^wa - q_b^wb); loss = softplus(-m).mean()
    """
    if logits.shape[0] % 2:
        raise ValueError("pair loss requires an even number of rows")
    qa = logits[0::2]
    qb = logits[1::2]
    wa = writer_a[0::2]
    wb = writer_b[0::2]
    m = (qa.gather(1, wa.unsqueeze(1)).squeeze(1) - qa.gather(1, wb.unsqueeze(1)).squeeze(1)
         - qb.gather(1, wa.unsqueeze(1)).squeeze(1) + qb.gather(1, wb.unsqueeze(1)).squeeze(1))
    return F.softplus(-m).mean()
