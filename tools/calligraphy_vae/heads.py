"""CalliVAE auxiliary heads (training-only; never fed to the decoder).

GlyphHead: parameter-free average pooling 4x32x32 -> 4x16x16, flatten, one
linear character classifier. WriterHead: fixed spatial statistics (40 dims)
feeding a small 40->64->7 MLP. Neither head has convolutional feature
extraction, so the latent itself must carry glyph/writer-readable structure.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GlyphHead(nn.Module):
    def __init__(self, num_chars: int):
        super().__init__()
        if num_chars <= 0:
            raise ValueError("num_chars must be positive")
        self.num_chars = int(num_chars)
        self.classifier = nn.Linear(1024, self.num_chars)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() != 4 or z.shape[1:] != (4, 32, 32):
            raise ValueError(f"GlyphHead expects (B,4,32,32), got {tuple(z.shape)}")
        pooled = F.avg_pool2d(z.float(), kernel_size=2).flatten(1)
        return self.classifier(pooled)


def writer_stats(z: torch.Tensor) -> torch.Tensor:
    """(B,40) fixed statistics: per-channel mean/std/max/min (16),
    mean abs horizontal/vertical gradients (8), 2x2 quadrant means (16)."""
    f = z.float()
    mean = f.mean(dim=(2, 3))
    std = f.std(dim=(2, 3), unbiased=False)
    mx = f.amax(dim=(2, 3))
    mn = f.amin(dim=(2, 3))
    gx = (f[:, :, :, 1:] - f[:, :, :, :-1]).abs().mean(dim=(2, 3))
    gy = (f[:, :, 1:, :] - f[:, :, :-1, :]).abs().mean(dim=(2, 3))
    quad = F.adaptive_avg_pool2d(f, (2, 2)).flatten(1)
    return torch.cat([mean, std, mx, mn, gx, gy, quad], dim=1)


class WriterHead(nn.Module):
    def __init__(self, num_writers: int = 7):
        super().__init__()
        self.num_writers = int(num_writers)
        self.classifier = nn.Sequential(
            nn.LayerNorm(40),
            nn.Linear(40, 64),
            nn.SiLU(),
            nn.Linear(64, self.num_writers),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() != 4 or z.shape[1] != 4:
            raise ValueError(f"WriterHead expects (B,4,H,W), got {tuple(z.shape)}")
        return self.classifier(writer_stats(z))
