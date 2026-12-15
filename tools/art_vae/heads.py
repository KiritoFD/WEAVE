"""Latent-side heads for the HELIOS VAE regularisation experiments.

V2 uses the style head: a small convolutional feature extractor on the native
4x64x64 latent followed by parameter-free spatial statistics and an MLP
classifier, trained with direct cross-entropy on the latent (no detach).

V3 adds the content head: two stride-2 convolutions mapping the same latent to
32x16x16 features supervised by the frozen ConvNeXt/Stiefel Q32 target.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LatentContentHead(nn.Module):
    """Spatial content head: 4x64x64 scaled latent -> 32x16x16 features."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 32, 3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() != 4 or z.shape[1] != 4:
            raise ValueError(f"LatentContentHead expects (B,4,H,W), got {tuple(z.shape)}")
        out = self.net(z.float())
        if out.shape[-2:] != (16, 16):
            raise ValueError(f"LatentContentHead expects 64x64 latent, got {tuple(z.shape)}")
        return out


class LatentStyleHead(nn.Module):
    """Style classifier operating on the scaled 4x64x64 latent."""

    def __init__(self, num_styles: int = 5):
        super().__init__()
        if int(num_styles) <= 0:
            raise ValueError("num_styles must be positive")
        self.num_styles = int(num_styles)
        self.features = nn.Sequential(
            nn.Conv2d(4, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.SiLU(),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(384),
            nn.Linear(384, 128),
            nn.SiLU(),
            nn.Linear(128, self.num_styles),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() != 4 or z.shape[1] != 4:
            raise ValueError(f"LatentStyleHead expects (B,4,H,W), got {tuple(z.shape)}")
        f = self.features(z).float().flatten(2)
        stats = torch.cat(
            [
                f.mean(dim=-1),
                f.std(dim=-1, unbiased=False),
                f.amax(dim=-1),
            ],
            dim=1,
        )
        return self.classifier(stats)
