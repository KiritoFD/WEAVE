"""Shared spatial/style blocks; original tensor formulas and initialization order."""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

from src.utils.structure import local_contrast_norm


def sinusoidal_time_emb(tau: torch.Tensor, dim: int = 64) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=tau.device, dtype=torch.float32) / half
    )
    args = tau.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class SPADEStyleBlock(nn.Module):
    """Spatial structure modulation (SPADE) + global style/time modulation (AdaLN-FiLM)."""

    def __init__(self, ch: int, struct_ch: int, cond_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(16, ch), ch, affine=False)
        self.spade = nn.Sequential(
            nn.Conv2d(struct_ch, 64, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, ch * 2, 3, padding=1),
        )
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(min(16, ch), ch, affine=False)
        self.film = nn.Linear(cond_dim, ch * 2)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor, s_map: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        gc, bc = self.spade(s_map).chunk(2, dim=1)
        h = self.conv1(self.act(h * (1.0 + gc) + bc))

        h = self.norm2(h)
        gs, bs = self.film(cond).chunk(2, dim=-1)
        h = self.conv2(self.act(h * (1.0 + gs[:, :, None, None]) + bs[:, :, None, None]))
        return x + h


class BottleneckAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 8):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        xf = x.flatten(2).transpose(1, 2)
        xn = self.norm(xf)
        out, _ = self.attn(xn, xn, xn, need_weights=False)
        return x + out.transpose(1, 2).reshape(B, C, H, W)

def coarse_y16_lcn(y64: torch.Tensor) -> torch.Tensor:
    """Pool 64x64 luminance to 16x16 (32px blocks) and apply LCN_3 so 0 micro-brushstroke edges survive!"""
    y16 = F.avg_pool2d(y64.float(), kernel_size=4, stride=4)  # (B, 1, 16, 16)
    return local_contrast_norm(y16, kernel=3, eps=0.04)


def project_latent_y16_lcn(z: torch.Tensor, w_luma: torch.Tensor, b_luma: torch.Tensor) -> torch.Tensor:
    w = w_luma.to(z.device).float().view(1, 4, 1, 1)
    b = b_luma.to(z.device).float()
    y64 = ((z.float() * w).sum(dim=1, keepdim=True) + b).clamp(0.0, 1.0)
    return coarse_y16_lcn(y64)


class PureStyleResBlock(nn.Module):
    """64x64 / 32x32 generative block modulated ONLY by style+time (ZERO source edge straightjacket!)."""

    def __init__(self, ch: int, cond_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(16, ch, affine=False)
        self.film1 = nn.Linear(cond_dim, ch * 2)
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(16, ch, affine=False)
        self.film2 = nn.Linear(cond_dim, ch * 2)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        g1, b1 = self.film1(cond).chunk(2, dim=-1)
        h = F.silu(self.norm1(x) * (1.0 + g1[:, :, None, None]) + b1[:, :, None, None])
        h = self.conv1(h)
        g2, b2 = self.film2(cond).chunk(2, dim=-1)
        h = F.silu(self.norm2(h) * (1.0 + g2[:, :, None, None]) + b2[:, :, None, None])
        h = self.conv2(h)
        return x + h

class SpatialRoutedResBlock(nn.Module):
    """PureStyleResBlock + zero-initialized Spatial AdaGN modulation from Q32 route map."""

    def __init__(self, width: int, cond_dim: int, route_ch: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(16, width, affine=False)
        self.norm2 = nn.GroupNorm(16, width, affine=False)
        self.film1 = nn.Linear(cond_dim, width * 2)
        self.film2 = nn.Linear(cond_dim, width * 2)
        self.smod1 = nn.Conv2d(route_ch, width * 2, 1)
        self.smod2 = nn.Conv2d(route_ch, width * 2, 1)
        nn.init.zeros_(self.smod1.weight)
        nn.init.zeros_(self.smod1.bias)
        nn.init.zeros_(self.smod2.weight)
        nn.init.zeros_(self.smod2.bias)
        self.conv1 = nn.Conv2d(width, width, 3, padding=1)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, r_map: torch.Tensor, *,
                route_enabled: bool = True) -> torch.Tensor:
        g1, b1 = self.film1(cond)[:, :, None, None].chunk(2, 1)
        if route_enabled:
            dg1, db1 = self.smod1(r_map).chunk(2, 1)
        else:
            dg1, db1 = torch.zeros_like(g1), torch.zeros_like(b1)
        h = self.conv1(F.silu(self.norm1(x) * (1.0 + g1 + dg1.tanh()) + b1 + db1))
        g2, b2 = self.film2(cond)[:, :, None, None].chunk(2, 1)
        if route_enabled:
            dg2, db2 = self.smod2(r_map).chunk(2, 1)
        else:
            dg2, db2 = torch.zeros_like(g2), torch.zeros_like(b2)
        h = self.conv2(F.silu(self.norm2(h) * (1.0 + g2 + dg2.tanh()) + b2 + db2))
        return x + h
