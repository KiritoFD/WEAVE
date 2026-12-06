"""E-Core residual editor and paired bridge with checkpoint-compatible layers."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .blocks import BottleneckAttention, PureStyleResBlock, SPADEStyleBlock, SpatialRoutedResBlock, sinusoidal_time_emb
from exp.v19.fiber_duality import apply_latent_chroma_shift


class UnifiedHybridUNet(nn.Module):
    """M2/M3 (~11.5M): 64->32->16->32->64 Residual Hybrid U-Net with:
    - Gated source high-freq direct inputs (P_Y(z_s) and c_64 multiplied by (1 - 0.80 * lambda))
    - Lightweight noise channel 0.12 * lambda * eps
    - 16x16 pure Q32 bottleneck with BottleneckAttention + SPADE
    - Spatial AdaGN routing at dec32 & dec64
    - Strict outer z0(lambda) + lambda * delta mathematical identity at lambda=0.
    """

    def __init__(self, stats_dim: int, w0: int = 128, w1: int = 192, w2: int = 288, cond_dim: int = 192,
                 *, source_gate_mode: str = "release", spatial_route: bool = True,
                 chroma_scale: float = 0.35, noise_scale: float = 0.12):
        super().__init__()
        if source_gate_mode not in {"release", "locked", "off"} or type(spatial_route) is not bool:
            raise ValueError(f"unknown source gate: {source_gate_mode}")
        self.source_gate_mode = source_gate_mode
        self.chroma_scale = chroma_scale
        self.noise_scale = noise_scale
        self.stats = nn.Linear(stats_dim, 64)
        self.cond = nn.Sequential(nn.Linear(5 + 32 + 64, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))

        # 4 (z0) + 4 (gated luma P_Y(z_s)) + 4 (gated c64) + 4 (noise) = 16
        self.in_conv = nn.Conv2d(16, w0, 3, padding=1)
        self.enc64 = nn.ModuleList([PureStyleResBlock(w0, cond_dim), PureStyleResBlock(w0, cond_dim)])
        self.down32 = nn.Conv2d(w0, w1, 3, stride=2, padding=1)
        self.enc32 = nn.ModuleList([PureStyleResBlock(w1, cond_dim), PureStyleResBlock(w1, cond_dim)])
        self.down16 = nn.Conv2d(w1, w2, 3, stride=2, padding=1)

        # Pure 16x16 Q32 bottleneck
        q_ch = 64
        self.q_proj = nn.Sequential(
            nn.Conv2d(32, 96, 1), nn.GroupNorm(16, 96), nn.SiLU(inplace=True), nn.Conv2d(96, q_ch, 1),
        )
        self.mid1 = SPADEStyleBlock(w2, q_ch, cond_dim)
        self.mid_attn = BottleneckAttention(w2, heads=8)
        self.mid2 = SPADEStyleBlock(w2, q_ch, cond_dim)

        # Spatial Q32 routing map -> dec32 & dec64 Spatial AdaGN
        route_ch = 128
        self.route = nn.Sequential(BottleneckAttention(32, heads=8), nn.Conv2d(32, route_ch, 1))
        self.route_gate = nn.Linear(cond_dim, route_ch)

        self.up32 = nn.Conv2d(w2, w1, 3, padding=1)
        self.skip32 = nn.Conv2d(w1 * 2, w1, 1)
        self.dec32 = nn.ModuleList([SpatialRoutedResBlock(w1, cond_dim, route_ch) for _ in range(2)])

        self.up64 = nn.Conv2d(w1, w0, 3, padding=1)
        self.skip64 = nn.Conv2d(w0 * 2, w0, 1)
        self.dec64 = nn.ModuleList([SpatialRoutedResBlock(w0, cond_dim, route_ch) for _ in range(2)])
        self.spatial_route = spatial_route

        self.out_norm = nn.GroupNorm(16, w0)
        self.out = nn.Conv2d(w0, 4, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        source: torch.Tensor,
        c64: torch.Tensor,
        q32: torch.Tensor,
        tid: torch.Tensor,
        strength: torch.Tensor,
        raw_stats: torch.Tensor,
        priors: dict,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_latent_opt(
            source, c64, q32, tid, strength, raw_stats, priors, noise=noise
        )

    def forward_latent_opt(
        self,
        source: torch.Tensor,
        c64: torch.Tensor,
        q32: torch.Tensor,
        tid: torch.Tensor,
        strength: torch.Tensor,
        raw_stats: torch.Tensor,
        priors: dict,
        noise: torch.Tensor | None = None,
        *,
        dz_in: torch.Tensor | None = None,
        dq32: torch.Tensor | None = None,
        dcond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass supporting test-time input/condition deltas projected purely through decoder manifold."""
        amount = strength[:, None, None, None]
        aligned = apply_latent_chroma_shift(source, tid, priors, alpha=1.0)
        z0 = source + self.chroma_scale * amount * (aligned - source)
        z0_in = z0 if dz_in is None else (z0 + dz_in)
        luma = torch.einsum("ij,bjhw->bihw", priors["P_Y"], source)

        # Gated source high-freq direct connection: releases 80% edge lock at lambda=1 while keeping lambda=0 exact
        gate_src = (1.0 - 0.80 * amount).clamp(0.0, 1.0)
        if self.source_gate_mode == "locked":
            gate_src = torch.ones_like(amount)
        elif self.source_gate_mode == "off":
            gate_src = torch.zeros_like(amount)
        eps = torch.zeros_like(source) if noise is None else noise
        noise_ch = self.noise_scale * amount * eps

        style = self.stats(raw_stats[tid])
        cond = self.cond(torch.cat((F.one_hot(tid, 5).float(), sinusoidal_time_emb(strength, 32), style), 1))
        if dcond is not None:
            cond = cond + dcond

        q_eff = q32 if dq32 is None else (q32 + dq32)
        inp = torch.cat((z0_in, luma * gate_src, c64 * gate_src, noise_ch), dim=1).contiguous(
            memory_format=torch.channels_last
        )
        delta = self._unet_core(inp, q_eff, cond)
        return z0 + amount * delta

    def _unet_core(self, inp: torch.Tensor, q_eff: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        s16_q = self.q_proj(q_eff)
        r16 = self.route(q_eff) * self.route_gate(cond).tanh()[:, :, None, None]
        r32 = F.interpolate(r16, size=(32, 32), mode="bilinear", align_corners=False)
        r64 = F.interpolate(r16, size=(64, 64), mode="bilinear", align_corners=False)

        h64 = self.in_conv(inp)
        for blk in self.enc64:
            h64 = blk(h64, cond)
        h32 = self.down32(h64)
        for blk in self.enc32:
            h32 = blk(h32, cond)
        h16 = self.down16(h32)
        h16 = self.mid1(h16, s16_q, cond)
        h16 = self.mid_attn(h16)
        h16 = self.mid2(h16, s16_q, cond)

        u32 = self.up32(h16.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1))
        u32 = self.skip32(torch.cat((u32, h32), dim=1))
        for blk in self.dec32:
            u32 = blk(u32, cond, r32, route_enabled=self.spatial_route)

        u64 = self.up64(u32.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1))
        u64 = self.skip64(torch.cat((u64, h64), dim=1))
        for blk in self.dec64:
            u64 = blk(u64, cond, r64, route_enabled=self.spatial_route)
        return self.out(F.silu(self.out_norm(u64)))


class BridgeHybridUNet(UnifiedHybridUNet):
    """4-Step Paired Latent Bridge U-Net (~11.5M, exact lambda=0 zero-velocity identity)."""

    def __init__(self, stats_dim: int, w0: int = 128, w1: int = 192, w2: int = 288, cond_dim: int = 192):
        super().__init__(stats_dim, w0=w0, w1=w1, w2=w2, cond_dim=cond_dim)
        self.t_bridge_mlp = nn.Sequential(nn.Linear(32, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        nn.init.zeros_(self.t_bridge_mlp[-1].weight)
        nn.init.zeros_(self.t_bridge_mlp[-1].bias)

    @staticmethod
    def bridge_sigma(strength: torch.Tensor) -> torch.Tensor:
        return 0.50 * strength.clamp(0.0, 1.15)

    def bridge_start(
        self,
        source: torch.Tensor,
        tid: torch.Tensor,
        strength: torch.Tensor,
        priors: dict,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        amount = strength[:, None, None, None]
        aligned = apply_latent_chroma_shift(source, tid, priors, alpha=1.0)
        z0 = source + 0.35 * amount * (aligned - source)
        sig = self.bridge_sigma(strength)[:, None, None, None]
        eps = torch.zeros_like(source) if noise is None else noise
        return (1.0 - sig) * z0 + sig * eps, z0

    def predict_velocity(
        self,
        z_t: torch.Tensor,
        source: torch.Tensor,
        c64: torch.Tensor,
        q32: torch.Tensor,
        tid: torch.Tensor,
        strength: torch.Tensor,
        t_bridge: torch.Tensor,
        raw_stats: torch.Tensor,
        priors: dict,
    ) -> torch.Tensor:
        amount = strength[:, None, None, None]
        luma = torch.einsum("ij,bjhw->bihw", priors["P_Y"], source)
        gate_src = (1.0 - 0.80 * amount).clamp(0.0, 1.0)
        style = self.stats(raw_stats[tid])
        cond = self.cond(torch.cat((F.one_hot(tid, 5).float(), sinusoidal_time_emb(strength, 32), style), 1))
        cond = cond + self.t_bridge_mlp(sinusoidal_time_emb(t_bridge, 32))
        inp = torch.cat((z_t, luma * gate_src, c64 * gate_src, 0.5 * (z_t - source)), dim=1).contiguous(
            memory_format=torch.channels_last
        )
        return amount * self._unet_core(inp, q32, cond)

    def forward(
        self,
        source: torch.Tensor,
        c64: torch.Tensor,
        q32: torch.Tensor,
        tid: torch.Tensor,
        strength: torch.Tensor,
        raw_stats: torch.Tensor,
        priors: dict,
        noise: torch.Tensor | None = None,
        steps: int = 4,
    ) -> torch.Tensor:
        z, _ = self.bridge_start(source, tid, strength, priors, noise=noise)
        dt = 1.0 / float(steps)
        for k in range(steps):
            tb = torch.full((len(source),), k * dt, device=source.device, dtype=torch.float32)
            z = z + dt * self.predict_velocity(z, source, c64, q32, tid, strength, tb, raw_stats, priors)
        return z
