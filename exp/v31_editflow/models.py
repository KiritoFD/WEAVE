"""V31 Models:
1. RCSMModule: Region-Conditioned Style Modulation (Q32 semantic matching -> 16D regional style stats -> Spatial AdaGN).
2. EditFlowPCoreUNet: Anchor-to-Target Editing Flow (u, tau0) + optional RCSM.
3. RegionalCorrectionNet (R_phi): Amortized regional style correction field predictor.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from exp.v18.ccf_model import BottleneckAttention, SPADEStyleBlock, sinusoidal_time_emb
from exp.v20.slf_flow import PureStyleResBlock


class RCSMModule(nn.Module):
    """Region-Conditioned Style Modulation (+~1.6M params):
    Routes source 16x16 Q32 queries against target K=8 sub-school 32-region prototypes (k_j, m_j),
    transmitting ONLY local style statistics m_i (never spatial Value features) into zero-init Spatial AdaGN!
    Supports 3 mandatory causal evaluation modes: 'matched', 'random', 'global_avg'.
    """

    def __init__(
        self,
        d_q: int = 32,
        d_m: int = 16,
        d_qk: int = 64,
        w_mid16: int = 432,
        w_dec32: int = 288,
        w_dec64: int = 144,
        temp: float = 0.25,
    ):
        super().__init__()
        self.d_qk = d_qk
        self.temp = temp
        self.q_proj = nn.Conv2d(d_q, d_qk, 1)
        self.k_proj = nn.Linear(d_q, d_qk)
        self.m_fuse = nn.Sequential(
            nn.Conv2d(d_m + 1, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.SiLU(inplace=True),
        )
        # bias=False guarantees drop_style / drop_content zero-masked f16 yields exact identity
        self.adagn16 = nn.Conv2d(64, w_mid16 * 2, 1, bias=False)
        self.adagn32 = nn.Conv2d(64, w_dec32 * 2, 1, bias=False)
        self.adagn64 = nn.Conv2d(64, w_dec64 * 2, 1, bias=False)
        for conv in (self.adagn16, self.adagn32, self.adagn64):
            nn.init.normal_(conv.weight, mean=0.0, std=0.02)
        self.gate16 = nn.Parameter(torch.tensor(0.25))
        self.gate32 = nn.Parameter(torch.tensor(0.25))
        self.gate64 = nn.Parameter(torch.tensor(0.25))

    def compute_region_stats_map(
        self,
        q32: torch.Tensor,
        k_proto: torch.Tensor,
        m_proto: torch.Tensor,
        *,
        mode: str = "matched",
        lscale: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute (B, 64, 16, 16) local style stat map via zero-cold-start Stiefel cosine routing."""
        B = q32.shape[0]
        q_raw = F.normalize(q32.float().flatten(2).transpose(1, 2), dim=-1)                # (B, 256, 32)
        k_raw = F.normalize(k_proto.float(), dim=-1)                                       # (B, J, 32)
        q_feat = F.normalize(self.q_proj(q32.float()).flatten(2).transpose(1, 2), dim=-1)  # (B, 256, d_qk)
        k_feat = F.normalize(self.k_proj(k_proto.float()), dim=-1)                         # (B, J, d_qk)
        logits_cos = torch.bmm(q_raw, k_raw.transpose(1, 2)) * (2.0 / max(self.temp, 1e-3))
        logits_adp = 0.25 * torch.bmm(q_feat, k_feat.transpose(1, 2)) / (math.sqrt(self.d_qk) * self.temp)
        attn = F.softmax(logits_cos + logits_adp, dim=-1)                                  # (B, 256, J)

        if mode == "matched":
            pass
        elif mode == "random":
            # Causal control: shuffle region attention across the 256 spatial locations (destroying local alignment)
            gen = torch.Generator(device=q32.device).manual_seed(20261199)
            perm = torch.randperm(attn.shape[1], device=q32.device, generator=gen)
            attn = attn[:, perm, :]
        elif mode == "global_avg":
            # Causal control: uniform attention across all J style regions (destroying local routing)
            attn = torch.full_like(attn, 1.0 / float(attn.shape[-1]))
        else:
            raise ValueError(f"Unknown RCSM mode: {mode!r}")

        conf = attn.max(dim=-1).values.view(B, 1, 16, 16)
        m_i = torch.bmm(attn, m_proto.float()).transpose(1, 2).view(B, -1, 16, 16)
        if lscale is not None:
            sc = lscale.float().view(B, 1, 1, 1)
            m_i = m_i * sc
            conf = conf * sc
        out = self.m_fuse(torch.cat([m_i, conf], dim=1))
        if active_mask is not None:
            out = out * active_mask.float().view(B, 1, 1, 1)
        return out

    def mod16(self, h16: torch.Tensor, f16: torch.Tensor) -> torch.Tensor:
        g, b = self.adagn16(f16).chunk(2, dim=1)
        gs = self.gate16.clamp(-1.0, 1.0)
        return h16 * (1.0 + gs * g.tanh()) + gs * b

    def mod32(self, h32: torch.Tensor, f16: torch.Tensor) -> torch.Tensor:
        f32 = F.interpolate(f16, size=(32, 32), mode="bilinear", align_corners=False)
        g, b = self.adagn32(f32).chunk(2, dim=1)
        gs = self.gate32.clamp(-1.0, 1.0)
        return h32 * (1.0 + gs * g.tanh()) + gs * b

    def mod64(self, h64: torch.Tensor, f16: torch.Tensor) -> torch.Tensor:
        f64 = F.interpolate(f16, size=(64, 64), mode="bilinear", align_corners=False)
        g, b = self.adagn64(f64).chunk(2, dim=1)
        gs = self.gate64.clamp(-1.0, 1.0)
        return h64 * (1.0 + gs * g.tanh()) + gs * b


class EditFlowPCoreUNet(nn.Module):
    """P-Core Coarse-16 U-Net supporting both generative flow (tau) AND Anchor-to-Target editing flow (u, tau0) + RCSM."""

    N_STYLE = 5

    def __init__(
        self,
        base_dim: int = 144,
        u_dim: int = 417,
        cond_dim: int = 320,
        *,
        edit_flow: bool = False,
        use_rcsm: bool = False,
        use_gamma: bool = True,
        normalize_u: bool = True,
    ):
        super().__init__()
        self.base_dim = base_dim
        self.u_dim = u_dim
        self.cond_dim = cond_dim
        self.edit_flow = edit_flow
        self.use_rcsm = use_rcsm
        self.use_gamma = use_gamma
        self.normalize_u = normalize_u
        w0, w1, w2 = base_dim, base_dim * 2, base_dim * 3
        dino_ch = 80

        self.dino_proj = nn.Sequential(
            nn.Conv2d(32, 160, 1),
            nn.GroupNorm(16, 160),
            nn.SiLU(inplace=True),
            nn.Conv2d(160, dino_ch, 1),
        )
        in_cond = 64 + self.N_STYLE + u_dim + 2 + (16 if use_gamma else 0)
        self.cond_mlp = nn.Sequential(
            nn.Linear(in_cond, cond_dim),
            nn.SiLU(inplace=True),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(inplace=True),
        )

        self.in_conv = nn.Conv2d(4, w0, 3, padding=1)
        self.enc64 = nn.ModuleList([PureStyleResBlock(w0, cond_dim), PureStyleResBlock(w0, cond_dim)])
        self.down32 = nn.Conv2d(w0, w1, 3, stride=2, padding=1)
        self.enc32 = nn.ModuleList([PureStyleResBlock(w1, cond_dim), PureStyleResBlock(w1, cond_dim)])
        self.down16 = nn.Conv2d(w1, w2, 3, stride=2, padding=1)

        s16_ch = 1 + dino_ch
        self.mid1 = SPADEStyleBlock(w2, s16_ch, cond_dim)
        self.mid_attn = BottleneckAttention(w2, heads=8)
        self.mid2 = SPADEStyleBlock(w2, s16_ch, cond_dim)

        self.up32 = nn.Conv2d(w2, w1, 3, padding=1)
        self.skip32 = nn.Conv2d(w1 * 2, w1, 1)
        self.dec32 = nn.ModuleList([PureStyleResBlock(w1, cond_dim), PureStyleResBlock(w1, cond_dim)])

        self.up64 = nn.Conv2d(w1, w0, 3, padding=1)
        self.skip64 = nn.Conv2d(w0 * 2, w0, 1)
        self.dec64 = nn.ModuleList([PureStyleResBlock(w0, cond_dim), PureStyleResBlock(w0, cond_dim)])

        self.rcsm = RCSMModule(w_mid16=w2, w_dec32=w1, w_dec64=w0) if use_rcsm else None

        self.out_norm = nn.GroupNorm(16, w0)
        self.out_conv = nn.Conv2d(w0, 4, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        z_t: torch.Tensor,
        y16_lcn: torch.Tensor,
        q32_16: torch.Tensor,
        style_id: torch.Tensor,
        u_style: torch.Tensor,
        time_u: torch.Tensor,
        *,
        tau0: torch.Tensor | None = None,
        k_proto: torch.Tensor | None = None,
        m_proto: torch.Tensor | None = None,
        rcsm_mode: str = "matched",
        drop_style: torch.Tensor | None = None,
        drop_content: torch.Tensor | None = None,
        layout_scale: torch.Tensor | None = None,
        gamma: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = z_t.shape[0]
        dev = z_t.device
        if drop_style is None:
            drop_style = torch.zeros(B, dtype=torch.bool, device=dev)
        if drop_content is None:
            drop_content = torch.zeros(B, dtype=torch.bool, device=dev)

        cmask4 = (~drop_content).float().view(B, 1, 1, 1)
        smask2 = (~drop_style).float().view(B, 1)
        if layout_scale is None:
            lscale = (~drop_content).float()
        else:
            lscale = layout_scale.to(dev).float().view(B).clamp(0.0, 1.0) * (~drop_content).float()
        lscale4 = lscale.view(B, 1, 1, 1)

        q_in, y_in = q32_16, y16_lcn
        if self.use_gamma:
            g_val = torch.ones(B, device=dev, dtype=torch.float32) if gamma is None else gamma.to(dev).float().view(B).clamp(0.0, 1.0)
            g4 = g_val.view(B, 1, 1, 1)
            q4 = F.avg_pool2d(q_in, 4).repeat_interleave(4, dim=-2).repeat_interleave(4, dim=-1)
            q4 = q4 - q4.mean(dim=(2, 3), keepdim=True)
            if self.training:
                q4 = q4 + (1.0 - g4) * 0.10 * torch.randn_like(q4)
            q_in = g4 * q_in + (1.0 - g4) * q4
            y_in = y_in * g4

        d_feat = self.dino_proj(q_in * cmask4) * lscale4
        s16 = torch.cat([y_in * lscale4, d_feat], dim=1)

        oh = F.one_hot(style_id.clamp(0, self.N_STYLE - 1), self.N_STYLE).float() * smask2
        uv = (F.normalize(u_style, dim=-1) * 2.0 if self.normalize_u else u_style) * smask2
        if self.edit_flow:
            tau0_v = torch.zeros(B, device=dev) if tau0 is None else tau0.to(dev).float().view(B)
            temb = torch.cat([sinusoidal_time_emb(time_u, 48), sinusoidal_time_emb(tau0_v, 16)], dim=-1)
        else:
            temb = sinusoidal_time_emb(time_u, 64)
        flags = torch.stack([drop_style.float(), 1.0 - lscale], dim=-1)
        cond_parts = [temb, oh, uv, flags]
        if self.use_gamma:
            cond_parts.append(sinusoidal_time_emb(g_val, 16))
        cond = self.cond_mlp(torch.cat(cond_parts, dim=-1))

        f16_rcsm = None
        if self.rcsm is not None and k_proto is not None and m_proto is not None:
            kp = k_proto * smask2.unsqueeze(-1)
            mp = m_proto * smask2.unsqueeze(-1)
            rcsm_active = (~drop_style).float() * lscale
            f16_rcsm = self.rcsm.compute_region_stats_map(
                q_in * cmask4, kp, mp, mode=rcsm_mode, lscale=lscale, active_mask=rcsm_active,
            )

        h64 = self.in_conv(z_t)
        for blk in self.enc64:
            h64 = blk(h64, cond)

        h32 = self.down32(h64)
        for blk in self.enc32:
            h32 = blk(h32, cond)

        h16 = self.down16(h32)
        h16 = self.mid1(h16, s16, cond)
        if f16_rcsm is not None:
            h16 = self.rcsm.mod16(h16, f16_rcsm)
        h16 = self.mid_attn(h16)
        h16 = self.mid2(h16, s16, cond)

        u32 = self.up32(h16.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1))
        u32 = self.skip32(torch.cat([u32, h32], dim=1))
        for blk in self.dec32:
            u32 = blk(u32, cond)
        if f16_rcsm is not None:
            u32 = self.rcsm.mod32(u32, f16_rcsm)

        u64 = self.up64(u32.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1))
        u64 = self.skip64(torch.cat([u64, h64], dim=1))
        for blk in self.dec64:
            u64 = blk(u64, cond)
        if f16_rcsm is not None:
            u64 = self.rcsm.mod64(u64, f16_rcsm)

        return self.out_conv(F.silu(self.out_norm(u64)))


class RegionalCorrectionNet(nn.Module):
    """Lightweight R_phi(z_t, u, tau0, c, s) (~4.5M) predicting negative gradient g_t = -dL_regional/dz_t."""

    def __init__(self, base_dim: int = 80, u_dim: int = 417, cond_dim: int = 192):
        super().__init__()
        w0, w1, w2 = base_dim, base_dim * 2, base_dim * 3
        self.cond_mlp = nn.Sequential(
            nn.Linear(64 + 5 + u_dim, cond_dim),
            nn.SiLU(inplace=True),
            nn.Linear(cond_dim, cond_dim),
        )
        self.in_conv = nn.Conv2d(4, w0, 3, padding=1)
        self.e64 = PureStyleResBlock(w0, cond_dim)
        self.d32 = nn.Conv2d(w0, w1, 3, stride=2, padding=1)
        self.e32 = PureStyleResBlock(w1, cond_dim)
        self.d16 = nn.Conv2d(w1, w2, 3, stride=2, padding=1)
        self.mid = SPADEStyleBlock(w2, 33, cond_dim)
        self.u32 = nn.Conv2d(w2, w1, 3, padding=1)
        self.s32 = nn.Conv2d(w1 * 2, w1, 1)
        self.dec32 = PureStyleResBlock(w1, cond_dim)
        self.u64 = nn.Conv2d(w1, w0, 3, padding=1)
        self.s64 = nn.Conv2d(w0 * 2, w0, 1)
        self.dec64 = PureStyleResBlock(w0, cond_dim)
        self.out_norm = nn.GroupNorm(16, w0)
        self.out_conv = nn.Conv2d(w0, 4, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        z_t: torch.Tensor,
        y16_lcn: torch.Tensor,
        q32_16: torch.Tensor,
        tid: torch.Tensor,
        u_style: torch.Tensor,
        time_u: torch.Tensor,
        tau0: torch.Tensor,
    ) -> torch.Tensor:
        temb = torch.cat([sinusoidal_time_emb(time_u, 48), sinusoidal_time_emb(tau0, 16)], dim=-1)
        oh = F.one_hot(tid.clamp(0, 4), 5).float()
        uv = F.normalize(u_style, dim=-1) * 2.0
        cond = self.cond_mlp(torch.cat([temb, oh, uv], dim=-1))

        h64 = self.e64(self.in_conv(z_t), cond)
        h32 = self.e32(self.d32(h64), cond)
        h16 = self.mid(self.d16(h32), torch.cat([y16_lcn, q32_16], dim=1), cond)
        u32 = self.dec32(self.s32(torch.cat([self.u32(h16.repeat_interleave(2, -2).repeat_interleave(2, -1)), h32], dim=1)), cond)
        u64 = self.dec64(self.s64(torch.cat([self.u64(u32.repeat_interleave(2, -2).repeat_interleave(2, -1)), h64], dim=1)), cond)
        return self.out_conv(F.silu(self.out_norm(u64)))
