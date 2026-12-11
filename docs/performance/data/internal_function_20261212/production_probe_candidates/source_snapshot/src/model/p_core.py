"""P-Core U-Net with Q32/Y16 bottleneck and global style/time conditioning."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .blocks import BottleneckAttention, PureStyleResBlock, SPADEStyleBlock, sinusoidal_time_emb


class PCoreSLFUNet(nn.Module):
    """~21.6M-22M Coarse-16 Q32-PCore-Flow U-Net:
    - Pure generative 64x64 / 32x32 stages (zero source edge skips)
    - 16x16 bottleneck receives ONLY Q32 (32ch, 20% Gram floor) + y16_lcn (1ch)
    - Style condition: onehot(5) + uncompressed 417D (Oklab 27 + Haar 6 + RGB-DINO 384)
    - Optional continuous content-looseness scalar gamma in [0, 1] (P4): blends 16x16 Q32 -> 4x4 coarse skeleton.
    """

    N_STYLE = 5

    def __init__(
        self,
        base_dim: int = 144,
        u_dim: int = 417,
        cond_dim: int = 320,
        *,
        use_gamma: bool = False,
        normalize_u: bool = False,
        y16_input: bool = True,
        q32_input: bool = True,
        source32_adapter: bool = False,
        source32_input: bool = True,
        target_mod32: bool = False,
    ):
        super().__init__()
        self.u_dim = u_dim
        self.use_gamma = use_gamma
        self.coarse_noise_power = 2.0
        self.normalize_u = normalize_u
        self.y16_input = y16_input
        self.q32_input = q32_input
        self.source32_input = source32_input
        self.has_source32_adapter = source32_adapter
        self.target_mod32 = target_mod32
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

        self.out_norm = nn.GroupNorm(16, w0)
        self.out_conv = nn.Conv2d(w0, 4, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)
        if source32_adapter:
            self.source32_adapter = nn.Conv2d(32, w1, 1)
            nn.init.zeros_(self.source32_adapter.weight)
            nn.init.zeros_(self.source32_adapter.bias)
        if target_mod32:
            self.mod32_norm = nn.GroupNorm(32, w1, affine=False)
            mod32_in = self.N_STYLE + u_dim + 1 + 64
            self.mod32_proj = nn.Sequential(
                nn.Linear(mod32_in, w1),
                nn.SiLU(inplace=True),
                nn.Linear(w1, w1 * 2),
            )
            nn.init.zeros_(self.mod32_proj[2].weight)
            nn.init.zeros_(self.mod32_proj[2].bias)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def upgrade_with_gamma(self) -> "PCoreSLFUNet":
        """Create a gamma-enabled copy initialized cleanly from a gamma=False checkpoint (zero-init gamma cols)."""
        if self.use_gamma:
            return self
        out = PCoreSLFUNet(
            base_dim=self.in_conv.out_channels,
            u_dim=self.u_dim,
            cond_dim=self.cond_mlp[0].out_features,
            use_gamma=True,
            normalize_u=self.normalize_u,
            y16_input=self.y16_input, q32_input=self.q32_input,
            source32_adapter=self.has_source32_adapter, source32_input=self.source32_input,
            target_mod32=self.target_mod32,
        ).to(next(self.parameters()).device)
        sd = self.state_dict()
        w0 = sd.pop("cond_mlp.0.weight")
        b0 = sd.pop("cond_mlp.0.bias")
        out.load_state_dict(sd, strict=False)
        with torch.no_grad():
            in_base = w0.shape[1]
            out.cond_mlp[0].weight[:, :in_base].copy_(w0)
            out.cond_mlp[0].weight[:, in_base:].zero_()
            out.cond_mlp[0].bias.copy_(b0)
        return out

    def forward(
        self,
        z_tau: torch.Tensor,
        y16_lcn: torch.Tensor,
        q32_16: torch.Tensor,
        style_id: torch.Tensor,
        u_style: torch.Tensor,
        tau: torch.Tensor,
        *,
        drop_style: torch.Tensor | None = None,
        drop_content: torch.Tensor | None = None,
        layout_scale: torch.Tensor | None = None,
        gamma: torch.Tensor | None = None,
        q32_hi: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = z_tau.shape[0]
        dev = z_tau.device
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

        q_in = q32_16
        y_in = y16_lcn
        if self.use_gamma:
            g_val = torch.ones(B, device=dev, dtype=torch.float32) if gamma is None else gamma.to(dev).float().view(B).clamp(0.0, 1.0)
            g4 = g_val.view(B, 1, 1, 1)
            q4 = F.avg_pool2d(q_in, 4).repeat_interleave(4, dim=-2).repeat_interleave(4, dim=-1)
            q4 = q4 - q4.mean(dim=(2, 3), keepdim=True)
            if self.training:
                # The later blend contributes one further (1-gamma) factor.
                power = float(getattr(self, "coarse_noise_power", 2.0))
                q4 = q4 + (1.0 - g4).pow(power - 1.0) * 0.10 * torch.randn_like(q4)
            q_in = g4 * q_in + (1.0 - g4) * q4
            y_in = y_in * g4

        d_feat = self.dino_proj(q_in * cmask4) * lscale4
        if not self.q32_input:
            d_feat = torch.zeros_like(d_feat)
        y_feat = y_in * lscale4 if self.y16_input else torch.zeros_like(y_in)
        s16 = torch.cat([y_feat, d_feat], dim=1)

        oh = F.one_hot(style_id.clamp(0, self.N_STYLE - 1), self.N_STYLE).float() * smask2
        uv = (F.normalize(u_style, dim=-1) * 2.0 if self.normalize_u else u_style) * smask2
        temb = sinusoidal_time_emb(tau, 64)
        flags = torch.stack([drop_style.float(), 1.0 - lscale], dim=-1)
        cond_parts = [temb, oh, uv, flags]
        if self.use_gamma:
            cond_parts.append(sinusoidal_time_emb(g_val, 16))
        cond = self.cond_mlp(torch.cat(cond_parts, dim=-1))

        h64 = self.in_conv(z_tau)
        for blk in self.enc64:
            h64 = blk(h64, cond)

        h32 = self.down32(h64)
        for blk in self.enc32:
            h32 = blk(h32, cond)

        h16 = self.down16(h32)
        h16 = self.mid1(h16, s16, cond)
        h16 = self.mid_attn(h16)
        h16 = self.mid2(h16, s16, cond)

        u32 = self.up32(h16.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1))
        u32 = self.skip32(torch.cat([u32, h32], dim=1))
        if self.has_source32_adapter:
            if q32_hi is None or q32_hi.shape != (B, 32, 32, 32):
                raise ValueError("source32 adapter requires actual Bx32x32x32 cached structure")
            source32 = q32_hi if self.source32_input else torch.zeros_like(q32_hi)
            u32 = u32 + self.source32_adapter(source32 * cmask4) * lscale4
        if self.target_mod32:
            t_vec = torch.cat([oh, uv, drop_style.float().view(B, 1), temb], dim=-1)
            g32, b32 = self.mod32_proj(t_vec).chunk(2, dim=1)
            u32 = u32 + g32[:, :, None, None] * self.mod32_norm(u32) + b32[:, :, None, None]
        for blk in self.dec32:
            u32 = blk(u32, cond)

        u64 = self.up64(u32.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1))
        u64 = self.skip64(torch.cat([u64, h64], dim=1))
        for blk in self.dec64:
            u64 = blk(u64, cond)

        return self.out_conv(F.silu(self.out_norm(u64)))


def match_raw_k8_submode(d16_src: torch.Tensor, tid: torch.Tensor, raw_bank: dict) -> torch.Tensor:
    """Match source scene 4x4 layout to uncompressed K=8 sub-school 417D centroid (zero FiberEncoder)."""
    dev = d16_src.device
    sc_src = F.normalize(F.avg_pool2d(d16_src.float(), 4).flatten(1), dim=-1)
    sub_sc = raw_bank["sub_scene"].to(dev).float()[tid]
    best = torch.einsum("bd,bkd->bk", sc_src, sub_sc).argmax(dim=1)
    return raw_bank["sub_raw417"].to(dev).float()[tid, best]
