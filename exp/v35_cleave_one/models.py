"""V35 CLEAVE-One architectures:
1. StyleEncoderA (1,561-D explicit stat MLP -> 256-D style vector)
2. StyleEncoderB (Unordered multi-scale ConvNeXt patch encoder -> 256-D, <=2.5M params, NO pos-enc)
3. StyleEncoderC (Hybrid explicit stat + learned unordered patch -> 256-D + attr pred head)
4. OneShotPCoreNet (Open-shot P-Core inheriting V32 PCoreSLFUNet 22.3M / optional 44M O4 weights,
   with continuous per-layer AdaGN projections & synchronized CFG drop_style).
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from exp.v29_biglittle.pcore_model import (
    BottleneckAttention,
    PureStyleResBlock,
    SPADEStyleBlock,
    sinusoidal_time_emb,
)


class StyleEncoderA(nn.Module):
    """Fixed 1,561-D explicit stat encoder -> continuous 256-D style representation."""

    def __init__(
        self,
        in_dim: int = 1561,
        out_dim: int = 256,
        stat_mean: torch.Tensor | None = None,
        stat_std: torch.Tensor | None = None,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.register_buffer("stat_mean", torch.zeros(1, in_dim) if stat_mean is None else stat_mean.float().view(1, in_dim))
        self.register_buffer("stat_std", torch.ones(1, in_dim) if stat_std is None else stat_std.float().clamp_min(1e-3).view(1, in_dim))
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(inplace=True),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.SiLU(inplace=True),
            nn.Linear(512, out_dim),
        )
        self.out_norm = nn.LayerNorm(out_dim)

    def normalize_stats(self, stat: torch.Tensor) -> torch.Tensor:
        return ((stat.float() - self.stat_mean) / self.stat_std).clamp(-10.0, 10.0)

    def forward(self, stat: torch.Tensor) -> torch.Tensor:
        z = self.normalize_stats(stat)
        return self.out_norm(self.net(z))


def sample_multiscale_unordered_tokens(
    f1: torch.Tensor,
    f2: torch.Tensor,
    f3: torch.Tensor,
    *,
    patches_per_scale: int = 16,
    training_jitter: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample unordered local mean+std patch descriptors from multi-scale ConvNeXt feature maps
    WITHOUT any spatial positional encoding.

    f1: (B, 96, 64, 64)   -> fine 8x8 blocks (~32px in 256px RGB) -> 192-D (mean||std)
    f2: (B, 192, 32, 32)  -> mid  8x8 blocks (~64px in 256px RGB) -> 384-D (mean||std)
    f3: (B, 384, 16, 16)  -> coarse 8x8 blocks (~128px in 256px RGB) -> 768-D (mean||std)
    Returns (t1, t2, t3) of shapes (B, K, 2*C).
    """
    def _pool_scale(feat: torch.Tensor, grid: int = 4) -> torch.Tensor:
        # 4x4 grid = 16 patches; each cell's mean & std captures local stroke texture & color statistics
        B, C, H, W = feat.shape
        x = feat.float()
        if training_jitter and H >= 8:
            sh = int(torch.randint(0, max(1, H // 8), (1,), device=feat.device).item())
            sw = int(torch.randint(0, max(1, W // 8), (1,), device=feat.device).item())
            x = torch.roll(x, shifts=(sh, sw), dims=(2, 3))
        gh, gw = max(1, H // grid), max(1, W // grid)
        # Reshape cleanly into grid x grid non-overlapping blocks
        x_g = x[:, :, :gh * grid, :gw * grid].view(B, C, grid, gh, grid, gw)
        x_g = x_g.permute(0, 2, 4, 1, 3, 5).reshape(B, grid * grid, C, gh * gw)
        m = x_g.mean(dim=-1)
        s = x_g.std(dim=-1, unbiased=False)
        tok = torch.cat([m, s], dim=-1)  # (B, grid*grid, 2C)
        if patches_per_scale < grid * grid:
            idx = torch.randperm(grid * grid, device=feat.device)[:patches_per_scale]
            tok = tok[:, idx]
        elif training_jitter:
            # Shuffle token order so network cannot rely on spatial grid ordering
            perm = torch.randperm(tok.shape[1], device=feat.device)
            tok = tok[:, perm]
        return tok

    return _pool_scale(f1, 4), _pool_scale(f2, 4), _pool_scale(f3, 4)


class StyleEncoderB(nn.Module):
    """Learnable Unordered Multi-Scale Patch Encoder (~1.5M params, NO positional encoding,
    NO direct reference spatial Value injection into content bottleneck).
    """

    def __init__(self, out_dim: int = 256, d_model: int = 192, n_queries: int = 4, n_heads: int = 4):
        super().__init__()
        self.out_dim = out_dim
        self.d_model = d_model
        # S1 (192->d), S2 (384->d), S3 (768->d), NO positional embeddings!
        self.proj1 = nn.Sequential(nn.Linear(192, d_model), nn.LayerNorm(d_model), nn.SiLU(inplace=True))
        self.proj2 = nn.Sequential(nn.Linear(384, d_model), nn.LayerNorm(d_model), nn.SiLU(inplace=True))
        self.proj3 = nn.Sequential(nn.Linear(768, d_model), nn.LayerNorm(d_model), nn.SiLU(inplace=True))
        # Scale-type embedding only (which receptive-field scale, NOT spatial (x,y) coordinate!)
        self.scale_emb = nn.Parameter(torch.randn(3, d_model) * 0.02)

        self.queries = nn.Parameter(torch.randn(1, n_queries, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(inplace=True),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.out_proj = nn.Sequential(
            nn.Linear(n_queries * d_model, 384),
            nn.LayerNorm(384),
            nn.SiLU(inplace=True),
            nn.Linear(384, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(
        self,
        f1: torch.Tensor,
        f2: torch.Tensor,
        f3: torch.Tensor,
        *,
        training_jitter: bool = False,
    ) -> torch.Tensor:
        t1, t2, t3 = sample_multiscale_unordered_tokens(f1, f2, f3, training_jitter=training_jitter)
        k1 = self.proj1(t1) + self.scale_emb[0].view(1, 1, -1)
        k2 = self.proj2(t2) + self.scale_emb[1].view(1, 1, -1)
        k3 = self.proj3(t3) + self.scale_emb[2].view(1, 1, -1)
        bag = torch.cat([k1, k2, k3], dim=1)  # (B, 48, d_model)

        q = self.queries.expand(bag.shape[0], -1, -1)
        attn_out, _ = self.cross_attn(q, bag, bag, need_weights=False)
        q = self.norm1(q + attn_out)
        q = self.norm2(q + self.ffn(q))
        return self.out_proj(q.flatten(1))


class StyleEncoderC(nn.Module):
    """Hybrid Explicit Stats + Unordered Learned Patch Encoder + Attribute Reconstruction Head."""

    def __init__(
        self,
        in_stat_dim: int = 1561,
        out_dim: int = 256,
        stat_mean: torch.Tensor | None = None,
        stat_std: torch.Tensor | None = None,
        attr_dim: int = 33,  # Oklab 27 + Haar 6
    ):
        super().__init__()
        self.out_dim = out_dim
        self.enc_a = StyleEncoderA(in_stat_dim, out_dim, stat_mean=stat_mean, stat_std=stat_std)
        self.enc_b = StyleEncoderB(out_dim=out_dim)
        self.fuse = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(inplace=True),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )
        # Auxiliary attribute reconstruction head (prevents style collapse during self-sup training)
        self.attr_head = nn.Sequential(
            nn.Linear(out_dim, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, attr_dim),
        )

    def forward(
        self,
        stat: torch.Tensor,
        f1: torch.Tensor,
        f2: torch.Tensor,
        f3: torch.Tensor,
        *,
        training_jitter: bool = False,
        return_parts: bool = False,
    ):
        ea = self.enc_a(stat)
        eb = self.enc_b(f1, f2, f3, training_jitter=training_jitter)
        es = self.fuse(torch.cat([ea, eb], dim=-1))
        if return_parts:
            return es, ea, eb, self.attr_head(es)
        return es


class OneShotPCoreNet(nn.Module):
    """Continuous Open-Domain One-Shot P-Core inheriting V32 PCoreSLFUNet weights.

    Replaces V32's discrete 5-way one-hot + K=8 style bank with:
    - Base content+time+gamma condition MLP (inherited directly from V32).
    - Continuous style conditioning e_s (417-D in O0, or 256-D from StyleEncoderA/B/C in O1..O4)
      projected into global cond PLUS independent per-stage AdaGN residual modulation heads!
    - Zero style ID, zero discrete class slot, zero training-set retrieval.
    """

    def __init__(
        self,
        base_dim: int = 144,
        style_dim: int = 256,
        cond_dim: int = 320,
        *,
        use_gamma: bool = True,
        normalize_style: bool = True,
        per_layer_adagn: bool = True,
    ):
        super().__init__()
        self.base_dim = base_dim
        self.style_dim = style_dim
        self.cond_dim = cond_dim
        self.use_gamma = use_gamma
        self.normalize_style = normalize_style
        self.per_layer_adagn = per_layer_adagn

        w0, w1, w2 = base_dim, base_dim * 2, base_dim * 3
        dino_ch = 80

        self.dino_proj = nn.Sequential(
            nn.Conv2d(32, 160, 1),
            nn.GroupNorm(16, 160),
            nn.SiLU(inplace=True),
            nn.Conv2d(160, dino_ch, 1),
        )

        # Time (64) + flags (2) + gamma (16) base conditioning (no style class slots!)
        in_base = 64 + 2 + (16 if use_gamma else 0)
        self.base_cond_mlp = nn.Sequential(
            nn.Linear(in_base, cond_dim),
            nn.SiLU(inplace=True),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(inplace=True),
        )
        # Continuous style projection into cond space
        self.style_cond_mlp = nn.Sequential(
            nn.Linear(style_dim, cond_dim),
            nn.SiLU(inplace=True),
            nn.Linear(cond_dim, cond_dim),
        )

        # Independent per-layer AdaGN residual style modulation heads (Spec §1.1)
        if per_layer_adagn:
            self.layer_style_heads = nn.ModuleDict({
                k: nn.Linear(style_dim, cond_dim)
                for k in ("enc64", "enc32", "mid1", "mid2", "dec32", "dec64")
            })
            for head in self.layer_style_heads.values():
                nn.init.normal_(head.weight, std=0.01)
                nn.init.zeros_(head.bias)
        else:
            self.layer_style_heads = None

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

    @torch.no_grad()
    def load_v32_backbone(self, ckpt_path: str | Path, *, legacy_style_u_dim: int = 417) -> dict:
        """Inherit spatial UNet weights from V32 PCoreSLFUNet checkpoint (`PCore_NoDINO_s3500.pt`).
        When base_dim == 144, copies 100% of conv/ResBlock/SPADE/Attn weights verbatim and cleanly
        slices cond_mlp time/flags/gamma weights into base_cond_mlp (and u-slice if style_dim == 417).
        """
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck.get("ema", ck.get("model", ck))
        own = self.state_dict()
        loaded, skipped = [], []

        for k, v in sd.items():
            if k in own and own[k].shape == v.shape:
                own[k].copy_(v)
                loaded.append(k)
            else:
                skipped.append(k)

        # Slice V32 cond_mlp[0].weight (320, 504 = 64 temb + 5 oh + 417 u + 2 flags + 16 gamma)
        w0_key = "cond_mlp.0.weight"
        b0_key = "cond_mlp.0.bias"
        w2_key = "cond_mlp.2.weight"
        b2_key = "cond_mlp.2.bias"
        if w0_key in sd and self.base_dim == 144:
            W = sd[w0_key]
            # temb [0:64], flags [64+5+417 : 64+5+417+2], gamma [last 16]
            idx_base = list(range(0, 64)) + list(range(64 + 5 + legacy_style_u_dim, 64 + 5 + legacy_style_u_dim + 2))
            if self.use_gamma:
                idx_base += list(range(W.shape[1] - 16, W.shape[1]))
            if len(idx_base) == own["base_cond_mlp.0.weight"].shape[1]:
                own["base_cond_mlp.0.weight"].copy_(W[:, idx_base])
                own["base_cond_mlp.0.bias"].copy_(sd[b0_key])
                own["base_cond_mlp.2.weight"].copy_(sd[w2_key])
                own["base_cond_mlp.2.bias"].copy_(sd[b2_key])
                loaded.append("base_cond_mlp(sliced)")
            if self.style_dim == legacy_style_u_dim:
                own["style_cond_mlp.0.weight"].copy_(W[:, 69:69 + legacy_style_u_dim])
                own["style_cond_mlp.0.bias"].zero_()
                own["style_cond_mlp.2.weight"].copy_(sd[w2_key])
                own["style_cond_mlp.2.bias"].zero_()
                loaded.append("style_cond_mlp(sliced_417)")

        self.load_state_dict(own, strict=True)
        return {"loaded_keys": len(loaded), "skipped_keys": skipped}

    def forward(
        self,
        z_tau: torch.Tensor,
        y16_lcn: torch.Tensor,
        q32_16: torch.Tensor,
        e_style: torch.Tensor,
        tau: torch.Tensor,
        *,
        drop_style: torch.Tensor | None = None,
        drop_content: torch.Tensor | None = None,
        layout_scale: torch.Tensor | None = None,
        gamma: torch.Tensor | None = None,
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
                q4 = q4 + (1.0 - g4) * 0.10 * torch.randn_like(q4)
            q_in = g4 * q_in + (1.0 - g4) * q4
            y_in = y_in * g4

        d_feat = self.dino_proj(q_in * cmask4) * lscale4
        s16 = torch.cat([y_in * lscale4, d_feat], dim=1)

        temb = sinusoidal_time_emb(tau, 64)
        flags = torch.stack([drop_style.float(), 1.0 - lscale], dim=-1)
        base_parts = [temb, flags]
        if self.use_gamma:
            base_parts.append(sinusoidal_time_emb(g_val, 16))
        c_base = self.base_cond_mlp(torch.cat(base_parts, dim=-1))

        s_vec = (F.normalize(e_style.float(), dim=-1) * 2.0 if self.normalize_style else e_style.float()) * smask2
        cond = c_base + self.style_cond_mlp(s_vec) * smask2

        def _c(name: str) -> torch.Tensor:
            if self.layer_style_heads is None:
                return cond
            return cond + self.layer_style_heads[name](s_vec) * smask2

        h64 = self.in_conv(z_tau)
        c_e64 = _c("enc64")
        for blk in self.enc64:
            h64 = blk(h64, c_e64)

        h32 = self.down32(h64)
        c_e32 = _c("enc32")
        for blk in self.enc32:
            h32 = blk(h32, c_e32)

        h16 = self.down16(h32)
        h16 = self.mid1(h16, s16, _c("mid1"))
        h16 = self.mid_attn(h16)
        h16 = self.mid2(h16, s16, _c("mid2"))

        u32 = self.up32(h16.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1))
        u32 = self.skip32(torch.cat([u32, h32], dim=1))
        c_d32 = _c("dec32")
        for blk in self.dec32:
            u32 = blk(u32, c_d32)

        u64 = self.up64(u32.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1))
        u64 = self.skip64(torch.cat([u64, h64], dim=1))
        c_d64 = _c("dec64")
        for blk in self.dec64:
            u64 = blk(u64, c_d64)

        return self.out_conv(F.silu(self.out_norm(u64)))
