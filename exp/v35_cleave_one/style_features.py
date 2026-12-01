"""Zero-DINO multi-scale explicit style descriptors (1,561-D), Q32 content quotient,
and lightweight reverse de-stylization proxy helpers for V35 CLEAVE-One.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from exp.v20.submode_patchswd import load_convnext_tiny_offline
from exp.v32_nodino.cnx_layout import ConvNeXtTinyStage3Extractor, extract_cnx_q32
from src.utils.structure import dwt2_haar, extract_color_fiber_27d, rgb_to_gray, rgb_to_oklab

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def haar_signature_6d(rgb01: torch.Tensor) -> torch.Tensor:
    """6-D log energy ratio across 2-level Haar subbands of luminance."""
    ll, *hi = dwt2_haar(rgb_to_gray(rgb01.float()))
    ll2, *mid = dwt2_haar(ll)
    floor = ll2.var(dim=(2, 3), unbiased=False).clamp_min(1e-5)
    return torch.cat([(b.square().mean((2, 3)) / floor + 1e-5).log() for b in hi + mid], dim=1)


def _signed_sqrt(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.sqrt(torch.abs(x) + 1e-8)


def _orient_hist_and_mag(gray: torch.Tensor, n_bins: int = 8) -> torch.Tensor:
    """12-D stats at a single scale: 8-bin weighted gradient orientation hist + 4 magnitude moments."""
    kx = gray.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3) / 4.0
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    mag = torch.sqrt(gx.square() + gy.square() + 1e-8)
    # Unsigned orientation in [0, pi) captures stroke direction symmetry
    ang = torch.atan2(gy, gx) % math.pi
    bin_f = ang / math.pi * float(n_bins)
    B, _, H, W = mag.shape
    mag_flat = mag.view(B, H * W)
    b0 = torch.floor(bin_f).long().clamp(0, n_bins - 1).view(B, H * W)
    hist = gray.new_zeros(B, n_bins)
    hist.scatter_add_(1, b0, mag_flat)
    hist = hist / hist.sum(dim=1, keepdim=True).clamp_min(1e-6)

    m_mean = mag_flat.mean(dim=1, keepdim=True)
    m_std = mag_flat.std(dim=1, unbiased=False, keepdim=True)
    m_q50 = mag_flat.quantile(0.50, dim=1, keepdim=True)
    m_q90 = mag_flat.quantile(0.90, dim=1, keepdim=True)
    m_q99 = mag_flat.quantile(0.99, dim=1, keepdim=True)
    mom = torch.cat([m_mean, m_std, m_q90, m_q99 - m_q50], dim=1)
    return torch.cat([hist, mom], dim=1)  # (B, 12)


def extract_texture_edge_stats_64d(rgb01: torch.Tensor) -> torch.Tensor:
    """64-D multi-scale edge, orientation, Laplacian ratio, and Oklab tone/chroma quantiles."""
    x = rgb01.float().clamp(0.0, 1.0)
    if x.shape[-1] != 256 or x.shape[-2] != 256:
        x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
    g0 = rgb_to_gray(x)                       # 256x256
    g1 = F.avg_pool2d(g0, 2, 2)               # 128x128
    g2 = F.avg_pool2d(g1, 2, 2)               # 64x64
    g3 = F.avg_pool2d(g2, 2, 2)               # 32x32

    s0 = _orient_hist_and_mag(g0)             # 12
    s1 = _orient_hist_and_mag(g1)             # 12
    s2 = _orient_hist_and_mag(g2)             # 12 -> total 36

    # 4-D multi-scale Laplacian / band-pass roughness ratios
    lap_ratios = []
    for fine, coarse in ((g0, g1), (g1, g2), (g2, g3)):
        up = F.interpolate(coarse, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        res = (fine - up).var(dim=(2, 3), unbiased=False)
        base = fine.var(dim=(2, 3), unbiased=False).clamp_min(1e-5)
        lap_ratios.append(torch.log(res / base + 1e-5))
    # Global vs 16x16 local luminance dynamic range
    l_glob = g0.flatten(2).std(dim=-1, unbiased=False)
    l_loc = g2.unfold(2, 8, 8).unfold(3, 8, 8).std(dim=(-1, -2), unbiased=False).mean(dim=(2, 3))
    lap_ratios.append(torch.log((l_loc + 1e-4) / (l_glob + 1e-4)))  # 4-D -> running 40

    # 24-D Oklab luminance & chroma quantiles + high-frequency chroma variance
    lab = rgb_to_oklab(x)
    L = lab[:, 0].flatten(1)
    a = lab[:, 1].flatten(1)
    b = lab[:, 2].flatten(1)
    C = torch.sqrt(a.square() + b.square() + 1e-8)

    qs = L.new_tensor([0.05, 0.25, 0.50, 0.75, 0.95])
    L_q = torch.quantile(L, qs, dim=1).T       # 5
    C_q = torch.quantile(C, qs, dim=1).T       # 5
    a_q = torch.quantile(a, qs[[0, 2, 4]], dim=1).T  # 3
    b_q = torch.quantile(b, qs[[0, 2, 4]], dim=1).T  # 3

    # Normalized higher moments + chroma high-freq energy (4 + 4 = 8)
    L_c = L - L.mean(dim=1, keepdim=True)
    L_sd = L_c.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-4)
    L_z = L_c / L_sd
    L_skew = (L_z ** 3).mean(dim=1, keepdim=True).clamp(-5.0, 5.0)
    L_kurt = ((L_z ** 4).mean(dim=1, keepdim=True) - 3.0).clamp(-3.0, 10.0)
    C_mean = C.mean(dim=1, keepdim=True)
    C_std = C.std(dim=1, unbiased=False, keepdim=True)

    ab = lab[:, 1:3]
    ab_blur = F.avg_pool2d(F.avg_pool2d(ab, 4, 4), 1)
    ab_up = F.interpolate(ab_blur, size=ab.shape[-2:], mode="bilinear", align_corners=False)
    ab_hf = (ab - ab_up).square().mean(dim=(2, 3)).sqrt()  # 2-D
    L_blur = F.avg_pool2d(lab[:, 0:1], 8, 8)
    L_up = F.interpolate(L_blur, size=lab.shape[-2:], mode="bilinear", align_corners=False)
    L_hf = (lab[:, 0:1] - L_up).square().mean(dim=(2, 3)).sqrt()  # 1-D
    sat_ratio = (C > 0.08).float().mean(dim=1, keepdim=True)       # 1-D

    extra = torch.cat([L_q, C_q, a_q, b_q, L_skew, L_kurt, C_mean, C_std, ab_hf, L_hf, sat_ratio], dim=1)
    out = torch.cat([s0, s1, s2, *lap_ratios, extra], dim=1)
    assert out.shape[1] == 64, f"Expected 64-D texture/edge vector, got {out.shape[1]}"
    return out


def _fixed_orthogonal_proj(in_dim: int, out_dim: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(in_dim, out_dim, generator=g, dtype=torch.float32)
    q, _ = torch.linalg.qr(w)
    return q[:, :out_dim].contiguous()


def _cov_upper_tri_136(feat: torch.Tensor, proj: torch.Tensor) -> torch.Tensor:
    """feat: (B, C, H, W), proj: (C, 16) -> (B, 136) signed-sqrt normalized covariance upper-tri."""
    B, C, H, W = feat.shape
    x = feat.float().view(B, C, H * W).transpose(1, 2)  # (B, N, C)
    x = x - x.mean(dim=1, keepdim=True)
    z = x @ proj  # (B, N, 16)
    cov = torch.bmm(z.transpose(1, 2), z) / float(max(1, H * W))  # (B, 16, 16)
    # Normalize by Frobenius norm / dimension to stabilize scale across layers
    denom = cov.diagonal(dim1=1, dim2=2).mean(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1e-4)
    cov_n = cov / denom
    idx = torch.triu_indices(16, 16, offset=0, device=feat.device)
    vec = cov_n[:, idx[0], idx[1]]
    return _signed_sqrt(vec)


class ConvNeXtExplicitAndPatchBackbone(nn.Module):
    """Frozen ImageNet ConvNeXt-Tiny backbone for:
    1) Fixed 1,561-D multi-scale style stats (ZERO DINO, ZERO dataset-specific fitting).
    2) Multi-scale S1/S2/S3 feature maps used by unordered Patch Encoder B/C.
    3) Grayscale S3 Stiefel Q32 extraction when paired with frozen V32 W_stiefel_cnx.
    """

    def __init__(self, device: str = "cuda"):
        super().__init__()
        feats = load_convnext_tiny_offline(device)
        for p in feats.parameters():
            p.requires_grad_(False)
        self.s1 = feats[:2].eval()   # (B, 96, H/4, W/4)
        self.s2 = feats[2:4].eval()  # (B, 192, H/8, W/8)
        self.s3 = feats[4:6].eval()  # (B, 384, H/16, W/16)

        self.register_buffer("im_mean", torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1))
        self.register_buffer("p1", _fixed_orthogonal_proj(96, 16, 20263511).to(device))
        self.register_buffer("p2", _fixed_orthogonal_proj(192, 16, 20263512).to(device))
        self.register_buffer("p3", _fixed_orthogonal_proj(384, 16, 20263513).to(device))

    @torch.no_grad()
    def extract_stages(self, rgb01: torch.Tensor, size: int = 256) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = rgb01.float().clamp(0.0, 1.0)
        if x.shape[-1] != size or x.shape[-2] != size:
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        xn = (x - self.im_mean) / self.im_std
        f1 = self.s1(xn)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        return f1, f2, f3

    @torch.no_grad()
    def extract_stat_1561(self, rgb01: torch.Tensor) -> torch.Tensor:
        """Exact 1,561-D vector:
        [0:27]     Oklab 27
        [27:33]    Haar 6
        [33:417]   ConvNeXt-S3 RGB mean 384   (so [:417] == exact V32 417-D layout!)
        [417:1089] ConvNeXt S1(96)+S2(192)+S3(384) spatial std (672)
        [1089:1497] 3 x 16-D projected covariance upper-tri (3 x 136 = 408)
        [1497:1561] Multi-scale edge/orientation/texture stats (64)
        """
        x256 = rgb01.float().clamp(0.0, 1.0)
        if x256.shape[-1] != 256 or x256.shape[-2] != 256:
            x256 = F.interpolate(x256, size=(256, 256), mode="bilinear", align_corners=False)
        ok27 = extract_color_fiber_27d(x256)
        haar6 = haar_signature_6d(x256)
        f1, f2, f3 = self.extract_stages(x256, size=256)
        s3_mean = f3.mean(dim=(2, 3))
        s1_std = f1.std(dim=(2, 3), unbiased=False)
        s2_std = f2.std(dim=(2, 3), unbiased=False)
        s3_std = f3.std(dim=(2, 3), unbiased=False)
        cov1 = _cov_upper_tri_136(f1, self.p1)
        cov2 = _cov_upper_tri_136(f2, self.p2)
        cov3 = _cov_upper_tri_136(f3, self.p3)
        tex64 = extract_texture_edge_stats_64d(x256)
        out = torch.cat([ok27, haar6, s3_mean, s1_std, s2_std, s3_std, cov1, cov2, cov3, tex64], dim=1)
        assert out.shape[1] == 1561, f"Expected 1561 dims, got {out.shape[1]}"
        return out


@torch.no_grad()
def destylize_proxy_rgb(rgb01: torch.Tensor, *, strength: float = 0.90) -> torch.Tensor:
    """Lightweight style-removal proxy in pixel space:
    - Strips reference color palette (nearly grayscale, slight neutral luminance tint).
    - Suppresses brushstroke & halftone texture via multi-scale smoothing + residual attenuation.
    - Retains coarse edge geometry & luminance composition for 40% reverse proxy triplets.
    """
    x = rgb01.float().clamp(0.0, 1.0)
    lab = rgb_to_oklab(x)
    L = lab[:, 0:1]
    # Preserve coarse structure while smoothing micro brushstroke texture
    L_s = F.interpolate(F.avg_pool2d(L, 4, 4), size=L.shape[-2:], mode="bilinear", align_corners=False)
    L_mid = F.interpolate(F.avg_pool2d(L, 2, 2), size=L.shape[-2:], mode="bilinear", align_corners=False)
    detail = L - L_mid
    # Dampen high-freq brushstrokes while keeping strong structural boundaries
    edge_gate = (detail.abs() * 8.0).clamp(0.0, 1.0)
    L_clean = 0.65 * L_mid + 0.35 * L_s + 0.20 * edge_gate * detail
    # Mild local luminance centering so extreme contrast/tint bias doesn't leak movement
    L_bg = F.interpolate(F.avg_pool2d(L_clean, 32, 32), size=L.shape[-2:], mode="bilinear", align_corners=False)
    L_out = (0.50 + 0.72 * (L_clean - 0.35 * (L_bg - 0.50))).clamp(0.02, 0.98)
    # Nearly neutral gray in RGB (tiny residual 1-strength tint avoids degenerate flatness)
    ab_keep = (1.0 - strength) * lab[:, 1:3] * 0.15
    # Convert Oklab (L_out, ab_keep) back to approximate neutral RGB cleanly via linear sRGB
    l_ = L_out + 0.3963377774 * ab_keep[:, 0:1] + 0.2158037573 * ab_keep[:, 1:2]
    m_ = L_out - 0.1055613458 * ab_keep[:, 0:1] - 0.0638541728 * ab_keep[:, 1:2]
    s_ = L_out - 0.0894841775 * ab_keep[:, 0:1] - 1.2914855480 * ab_keep[:, 1:2]
    l3, m3, s3 = l_ ** 3, m_ ** 3, s_ ** 3
    r = +4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3
    g = -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3
    b = -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3
    lin = torch.cat([r, g, b], dim=1).clamp(0.0, 1.0)
    # Linear to sRGB gamma
    srgb = torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * torch.pow(lin.clamp_min(1e-6), 1.0 / 2.4) - 0.055)
    return srgb.clamp(0.0, 1.0)


@torch.no_grad()
def extract_q32_from_rgb(
    rgb01: torch.Tensor,
    cnx_gray_ext: ConvNeXtTinyStage3Extractor,
    w_stiefel: torch.Tensor,
    batch: int = 32,
) -> torch.Tensor:
    outs = []
    dev = w_stiefel.device
    for st in range(0, rgb01.shape[0], batch):
        xb = rgb01[st:st + batch].to(dev).float()
        p16 = cnx_gray_ext.extract_gray_layout(xb)
        q32 = extract_cnx_q32(p16, w_stiefel)
        outs.append(q32.half().cpu())
    return torch.cat(outs, dim=0)
