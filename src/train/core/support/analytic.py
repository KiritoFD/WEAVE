"""Train-only analytic luminance/chroma draft transforms and priors."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from exp.v27_single.bare_q32 import load_cache
from exp.v34_frontier import OUT


def gaussian_lowpass_2d(x: torch.Tensor, kernel_size: int = 19, sigma: float = 4.5) -> torch.Tensor:
    """Separable 2D Gaussian low-pass filter with reflect padding on (B, C, H, W)."""
    half = kernel_size // 2
    coords = torch.arange(-half, half + 1, device=x.device, dtype=torch.float32)
    g1d = torch.exp(-0.5 * (coords / float(sigma)).square())
    g1d = g1d / g1d.sum()
    c = x.shape[1]
    kx = g1d.view(1, 1, 1, kernel_size).repeat(c, 1, 1, 1)
    ky = g1d.view(1, 1, kernel_size, 1).repeat(c, 1, 1, 1)
    xf = x.float()
    h = F.conv2d(F.pad(xf, (half, half, 0, 0), mode="reflect"), kx, groups=c)
    return F.conv2d(F.pad(h, (0, 0, half, half), mode="reflect"), ky, groups=c)


def _py_unit_vec(p_y: torch.Tensor) -> torch.Tensor:
    """Return the unit luminance eigenvector u_y such that P_Y ~= u_y u_y^T."""
    _, _, vh = torch.linalg.svd(p_y.float(), full_matrices=False)
    u = vh[0]
    # Deterministic sign convention: largest magnitude component positive
    idx = int(u.abs().argmax().item())
    if float(u[idx].item()) < 0.0:
        u = -u
    return u


def decompose_py_luma(z: torch.Tensor, p_y: torch.Tensor, *, kernel_size: int = 19, sigma: float = 4.5) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose P_Y z = L_low + L_high cleanly along rank-1 luminance direction u_y in 4x64x64 latent space."""
    py = p_y.to(device=z.device, dtype=torch.float32)
    zy = torch.einsum("ij,bjhw->bihw", py, z.float())
    l_low = gaussian_lowpass_2d(zy, kernel_size=kernel_size, sigma=sigma)
    l_high = zy - l_low
    return l_low, l_high, zy


def reconstruct_analytic_draft(
    z_e: torch.Tensor,
    tid: torch.Tensor,
    priors_a: dict[str, torch.Tensor],
    *,
    mode: str,
    kernel_size: int = 19,
    sigma: float = 4.5,
) -> torch.Tensor:
    """Apply A0/A1/A2/A3 analytic redistribution to E-Core draft z_E."""
    if mode == "A0":
        return z_e
    dev = z_e.device
    zf = z_e.float()
    p_y = priors_a["P_Y"].to(dev)
    p_c = priors_a["P_C"].to(dev)
    u_y = priors_a["u_y"].to(dev)  # (4,) unit vector

    l_low, l_high, zy = decompose_py_luma(zf, p_y, kernel_size=kernel_size, sigma=sigma)
    zc = torch.einsum("ij,bjhw->bihw", p_c, zf)

    if mode in ("A1", "A3"):
        # Scalar 1D projection along u_y avoids rank-1 negative-component division/sign ambiguity
        s_low = torch.einsum("c,bchw->bhw", u_y, l_low).unsqueeze(1)  # (B, 1, H, W)
        mu_low_t = priors_a["mu_low_1d"].to(dev)[tid]    # (B, 1, 1, 1)
        std_low_t = priors_a["std_low_1d"].to(dev)[tid]  # (B, 1, 1, 1)
        mu_s = s_low.mean(dim=(2, 3), keepdim=True)
        std_s = s_low.std(dim=(2, 3), keepdim=True, unbiased=False).clamp_min(1e-4)
        s_low_new = (s_low - mu_s) / std_s * std_low_t + mu_low_t
        l_low_new = s_low_new * u_y.view(1, 4, 1, 1)
        zy_out = l_low_new + l_high
    else:
        zy_out = zy

    if mode in ("A2", "A3"):
        mu_c_t = priors_a["mu_c"].to(dev)[tid]    # (B, 4, 1, 1)
        std_c_t = priors_a["std_c"].to(dev)[tid]  # (B, 4, 1, 1)
        mu_cs = zc.mean(dim=(2, 3), keepdim=True)
        std_cs = zc.std(dim=(2, 3), keepdim=True, unbiased=False).clamp_min(1e-4)
        zc_new = (zc - mu_cs) / std_cs * std_c_t + mu_c_t
        zc_out = torch.einsum("ij,bjhw->bihw", p_c, zc_new)
    else:
        zc_out = zc

    return zy_out + zc_out


@torch.no_grad()
def build_or_load_analytic_priors(priors_ec: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Compute target style L_low (1D along u_y) and P_C moments strictly from train_4400 core paintings."""
    cache_dir = OUT / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / "v34_analytic_priors.pt"
    if p.exists():
        loaded = torch.load(p, map_location="cpu", weights_only=False)
        if "mu_low_1d" in loaded and "u_y" in loaded:
            return loaded

    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    cnx_bank = load_cache("runs/v32_nodino/cache/k8_cnx417_bank.pt")
    z_tr = v18["train"]["z"].float()
    core_cls = [ci.cpu().long() for ci in cnx_bank["core_idx_per_style"]]

    p_y = priors_ec["P_Y"].float().cpu()
    p_c = priors_ec["P_C"].float().cpu()
    u_y = _py_unit_vec(p_y)

    mu_low_1d = torch.zeros(5, 1, 1, 1)
    std_low_1d = torch.zeros(5, 1, 1, 1)
    mu_c = torch.zeros(5, 4, 1, 1)
    std_c = torch.zeros(5, 4, 1, 1)

    for s in range(5):
        zs = z_tr[core_cls[s]]
        l_low, _, _ = decompose_py_luma(zs, p_y)
        s_low = torch.einsum("c,bchw->bhw", u_y, l_low).unsqueeze(1)
        zc = torch.einsum("ij,bjhw->bihw", p_c, zs)
        mu_low_1d[s] = s_low.mean().view(1, 1, 1)
        # Target per-image low-freq spatial contrast std (not cross-image variance)
        std_low_1d[s] = s_low.std(dim=(2, 3), unbiased=False).mean().view(1, 1, 1)
        mu_c[s] = zc.mean(dim=(0, 2, 3)).view(4, 1, 1)
        std_c[s] = zc.std(dim=(2, 3), unbiased=False).mean(dim=0).view(4, 1, 1)

    out = {
        "P_Y": p_y,
        "P_C": p_c,
        "u_y": u_y,
        "mu_low_1d": mu_low_1d,
        "std_low_1d": std_low_1d,
        "mu_c": mu_c,
        "std_c": std_c,
    }
    torch.save(out, p)
    return out
