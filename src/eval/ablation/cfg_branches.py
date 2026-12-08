"""Explicit N-branch P-Core CFG evaluation used by the simplification ablations.

The production pipeline always evaluates four conditioning branches (``v_sc, v_s0,
v_0c, v_00``) and combines them.  Two of those branches are *provably identical* once the
content scale is zero:

* ``lscale = 0`` makes ``d_feat = 0`` and ``flags = [drop_style, 1]``, so ``v_sc == v_s0``
  and ``v_0c == v_00``.  Only two distinct fields remain and 28 evaluations collapse to 14.
* ``wsp = 0`` never uses ``v_s0``, so three branches suffice (28 -> 21).

This module reproduces the production 4-branch forward for ``n=4`` (bit-comparable) and
generalises it to ``n=3`` / ``n=2`` so the speed claim can be measured instead of assumed.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from exp.v18.ccf_model import sinusoidal_time_emb


def _prepare(fast, y16, q32, tid, u_style, ds, dc, lsc, gamma_val):
    B = y16.shape[0]
    n = ds.numel() // B
    if gamma_val < 1.0:
        q4 = F.interpolate(F.avg_pool2d(q32, 4), scale_factor=4.0, mode="nearest")
        q4 = q4 - q4.mean(dim=(2, 3), keepdim=True)
        q_eff = gamma_val * q32 + (1.0 - gamma_val) * q4
        y_eff = y16 * gamma_val
    else:
        q_eff, y_eff = q32, y16

    ls = lsc[:B].view(B, 1, 1, 1)
    s16_on = torch.cat([y_eff * ls, fast.m.dino_proj(q_eff) * ls], dim=1)
    s16_off = torch.zeros_like(s16_on)
    s16_pair = torch.cat([s16_on, s16_off], dim=0)
    g1, b1 = fast.m.mid1.spade(s16_pair).chunk(2, dim=1)
    g2, b2 = fast.m.mid2.spade(s16_pair).chunk(2, dim=1)
    ar = torch.arange(B, device=y16.device)
    use_on = (~dc.view(n, B)[:, 0])
    idx = torch.cat([ar + (0 if bool(use_on[i]) else B) for i in range(n)], dim=0)
    gc1, bc1, gc2, bc2 = g1[idx], b1[idx], g2[idx], b2[idx]

    sm = (~ds).float().view(n * B, 1)
    oh = F.one_hot(tid.repeat(n).clamp(0, 4), 5).float() * sm
    uv = (F.normalize(u_style.repeat(n, 1), dim=-1) * 2.0) * sm
    lsc_eff = lsc * (~dc).float()
    flags = torch.stack([ds.float(), 1.0 - lsc_eff], dim=-1)
    g_t = torch.full((n * B,), float(gamma_val), device=y16.device)
    static = torch.cat([oh, uv, flags, sinusoidal_time_emb(g_t, 16)], dim=-1)
    cond_bias = F.linear(static, fast.w_rest, fast.b0)
    return gc1, bc1, gc2, bc2, cond_bias


def _forward(fast, z_1b, t_1b, cond_bias, gc1, bc1, gc2, bc2, n):
    if fast.dtype == torch.float32:
        return _forward_core(fast, z_1b, t_1b, cond_bias, gc1, bc1, gc2, bc2, n).float()
    with torch.autocast("cuda", dtype=fast.dtype):
        return _forward_core(fast, z_1b, t_1b, cond_bias, gc1, bc1, gc2, bc2, n).float()


def _forward_core(fast, z_1b, t_1b, cond_bias, gc1, bc1, gc2, bc2, n):
    m = fast.m
    z_n = z_1b.repeat(n, 1, 1, 1)
    tau_p = F.linear(sinusoidal_time_emb(t_1b, 64), fast.w_tau, None).repeat(n, 1)
    cond = m.cond_mlp[3](m.cond_mlp[2](F.silu(tau_p + cond_bias)))

    h64 = m.in_conv(z_n)
    for blk in m.enc64:
        h64 = blk(h64, cond)
    h32 = m.down32(h64)
    for blk in m.enc32:
        h32 = blk(h32, cond)
    h16 = m.down16(h32)

    h = m.mid1.norm1(h16)
    h = m.mid1.conv1(m.mid1.act(h * (1.0 + gc1) + bc1))
    gs, bs = m.mid1.film(cond).chunk(2, dim=-1)
    h16 = h16 + m.mid1.conv2(m.mid1.act(m.mid1.norm2(h) * (1.0 + gs[:, :, None, None]) + bs[:, :, None, None]))

    h16 = m.mid_attn(h16)

    h = m.mid2.norm1(h16)
    h = m.mid2.conv1(m.mid2.act(h * (1.0 + gc2) + bc2))
    gs2, bs2 = m.mid2.film(cond).chunk(2, dim=-1)
    h16 = h16 + m.mid2.conv2(m.mid2.act(m.mid2.norm2(h) * (1.0 + gs2[:, :, None, None]) + bs2[:, :, None, None]))

    u32 = m.up32(F.interpolate(h16, scale_factor=2.0, mode="nearest"))
    u32 = m.skip32(torch.cat([u32, h32], dim=1))
    for blk in m.dec32:
        u32 = blk(u32, cond)
    u64 = m.up64(F.interpolate(u32, scale_factor=2.0, mode="nearest"))
    u64 = m.skip64(torch.cat([u64, h64], dim=1))
    for blk in m.dec64:
        u64 = blk(u64, cond)
    return m.out_conv(F.silu(m.out_norm(u64)))


def branch_spec(cfg_mode: str, lscale: float, batch: int, device):
    """Return (drop_style, drop_content, layout_scale, wsp_used) for the requested mode."""
    z = torch.zeros(batch, dtype=torch.bool, device=device)
    o = torch.ones(batch, dtype=torch.bool, device=device)
    ls = torch.full((batch,), float(lscale), device=device)
    if cfg_mode == "2b_nostruct":
        if lscale != 0.0:
            raise ValueError("2b_nostruct requires lscale=0 (content branch is provably null)")
        ds = torch.cat([z, o]); dc = torch.cat([z, o]); lsc = torch.cat([ls, ls])
        return ds, dc, lsc, 0.0
    if cfg_mode == "3b_nowsp":
        ds = torch.cat([z, o, o]); dc = torch.cat([z, z, o]); lsc = torch.cat([ls, ls, ls])
        return ds, dc, lsc, 0.0
    ds = torch.cat([z, z, o, o]); dc = torch.cat([z, o, z, o]); lsc = torch.cat([ls, ls, ls, ls])
    return ds, dc, lsc, 1.0


def eval_branches(fast, z, t_val, y16, q32, tid, u_style, gamma, spec, batch, device):
    """Evaluate the selected branches at one time value and return the velocity chunk tuple."""
    ds, dc, lsc, _ = spec
    n = ds.numel() // batch
    gc1, bc1, gc2, bc2, cond_bias = _prepare(fast, y16, q32, tid, u_style, ds, dc, lsc, gamma)
    t = torch.full((batch,), float(t_val), device=device, dtype=torch.float32)
    out = _forward(fast, z, t, cond_bias, gc1, bc1, gc2, bc2, n)
    return out.float().chunk(n, 0)


def combine(velocities, cfg_mode, wc, ws, wsp):
    """Combine the evaluated branches exactly like the production 4-branch formula."""
    if cfg_mode == "2b_nostruct":
        v_s0, v_00 = velocities
        return v_00 + (ws + wsp) * (v_s0 - v_00)
    if cfg_mode == "3b_nowsp":
        v_sc, v_0c, v_00 = velocities
        return v_00 + wc * (v_0c - v_00) + ws * (v_sc - v_0c)
    v_sc, v_s0, v_0c, v_00 = velocities
    return v_00 + wc * (v_0c - v_00) + ws * (v_sc - v_0c) + wsp * (v_s0 - v_00)


@torch.inference_mode()
def integrate_branches(pipe, ze, eps, y16, q32, tid, u_style, *, tau0, ws, wc, wsp,
                       rescale_phi, gamma, lscale, steps=6, cfg_mode="4b"):
    """Same DPM-2M integrator as production, but with N real branch evaluations.

    ``cfg_mode`` selects the branch set: ``4b`` (production), ``3b_nowsp`` (wsp=0) or
    ``2b_nostruct`` (lscale=0).  ``rescale_phi`` uses the first evaluated branch as the
    reference field, which is exactly the production ``v_sc`` term.
    """
    from exp.deploy_v35.pipeline import _precompute_dpm2m_schedule

    batch, device = eps.shape[0], pipe.device
    tau = float(tau0)
    z = (1.0 - tau) * eps + tau * ze
    spec = branch_spec(cfg_mode, lscale, batch, device)
    wsp_eff = 0.0 if cfg_mode == "3b_nowsp" else wsp
    schedule = _precompute_dpm2m_schedule(steps, tau, ws, wc, wsp_eff, startup="midpoint")
    fast = pipe.fast_pcore
    if fast is None:
        raise RuntimeError("N-branch evaluation requires the fast P-Core wrapper")

    def step(zz, t_val, wc_v, ws_v, wsp_v):
        fields = eval_branches(fast, zz, t_val, y16, q32, tid, u_style, gamma, spec, batch, device)
        velocity = combine(fields, cfg_mode, wc_v, ws_v, wsp_v)
        if rescale_phi > 0.0:
            s_ref = fields[0].flatten(1).std(1).view(batch, 1, 1, 1).clamp_min(1e-4)
            s_raw = velocity.flatten(1).std(1).view(batch, 1, 1, 1).clamp_min(1e-4)
            velocity = rescale_phi * velocity * (s_ref / s_raw) + (1.0 - rescale_phi) * velocity
        return velocity

    previous = None
    for row in schedule:
        v1 = step(z, row["t0"], row["wc0"], row["ws0"], row["wsp0"])
        dt = row["dt"]
        if row["need_midpoint"]:
            z = z + dt * step(z + 0.5 * dt * v1, row["tm"], row["wcm"], row["wsm"], row["wspm"])
        elif previous is not None:
            z = z + dt * (v1 + 0.5 * row["ratio_prev"] * (v1 - previous))
        else:
            z = z + dt * v1
        previous = v1
    return z
