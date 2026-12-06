"""Pinned V35 four-branch integration used by frozen-weight ablation arms."""
from __future__ import annotations

import torch

from exp.deploy_v35.pipeline import _precompute_dpm2m_schedule


@torch.inference_mode()
def integrate_ablation(pipe, ze, eps, y16, q32, tid, u_style, *, tau0, ws, wc, wsp,
                       rescale_phi, gamma, lscale, steps=6, cfg_mode="4b"):
    batch, device = eps.shape[0], pipe.device
    tau = float(tau0)
    z = (1.0 - tau) * eps + tau * ze
    drop_style = torch.zeros(batch, dtype=torch.bool, device=device)
    keep_style = torch.ones(batch, dtype=torch.bool, device=device)
    scale_on = torch.full((batch,), float(lscale), device=device)
    scale_off = torch.zeros(batch, device=device)
    drop_s = torch.cat([drop_style, drop_style, keep_style, keep_style])
    drop_c = torch.cat([drop_style, keep_style, drop_style, keep_style])
    scale = torch.cat([scale_on, scale_off, scale_on, scale_off])
    wsp = 0.0 if cfg_mode == "3b_nowsp" else wsp
    schedule = _precompute_dpm2m_schedule(steps, tau, ws, wc, wsp, startup="midpoint")
    g1, b1, g2, b2, condition = pipe.fast_pcore.prepare_traj(
        y16, q32, tid, u_style, drop_s, drop_c, scale, float(gamma))
    predict = pipe._get_callable("pcore", batch, pipe.fast_pcore)

    def evaluate(latent, time):
        t = torch.full((batch,), time, device=device, dtype=torch.float32)
        return predict(latent, t, condition, g1, b1, g2, b2).chunk(4, 0)

    def combine(v_style_content, v_style, v_content, v_null, wc, ws, wsp):
        if cfg_mode == "1b":
            velocity = v_style_content
        elif cfg_mode == "2b_joint":
            velocity = v_null + ws * (v_style_content - v_null)
        else:
            velocity = v_null + wc * (v_content - v_null) + ws * (v_style_content - v_content)
            velocity = velocity + wsp * (v_style - v_null)
        if rescale_phi > 0 and cfg_mode != "1b":
            reference_std = v_style_content.flatten(1).std(1).view(batch, 1, 1, 1).clamp_min(1e-4)
            velocity_std = velocity.flatten(1).std(1).view(batch, 1, 1, 1).clamp_min(1e-4)
            velocity = rescale_phi * velocity * (reference_std / velocity_std) + (1 - rescale_phi) * velocity
        return velocity

    previous = None
    for row in schedule:
        v1 = combine(*evaluate(z, row["t0"]), row["wc0"], row["ws0"], row["wsp0"])
        dt = row["dt"]
        if row["need_midpoint"]:
            vm = combine(*evaluate(z + .5 * dt * v1, row["tm"]),
                          row["wcm"], row["wsm"], row["wspm"])
            z = z + dt * vm
        elif previous is not None:
            z = z + dt * (v1 + .5 * row["ratio_prev"] * (v1 - previous))
        else:
            z = z + dt * v1
        previous = v1
    return z
