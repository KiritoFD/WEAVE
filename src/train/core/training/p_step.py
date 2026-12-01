"""P-Core optimizer update and analytic bridge helpers."""
from __future__ import annotations

import math
from contextlib import nullcontext

import torch
import torch.nn as nn

from exp.v20.slf_flow import project_latent_y16_lcn
from src.train.core.objectives import endpoint_with_jacobian_compensation, select_pixel_indices
from src.train.core.p_conditions import rotating_group_mask
from src.train.core.support.pcore_helpers import _pseudo_huber_velocity


def _pcore_autocast(device: str, compute_dtype: str):
    if compute_dtype == "fp32":
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16) if str(device).startswith("cuda") else nullcontext()


def _forward_model(model, zt, y16, q16, tid, u_in, tau, *, use_adapter, q32_hi=None,
                   drop_style, drop_content, layout_scale, gamma):
    if use_adapter:
        return model(zt, y16, q16, tid, u_in, tau, q32_hi=q32_hi, drop_style=drop_style,
                     drop_content=drop_content, layout_scale=layout_scale, gamma=gamma)
    return model(zt, y16, q16, tid, u_in, tau, drop_style=drop_style, drop_content=drop_content,
                 layout_scale=layout_scale, gamma=gamma)


def run_pcore_train_step(
    *, model: nn.Module, opt: torch.optim.Optimizer, ema: nn.Module,
    params_list: list[nn.Parameter], swd_critic, w_luma: torch.Tensor, b_luma: torch.Tensor,
    z1: torch.Tensor, zt: torch.Tensor, target_v: torch.Tensor, y16: torch.Tensor,
    y16_aug: torch.Tensor, y16_clean_m: torch.Tensor, q16_aug: torch.Tensor, tid: torch.Tensor,
    u_in: torch.Tensor, tau: torch.Tensor, ds: torch.Tensor, dc: torch.Tensor,
    lscale: torch.Tensor, gamma_b: torch.Tensor, micro: int, accum: int, swd_micro: int,
    step: int, seed_base: int, use_adapter: bool = False, q32_hi_aug: torch.Tensor | None = None,
    r4_y16_full_batch: bool = False, r4_is_pool_c: torch.Tensor | None = None,
    r4_y_mode: str = "src", r4_swd_policy: str = "first6", r4_swd_jacobian_power: float = 0.0,
    r4_swd_min_tau: float = 0.60, r4_pixel_cap_ratio: float = 0.25,
    r4_swd_sample_micro: int | None = None, r4_swd_period: int = 2,
    r4_swd_rotate_groups: bool = False, r4_perform_optimizer_step: bool = True,
    r4_update_ema: bool = True, r4_ema_decay: float = 0.996, r4_active: bool = False,
    grad_clip: float = 1.0, pixel_generator: torch.Generator | None = None,
    training_stats: dict | None = None, disable_s10_swd: bool = False,
    disable_y16: bool = False, defer_metric_sync: bool = False,
    compute_dtype: str = "bf16", device: str = "cuda",
) -> tuple[float, float, float, float]:
    if r4_y_mode not in {"src", "skip_pool", "real"}:
        raise ValueError(f"unknown R4 Pool C Y16 mode: {r4_y_mode}")
    if r4_y_mode == "skip_pool" and r4_is_pool_c is None:
        raise ValueError("R4 skip_pool Y16 mode requires r4_is_pool_c")
    opt.zero_grad(set_to_none=True)
    phuber_values, st_values, pix_values = [], [], []
    phuber_acc, st_acc = 0.0, 0.0
    full_y_mask = None
    full_y_den = None
    if not disable_y16 and r4_active and (r4_y16_full_batch or r4_y_mode == "skip_pool"):
        full_y_mask = (tau > 0.25) & (~dc) & y16_clean_m.bool() & (gamma_b > 0.75)
        if r4_y_mode == "skip_pool":
            full_y_mask &= ~r4_is_pool_c.bool()
        full_y_den = full_y_mask.float().sum().clamp_min(1.0)
    for micro_index in range(accum):
        sl = slice(micro_index * micro, (micro_index + 1) * micro)
        q32_sl = q32_hi_aug[sl] if q32_hi_aug is not None else None
        with _pcore_autocast(device, compute_dtype):
            pred_v = _forward_model(model, zt[sl], y16_aug[sl], q16_aug[sl], tid[sl], u_in[sl], tau[sl],
                                    use_adapter=use_adapter, q32_hi=q32_sl, drop_style=ds[sl],
                                    drop_content=dc[sl], layout_scale=lscale[sl], gamma=gamma_b[sl])
            phuber_m = _pseudo_huber_velocity(pred_v, target_v[sl], delta=0.05)
            if disable_y16:
                st_m = phuber_m.new_zeros(())
                loss_m = phuber_m / float(accum)
            else:
                z1_hat = (zt[sl] + (1.0 - tau[sl]).view(-1, 1, 1, 1) * pred_v.float()).clamp(-5.5, 5.5)
                y16_hat = project_latent_y16_lcn(z1_hat, w_luma, b_luma)
                st_ps = (y16_hat - y16[sl]).abs().mean(dim=(1, 2, 3))
            if not disable_y16 and r4_active and r4_y16_full_batch:
                w_st = full_y_mask[sl].float()
                st_m = (st_ps * w_st).sum() / full_y_den
                loss_m = phuber_m / float(accum) + 0.10 * st_m
            elif not disable_y16:
                w_st = ((tau[sl] > 0.25).float() * (~dc[sl]).float() * y16_clean_m[sl].float()
                        * (gamma_b[sl] > 0.75).float())
                if r4_active and r4_y_mode == "skip_pool":
                    w_st *= (~r4_is_pool_c[sl]).float()
                st_m = (st_ps * w_st).sum() / w_st.sum().clamp_min(1.0)
                loss_m = (phuber_m + 0.10 * st_m) / float(accum)
        loss_m.backward()
        if defer_metric_sync:
            phuber_values.append(phuber_m.detach() / accum)
            st_values.append(st_m.detach() if r4_active and r4_y16_full_batch else st_m.detach() / accum)
        else:
            phuber_acc += float(phuber_m.item()) / accum
            st_acc += float(st_m.item()) if r4_active and r4_y16_full_batch else float(st_m.item()) / accum

    pix_val = 0.0
    sample_micro = int(r4_swd_sample_micro or 6)
    if not disable_s10_swd and (r4_swd_min_tau < 0 or r4_swd_min_tau >= .95 or r4_pixel_cap_ratio <= 0):
        raise ValueError("invalid R4 SWD window or auxiliary gradient ratio")
    if training_stats is not None:
        training_stats.update(swd_executed=False, swd_picked=[], swd_eligible=[])
    if not disable_s10_swd and step % max(1, int(r4_swd_period)) == 0:
        hi_idx = ((tau >= r4_swd_min_tau) & (tau <= .95) & (~dc)).nonzero().flatten()
        if training_stats is not None:
            training_stats["swd_eligible"] = hi_idx.detach().cpu().tolist()
        if r4_swd_rotate_groups:
            mask = rotating_group_mask(tid, r4_is_pool_c, step)
            hi_idx = hi_idx[mask[hi_idx]]
        if len(hi_idx) >= 2:
            if not r4_active or r4_swd_policy == "first6":
                pick = hi_idx[:sample_micro]
            else:
                is_pool = r4_is_pool_c.bool() if r4_is_pool_c is not None else torch.zeros_like(dc)
                eligible = (tau >= r4_swd_min_tau) & (tau <= .95) & (~dc)
                if r4_swd_rotate_groups:
                    eligible &= mask
                pick = select_pixel_indices(eligible, tid, is_pool, policy=r4_swd_policy,
                                            generator=pixel_generator or torch.Generator().manual_seed(seed_base + 9000 + step),
                                            limit=sample_micro).to(device)
            if len(pick) < 2:
                pick = hi_idx[:min(2, len(hi_idx))]
            n_pick = len(pick)
            if training_stats is not None:
                training_stats["swd_picked"] = pick.detach().cpu().tolist()
            g_main = [p.grad.detach().clone() if p.grad is not None else None for p in params_list]
            if r4_active:
                norm_main_sq = torch.zeros((), device=device)
                for grad in g_main:
                    if grad is not None:
                        norm_main_sq.add_(grad.float().square().sum())
                norm_main = norm_main_sq.sqrt()
            else:
                norm_main = math.sqrt(sum(float(g.square().sum().item()) for g in g_main if g is not None))
            opt.zero_grad(set_to_none=True)
            pg_s = torch.Generator(device=device).manual_seed(seed_base + 9000 + step)
            proj = tuple(torch.linalg.qr(torch.randn(c, 64, device=device, generator=pg_s), mode="reduced").Q
                         for c in (64, 128, 256))
            for start in range(0, n_pick, swd_micro):
                sub = pick[start:start + swd_micro]
                with _pcore_autocast(device, compute_dtype):
                    q32_pick = q32_hi_aug[sub] if q32_hi_aug is not None else None
                    pv_hi = _forward_model(model, zt[sub], y16_aug[sub], q16_aug[sub], tid[sub], u_in[sub], tau[sub],
                                           use_adapter=use_adapter, q32_hi=q32_pick, drop_style=ds[sub],
                                           drop_content=dc[sub], layout_scale=lscale[sub], gamma=gamma_b[sub])
                    z1_hi = ((zt[sub] + (1.0 - tau[sub]).view(-1, 1, 1, 1) * pv_hi.float()).clamp(-5.5, 5.5)
                             if not r4_active or r4_swd_jacobian_power == 0.0 else
                             endpoint_with_jacobian_compensation(zt[sub], pv_hi, tau[sub], power=r4_swd_jacobian_power))
                    if swd_critic is None:
                        raise RuntimeError("S10 SWD is enabled but its critic was not constructed")
                    l_pix_sub = swd_critic.loss(z1_hi, z1[sub], proj) * (len(sub) / float(n_pick))
                    if defer_metric_sync:
                        pix_values.append(l_pix_sub.detach())
                    elif r4_active:
                        pix_val += l_pix_sub.detach()
                    else:
                        pix_val += float(l_pix_sub.item())
                l_pix_sub.backward()
            if r4_active:
                norm_pix_sq = torch.zeros((), device=device)
                for param in params_list:
                    if param.grad is not None:
                        norm_pix_sq.add_(param.grad.float().square().sum())
                norm_pix = norm_pix_sq.sqrt().clamp_min(1e-6)
                scale = torch.clamp((float(r4_pixel_cap_ratio) * norm_main) / norm_pix, max=2.0)
            else:
                norm_pix = math.sqrt(sum(float(p.grad.square().sum().item()) for p in params_list if p.grad is not None))
                scale = min(2.0, (float(r4_pixel_cap_ratio) * norm_main) / max(norm_pix, 1e-6))
            for param, main_grad in zip(params_list, g_main):
                if param.grad is not None and main_grad is not None:
                    param.grad.mul_(scale.to(param.grad.dtype) if r4_active else scale).add_(main_grad)
                elif main_grad is not None:
                    param.grad = main_grad
            del g_main
            if training_stats is not None:
                training_stats.update(main_grad_norm=float(norm_main), pixel_grad_norm=float(norm_pix), pixel_scale=float(scale))

    if defer_metric_sync:
        phuber_acc = torch.stack(phuber_values).sum()
        st_acc = torch.stack(st_values).sum()
        pix_val = torch.stack(pix_values).sum() if pix_values else torch.zeros((), device=z1.device)
    gn = torch.nn.utils.clip_grad_norm_(params_list, grad_clip, error_if_nonfinite=not defer_metric_sync)
    if r4_perform_optimizer_step:
        opt.step()
    if r4_update_ema and ema is not None:
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), [p.detach() for p in params_list],
                                 1.0 - (r4_ema_decay if r4_active else 0.996))
    if defer_metric_sync:
        return phuber_acc.detach(), st_acc.detach(), pix_val.detach(), gn.detach()
    return phuber_acc, st_acc, float(pix_val), float(gn)


def sample_analytic_bridge_segment(z1, z0, ze_analytic, tau0, s_prog):
    t0 = tau0.view(-1, 1, 1, 1)
    progress = s_prog.view(-1, 1, 1, 1)
    start = (1.0 - t0) * z0 + t0 * ze_analytic
    tau = tau0 + s_prog * (1.0 - tau0)
    zt = (1.0 - progress) * start + progress * z1
    return tau, zt, (z1 - start) / (1.0 - t0).clamp_min(0.15)


def run_pcore_train_step(
    *,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    ema: nn.Module,
    params_list: list[nn.Parameter],
    swd_critic: _HighTEndpointSWDCritic | None,
    w_luma: torch.Tensor,
    b_luma: torch.Tensor,
    z1: torch.Tensor,
    zt: torch.Tensor,
    target_v: torch.Tensor,
    y16: torch.Tensor,
    y16_aug: torch.Tensor,
    y16_clean_m: torch.Tensor,
    q16_aug: torch.Tensor,
    tid: torch.Tensor,
    u_in: torch.Tensor,
    tau: torch.Tensor,
    ds: torch.Tensor,
    dc: torch.Tensor,
    lscale: torch.Tensor,
    gamma_b: torch.Tensor,
    micro: int,
    accum: int,
    swd_micro: int,
    step: int,
    seed_base: int,
    use_adapter: bool = False,
    q32_hi_aug: torch.Tensor | None = None,
    r4_y16_full_batch: bool = False,
    r4_is_pool_c: torch.Tensor | None = None,
    r4_y_mode: str = "src",
    r4_swd_policy: str = "first6",
    r4_swd_jacobian_power: float = 0.0,
    r4_swd_min_tau: float = 0.60,
    r4_pixel_cap_ratio: float = 0.25,
    r4_swd_sample_micro: int | None = None,
    r4_swd_period: int = 2,
    r4_swd_rotate_groups: bool = False,
    r4_perform_optimizer_step: bool = True,
    r4_update_ema: bool = True,
    r4_ema_decay: float = 0.996,
    r4_active: bool = False,
    grad_clip: float = 1.0,
    pixel_generator: torch.Generator | None = None,
    training_stats: dict | None = None,
    disable_s10_swd: bool = False,
    disable_y16: bool = False,
    defer_metric_sync: bool = False,
    compute_dtype: str = "bf16",
    device: str = "cuda",
) -> tuple[float, float, float, float]:
    """Execute one PHuber + Y16 + norm-balanced SWD step.

    R4 options are opt-in; default behavior remains the original micro-normalized,
    first-six, uncompensated objective.
    """
    if r4_y_mode not in {"src", "skip_pool", "real"}:
        raise ValueError(f"unknown R4 Pool C Y16 mode: {r4_y_mode}")
    if r4_y_mode == "skip_pool" and r4_is_pool_c is None:
        raise ValueError("R4 skip_pool Y16 mode requires r4_is_pool_c")
    opt.zero_grad(set_to_none=True)
    phuber_values, st_values, pix_values = [], [], []
    phuber_acc, st_acc = 0.0, 0.0
    full_y_mask = None
    full_y_den = None
    if not disable_y16 and r4_active and (r4_y16_full_batch or r4_y_mode == "skip_pool"):
        full_y_mask = (tau > 0.25) & (~dc) & y16_clean_m.bool() & (gamma_b > 0.75)
        if r4_y_mode == "skip_pool":
            full_y_mask = full_y_mask & ~r4_is_pool_c.bool()
        full_y_den = full_y_mask.float().sum().clamp_min(1.0)
    for m in range(accum):
        sl = slice(m * micro, (m + 1) * micro)
        q32_sl = q32_hi_aug[sl] if q32_hi_aug is not None else None
        with _pcore_autocast(device, compute_dtype):
            pred_v = _forward_model(
                model, zt[sl], y16_aug[sl], q16_aug[sl], tid[sl], u_in[sl], tau[sl],
                use_adapter=use_adapter, q32_hi=q32_sl,
                drop_style=ds[sl], drop_content=dc[sl], layout_scale=lscale[sl], gamma=gamma_b[sl],
            )
            phuber_m = _pseudo_huber_velocity(pred_v, target_v[sl], delta=0.05)
            if disable_y16:
                st_m = phuber_m.new_zeros(())
                loss_m = phuber_m / float(accum)
            else:
                z1_hat = (zt[sl] + (1.0 - tau[sl]).view(-1, 1, 1, 1) * pred_v.float()).clamp(-5.5, 5.5)
                y16_hat = project_latent_y16_lcn(z1_hat, w_luma, b_luma)
                st_ps = (y16_hat - y16[sl]).abs().mean(dim=(1, 2, 3))
            if not disable_y16 and r4_active and r4_y16_full_batch:
                w_st = full_y_mask[sl].float()
                st_num = (st_ps * w_st).sum()
                st_m = st_num / full_y_den
                loss_m = phuber_m / float(accum) + 0.10 * st_m
            elif not disable_y16:
                w_st = ((tau[sl] > 0.25).float() * (~dc[sl]).float() * y16_clean_m[sl].float()
                        * (gamma_b[sl] > 0.75).float())
                if r4_active and r4_y_mode == "skip_pool":
                    w_st = w_st * (~r4_is_pool_c[sl]).float()
                st_m = (st_ps * w_st).sum() / w_st.sum().clamp_min(1.0)
                loss_m = (phuber_m + 0.10 * st_m) / float(accum)
        loss_m.backward()
        if defer_metric_sync:
            phuber_values.append(phuber_m.detach() / accum)
            st_values.append(st_m.detach() if (r4_active and r4_y16_full_batch)
                             else st_m.detach() / accum)
        else:
            phuber_acc += float(phuber_m.item()) / float(accum)
            st_acc += float(st_m.item()) if (r4_active and r4_y16_full_batch) else float(st_m.item()) / float(accum)

    pix_val = 0.0
    sample_micro = int(r4_swd_sample_micro or 6)
    if not disable_s10_swd and (r4_swd_min_tau < 0 or r4_swd_min_tau >= .95 or r4_pixel_cap_ratio <= 0):
        raise ValueError("invalid R4 SWD window or auxiliary gradient ratio")
    swd_due = (not disable_s10_swd) and (step % max(1, int(r4_swd_period)) == 0)
    if training_stats is not None:
        training_stats.update(swd_executed=False, swd_picked=[], swd_eligible=[])
    if swd_due:
        hi_idx = ((tau >= r4_swd_min_tau) & (tau <= 0.95) & (~dc)).nonzero().flatten()
        if training_stats is not None:
            training_stats["swd_eligible"] = hi_idx.detach().cpu().tolist()
        if r4_swd_rotate_groups:
            mask = rotating_group_mask(tid, r4_is_pool_c, step)
            hi_idx = hi_idx[mask[hi_idx]]
        if len(hi_idx) >= 2:
            if not r4_active or r4_swd_policy == "first6":
                pick = hi_idx[:sample_micro]
            else:
                is_pool = (r4_is_pool_c if r4_is_pool_c is not None else torch.zeros_like(dc)).bool()
                eligible = (tau >= r4_swd_min_tau) & (tau <= 0.95) & (~dc)
                if r4_swd_rotate_groups:
                    eligible &= mask
                pick = select_pixel_indices(
                    eligible, tid, is_pool, policy=r4_swd_policy,
                    generator=pixel_generator or torch.Generator(device="cpu").manual_seed(seed_base + 9000 + step),
                    limit=sample_micro,
                ).to(device)
            if len(pick) < 2:
                pick = hi_idx[:min(2, len(hi_idx))]
            n_pick = len(pick)
            if training_stats is not None:
                training_stats.update(swd_executed=True, swd_picked=pick.detach().cpu().tolist())
            g_main = [p.grad.detach().clone() if p.grad is not None else None for p in params_list]
            if r4_active:
                norm_main_sq = torch.zeros((), device=device, dtype=torch.float32)
                for grad in g_main:
                    if grad is not None:
                        norm_main_sq.add_(grad.detach().float().square().sum())
                norm_main = norm_main_sq.sqrt()
            else:
                norm_main = math.sqrt(sum(float(g.square().sum().item()) for g in g_main if g is not None))
            opt.zero_grad(set_to_none=True)

            pg_s = torch.Generator(device=device).manual_seed(seed_base + 9000 + step)
            proj = tuple(torch.linalg.qr(torch.randn(c, 64, device=device, generator=pg_s), mode="reduced").Q for c in (64, 128, 256))
            for s_st in range(0, n_pick, swd_micro):
                sub = pick[s_st:s_st + swd_micro]
                w_sub = float(len(sub)) / float(n_pick)
                with _pcore_autocast(device, compute_dtype):
                    q32_pick = q32_hi_aug[sub] if q32_hi_aug is not None else None
                    pv_hi = _forward_model(
                        model, zt[sub], y16_aug[sub], q16_aug[sub], tid[sub], u_in[sub], tau[sub],
                        use_adapter=use_adapter, q32_hi=q32_pick,
                        drop_style=ds[sub], drop_content=dc[sub], layout_scale=lscale[sub], gamma=gamma_b[sub],
                    )
                    if not r4_active or r4_swd_jacobian_power == 0.0:
                        z1_hi = (zt[sub] + (1.0 - tau[sub]).view(-1, 1, 1, 1) * pv_hi.float()).clamp(-5.5, 5.5)
                    else:
                        z1_hi = endpoint_with_jacobian_compensation(
                            zt[sub], pv_hi, tau[sub], power=r4_swd_jacobian_power,
                        )
                    if swd_critic is None:
                        raise RuntimeError("S10 SWD is enabled but its critic was not constructed")
                    l_pix_sub = swd_critic.loss(z1_hi, z1[sub], proj) * w_sub
                    if defer_metric_sync:
                        pix_values.append(l_pix_sub.detach())
                    elif r4_active:
                        pix_val += l_pix_sub.detach()
                    else:
                        pix_val += float(l_pix_sub.item())
                l_pix_sub.backward()

            if r4_active:
                norm_pix_sq = torch.zeros((), device=device, dtype=torch.float32)
                for param in params_list:
                    if param.grad is not None:
                        norm_pix_sq.add_(param.grad.detach().float().square().sum())
                norm_pix = norm_pix_sq.sqrt().clamp_min(1e-6)
                scale = torch.clamp((float(r4_pixel_cap_ratio) * norm_main) / norm_pix, max=2.0)
            else:
                norm_pix = math.sqrt(sum(float(p.grad.square().sum().item()) for p in params_list if p.grad is not None))
                scale = min(2.0, (float(r4_pixel_cap_ratio) * norm_main) / max(norm_pix, 1e-6))
            for p, gm in zip(params_list, g_main):
                if p.grad is not None and gm is not None:
                    if r4_active:
                        p.grad.mul_(scale.to(p.grad.dtype)).add_(gm)
                    else:
                        p.grad.mul_(scale).add_(gm)
                elif gm is not None:
                    p.grad = gm
            del g_main
            if training_stats is not None:
                training_stats.update(main_grad_norm=float(norm_main), pixel_grad_norm=float(norm_pix),
                                      pixel_scale=float(scale))

    if defer_metric_sync:
        phuber_acc = torch.stack(phuber_values).sum()
        st_acc = torch.stack(st_values).sum()
        pix_val = torch.stack(pix_values).sum() if pix_values else torch.zeros((), device=z1.device)
    gn = torch.nn.utils.clip_grad_norm_(params_list, grad_clip, error_if_nonfinite=not defer_metric_sync)
    if r4_perform_optimizer_step:
        opt.step()
    if r4_update_ema:
        if ema is not None:
            with torch.no_grad():
                decay = r4_ema_decay if r4_active else 0.996
                torch._foreach_lerp_(list(ema.parameters()), [p.detach() for p in params_list], 1.0 - decay)
    if defer_metric_sync:
        return phuber_acc.detach(), st_acc.detach(), pix_val.detach(), gn.detach()
    return phuber_acc, st_acc, float(pix_val), float(gn)
