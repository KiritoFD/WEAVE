from __future__ import annotations

import torch
from torch import nn

from exp.r4_recipe_tuning.checkpoint import capture_rng_state, restore_rng_state
from exp.r4_recipe_tuning.objectives import (
    barycentric_band_rms,
    barycentric_endpoint_loss,
    endpoint_with_jacobian_compensation,
    full_batch_y16_loss,
    high_frequency_energy_deficit,
    select_pixel_indices,
)
from exp.r4_recipe_tuning.optim import (
    RelativeRMSMuon,
    TailSWA,
    relative_rms_direction,
    zero_lr_moments_burn_in,
)
from exp.r4_recipe_tuning.schedule import continuous_lambda_tau, make_continuous_candidate_schedule


def test_continuous_schedule_hits_anchors_and_is_monotone():
    lam, tau = zip(*(continuous_lambda_tau(x) for x in (0.50, 0.60, 0.65, 0.68, 0.70, 0.72, 0.75, 0.85, 1.0, 1.25, 1.50)))
    assert lam == (0.45, 0.5, 0.55, 0.58, 0.6, 0.62, 0.65, 0.75, 0.9, 1.0, 1.0)
    assert all(a <= b for a, b in zip(lam, lam[1:]))
    assert all(a >= b for a, b in zip(tau, tau[1:]))
    assert make_continuous_candidate_schedule(0.0)["tau0"] == 1.0


def test_full_batch_y16_denominator_and_pool_c_skip():
    pred = torch.tensor([[[[2.0]]], [[[4.0]]], [[[7.0]]]])
    target = torch.zeros_like(pred)
    valid = torch.tensor([True, True, True])
    pool = torch.tensor([False, False, True])
    loss, denom = full_batch_y16_loss(pred, target, valid, is_pool_c=pool, pool_mode="skip_pool")
    assert denom.item() == 2
    assert loss.item() == 3


def test_stratified_swd_sampler_is_unique_and_includes_available_styles():
    eligible = torch.ones(7, dtype=torch.bool)
    styles = torch.tensor([0, 1, 2, 3, 4, 4, 0])
    pool = torch.tensor([False, False, False, False, False, True, False])
    selected = select_pixel_indices(eligible, styles, pool, policy="stratified6",
                                    generator=torch.Generator().manual_seed(7), limit=6)
    assert selected.unique().numel() == selected.numel()
    assert pool[selected].sum().item() == 1
    assert set(styles[selected[~pool[selected]]].tolist()) == {0, 1, 2, 3, 4}


def test_jacobian_compensation_keeps_forward_and_clamp_mask():
    zt = torch.tensor([[[[0.1, 10.0]]]])
    tau = torch.tensor([0.6])
    v0 = torch.tensor([[[[0.2, 0.2]]]], requires_grad=True)
    v1 = v0.detach().clone().requires_grad_(True)
    base = endpoint_with_jacobian_compensation(zt, v0, tau, power=0)
    compensated = endpoint_with_jacobian_compensation(zt, v1, tau, power=0.5)
    assert torch.equal(base, compensated)
    base.sum().backward()
    compensated.sum().backward()
    assert torch.allclose(v0.grad[..., 0], torch.tensor([[[0.4]]]))
    assert v0.grad[..., 1].item() == 0
    assert torch.allclose(v1.grad[..., 0] / v0.grad[..., 0], torch.tensor([[[0.5 ** 0.5]]]))
    assert v1.grad[..., 1].item() == 0


def test_endpoint_barycenter_and_energy_identity():
    a = torch.tensor([[[[1.0, -1.0]]]])
    b = -a
    alpha = torch.tensor([0.5])
    stats = high_frequency_energy_deficit(a, b, alpha)
    assert torch.allclose(stats["energy_mix"], stats["energy_identity"])
    loss = barycentric_endpoint_loss(torch.tensor([2.0]), torch.tensor([6.0]), alpha)
    assert loss.item() == 4.0
    target = barycentric_band_rms(a, b, alpha)
    assert target.item() == 1.0


def test_zero_lr_burnin_restores_rng_and_leaves_parameters_fixed():
    model = nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    initial = model.weight.detach().clone()
    torch.manual_seed(91)
    rng_before = capture_rng_state()
    batches = [torch.tensor([[float(i), 1.0]]) for i in range(3)]

    def backward(batch):
        loss = model(batch).square().mean()
        loss.backward()
        return loss.detach()

    result = zero_lr_moments_burn_in(model, optimizer, batches, backward, steps=3)
    assert result["optimizer_state_entries"] == 1
    assert torch.equal(model.weight, initial)
    assert optimizer.param_groups[0]["lr"] == 1e-2
    probe_expected = torch.rand(2)
    restore_rng_state(rng_before)
    assert torch.equal(torch.rand(2), probe_expected)


def test_relative_rms_muon_target_and_tail_swa_resume():
    weight = torch.full((3, 4), 2.0)
    direction = torch.randn_like(weight)
    update = relative_rms_direction(weight, direction, 0.01)
    assert abs(float(update.square().mean().sqrt()) / 2.0 - 0.01) < 1e-6

    param = nn.Parameter(torch.eye(3))
    opt = RelativeRMSMuon([param], lr_relative=0.01, ns_steps=2)
    param.grad = torch.randn_like(param)
    before = param.detach().clone()
    opt.step()
    assert torch.isfinite(param).all()
    actual_relative = (param.detach() - before).square().mean().sqrt() / before.square().mean().sqrt()
    assert abs(float(actual_relative) - 0.01) < 1e-6

    model = nn.Linear(2, 1, bias=False)
    swa = TailSWA(start_after=2, stride=1)
    with torch.no_grad():
        model.weight.fill_(1.0)
    assert not swa.update(model, 2)
    assert swa.update(model, 3)
    with torch.no_grad():
        model.weight.fill_(3.0)
    assert swa.update(model, 4)
    state = swa.state_dict()
    resumed = TailSWA(start_after=2, stride=1)
    resumed.load_state_dict(state)
    assert resumed.count == 2 and resumed.last_step == 4
    averaged = resumed.averaged_state(model)
    assert torch.equal(averaged["weight"], torch.full_like(model.weight, 2.0))
