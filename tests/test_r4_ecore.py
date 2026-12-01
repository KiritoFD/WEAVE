from __future__ import annotations

import pytest
import torch
from torch import nn

from exp.r4_recipe_tuning.checkpoint import capture_rng_state, restore_rng_state
from exp.r4_recipe_tuning.optim import TailSWA, zero_lr_moments_burn_in
from exp.v32_nodino.train_ecore_nodino import (
    blend_raw_conditions,
    r4_e_endpoint_selection,
    _latent_loss_ecore_r4,
    _sample_duel_batch,
    select_teacher_pair_rows,
    _r4_e_backward,
    validate_r4_e_recipe,
)


def test_r4_e_recipe_defaults_and_strict_switch_validation(tmp_path):
    recipe = validate_r4_e_recipe({"lr": 1e-5, "style_target": "endpoint_sampled"})
    assert recipe["optimizer"] == "adamw"
    assert recipe["raw_pixel_target"] is False
    assert recipe["style_target"] == "endpoint_sampled"
    assert recipe["teacher_pair_fraction"] == 1.0
    assert validate_r4_e_recipe({"teacher_pair_fraction": .1})["teacher_pair_fraction"] == .1
    with pytest.raises(ValueError, match="teacher_pair_fraction"):
        validate_r4_e_recipe({"teacher_pair_fraction": .4})
    with pytest.raises(ValueError, match="unknown R4 E recipe fields"):
        validate_r4_e_recipe({"optimizer_lr": 1e-5})
    with pytest.raises(ValueError, match="raw_condition_cache"):
        validate_r4_e_recipe({"input_domain": "raw50"})
    with pytest.raises(ValueError, match="RGB target/teacher mapping cache"):
        validate_r4_e_recipe({"raw_pixel_target": True})
    with pytest.raises(ValueError, match="measured muon_relative_lr"):
        validate_r4_e_recipe({"optimizer": "muon_adamw", "muon_relative_lr": .01})
    artifact = tmp_path / "muon.json"
    artifact.write_text('{"muon_relative_lr":0.01}', encoding="utf-8")
    assert validate_r4_e_recipe({"optimizer": "muon_adamw", "muon_relative_lr": .01,
                                 "muon_calibration_path": str(artifact)})["optimizer"] == "muon_adamw"


def test_pair_ablation_selects_whole_sources_per_style_and_keeps_identity():
    # Four source images per style; target rows are source->all five styles.
    sid = torch.arange(5).repeat_interleave(4)
    src = torch.arange(20).repeat_interleave(5)
    tid = torch.arange(5).repeat(20)
    same = tid == sid[src]
    hi = torch.arange(len(src))
    pairs = {"src": src, "tid": tid, "same": same, "hiC": hi, "hiS": hi + 100,
             "description": "not a pair tensor"}
    selected_rows, manifest = select_teacher_pair_rows(pairs, sid, .25, seed=17)
    assert manifest["source_style_counts"] == {str(i): 1 for i in range(5)}
    assert manifest["sources"] == 5 and manifest["pairs"] == 25
    chosen_src = src[selected_rows].unique(sorted=True)
    assert len(chosen_src) == 5
    assert torch.equal(src[selected_rows], torch.repeat_interleave(chosen_src, 5))
    assert torch.equal(tid[selected_rows], torch.arange(5).repeat(5))
    assert torch.equal(same[selected_rows], sid[src[selected_rows]] == tid[selected_rows])
    assert manifest["same_count"] == 5 and manifest["cross_count"] == 20
    again, same_manifest = select_teacher_pair_rows(pairs, sid, .25, seed=17)
    assert torch.equal(selected_rows, again) and manifest == same_manifest
    half_rows, half_manifest = select_teacher_pair_rows(pairs, sid, .5, seed=17)
    assert half_manifest["sources"] == 10 and half_manifest["pairs"] == 50
    assert len(src[half_rows].unique()) == 10
    filtered = {key: (value[selected_rows] if torch.is_tensor(value) and value.ndim > 0 and
                      len(value) == len(src) else value) for key, value in pairs.items()}
    sample_rows, levels, codes = _sample_duel_batch(
        filtered, filtered["same"].nonzero().flatten(), (~filtered["same"]).nonzero().flatten(),
        1, 20, 4, torch.Generator().manual_seed(37))
    assert len(sample_rows) == len(levels) == len(codes) == 20
    assert set(filtered["src"][sample_rows].tolist()).issubset(set(chosen_src.tolist()))
    assert torch.equal(filtered["same"][sample_rows],
                       sid[filtered["src"][sample_rows]] == filtered["tid"][sample_rows])
    assert int(filtered["same"][sample_rows].sum()) == 4


@pytest.mark.parametrize("mode", ("original", "barycenter", "smooth"))
def test_r4_e_haar_objective_runs_real_cpu_forward_backward(mode):
    pred = torch.randn(4, 4, 8, 8, requires_grad=True)
    a, b = torch.randn_like(pred), torch.randn_like(pred)
    lv, same = torch.tensor([.50, .65, .75, .50]), torch.tensor([False, False, False, True])
    batch = {"endpoint_a": a, "endpoint_b": b,
             "endpoint_alpha": ((lv - .45) / .55).clamp(0, 1),
             "endpoint_active": torch.tensor([True, True, False, False])}
    loss = _latent_loss_ecore_r4(pred, a.lerp(b, .5), lv, same, "original", batch, mode)
    grad, = torch.autograd.grad(loss, pred)
    assert torch.isfinite(loss) and torch.isfinite(grad).all() and float(grad.norm()) > 0


@pytest.mark.parametrize("haar,style,cap", [
    ("original", "interpolated", 0.0),
    ("barycenter", "interpolated", 0.35),
    ("smooth", "endpoint_sampled", 0.0),
    ("original", "endpoint_barycenter", 0.35),
])
def test_r4_e_actual_backward_wires_endpoints_and_style_modes(haar, style, cap):
    class TinyE(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(.7))

        def forward(self, source, c64, q32, tid, levels, raw_stats, priors, *, noise):
            return self.scale * (source + noise)

    class Critic:
        def __init__(self):
            self.seen = None

        def compute_pixel_and_struct(self, pred, target, source, same, levels, projection,
                                     *, sample_weights, w_gss, w_lcn, **extra):
            self.seen = extra
            loss = ((pred - target) ** 2).mean() * sample_weights.mean()
            return loss, pred, target, loss.detach()

    model, critic = TinyE(), Critic()
    shape = (4, 4, 8, 8)
    source, a, b = (torch.randn(shape) for _ in range(3))
    levels = torch.tensor([.50, .65, .75, .50])
    active = torch.tensor([True, True, False, False])
    batch = {"source": source, "target": a.lerp(b, .5), "c64": torch.zeros(4, 4, 8, 8),
             "q32": torch.zeros(4, 32, 8, 8), "tid": torch.tensor([0, 1, 2, 3]),
             "levels": levels, "same": torch.tensor([False, False, False, True]),
             "noise": torch.randn(shape), "endpoint_a": a, "endpoint_b": b,
             "endpoint_alpha": ((levels - .45) / .55).clamp(0, 1),
             "endpoint_active": active, "endpoint_choices": torch.tensor([False, True, False, False])}
    recipe = {"micro": 2, "pixel_micro": 2, "pixel_cap_ratio": cap, "grad_clip": 2.,
              "mid_loss_type": "original", "style_target": style, "haar_target": haar,
              "raw_pixel_target": False}
    metrics = _r4_e_backward(model=model, critic=critic, batch=batch, raw_stats=torch.zeros(5, 417),
                             priors={}, recipe=recipe, projection=())
    assert torch.isfinite(metrics["latent"]) and torch.isfinite(metrics["grad_norm"])
    assert model.scale.grad is not None and torch.isfinite(model.scale.grad)
    if style == "endpoint_sampled":
        assert set(critic.seen) == {"r4_endpoint_sample", "r4_bary_mask"}
    elif style == "endpoint_barycenter":
        assert set(critic.seen) == {"r4_endpoint_a", "r4_endpoint_b", "r4_alpha", "r4_bary_mask"}


def test_raw_condition_blend_is_paired_and_reproducible():
    rec_c, rec_q = torch.zeros(8, 4, 2, 2), torch.zeros(8, 32, 2, 2)
    raw_c, raw_q = torch.ones_like(rec_c), torch.full_like(rec_q, 2.0)
    g1 = torch.Generator().manual_seed(82)
    g2 = torch.Generator().manual_seed(82)
    c1, q1, mask1 = blend_raw_conditions(rec_c, rec_q, raw_c, raw_q, domain="raw50", generator=g1)
    c2, q2, mask2 = blend_raw_conditions(rec_c, rec_q, raw_c, raw_q, domain="raw50", generator=g2)
    assert torch.equal(mask1, mask2) and mask1.any() and (~mask1).any()
    assert torch.equal(c1, c2) and torch.equal(q1, q2)
    assert torch.equal(c1[:, 0, 0, 0].bool(), q1[:, 0, 0, 0].bool())
    with pytest.raises(ValueError, match="shapes differ"):
        blend_raw_conditions(rec_c, rec_q, raw_c[:1], raw_q, domain="raw100", generator=g1)


def test_endpoint_sample_uses_declared_midpoint_codes_only():
    codes = torch.tensor([3, 3, 2, 3, 3])
    levels = torch.tensor([.50, .70, .70, .45, 1.0])
    same = torch.tensor([False, False, False, False, False])
    active, alpha, choices = r4_e_endpoint_selection(codes, levels, same,
                                                      generator=torch.Generator().manual_seed(8))
    assert active.tolist() == [True, True, False, False, False]
    assert alpha[0].item() == pytest.approx(1 / 11)
    assert alpha[1].item() == pytest.approx(5 / 11)
    assert choices.dtype == torch.bool and len(choices) == len(codes)


def _toy_step(model, optimizer, batch):
    optimizer.zero_grad(set_to_none=True)
    loss = model(batch).square().mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
    return loss.detach()


def test_r4_toy_fullstate_resume_and_tail_swa_match_uninterrupted(tmp_path):
    initial = nn.Linear(2, 1)
    original = {k: v.detach().clone() for k, v in initial.state_dict().items()}
    uninterrupted = nn.Linear(2, 1)
    resumed = nn.Linear(2, 1)
    uninterrupted.load_state_dict(original)
    resumed.load_state_dict(original)
    opt_full = torch.optim.AdamW(uninterrupted.parameters(), lr=.01, betas=(.5, .99), weight_decay=.02)
    opt_resume = torch.optim.AdamW(resumed.parameters(), lr=.01, betas=(.5, .99), weight_decay=.02)
    ema_full, ema_resume = nn.Linear(2, 1), nn.Linear(2, 1)
    ema_full.load_state_dict(original)
    ema_resume.load_state_dict(original)
    swa_full, swa_resume = TailSWA(start_after=1, stride=1), TailSWA(start_after=1, stride=1)
    batches = [torch.tensor([[1.0, i / 5], [i / 7, -1.0]]) for i in range(1, 5)]

    for step, batch in enumerate(batches, 1):
        _toy_step(uninterrupted, opt_full, batch)
        with torch.no_grad():
            for ep, p in zip(ema_full.parameters(), uninterrupted.parameters()):
                ep.lerp_(p, .1)
        swa_full.update(uninterrupted, step)
        if step == 2:
            checkpoint = tmp_path / "fullstate.pt"
            torch.save({"online": uninterrupted.state_dict(), "ema": ema_full.state_dict(),
                        "optimizer": opt_full.state_dict(), "step": step,
                        "tail_swa": swa_full.state_dict()}, checkpoint)

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    resumed.load_state_dict(saved["online"], strict=True)
    ema_resume.load_state_dict(saved["ema"], strict=True)
    opt_resume.load_state_dict(saved["optimizer"])
    swa_resume.load_state_dict(saved["tail_swa"])
    for step, batch in enumerate(batches[2:], 3):
        _toy_step(resumed, opt_resume, batch)
        with torch.no_grad():
            for ep, p in zip(ema_resume.parameters(), resumed.parameters()):
                ep.lerp_(p, .1)
        swa_resume.update(resumed, step)
    assert all(torch.equal(a, b) for a, b in zip(uninterrupted.parameters(), resumed.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(ema_full.parameters(), ema_resume.parameters()))
    assert all(torch.equal(swa_full.sums[k], swa_resume.sums[k]) for k in swa_full.sums)


def test_burn_uses_full_objective_but_does_not_move_model_or_consume_rng():
    model = nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.1)
    weights_before = [p.detach().clone() for p in model.parameters()]
    rng_before = capture_rng_state()
    batches = [torch.tensor([[1.0, float(i)]]) for i in range(3)]
    objectives = []

    def backward(batch):
        loss_latent = model(batch).square().mean()
        loss_texture = (model(batch) - 1).abs().mean()
        loss = loss_latent + .38 * loss_texture
        objectives.append((float(loss_latent.detach()), float(loss_texture.detach())))
        loss.backward()
        return loss.detach()

    result = zero_lr_moments_burn_in(model, optimizer, batches, backward, steps=3)
    assert result["optimizer_state_entries"] == 2
    assert len(objectives) == 3 and all(lat > 0 and pix > 0 for lat, pix in objectives)
    assert all(torch.equal(before, after) for before, after in zip(weights_before, model.parameters()))
    after_burn = capture_rng_state()
    probe_a = torch.rand(4)
    restore_rng_state(rng_before)
    probe_b = torch.rand(4)
    assert torch.equal(probe_a, probe_b)
    restore_rng_state(after_burn)

