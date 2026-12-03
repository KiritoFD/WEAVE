"""Regression coverage for independent E-Core texture and discriminator switches."""
from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import torch
from torch import nn

import src.train.core.duel as duel


class _MomentFeatures(nn.Module):
    def forward(self, rgb, multi_scale=False):
        return rgb.mean(dim=(2, 3), keepdim=True)


class _VGGFeatures:
    def __init__(self):
        self.s1 = nn.Identity()
        self.s2 = nn.Identity()
        self.s3 = nn.Identity()
        self.s4 = nn.Identity()


class _PixelBridge:
    def __init__(self, *_args, **_kwargs):
        self.vgg = _VGGFeatures()
        self.layers = []
        self.scale = torch.ones(1, 3, 1, 1)


class _Rollout(nn.Module):
    def __init__(self, *_args, **_kwargs):
        super().__init__()

    def forward_style(self, rgb):
        b = len(rgb)
        device = rgb.device
        return (torch.zeros(b, 64, 8, 8, device=device),
                torch.zeros(b, 128, 4, 4, device=device),
                torch.zeros(b, 256, 2, 2, device=device),
                torch.zeros(b, 512, 1, 1, device=device))

    def forward_gray_r42(self, rgb):
        return rgb.mean(dim=1, keepdim=True)


class _CNXStages(nn.Sequential):
    pass


def _bare_critic(*, disable_moment_matching: bool):
    critic = object.__new__(duel._DuelPerceptualCritic)
    critic.device = "cpu"
    critic.precision = "float32"
    critic.pixel = SimpleNamespace(vgg=_MomentFeatures(), layers=[], scale=torch.ones(1, 3, 1, 1))
    critic.vgg_ro = SimpleNamespace(forward_gray_r42=lambda rgb: rgb.mean(dim=1, keepdim=True))
    critic.swd_ext = None
    critic.disable_patch_swd = True
    critic.disable_swd = True
    critic.disable_moment_matching = disable_moment_matching
    critic.disable_gss = False
    critic.disable_lcn = False
    critic.include_vgg_discriminator = True
    critic.w_luma = torch.tensor([1.0, 0.0, 0.0, 0.0])
    critic.b_luma = torch.tensor(0.0)
    critic._decode = lambda z: z[:, :3]
    critic._autocast = lambda: nullcontext()
    return critic


def test_disabling_patch_swd_keeps_moment_matching_active():
    pred = torch.zeros(2, 4, 16, 16, requires_grad=True)
    target = torch.ones_like(pred)
    common = (pred, target, target, torch.zeros(2, dtype=torch.bool),
              torch.ones(2), ())

    critic = _bare_critic(disable_moment_matching=False)
    loss, *_ = critic.compute_pixel_and_struct(
        *common, disable_patch_swd=True, w_gss=0.0, w_lcn=0.0,
    )
    assert loss.item() > 0.0
    grad, = torch.autograd.grad(loss, pred)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0

    no_moments = _bare_critic(disable_moment_matching=True)
    zero_loss, *_ = no_moments.compute_pixel_and_struct(
        *common, disable_patch_swd=True, w_gss=0.0, w_lcn=0.0,
    )
    assert zero_loss.item() == 0.0


def test_gan_off_keeps_rgb_objective_without_real_rgb_or_lcn_work(monkeypatch):
    pred = torch.zeros(2, 4, 16, 16, requires_grad=True)
    target = torch.ones_like(pred)
    common = (pred, target, target, torch.zeros(2, dtype=torch.bool), torch.ones(2), ())
    critic = _bare_critic(disable_moment_matching=False)
    critic.disable_lcn = True

    def fail_if_lcn_called(*_args):
        raise AssertionError("R6 full-batch LCN must not be repeated inside the pixel critic")

    monkeypatch.setattr(duel, "latent_lcn_cost", fail_if_lcn_called)

    loss, rgb_pred, rgb_real, _ = critic.compute_pixel_and_struct(
        *common, return_real_rgb=False, disable_patch_swd=True, w_gss=0.0, w_lcn=0.0,
    )
    assert loss.item() > 0.0
    assert rgb_pred is not None and rgb_real is None
    grad, = torch.autograd.grad(loss, pred)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_gan_off_disables_adversarial_schedule_after_ramp_starts():
    from src.train.core.e_core import _adversarial_weight_at_step

    assert _adversarial_weight_at_step(351, enabled=False, weight=.05, start=350, ramp=300) == 0.0
    assert _adversarial_weight_at_step(351, enabled=True, weight=.05, start=350, ramp=300) == .05 / 300


def test_vgg_discriminator_feature_toggle_is_independent_of_patch_swd(monkeypatch):
    monkeypatch.setattr(duel, "PixelBridgeV28", _PixelBridge)
    monkeypatch.setattr(duel, "FrozenVGG16Rollout", _Rollout)
    monkeypatch.setattr(duel, "load_convnext_tiny_offline", lambda *_a, **_kw: _CNXStages())
    monkeypatch.setattr(duel._DuelPerceptualCritic, "_autocast", lambda self: nullcontext())

    kwargs = {"disable_patch_swd": True, "share_frozen_features": True}
    with_vgg = duel._DuelPerceptualCritic(
        {"w": torch.ones(4), "b": torch.tensor(0.0)}, device="cpu",
        include_vgg_discriminator=True, **kwargs,
    )
    without_vgg = duel._DuelPerceptualCritic(
        {"w": torch.ones(4), "b": torch.tensor(0.0)}, device="cpu",
        include_vgg_discriminator=False, **kwargs,
    )

    rgb = torch.rand(2, 3, 16, 16)
    vgg_feats = with_vgg.extract_d_feats(rgb)
    cnx_feats = without_vgg.extract_d_feats(rgb)
    assert {"vgg_s2", "vgg_s3", "vgg_s4"}.issubset(vgg_feats)
    assert not ({"vgg_s2", "vgg_s3", "vgg_s4"} & cnx_feats.keys())
    assert {"cnx_s1", "cnx_s2", "cnx_s3"}.issubset(vgg_feats)
    assert {"cnx_s1", "cnx_s2", "cnx_s3"}.issubset(cnx_feats)

    full_d = duel.ProjectedMultiScaleD(include_vgg=True)
    cnx_only_d = duel.ProjectedMultiScaleD(include_vgg=False)
    assert len(full_d.specs) == 6
    assert len(cnx_only_d.specs) == 3
    assert all(name.startswith("cnx_") for name, _, _ in cnx_only_d.specs)
