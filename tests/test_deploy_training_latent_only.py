"""Tests for deploy.training pure-latent switch and zero-pixel-level execution."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import deploy.training.engine as engine


def _dummy_assets():
    n_src = 4
    n_pairs = n_src * 5
    src = torch.arange(n_src).repeat_interleave(5)
    tid = torch.arange(5).repeat(n_src)
    sid = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    same = sid[src] == tid
    assets = {
        "ccf": {
            "train": {
                "z": torch.randn(n_src, 4, 16, 16),
                "c_64": torch.randn(n_src, 4, 16, 16),
                "sid": sid,
            },
            "luma_proj": {
                "w": torch.tensor([0.25, 0.25, 0.25, 0.25]),
                "b": torch.tensor(0.5),
            },
        },
        "cnx": {"train": {"q32": torch.randn(n_src, 32, 4, 4)}},
        "teacher": {
            "src": src,
            "tid": tid,
            "same": same,
            "hiC": torch.randn(n_pairs, 4, 16, 16),
            "hiS": torch.randn(n_pairs, 4, 16, 16),
        },
    }
    raw_stats = torch.randn(5, 417)
    priors = {
        "P_Y": torch.eye(4),
        "P_C": torch.eye(4),
        "mu_c": torch.zeros(4),
        "std_c": torch.ones(4),
    }
    return assets, raw_stats, priors


def test_latent_only_skips_all_pixel_level_computation(tmp_path, monkeypatch):
    cfg = json.loads(Path("deploy/training/config.json").read_text(encoding="utf-8-sig"))
    cfg["updates"] = 2
    cfg["effective_batch"] = 4
    cfg["micro"] = 2
    cfg["pixel_micro"] = 2
    cfg["disable_pixel_level"] = True

    monkeypatch.setattr(engine, "load_assets", lambda _cfg, _dev: _dummy_assets())
    monkeypatch.setattr(
        engine,
        "critic_factory",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("critic_factory must not run in latent_only")),
    )

    class _TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(4, 4, 1)

        def forward(self, zs, *_args, **_kwargs):
            return zs + self.conv(zs) * 0.1

    import src.model.student as student_mod
    monkeypatch.setattr(student_mod, "build_student_model", lambda *_a, **_kw: _TinyModel())

    out = tmp_path / "latent_run"
    report = engine.train(
        cfg, "latent_only", out, tmp_path / "bundle", tmp_path / "vgg.pth",
        {"test": "prov"}, smoke=True, resume=False, device="cpu",
    )
    assert report["status"] == "smoke"
    assert report["disable_pixel_level"] is True
    assert report["rgb_decoder_used_during_training"] is False
    assert report["full_vgg_cnx_discriminator"] is False
    assert report["swd_computation_disabled"] is True
    assert report["latent_lcn_retained"] is True
    assert (out / "step_zero.pt").is_file()
    assert (out / "smoke" / "latent_only" / "progress.json").is_file()

    with pytest.raises(ValueError, match="disable_pixel_level"):
        engine.train(
            cfg, "rgb_no_swd", out, tmp_path / "bundle", tmp_path / "vgg.pth",
            {"test": "prov"}, smoke=True, resume=False, device="cpu",
        )


def test_evaluate_cli_accepts_latent_only(monkeypatch):
    import deploy.training.evaluate as evaluate
    import sys

    monkeypatch.setattr(
        sys, "argv",
        ["evaluate.py", "--stage", "measure", "--out", "o", "--bundle", "b", "--arm", "latent_only"],
    )
    # Just verify argument parsing does not reject latent_only before contract check.
    with pytest.raises(FileNotFoundError):
        evaluate.main()
