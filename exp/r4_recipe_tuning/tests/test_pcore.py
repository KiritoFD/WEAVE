"""Small CPU integrations for P update, warm-start streams and exact stop/resume."""
from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from exp.r4_recipe_tuning.optim import calibrate_muon_relative_lr, zero_lr_moments_burn_in
from exp.v34_frontier import train_common as trainer


class TinyP(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Conv2d(4, 4, 1)

    def forward(self, zt, y16, q16, tid, u, tau, **kwargs):
        # Exercise global RNG checkpointing without GPU or a feature extractor.
        jitter = 0.99 + 0.01 * torch.rand(()) if self.training else 1.0
        return self.body(zt) * jitter


class TinyCritic:
    def __init__(self, device, *, convnext_path=None, vgg16_path=None, s10_path=None):
        pass

    def set_moment_scale(self, samples):
        pass

    def loss(self, predicted, target, projections):
        return (predicted - target).square().mean()


@pytest.fixture
def tiny_p(monkeypatch, tmp_path):
    torch.manual_seed(100)
    # Isolate CPU tests from CUDA RNG initialization by checkpoint helpers.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    train = {"z": torch.randn(10, 4, 4, 4), "sid": torch.arange(5).repeat_interleave(2),
             "y_64": torch.rand(10, 1, 4, 4)}
    pool = {"z_real": torch.randn(5, 4, 4, 4), "y_64": torch.rand(5, 1, 4, 4),
            "tid": torch.arange(5), "real_idx": torch.arange(5)}
    pool_path = tmp_path / "pool.pt"
    torch.save(pool, pool_path)
    monkeypatch.setattr(trainer, "POOL_C_PATH", pool_path)
    monkeypatch.setattr(trainer, "load_cache", lambda *args: {
        "train": train, "luma_proj": {"w": torch.ones(4), "b": torch.zeros(())}})
    monkeypatch.setattr(trainer, "coarse_y16_lcn", lambda y: y)
    monkeypatch.setattr(trainer, "project_latent_y16_lcn", lambda z, w, b: z.mean(1, keepdim=True))
    monkeypatch.setattr(trainer, "_HighTEndpointSWDCritic", TinyCritic)
    assets = {"stiefel": {"train": {"q32": torch.randn(10, 2, 4, 4)}},
              "bank": {"norm_417_all": torch.randn(10, 417), "sub_raw417": torch.randn(5, 8, 417),
                       "core_idx_per_style": [torch.tensor([2*s, 2*s+1]) for s in range(5)]}}
    monkeypatch.setattr(trainer, "build_or_load_cnx_assets", lambda **kwargs: assets)

    def build_model(**kwargs):
        return TinyP(), {"base_dim": kwargs["base_dim"], "u_dim": kwargs["u_dim"],
                         "cond_dim": kwargs["cond_dim"], "use_adapter": False,
                         "total_params": 20, "pcore_params": 20, "ctrl_params": 0}

    monkeypatch.setattr(trainer, "build_pcore_v34", build_model)
    warm = tmp_path / "warm.pt"
    torch.save({"ema": TinyP().state_dict()}, warm)
    return dict(updates=12, batch_size=10, seed_offset=91, device="cpu", r4_enabled=True,
                r4_warmstart_ckpt=warm, r4_lr=1e-3, r4_micro=5,
                r4_y16_full_batch=True, r4_swd_policy="stratified6", r4_swd_jacobian_power=0.5,
                r4_enable_burn_in=True, r4_burn_steps=2, r4_warmup_steps=3,
                r4_enable_tail_swa=True, r4_checkpoint_interval=6)


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _assert_same(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for x, y in zip(left, right):
            _assert_same(x, y)
    else:
        assert left == right


def test_p_stop_resume_matches_uninterrupted_optimizer_ema_swa(tiny_p, tmp_path):
    full = trainer.train_pcore_v34("arm", tmp_path / "full", **tiny_p)
    interrupted_dir = tmp_path / "interrupted"
    completed = 0

    def stop_after_nine_checks():
        nonlocal completed
        completed += 1
        return completed == 9

    with pytest.raises(InterruptedError, match="optimizer step 7"):
        trainer.train_pcore_v34("arm", interrupted_dir, **tiny_p, r4_should_stop=stop_after_nine_checks)
    assert not (interrupted_dir / "arm_final.pt").exists()
    stopped = _load(interrupted_dir / "arm_r4_resume.pt")
    assert stopped["step"] == 7 and stopped["tail_swa"]["count"] == 0
    resumed = trainer.train_pcore_v34("arm", interrupted_dir, **tiny_p)
    a, b = _load(full["resume"]), _load(resumed["resume"])
    for key in ("model", "ema", "opt", "tail_swa", "r4_recipe"):
        _assert_same(a[key], b[key])
    assert a["step"] == b["step"] == 12


def test_burn_does_not_change_formal_data_noise_stream(tiny_p, tmp_path, monkeypatch):
    batches = []
    run_step = trainer.run_pcore_train_step

    def record(**kwargs):
        if kwargs.get("r4_perform_optimizer_step", True):
            batches.append((kwargs["zt"].clone(), kwargs["tid"].clone(), kwargs["y16_aug"].clone()))
        return run_step(**kwargs)

    monkeypatch.setattr(trainer, "run_pcore_train_step", record)
    trainer.train_pcore_v34("arm", tmp_path / "burn", **{**tiny_p, "updates": 2})
    burn_batches = batches[:]
    batches.clear()
    trainer.train_pcore_v34("arm", tmp_path / "no_burn", **{**tiny_p, "updates": 2, "r4_enable_burn_in": False})
    for burned, plain in zip(burn_batches, batches):
        for x, y in zip(burned, plain):
            assert torch.equal(x, y)


def test_default_p_step_performs_exactly_one_update(tiny_p):
    model = TinyP()
    ema = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    z = torch.randn(4, 4, 4, 4)
    trainer.run_pcore_train_step(
        model=model, ema=ema, opt=optimizer, params_list=list(model.parameters()), swd_critic=TinyCritic("cpu"),
        w_luma=torch.ones(4), b_luma=torch.zeros(()), z1=z, zt=z, target_v=z * .2,
        y16=z[:, :1], y16_aug=z[:, :1], y16_clean_m=torch.ones(4, dtype=torch.bool), q16_aug=z,
        tid=torch.arange(4), u_in=torch.zeros(4, 417), tau=torch.full((4,), .8),
        ds=torch.zeros(4, dtype=torch.bool), dc=torch.zeros(4, dtype=torch.bool), lscale=torch.ones(4),
        gamma_b=torch.ones(4), micro=2, accum=2, swd_micro=2, step=2, seed_base=42, device="cpu")
    assert all(int(state["step"]) == 1 for state in optimizer.state.values())


def test_shadow_calibrates_only_muon_matrices_and_excludes_decay():
    model = nn.Sequential(nn.Linear(2, 2, bias=False), nn.Linear(2, 1))
    before = copy.deepcopy(model.state_dict())

    def backward(model, optimizer, batch):
        # Connected zero gradients: any movement is pure AdamW weight decay.
        loss = sum(p.sum() * 0 for p in model.parameters())
        loss.backward()
        return loss.detach()

    with pytest.raises(RuntimeError, match="no nonzero matrix gradient updates"):
        calibrate_muon_relative_lr(model, batch_factory=lambda stream: iter([None]),
                                   backward_step=backward, lr=.01, weight_decay=.1,
                                   steps=1, burn_steps=0, grad_clip_norm=None)
    _assert_same(before, model.state_dict())


def test_burn_restores_mutable_buffers():
    model = nn.BatchNorm1d(2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    before = copy.deepcopy(model.state_dict())

    def backward(batch):
        loss = model(batch).square().mean()
        loss.backward()
        return loss.detach()

    zero_lr_moments_burn_in(model, optimizer, [torch.randn(4, 2)], backward, steps=1)
    _assert_same(before, model.state_dict())
