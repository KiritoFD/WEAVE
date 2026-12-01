"""CPU-only contracts for scratch initialization, EMA, and resume guards."""
from pathlib import Path

import pytest
import torch
from torch import nn

from src.train.core.support.r5_state import (
    move_shadows,
    restore_fixed_ema,
    state_sha256,
    update_shadow,
    validate_ema_specs,
    validate_explicit_resume,
    validate_resume_step,
)


def test_state_hash_covers_names_shapes_dtype_and_values():
    state = {"weight": torch.arange(6, dtype=torch.float32).reshape(2, 3)}
    assert state_sha256(state) == state_sha256({"weight": state["weight"].clone()})
    assert state_sha256(state) != state_sha256({"renamed": state["weight"]})
    assert state_sha256(state) != state_sha256({"weight": state["weight"].double()})
    assert state_sha256(state) != state_sha256({"weight": state["weight"].reshape(3, 2)})


def test_ema_specs_require_fixed_base_and_safe_unique_names():
    specs = ({"name": "fixed_994", "kind": "fixed", "beta": .994},
             {"name": "fixed_996", "kind": "fixed", "beta": .996})
    assert validate_ema_specs(specs, base_name="fixed_994", base_beta=.994) == specs
    with pytest.raises(ValueError, match="requires original EMA"):
        validate_ema_specs(specs[1:], base_name="fixed_994", base_beta=.994)
    with pytest.raises(ValueError, match="unique safe"):
        validate_ema_specs((specs[0], {**specs[0]}), base_name="fixed_994", base_beta=.994)


def test_ema_updates_match_model_and_resume_moves_shadow(tmp_path):
    model = nn.Linear(3, 2)
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    old = {key: value.clone() for key, value in state.items()}
    with torch.no_grad():
        for param in model.parameters():
            param.add_(2)
    update_shadow(state, model, .5)
    for key, value in model.state_dict().items():
        assert torch.allclose(state[key], (old[key] + value) / 2, atol=1e-7, rtol=1e-7)
    moved = move_shadows([{"spec": {"name": "fixed_994"}, "state": state}], "cpu")
    assert all(value.device.type == "cpu" for value in moved[0]["state"].values())


def test_fixed_ema_resume_supports_shadow_and_legacy_root_slot():
    model = nn.Linear(3, 2)
    state = {key: value.detach().clone() + 4 for key, value in model.state_dict().items()}
    restore_fixed_ema(model, {"ema_shadows": [{"spec": {"name": "fixed_996"}, "state": state}]},
                      name="fixed_996")
    assert all(torch.equal(model.state_dict()[key], value) for key, value in state.items())
    other = nn.Linear(3, 2)
    restore_fixed_ema(other, {"ema": state}, name="fixed_996")
    assert all(torch.equal(other.state_dict()[key], value) for key, value in state.items())


@pytest.mark.parametrize("step", [0, 1, 3500])
def test_resume_accepts_only_complete_steps(step):
    assert validate_resume_step(step, 3500) == step


@pytest.mark.parametrize("step", [-1, 3501, True, 2.0])
def test_resume_rejects_invalid_or_out_of_horizon_step(step):
    with pytest.raises(ValueError, match="optimizer step"):
        validate_resume_step(step, 3500)


def test_explicit_resume_must_exist_and_formal_resume_is_not_a_smoke():
    with pytest.raises(FileNotFoundError):
        validate_explicit_resume(Path("missing-resume.pt"), smoke_steps=0)
    with pytest.raises(ValueError, match="cannot resume"):
        validate_explicit_resume(Path(__file__), smoke_steps=2)
    validate_explicit_resume(None, smoke_steps=2)


def test_pcore_deferred_metric_sync_preserves_loss_and_gradient():
    from src.train.core.p_core import run_pcore_train_step

    class TinyP(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(4, 4, 1)

        def forward(self, zt, y16, q16, tid, u, tau, **kwargs):
            return self.conv(zt)

    class DisabledCritic:
        pass

    torch.manual_seed(804)
    initial = TinyP().state_dict()
    models, emas, opts = [], [], []
    for _ in range(2):
        model = TinyP()
        model.load_state_dict(initial)
        ema = TinyP()
        ema.load_state_dict(initial)
        models.append(model)
        emas.append(ema)
        opts.append(torch.optim.AdamW(model.parameters(), lr=1e-3))

    batch = 4
    z1, zt = (torch.randn(batch, 4, 64, 64) for _ in range(2))
    y16 = torch.randn(batch, 1, 16, 16)
    q16, u = torch.randn(batch, 32, 16, 16), torch.randn(batch, 417)
    target_v = torch.randn_like(z1)
    args = dict(swd_critic=None, w_luma=torch.ones(4), b_luma=torch.zeros(()),
                z1=z1, zt=zt, target_v=target_v, y16=y16,
                y16_aug=y16, y16_clean_m=torch.ones(batch, dtype=torch.bool), q16_aug=q16,
                tid=torch.arange(batch), u_in=u, tau=torch.full((batch,), .8),
                ds=torch.zeros(batch, dtype=torch.bool), dc=torch.zeros(batch, dtype=torch.bool),
                lscale=torch.ones(batch), gamma_b=torch.ones(batch), micro=2, accum=2,
                swd_micro=2, step=1, seed_base=4, disable_s10_swd=True, device="cpu")
    results = []
    for i, defer in enumerate((False, True)):
        results.append(run_pcore_train_step(model=models[i], opt=opts[i], ema=emas[i],
                                            params_list=list(models[i].parameters()),
                                            defer_metric_sync=defer, **args))
    eager, deferred = results
    assert deferred[0].item() == pytest.approx(eager[0], abs=1e-7)
    assert deferred[1].item() == pytest.approx(eager[1], abs=1e-7)
    assert deferred[2].item() == 0.0 and eager[2] == 0.0
    assert torch.equal(deferred[3], torch.as_tensor(eager[3]))
    assert all(torch.equal(a, b) for a, b in zip(models[0].parameters(), models[1].parameters()))
