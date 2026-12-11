"""Small CPU contracts for JSON recipes and independent scratch matrix arms."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from src.train.args import build_parser
from src.train.config import TrainingRequest


def test_json_cli_alias_and_matrix_selection():
    parser = build_parser()
    primary = parser.parse_args([
        "--json", "recipes.json", "--plan-only", "--only", "P00", "E00",
        "--smoke-steps", "2",
    ])
    legacy = parser.parse_args(["--config", "recipes.json", "--check"])
    assert primary.config == legacy.config == Path("recipes.json")
    assert primary.plan_only and primary.only == ["P00", "E00"]
    assert primary.smoke_steps == 2 and legacy.check


def test_request_defaults_disable_p_swd_and_roundtrip_scratch_recipe():
    default = TrainingRequest.from_dict({"run_name": "P00"})
    assert default.p.disable_s10_swd is True
    assert (default.p.drop_content_prob, default.p.style_instance_prob,
            default.p.style_bank_mode) == (0.30, 0.75, "k8")
    assert default.scratch is False
    request = TrainingRequest.from_dict({
        "run_name": "E03", "cores": ["E"], "scratch": True, "seed": 42,
        "e": {"optimizer": "adamw", "betas": [0.9, 0.99],
              "style_scale": 1.0, "checkpoint_interval": 200},
    })
    restored = TrainingRequest.from_dict(json.loads(json.dumps(request.to_dict())))
    assert restored == request
    assert restored.e.betas == (0.9, 0.99)
    assert restored.scratch and restored.seed == 42
    e_swd_off = TrainingRequest.from_dict({
        "run_name": "E_swd_off", "cores": ["E"], "scratch": True, "seed": 42,
        "e": {"disable_patch_swd": True},
    })
    assert e_swd_off.e.disable_patch_swd is True
    e_legacy_alias = TrainingRequest.from_dict({
        "run_name": "E_legacy_swd", "cores": ["E"], "scratch": True, "seed": 42,
        "e": {"disable_swd": True},
    })
    assert e_legacy_alias.e.disable_patch_swd is True
    with pytest.raises(ValueError, match="legacy alias"):
        TrainingRequest.from_dict({
            "run_name": "E_ambiguous_swd", "cores": ["E"], "scratch": True, "seed": 42,
            "e": {"disable_swd": True, "disable_patch_swd": False},
        })
    independent_switches = TrainingRequest.from_dict({
        "run_name": "E_independent_switches", "cores": ["E"], "scratch": True, "seed": 42,
        "e": {"disable_patch_swd": True, "disable_moment_matching": True,
              "include_vgg_discriminator": False},
    }).e
    assert independent_switches.disable_patch_swd
    assert independent_switches.disable_moment_matching
    assert not independent_switches.include_vgg_discriminator
    with pytest.raises(ValueError, match="preserve E00"):
        TrainingRequest.from_dict({
            "run_name": "E_muon_omits_objectives", "cores": ["E"], "scratch": True, "seed": 42,
            "e": {"optimizer": "muon_adamw", "disable_patch_swd": True,
                  "muon_control_lr": 4.5e-4, "disable_moment_matching": True},
        })


@pytest.mark.parametrize("payload", [
    {"p": {"updates": 3500.5}},
    {"p": {"batch_size": True}},
    {"e": {"checkpoint_interval": 2.5}},
    {"scratch": "true"},
])
def test_request_rejects_json_types_that_cannot_drive_update_loop(payload):
    with pytest.raises((TypeError, ValueError)):
        TrainingRequest.from_dict({"run_name": "invalid", **payload})


@pytest.mark.parametrize("payload", [
    {"warmstart_ckpt": "production.pt"},
    {"p": {"warmstart_from_ema": True}},
    {"e": {"lr_typo": 0.001}},
])
def test_unknown_or_warmstart_options_fail_before_training(payload):
    with pytest.raises(ValueError, match="unknown"):
        TrainingRequest.from_dict({"run_name": "bad", "scratch": True, **payload})


def _matrix_payload():
    return {
        "kind": "r5_matrix",
        "schema_version": 1,
        "run_name": "r5_contract",
        "output_dir": "runs/r5_contract",
        "seed": 42,
        "evaluate": False,
        "defaults": {
            "p": {"batch_size": 128, "micro": 64, "lr": 0.0003},
            "e": {"batch_size": 96, "micro": 32},
        },
        "arms": [
            {"id": "P00", "core": "P", "config": {"updates": 3500}},
            {"id": "P2500", "core": "P", "extends": "P00", "config": {"updates": 2500}},
            {"id": "P5000", "core": "P", "extends": "P00", "config": {"updates": 5000}},
            {"id": "E2000", "core": "E", "config": {"updates": 2000}},
            {"id": "E4000", "core": "E", "config": {"updates": 4000}},
        ],
    }


def test_matrix_expands_independent_full_duration_recipes_without_mutating_defaults():
    from src.train.matrix import resolve_matrix

    payload = _matrix_payload()
    original = deepcopy(payload)
    plan = resolve_matrix(payload)
    assert payload == original
    by_id = {arm["id"]: arm for arm in plan["arms"]}
    assert set(by_id) == {"P00", "P2500", "P5000", "E2000", "E4000"}
    for name, core, steps in (("P00", "P", 3500), ("P2500", "P", 2500),
                              ("P5000", "P", 5000), ("E2000", "E", 2000),
                              ("E4000", "E", 4000)):
        request = TrainingRequest.from_dict(by_id[name]["request"])
        assert request.run_name == name
        assert request.output_dir.replace("\\", "/").endswith("/r5_contract/arms")
        assert request.cores == (core,)
        assert request.scratch and request.seed == 42
        config = request.p if core == "P" else request.e
        assert config.updates == steps
        assert config.batch_size == (128 if core == "P" else 96)
    # Mutating an expanded arm must not change siblings or caller defaults.
    by_id["P2500"]["request"]["p"]["lr"] = 0.5
    assert by_id["P00"]["request"]["p"]["lr"] == 0.0003
    assert payload == original


def test_matrix_duplicate_ids_and_unknown_arm_fields_are_rejected():
    from src.train.matrix import resolve_matrix

    duplicate = _matrix_payload()
    duplicate["arms"].append(deepcopy(duplicate["arms"][0]))
    with pytest.raises(ValueError, match="[Dd]uplicate|unique"):
        resolve_matrix(duplicate)
    typo = _matrix_payload()
    typo["arms"][0]["updtaes"] = 3500
    with pytest.raises(ValueError, match="unknown"):
        resolve_matrix(typo)


def test_matrix_preserves_explicit_noop_skip_and_dependency_metadata(tmp_path):
    from src.train.matrix import load_matrix, resolve_matrix

    payload = _matrix_payload()
    payload["arms"].append({
        "id": "P02", "core": "P", "enabled": False,
        "skip_reason": "SWD-off makes sampling-only arm duplicate P00",
        "depends_on": ["P00"], "notes": "Retained for plan provenance",
        "config": {"swd_policy": "uniform6"},
    })
    plan = resolve_matrix(payload)
    skipped = next(arm for arm in plan["arms"] if arm["id"] == "P02")
    assert skipped["enabled"] is False
    assert "duplicate" in skipped["skip_reason"]
    assert skipped["depends_on"] == ["P00"]
    assert skipped["request"]["p"]["disable_s10_swd"] is True
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_matrix(path) == plan


def test_default_r5_matrix_uses_larger_batches_and_separates_muon_followup():
    from src.train.matrix import load_matrix

    plan = load_matrix(Path("configs/training/r5_matrix.json"))
    arms = {arm["id"]: arm for arm in plan["arms"]}
    p = TrainingRequest.from_dict(arms["P00"]["request"]).p
    e = TrainingRequest.from_dict(arms["E00"]["request"]).e
    assert (p.batch_size, p.micro, p.disable_s10_swd) == (384, 64, True)
    assert (e.batch_size, e.micro, e.disable_patch_swd) == (192, 32, True)
    assert not e.disable_moment_matching and e.include_vgg_discriminator
    assert arms["P06"]["enabled"] is False and arms["E05"]["enabled"] is False
    assert sum(arm["enabled"] for arm in arms.values()) == 14

    muon_plan = load_matrix(Path("configs/training/r5_muon_matrix.json"))
    muon_arms = {arm["id"]: arm for arm in muon_plan["arms"]}
    assert set(muon_arms) == {"P06", "E05"}
    assert all(arm["enabled"] for arm in muon_arms.values())
    assert all("r5_scratch_seed42_all_swd_off" in arm["request"]["shared_init_dir"]
               for arm in muon_arms.values())
    p_muon = TrainingRequest.from_dict(muon_arms["P06"]["request"]).p
    e_muon = TrainingRequest.from_dict(muon_arms["E05"]["request"]).e
    assert p_muon.disable_s10_swd and p_muon.muon_control_arm == "P00"
    assert e_muon.disable_patch_swd and e_muon.muon_control_arm == "E00"
    assert not e_muon.disable_moment_matching and e_muon.include_vgg_discriminator


@pytest.mark.parametrize("p", [
    {"drop_content_prob": -0.01}, {"drop_content_prob": 1.01},
    {"style_instance_prob": -0.01}, {"style_instance_prob": 1.01},
    {"style_bank_mode": "k16"}, {"style_bank_mode": True},
])
def test_p_style_distribution_contract_rejects_invalid_fields(p):
    with pytest.raises(ValueError):
        TrainingRequest.from_dict({"run_name": "bad_style_contract", "p": p})


def test_p_style_distribution_options_enter_the_frozen_recipe(monkeypatch, tmp_path):
    from src.train.core.recipes.p_core import train_pcore_v35

    observed = {}

    def capture(*args, **kwargs):
        observed.update(kwargs)
        return kwargs

    monkeypatch.setattr("src.train.core.p_core._train_pcore_v34_impl", capture, raising=False)
    request = TrainingRequest.from_dict({
        "run_name": "P11", "scratch": True, "seed": 42,
        "p": {"drop_content_prob": .65, "style_instance_prob": .75,
              "style_bank_mode": "k8"},
    })
    kwargs = {
        "r5_recipe": {"drop_content_prob": .65, "style_instance_prob": .75,
                      "style_bank_mode": "k8", "run_seed": 42},
        "r5_init_path": tmp_path / "step0.pt",
        "r7_online_only": True, "r7_trajectory_interval": 100,
    }
    train_pcore_v35("P11", tmp_path, **kwargs)
    assert observed["drop_content_prob"] == .65
    assert observed["style_instance_prob"] == .75
    assert observed["style_bank_mode"] == "k8"
    assert observed["r5_recipe"]["drop_content_prob"] == .65
    assert request.p.style_bank_mode == "k8"


def test_r6_1_matrix_is_18_seed42_4090_runs_with_108_selected_ema_tracks():
    from src.train.matrix import load_matrix

    plan = load_matrix(Path("configs/training/r6_1_zero_copy.json"))
    arms = {arm["id"]: arm for arm in plan["arms"]}
    assert len(arms) == 18
    assert set(arms) == {
        "P111", "P_lr050", "P_y16_off", "P_y16_micro", "P2500", "P5000",
        "E111", "E110", "E101", "E011", "E100", "E010", "E001", "E000",
        "E000_L0", "E2000", "E4000", "E000_4000",
    }
    assert sum(arm["enabled"] for arm in plan["arms"]) == 18
    total_updates = {core: 0 for core in ("P", "E")}
    ema_tracks = 0
    for arm in plan["arms"]:
        req = TrainingRequest.from_dict(arm["request"])
        assert req.seed == 42 and req.scratch and req.evaluate
        assert req.device == "cuda:0"
        core = arm["core"]
        config = req.p if core == "P" else req.e
        assert (config.batch_size, config.micro) == ((256, 128) if core == "P" else (96, 32))
        if core == "E":
            assert config.pixel_micro == 4
        else:
            assert config.archive_checkpoints and config.checkpoint_interval == 100
        assert config.r6_zero_copy
        assert config.compute_dtype == "bf16"
        assert not config.channels_last and config.fused_adamw
        assert config.compile_mode == "model" and not config.cuda_graph
        total_updates[core] += config.updates
        ema_tracks += len(config.ema_weights)
    assert total_updates == {"P": 21_500, "E": 35_200}
    assert ema_tracks == 108

    by_id = {arm["id"]: TrainingRequest.from_dict(arm["request"]) for arm in plan["arms"]}
    assert by_id["P111"].p.y16_full_batch and not by_id["P111"].p.disable_y16
    assert by_id["P_y16_micro"].p.y16_full_batch is False
    assert by_id["P_y16_off"].p.disable_y16
    p_full, p_local = vars(by_id["P111"].p).copy(), vars(by_id["P_y16_micro"].p).copy()
    assert p_full.pop("y16_full_batch") is True
    assert p_local.pop("y16_full_batch") is False
    assert p_full == p_local
    for arm_id, flags in {
        "E111": (False, False, True), "E110": (False, False, False),
        "E101": (False, True, True), "E011": (True, False, True),
        "E100": (False, True, False), "E010": (True, False, False),
        "E001": (True, True, True), "E000": (True, True, False),
    }.items():
        cfg = by_id[arm_id].e
        assert (cfg.disable_moment_matching, cfg.disable_gss, cfg.include_gan_discriminator) == flags
        assert cfg.disable_patch_swd
    assert by_id["E000_L0"].e.disable_lcn
    assert by_id["E000_4000"].e.updates == by_id["E4000"].e.updates == 4000
    assert by_id["E000_4000"].e.disable_moment_matching and by_id["E000_4000"].e.disable_gss
    assert not by_id["E000_4000"].e.include_gan_discriminator
    assert by_id["P111"].p.ema_weights == (
        "fixed_994", "fixed_996", "fixed_998", "fixed_999", "ramp_998", "ramp_999")
    assert by_id["E111"].e.ema_weights == (
        "fixed_990", "fixed_992", "fixed_994", "fixed_996", "fixed_998", "ramp_998")


def test_r6_p_y16_full_and_micro_denominators_differ_for_unequal_masks(monkeypatch):
    import torch
    import src.train.core.training.p_step as p_step

    groups = [(torch.zeros(2, requires_grad=True), torch.tensor([1.0, 3.0]), torch.tensor([True, True])),
              (torch.zeros(2, requires_grad=True), torch.tensor([8.0, 0.0]), torch.tensor([True, False]))]
    outputs = []
    for full_batch in (True, False):
        predictions = [prediction.detach().clone().requires_grad_() for prediction, _, _ in groups]
        denominator = sum(mask.float().sum() for _, _, mask in groups).clamp_min(1.0)
        terms = [p_step._y16_micro_loss((prediction - target).abs(), mask, denominator, 2,
                                        full_batch=full_batch)
                 for prediction, (_, target, mask) in zip(predictions, groups)]
        loss = sum(objective for _, objective in terms)
        gradients = torch.autograd.grad(loss, predictions)
        metric = sum(value if full_batch else value / 2 for value, _ in terms)
        outputs.append((metric, gradients))

    assert outputs[0][0] == 4.0
    assert outputs[1][0] == 5.0
    assert any(not torch.allclose(global_grad, local_grad)
               for global_grad, local_grad in zip(outputs[0][1], outputs[1][1]))
