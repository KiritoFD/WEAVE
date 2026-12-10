"""CPU contracts for online snapshots, rolling resumes, and approximate EMA."""
import json

import pytest
import torch
from torch import nn

from src.train.trajectory import OnlineTrajectory, load_resume, save_resume
from src.train.trajectory.posthoc import reconstruct
from src.train.core.checkpoint import capture_rng_state, restore_rng_state
from src.train.trajectory.storage import verify_file


def test_online_snapshots_are_fp32_hashed_and_resume_isolated(tmp_path):
    model = nn.BatchNorm1d(3)
    run = tmp_path / "P00"
    trajectory = OnlineTrajectory(run, model, core="P", interval=2, metadata={"recipe": {"lr": 1e-3}})
    assert trajectory.rows[0]["step"] == 0
    for step in (1, 2):
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(step)
            model.running_mean.fill_(step)
        trajectory.save(model, step)
    manifest = json.loads((run / "online/manifest.json").read_text())
    assert [row["step"] for row in manifest["snapshots"]] == [0, 2]
    snapshot = torch.load(verify_file(run, manifest["snapshots"][-1]), weights_only=False)
    assert snapshot["weight_type"] == "online"
    assert snapshot["parameter_dtype"] == "fp32_master"
    assert all(snapshot["ema"][name].dtype == torch.float32 for name in manifest["contract"]["parameter_names"])

    save_resume(run, {"step": 2, "model": model.state_dict(), "opt": {"state": {}}})
    with torch.no_grad():
        model.weight.add_(1)
    save_resume(run, {"step": 3, "model": model.state_dict(), "opt": {"state": {}}})
    latest, _ = load_resume(run)
    previous, _ = load_resume(run, "previous")
    assert latest["step"] == 3 and previous["step"] == 2
    assert latest["weight_type"] == previous["weight_type"] == "full_resume"


def test_latest_resume_corruption_falls_back_to_previous_and_next_save_repairs_slots(tmp_path):
    run = tmp_path / "resume_fallback"
    save_resume(run, {"core": "P", "step": 1, "model": {"w": torch.tensor([1.])}})
    save_resume(run, {"core": "P", "step": 2, "model": {"w": torch.tensor([2.])}})
    latest, _ = load_resume(run)
    assert latest["step"] == 2
    latest_path = run / "resume" / "manifest.json"
    manifest = json.loads(latest_path.read_text())
    (run / "resume" / manifest["latest"]["path"]).write_bytes(b"bad")
    fallback, _ = load_resume(run)
    assert fallback["step"] == 1 and fallback["resume_slot"] == "previous"
    save_resume(run, {"core": "P", "step": 2, "model": {"w": torch.tensor([2.])}})
    repaired, _ = load_resume(run)
    assert repaired["step"] == 2
    assert load_resume(run, "previous")[0]["step"] == 1


def test_snapshot_ema_matches_per_update_at_stride_one_and_copies_latest_buffers(tmp_path):
    model = nn.BatchNorm1d(2)
    run = tmp_path / "E00"
    trajectory = OnlineTrajectory(run, model, core="E", interval=1, metadata={"recipe": "fixed"})
    expected = {name: value.detach().float().clone() for name, value in model.named_parameters()}
    beta = 0.75
    for step in range(1, 4):
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(step)
            model.running_mean.fill_(step)
        for name, value in model.named_parameters():
            expected[name].lerp_(value.detach(), 1.0 - beta)
        trajectory.save(model, step)

    output = tmp_path / "derived.pt"
    metadata = reconstruct(run, output, beta=beta)
    result = torch.load(output, weights_only=False)
    assert metadata["exact_per_update_ema"] is False
    assert metadata["algorithm"] == "right_endpoint_step_gap_v1"
    assert result["weight_type"] == "posthoc_snapshot_ema"
    for name, value in expected.items():
        assert torch.equal(result["ema"][name], value)
    assert torch.equal(result["ema"]["running_mean"], model.running_mean.cpu())
    assert result["ema"]["num_batches_tracked"].dtype == torch.int64


def test_posthoc_ema_rejects_missing_step0_and_corrupt_snapshots(tmp_path):
    model = nn.Linear(2, 1)
    run = tmp_path / "P01"
    trajectory = OnlineTrajectory(run, model, core="P", interval=1, metadata={"recipe": "fixed"})
    trajectory.save(model, 1, force=True)
    manifest_path = run / "online/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["snapshots"] = manifest["snapshots"][1:]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="requires online step0"):
        reconstruct(run, tmp_path / "bad.pt", beta=.9)

    manifest["snapshots"].insert(0, trajectory.rows[0])
    manifest_path.write_text(json.dumps(manifest))
    snapshot = run / manifest["snapshots"][0]["path"]
    snapshot.write_bytes(snapshot.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="SHA/size mismatch"):
        reconstruct(run, tmp_path / "bad.pt", beta=.9)


def test_interrupted_training_resume_matches_continuous_steps_16_to_32(tmp_path):
    torch.manual_seed(71)
    initial = nn.Linear(4, 3)
    initial_state = {key: value.clone() for key, value in initial.state_dict().items()}
    x = torch.arange(32, dtype=torch.float32).reshape(8, 4) / 31
    target = torch.arange(24, dtype=torch.float32).reshape(8, 3) / 23

    def create():
        model = nn.Linear(4, 3)
        model.load_state_dict(initial_state)
        return model, torch.optim.AdamW(model.parameters(), lr=1e-3), torch.Generator().manual_seed(93)

    def update(model, optimizer, generator, step):
        optimizer.zero_grad(set_to_none=True)
        loss = ((model(x) - target) ** 2).mean() + torch.rand((), generator=generator) * 1e-3
        loss.backward()
        optimizer.step()

    torch.manual_seed(101)
    continuous, opt_continuous, gen_continuous = create()
    for step in range(1, 33):
        update(continuous, opt_continuous, gen_continuous, step)

    torch.manual_seed(101)
    interrupted, opt_interrupted, gen_interrupted = create()
    for step in range(1, 17):
        update(interrupted, opt_interrupted, gen_interrupted, step)
    run = tmp_path / "resume_equivalence"
    save_resume(run, {"core": "P", "step": 16, "model": interrupted.state_dict(),
                      "optimizer": opt_interrupted.state_dict(), "sampler_generator": gen_interrupted.get_state(),
                      "rng_state": capture_rng_state()})
    resumed, opt_resumed, gen_resumed = create()
    state, _ = load_resume(run)
    resumed.load_state_dict(state["model"])
    opt_resumed.load_state_dict(state["optimizer"])
    gen_resumed.set_state(state["sampler_generator"])
    restore_rng_state(state["rng_state"])
    for step in range(17, 33):
        update(resumed, opt_resumed, gen_resumed, step)

    for key, value in continuous.state_dict().items():
        assert torch.equal(value, resumed.state_dict()[key])
    for left, right in zip(continuous.parameters(), resumed.parameters()):
        for key, value in opt_continuous.state[left].items():
            actual = opt_resumed.state[right][key]
            assert torch.equal(value, actual) if torch.is_tensor(value) else value == actual
    assert gen_continuous.get_state().equal(gen_resumed.get_state())
