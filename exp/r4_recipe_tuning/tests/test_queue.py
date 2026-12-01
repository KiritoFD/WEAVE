from dataclasses import replace
from pathlib import Path

from exp.r4_recipe_tuning.config import RunConfig
from exp.r4_recipe_tuning.runtime.queue import build_arm_plan


def test_original_profile_keeps_only_frozen_control():
    config = RunConfig(profile="original")
    assert [arm["id"] for arm in build_arm_plan(config)] == [
        "R0-preflight", "R0-P-original", "R0-E-original", "R1-schedule-legacy"]


def test_disabled_training_switches_restore_original_p_training_contract():
    config = RunConfig(profile="r4_candidate")
    switches = dict(config.switches)
    switches.update(p_full_batch_y16=False, p_swd_sampling=False,
                    p_endpoint_jacobian=False, zero_lr_burn_in=False,
                    tail_swa=False, p_warmstart_training=True)
    plan = build_arm_plan(replace(config, switches=switches))
    arms = {arm["id"]: arm for arm in plan}
    assert arms["R2-P-F0"]["y_full"] is False
    assert "R2-P-F1" not in arms
    assert "R2-P-F2" not in arms
    assert "R2-P-J1" not in arms
    assert arms["R2-P-F0"]["burn"] == 0
    assert arms["R2-P-F0"].get("tail_swa") is False


def test_plan_only_does_not_create_output_or_probe_gpu(tmp_path: Path, monkeypatch):
    import exp.r4_recipe_tuning.runtime.queue as queue

    config = RunConfig(output_dir="would_be_created")
    monkeypatch.setattr(queue, "audit", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("audit was called")))
    plan = queue.run_queue(config, root=tmp_path, plan_only=True)
    assert plan["arm_plan"]
    assert not (tmp_path / config.output_dir).exists()


def test_gpu_gate_allows_small_existing_allocation_with_enough_free_memory(monkeypatch):
    import exp.r4_recipe_tuning.runtime.queue as queue

    monkeypatch.setattr(queue, "inspect_assets", lambda *_a, **_k: {"ready": True})
    monkeypatch.setattr(queue.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(queue, "_gpu_processes", lambda _index: [{"pid": "1091267", "used_memory_mib": "1810"}])
    monkeypatch.setattr(queue.subprocess, "check_output", lambda *_a, **_k: "0,1833,22251,24564")
    assert queue.audit(RunConfig())["ready"]
    monkeypatch.setattr(queue.subprocess, "check_output", lambda *_a, **_k: "0,9000,15564,24564")
    assert not queue.audit(RunConfig())["ready"]
    monkeypatch.setattr(queue.subprocess, "check_output", lambda *_a, **_k: "100,1833,22251,24564")
    assert not queue.audit(RunConfig())["ready"]
