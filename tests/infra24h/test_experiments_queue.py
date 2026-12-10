from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import time

import pytest

from src.infra.experiments.runner import execute, preflight, status
from src.infra.experiments.storage import load_spec


def make_spec(tmp_path: Path, tasks: list[dict], *, duration: int = 120) -> tuple[Path, Path, dict]:
    now = datetime.now(timezone.utc)
    run_root = tmp_path / "run"
    spec = {"schema_version": 1, "run_id": "cpu-test", "started_at": now.isoformat(),
            "deadline_utc": (now + timedelta(seconds=duration)).isoformat(), "gpu_uuid": "CPU-TEST",
            "gpu_enabled": False, "gpu_lock_dir": str(tmp_path / "locks"),
            "output_dir": str(run_root), "artifact_cap_bytes": 8 * 1024 * 1024,
            "emergency_reserve_bytes": 1024, "protected_final_seconds": 1,
            "grace_seconds": .2, "max_retries": 0, "tasks": tasks}
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path, run_root, spec


def task(name: str, run_root: Path, code: str, *, dependencies=(), timeout: float = 8) -> dict:
    artifact = f"artifacts/{name}.txt"
    source = ("from pathlib import Path; import sys; p=Path(sys.argv[1]); "
              "p.parent.mkdir(parents=True, exist_ok=True); " + code)
    return {"id": name, "stage": "cpu", "argv": [sys.executable, "-c", source,
            str(run_root / artifact)], "cwd": str(Path.cwd()), "dependencies": list(dependencies),
            "timeout_seconds": timeout, "estimated_bytes": 16,
            "expected_artifacts": [{"path": artifact, "min_bytes": 1}]}


def test_serial_dag_success_and_repeat_launch(tmp_path, monkeypatch):
    monkeypatch.setattr("src.infra.experiments.runner.preflight",
                        lambda path, root: {"status": "READY"})
    spec_path, run_root, spec = make_spec(tmp_path, [
        task("first", run_root := tmp_path / "run", "p.write_text('one')"),
        task("second", run_root, "p.write_text('two')", dependencies=("first",)),
    ])
    state = execute(spec_path)
    assert state["status"] == "COMPLETE"
    assert state["tasks"]["first"]["status"] == "VERIFIED"
    assert execute(spec_path)["tasks"]["second"]["attempts"] == 1
    assert status(run_root)["status"] == "COMPLETE"


def test_nonzero_does_not_complete_or_run_dependent_task(tmp_path, monkeypatch):
    monkeypatch.setattr("src.infra.experiments.runner.preflight", lambda path, root: {})
    failed = task("failed", tmp_path / "run", "sys.exit(7)")
    dependent = task("dependent", tmp_path / "run", "p.write_text('bad')", dependencies=("failed",))
    path, run_root, _ = make_spec(tmp_path, [failed, dependent])
    state = execute(path)
    assert state["status"] == "FAILED"
    assert state["tasks"]["failed"]["last_exit_code"] == 7
    assert state["tasks"]["dependent"]["status"] == "BLOCKED"
    assert not (run_root / "artifacts/dependent.txt").exists()


def test_deadline_is_immutable_across_restart(tmp_path, monkeypatch):
    monkeypatch.setattr("src.infra.experiments.runner.preflight", lambda path, root: {})
    slow = task("slow", tmp_path / "run", "import time; time.sleep(10); p.write_text('late')", timeout=10)
    path, run_root, spec = make_spec(tmp_path, [slow], duration=2)
    spec["protected_final_seconds"] = 0
    path.write_text(json.dumps(spec), encoding="utf-8")
    state = execute(path)
    assert state["status"] in {"FAILED", "TIME_BUDGET_EXHAUSTED"}
    assert state["tasks"]["slow"]["attempts"] == 1
    if state["status"] == "TIME_BUDGET_EXHAUSTED":
        restarted = execute(run_root / "spec.json", run_root)
        assert restarted["status"] == state["status"]
        assert restarted["started_at"] == spec["started_at"]
    else:
        with pytest.raises(RuntimeError, match="new run"):
            execute(run_root / "spec.json", run_root)


def test_interrupted_running_task_is_not_restarted(tmp_path, monkeypatch):
    monkeypatch.setattr("src.infra.experiments.runner.preflight", lambda path, root: {})
    path, run_root, _ = make_spec(tmp_path, [task("write", tmp_path / "run", "p.write_text('ok')")])
    from src.infra.experiments.runner import bind_run

    _, digest, state_path = bind_run(path, run_root)
    state = json.loads(state_path.read_text())
    state["status"] = "RUNNING"
    state["tasks"]["write"].update(status="RUNNING", attempts=1,
                                    process={"pid": 999999, "start_ticks": "0"})
    state_path.write_text(json.dumps(state))
    result = execute(run_root / "spec.json", run_root)
    assert result["status"] == "FAILED"
    assert result["tasks"]["write"]["status"] == "FAILED_INTERRUPTED"
    assert result["tasks"]["write"]["attempts"] == 1
    with pytest.raises(RuntimeError, match="new run"):
        execute(run_root / "spec.json", run_root)


def test_artifact_tampering_invalidates_success(tmp_path, monkeypatch):
    monkeypatch.setattr("src.infra.experiments.runner.preflight", lambda path, root: {})
    path, run_root, _ = make_spec(tmp_path, [task("write", tmp_path / "run", "p.write_text('ok')")])
    execute(path)
    (run_root / "artifacts/write.txt").write_text("corrupt", encoding="utf-8")
    assert status(run_root)["tasks"]["write"]["status"] == "FAILED_ARTIFACT_CORRUPT"


def test_spec_mutation_rejected_after_binding(tmp_path, monkeypatch):
    monkeypatch.setattr("src.infra.experiments.runner.preflight", lambda path, root: {})
    path, run_root, _ = make_spec(tmp_path, [task("write", tmp_path / "run", "p.write_text('ok')")])
    execute(path)
    changed = json.loads(path.read_text())
    changed["tasks"][0]["timeout_seconds"] += 1
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="immutable spec"):
        execute(path)


def test_preflight_rejects_duplicate_and_cycle(tmp_path):
    one = task("one", tmp_path / "run", "p.write_text('ok')", dependencies=("two",))
    two = task("two", tmp_path / "run", "p.write_text('ok')", dependencies=("one",))
    path, _, _ = make_spec(tmp_path, [one, two])
    with pytest.raises(ValueError, match="cyclic"):
        preflight(path)


def test_default_artifacts_resolve_under_spec_output_dir(tmp_path):
    path, run_root, _ = make_spec(tmp_path, [task("write", tmp_path / "run", "p.write_text('ok')")])
    assert preflight(path)["status"] == "READY"
    state = execute(path)
    assert state["status"] == "COMPLETE"
    assert state["tasks"]["write"]["artifacts"][0]["path"] == str((run_root / "artifacts/write.txt").resolve())


@pytest.mark.parametrize("scope,flag", [
    ("spec", "adopt_verified_completed_tasks"), ("spec", "verified_prior_full_arm"),
    ("task", "reuse_completed"), ("task", "adopt_verified_online"),
])
def test_generic_adoption_flags_are_rejected(tmp_path, scope, flag):
    path, _, spec = make_spec(tmp_path, [task("write", tmp_path / "run", "p.write_text('ok')")])
    (spec if scope == "spec" else spec["tasks"][0])[flag] = True
    path.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="generic"):
        load_spec(path)


def p00_fixture(tmp_path):
    training_root = tmp_path / "prior" / "P00_b64"
    online = training_root / "p/P00_b64/online.pt"
    online.parent.mkdir(parents=True)
    online.write_bytes(b"only the independently verified checkpoint can be adopted")
    (training_root / "status.json").write_text(json.dumps({"status": "TRAINED"}), encoding="utf-8")
    config = {"output_dir": "prior", "run_name": "P00_b64", "cores": ["P"], "p": {"updates": 3500}}
    (tmp_path / "p00.json").write_text(json.dumps(config), encoding="utf-8")
    descriptor = {"id": "train_P00_b64", "stage": "train", "cwd": str(tmp_path),
                  "argv": [sys.executable, "train.py", "--config", "p00.json"],
                  "dependencies": [], "timeout_seconds": 8, "estimated_bytes": 0,
                  "artifact_root": str(training_root),
                  "expected_artifacts": [{"path": "p/P00_b64/online.pt", "min_bytes": 1},
                                         {"path": "status.json", "min_bytes": 1}]}
    return descriptor, training_root, online


def test_training_adoption_is_disabled_for_p00(tmp_path):
    descriptor, _, _ = p00_fixture(tmp_path)
    descriptor["adopt_completed_training"] = True
    path, _, spec = make_spec(tmp_path, [descriptor])
    path.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="reuse is disabled"):
        load_spec(path)


def test_expired_controller_deadline_does_not_kill_completed_task_group(tmp_path, monkeypatch):
    monkeypatch.setattr("src.infra.experiments.runner.preflight", lambda path, root: {})
    ready = task("write", tmp_path / "run", "p.write_text('ok')")
    path, run_root, spec = make_spec(tmp_path, [ready], duration=2)
    spec["started_at"] = (datetime.now(timezone.utc) - timedelta(seconds=3)).isoformat()
    spec["deadline_utc"] = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
    spec["protected_final_seconds"] = 0
    spec["started_at"] = (datetime.now(timezone.utc) - timedelta(seconds=60)).isoformat()
    spec["deadline_utc"] = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
    spec["protected_final_seconds"] = 0
    spec["run_id"] = "expired-test"
    path.write_text(json.dumps(spec), encoding="utf-8")
    from src.infra.experiments.runner import bind_run

    _, _, state_path = bind_run(path, run_root)
    state = json.loads(state_path.read_text())
    state["status"] = "RUNNING"
    state["tasks"]["write"].update(status="RUNNING", attempts=1,
                                      process={"pid": 999999, "start_ticks": "0"})
    state_path.write_text(json.dumps(state))
    assert execute(path)["status"] == "FAILED"


def test_gpu_lock_wait_times_out_at_fixed_deadline_without_spawning_work(tmp_path, monkeypatch):
    import os
    from src.infra.experiments.runner import bind_run

    if os.name == "nt":
        pytest.skip("GPU flock wait/timeout is a Linux execution contract")

    task_spec = task("gpu", tmp_path / "run", "p.write_text('ran')")
    task_spec.update(stage="train", estimated_seconds=0)
    path, run_root, spec = make_spec(tmp_path, [task_spec], duration=3)
    spec["gpu_enabled"] = True
    spec["gpu_uuid"] = "GPU-LOCK-TEST"
    spec["gpu_lock_dir"] = str(tmp_path / "gpu-locks")
    spec["started_at"] = (datetime.now(timezone.utc) - timedelta(seconds=60)).isoformat()
    spec["deadline_utc"] = (datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat()
    spec["protected_final_seconds"] = 0
    path.write_text(json.dumps(spec), encoding="utf-8")
    monkeypatch.setattr("src.infra.experiments.runner.preflight", lambda path, root: {})
    lock_path = Path(spec["gpu_lock_dir"]) / "weave-gpu-GPU_LOCK_TEST.lock"
    from src.infra.experiments.storage import lock

    with lock(lock_path, {"pid": 999}):
        _, _, state_path = bind_run(path, run_root)
        result = execute(path)
    state = json.loads(state_path.read_text())
    assert result["status"] == "TIME_BUDGET_EXHAUSTED"
    assert state["heartbeat"]["at"]
    assert state["tasks"]["gpu"]["attempts"] == 0
    assert not (run_root / "artifacts/gpu.txt").exists()


def test_lock_wait_writes_heartbeat_and_stops_at_deadline(tmp_path, monkeypatch):
    import os
    from src.infra.experiments.storage import lock

    if os.name == "nt":
        pytest.skip("flock heartbeat loop is a Linux execution contract")
    now = datetime.now(timezone.utc)
    updates = []
    with pytest.raises(TimeoutError, match="immutable run deadline"):
        with lock(tmp_path / "lock", {"pid": 1}):
            with lock(tmp_path / "lock", {"pid": 2}, on_wait=lambda: updates.append(time.time()),
                      deadline=(now + timedelta(seconds=1)).timestamp(), heartbeat_interval=.1):
                pytest.fail("second lock owner entered")
    assert updates


def test_existing_training_and_evaluation_artifacts_do_not_skip_commands(tmp_path):
    artifact_root = tmp_path / "preexisting"
    (artifact_root / "artifacts").mkdir(parents=True)
    descriptors = []
    for stage in ("train", "score"):
        (artifact_root / f"artifacts/{stage}.txt").write_text("old", encoding="utf-8")
        descriptor = task(stage, artifact_root, "p.write_text('fresh')")
        descriptor.update(stage=stage, artifact_root=str(artifact_root))
        descriptors.append(descriptor)
    path, _, _ = make_spec(tmp_path, descriptors)
    state = execute(path)
    assert state["status"] == "COMPLETE"
    assert all(state["tasks"][stage]["attempts"] == 1 for stage in ("train", "score"))
    assert all((artifact_root / f"artifacts/{stage}.txt").read_text() == "fresh" for stage in ("train", "score"))
