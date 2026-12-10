"""Small, serial DAG runner with immutable run identity and deadline."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .storage import (STAGES, SUCCESS, alive, artifact_path, artifact_receipt, atomic_json,
                      digest_file, load_spec, lock, owner, process_identity, read_json, timestamp, utc)
from .watchdog import terminate


def run_root_for(spec: dict, path: str | None) -> Path:
    result = Path(path or spec["output_dir"]).resolve()
    if not result.is_absolute():
        raise ValueError("run root must be absolute")
    return result


def state_template(spec: dict, digest: str) -> dict:
    return {"schema_version": 1, "run_id": spec["run_id"], "spec_sha256": digest,
            "started_at": spec["started_at"], "deadline_utc": spec["deadline_utc"],
            "status": "PENDING", "updated_at": utc(), "tasks": {
                task["id"]: {"status": "PENDING", "attempts": 0} for task in spec["tasks"]}}


def bind_run(spec_path: Path, run_root: Path) -> tuple[dict, str, Path]:
    spec, digest = load_spec(spec_path)
    run_root.mkdir(parents=True, exist_ok=True)
    saved_path = run_root / "spec.json"
    if saved_path.exists():
        saved, saved_digest = load_spec(saved_path)
        if saved_digest != digest:
            raise ValueError("run root is bound to a different immutable spec")
    else:
        atomic_json(saved_path, spec)
    state_path = run_root / "state.json"
    if not state_path.exists():
        atomic_json(state_path, state_template(spec, digest))
    return spec, digest, state_path


def tree_size(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file() and not file.is_symlink())


def validate_receipts(spec: dict, state: dict, root: Path) -> list[str]:
    corrupted = []
    tasks = {task["id"]: task for task in spec["tasks"]}
    for task_id, result in state["tasks"].items():
        if result["status"] not in SUCCESS:
            continue
        try:
            receipt = artifact_receipt(tasks[task_id], root)
        except (OSError, ValueError):
            receipt = None
        if receipt != result.get("artifacts"):
            result.update(status="FAILED_ARTIFACT_CORRUPT", error="completed artifact receipt changed")
            corrupted.append(task_id)
    return corrupted


def preflight(spec_path: Path, run_root: Path | None = None) -> dict:
    spec, digest = load_spec(spec_path)
    root = run_root_for(spec, str(run_root) if run_root else None)
    if root.exists() and any(root.iterdir()) and not (root / "spec.json").is_file():
        raise FileExistsError(f"refusing to adopt an unowned nonempty run root: {root}")
    if root.exists() and (root / "spec.json").is_file():
        saved, saved_digest = load_spec(root / "spec.json")
        if saved_digest != digest:
            raise ValueError("run root is bound to a different immutable spec")
    if spec.get("gpu_enabled", True) and os.name != "nt":
        gpu_uuids = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                                   check=True, capture_output=True, text=True, timeout=10).stdout.splitlines()
        if spec["gpu_uuid"] not in gpu_uuids:
            raise ValueError(f"configured GPU UUID is not present: {spec['gpu_uuid']}")
    for task in spec["tasks"]:
        if task.get("estimated_bytes", 0) < 0:
            raise ValueError(f"negative artifact estimate for {task['id']}")
        for artifact in task["expected_artifacts"]:
            artifact_path(task, artifact, root)
    planned = sum(task.get("estimated_bytes", 0) for task in spec["tasks"])
    disk_path = root.parent if root.parent.exists() else Path(root.anchor)
    free = shutil.disk_usage(disk_path).free
    if planned > spec["artifact_cap_bytes"] or planned + spec.get("emergency_reserve_bytes", 0) > free:
        raise ValueError(f"planned artifacts exceed cap or free disk: planned={planned} free={free}")
    current = tree_size(root)
    if current > spec["artifact_cap_bytes"]:
        raise ValueError("run root already exceeds artifact cap")
    return {"status": "READY", "run_id": spec["run_id"], "spec_sha256": digest,
            "gpu_uuid": spec["gpu_uuid"], "deadline_utc": spec["deadline_utc"],
            "planned_bytes": planned, "run_bytes": current, "free_bytes": free,
            "tasks": len(spec["tasks"]), "run_root": str(root)}


def heartbeat(state: dict, state_path: Path, run_root: Path, task: dict | None,
              worker: dict | None, spec: dict, detail: dict | None = None) -> None:
    free = shutil.disk_usage(run_root).free
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.used,utilization.gpu,power.draw,temperature.gpu",
                          "--format=csv,noheader,nounits"], check=True, capture_output=True,
                         text=True, timeout=10).stdout.strip().splitlines() if spec.get("gpu_enabled", True) else []
    state["heartbeat"] = {"at": utc(), "stage": task["stage"] if task else "idle",
                           "task_id": task["id"] if task else None,
                           "worker": worker, "queue_length": sum(
                               value["status"] in {"PENDING", "RUNNING", "RETRYABLE"}
                               for value in state["tasks"].values()),
                           "free_bytes": free, "run_bytes": tree_size(run_root),
                           "gpu": gpu, "deadline_utc": spec["deadline_utc"], **(detail or {})}
    state["updated_at"] = state["heartbeat"]["at"]
    atomic_json(state_path, state)


def command(task: dict, attempt: int, root: Path) -> list[str]:
    replacements = {"{run_root}": str(root), "{attempt}": str(attempt)}
    return [next((value.replace(token, replacement) for token, replacement in replacements.items()
                  if token in value), value) for value in task["argv"]]


def run_task(task: dict, attempt: int, root: Path, spec: dict, state: dict,
             state_path: Path) -> tuple[int, str, dict | None]:
    logfile = root / "logs" / task["id"] / f"attempt_{attempt:02d}.log"
    logfile.parent.mkdir(parents=True, exist_ok=True)
    argv = command(task, attempt, root)
    deadline = timestamp(spec["deadline_utc"])
    cutoff = deadline
    remaining = min(task["timeout_seconds"], cutoff - time.time())
    if remaining <= 0:
        return 124, "TIME_BUDGET_EXHAUSTED", None
    with logfile.open("a", encoding="utf-8", buffering=1) as output:
        output.write(f"[{utc()}] attempt={attempt} argv={json.dumps(argv)}\n")
        child = subprocess.Popen(argv, cwd=task["cwd"], stdin=subprocess.DEVNULL,
                                 stdout=output, stderr=subprocess.STDOUT,
                                 start_new_session=os.name != "nt")
    identity = process_identity(child.pid)
    if identity is None:
        raise RuntimeError("child process disappeared during spawn")
    state["tasks"][task["id"]].update(status="RUNNING", pid=child.pid, process=identity,
                                       argv=argv, started_at=utc(), attempt=attempt)
    atomic_json(state_path, state)
    watchdog = (subprocess.Popen([sys.executable, "-m", "src.infra.experiments.watchdog",
                                  "--pid", str(child.pid), "--start-ticks", identity["start_ticks"],
                                  "--deadline", spec["deadline_utc"], "--grace", str(spec["grace_seconds"])],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, start_new_session=True)
                if os.name != "nt" else None)
    started = time.monotonic()
    last_heartbeat = started
    timed_out = False
    try:
        while child.poll() is None:
            time.sleep(.2)
            elapsed = time.monotonic() - started
            if elapsed >= remaining:
                timed_out = True
                if os.name == "nt":
                    child.kill()
                else:
                    terminate(identity, spec["grace_seconds"])
                break
            if time.monotonic() - last_heartbeat >= 30 and child.poll() is None:
                heartbeat(state, state_path, root, task, identity, spec,
                          {"elapsed_seconds": elapsed, "timeout_seconds": task["timeout_seconds"]})
                last_heartbeat = time.monotonic()
        returncode = child.wait()
    finally:
        if child.poll() is None and os.name != "nt":
            terminate(identity, spec["grace_seconds"])
        if watchdog is not None:
            watchdog.terminate()
            watchdog.wait(timeout=5)
    elapsed = time.monotonic() - started
    if timed_out:
        if time.time() >= cutoff:
            return 124, "TIME_BUDGET_EXHAUSTED hard deadline", None
        return 124, "TASK_TIMEOUT", None
    if returncode == 0:
        try:
            artifacts = artifact_receipt(task, root)
        except (OSError, ValueError) as error:
            return 123, f"ARTIFACT_INVALID {type(error).__name__}: {error}", None
        if tree_size(root) > spec["artifact_cap_bytes"]:
            return 122, "ARTIFACT_CAP_EXCEEDED", None
        return returncode, f"EXITED elapsed={elapsed:.1f}s", {"artifacts": artifacts, "elapsed_seconds": elapsed}
    if time.time() >= cutoff:
        return 124, "TIME_BUDGET_EXHAUSTED", None
    return returncode, f"NONZERO_EXIT elapsed={elapsed:.1f}s rc={returncode}", None


def run_train_with_resume(task: dict, attempt: int, root: Path, spec: dict, state: dict,
                          state_path: Path) -> tuple[int, str, dict | None]:
    if "--config" not in task["argv"]:
        return run_task(task, attempt, root, spec, state, state_path)
    import torch

    config_path = Path(task["cwd"]) / task["argv"][task["argv"].index("--config") + 1]
    config = read_json(config_path)
    core = config["cores"][0]
    arm_root = (Path(task["cwd"]) / config["output_dir"] / config["run_name"]).resolve()
    checkpoint_dir = arm_root / ("p" / config["run_name"] if core == "P"
                                 else "e" / "ecore" / config["run_name"])
    request_path = checkpoint_dir / "resume_request.json"
    if request_path.is_file() and read_json(request_path) != config:
        raise ValueError(f"resume request differs from the frozen task config: {task['id']}")
    if not request_path.exists():
        atomic_json(request_path, config)
    if (checkpoint_dir / "resume" / "manifest.json").is_file():
        resume, _ = load_resume(checkpoint_dir)
        recipe_path = checkpoint_dir / "recipe.json"
        recipe = read_json(recipe_path)
        if (resume["core"] != core or resume["recipe"] != recipe
                or resume["run_seed"] != config["seed"]
                or resume["step"] >= config[core.lower()]["updates"]):
            raise ValueError(f"resume identity differs from the frozen arm: {task['id']}")
        argv = list(task["argv"])
        if "--resume" not in argv:
            argv.append("--resume")
        task = {**task, "argv": argv}
    return run_task(task, attempt, root, spec, state, state_path)


def execute(spec_path: Path, run_root: Path | None = None) -> dict:
    root_hint = str(run_root) if run_root else None
    spec, digest, state_path = bind_run(spec_path, run_root_for(load_spec(spec_path)[0], root_hint))
    root = state_path.parent
    preflight(spec_path, root)
    current = owner(spec, digest)
    state = read_json(state_path)
    if state["spec_sha256"] != digest or state["run_id"] != spec["run_id"]:
        raise ValueError("persistent queue state differs from immutable run identity")
    if state["status"] == "FAILED":
        if not any(task["stage"] == "train" and state["tasks"][task["id"]]["status"] in
                   {"FAILED", "FAILED_INTERRUPTED"} for task in spec["tasks"]):
            raise RuntimeError("failed queue is immutable; create a new run")
        state["status"] = "RUNNING"
        atomic_json(state_path, state)
    validate_receipts(spec, state, root)
    for task in spec["tasks"]:
        entry = state["tasks"][task["id"]]
        if entry["status"] == "FAILED_ARTIFACT_CORRUPT":
            raise RuntimeError(f"completed task artifact corrupted; create a new run: {task['id']}")
        if entry["status"] in {"FAILED", "FAILED_INTERRUPTED"}:
            if (task["stage"] != "train" or entry["attempts"] > spec["max_retries"]):
                continue
            config_path = Path(task["cwd"]) / task["argv"][task["argv"].index("--config") + 1]
            config = read_json(config_path)
            core = config["cores"][0]
            arm_root = (Path(task["cwd"]) / config["output_dir"] / config["run_name"] /
                        ("p" / Path(config["run_name"]) if core == "P" else
                         "e" / "ecore" / Path(config["run_name"])))
            resumed, _ = load_resume(arm_root)
            frozen = read_json(arm_root / "resume_request.json")
            recipe = read_json(arm_root / "recipe.json")
            if (frozen != config or resumed["core"] != core or resumed["recipe"] != recipe
                    or resumed["run_seed"] != config["seed"]
                    or resumed["step"] >= config[core.lower()]["updates"]):
                raise ValueError(f"failed task has no identity-matched usable resume: {task['id']}")
            entry.update(status="PENDING", detail="RECOVERING_FROM_VERIFIED_FULL_RESUME", error=None)
            state.update(status="PENDING", updated_at=utc())
            atomic_json(state_path, state)
            continue
        if entry["status"] != "RUNNING":
            continue
        if alive(entry["process"]):
            raise RuntimeError(f"task already running as PID {entry['pid']}: {task['id']}")
        if task["stage"] == "train":
            import torch

            config_path = Path(task["cwd"]) / task["argv"][task["argv"].index("--config") + 1]
            config = read_json(config_path)
            core = config["cores"][0]
            train_dir = (Path(task["cwd"]) / config["output_dir"] / config["run_name"] /
                         ("p" / Path(config["run_name"]) if core == "P" else
                          "e" / "ecore" / Path(config["run_name"])))
            try:
                resume, _ = load_resume(train_dir)
            except FileNotFoundError:
                resume = None
            frozen = read_json(train_dir / "resume_request.json")
            if frozen != config:
                raise ValueError(f"controller restart request differs from frozen config: {task['id']}")
            if resume is not None:
                updates = config[core.lower()]["updates"]
                recipe = read_json(train_dir / "recipe.json")
                if resume["core"] == core and resume["recipe"] == recipe and resume["run_seed"] == (config[core.lower()].get("run_seed", config["seed"]) if core == "E" else config[core.lower()].get("run_seed", config["seed"])) and resume["step"] < updates:
                    entry.update(status="PENDING", error=None, detail="CONTINUING_FROM_VERIFIED_FULL_RESUME",
                                 process=None, pid=None)
                    state["status"] = "PENDING"
                    atomic_json(state_path, state)
                    continue
        if task["stage"] == "train" and entry["attempts"] <= spec["max_retries"]:
            config_path = Path(task["cwd"]) / task["argv"][task["argv"].index("--config") + 1]
            config = read_json(config_path)
            core = config["cores"][0]
            arm_root = (Path(task["cwd"]) / config["output_dir"] / config["run_name"] /
                        ("p" / Path(config["run_name"]) if core == "P" else
                         "e" / "ecore" / Path(config["run_name"])))
            try:
                resumed, _ = load_resume(arm_root)
                recipe = read_json(arm_root / "recipe.json")
            except FileNotFoundError:
                resumed = None
            frozen = read_json(arm_root / "resume_request.json")
            if frozen != config:
                raise ValueError(f"failed task config differs from frozen request: {task['id']}")
            if resumed is not None:
                if (resumed["core"] != core or resumed["recipe"] != recipe
                        or resumed["run_seed"] != config["seed"]
                        or resumed["step"] >= config[core.lower()]["updates"]):
                    raise ValueError(f"controller restart resume identity mismatch: {task['id']}")
                entry.update(status="PENDING", error=None, detail="CONTINUING_VERIFIED_FULL_RESUME",
                             process=None, pid=None)
                state.update(status="PENDING", updated_at=utc())
                atomic_json(state_path, state)
                continue
        entry.update(status="FAILED_INTERRUPTED", error="controller restarted without a valid full resume")
        state.update(status="FAILED")
        atomic_json(state_path, state)
        return state
    if timestamp(spec["started_at"]) > time.time():
        raise ValueError("run start time is in the future")
    if time.time() >= timestamp(spec["deadline_utc"]):
        state.update(status="TIME_BUDGET_EXHAUSTED", updated_at=utc())
        atomic_json(state_path, state)
        return state
    lock_dir = Path(spec["gpu_lock_dir"])
    gpu_lock = lock_dir / f"weave-gpu-{spec['gpu_uuid'].replace('-', '_')}.lock"
    with ExitStack() as stack:
        stack.enter_context(lock(root / "run.lock", current))
        state.update(status="WAITING_GPU_LOCK", owner=current)
        atomic_json(state_path, state)
        if spec.get("gpu_enabled", True) and any(
                task["stage"] in {"train", "generate", "score"} for task in spec["tasks"]):
            try:
                stack.enter_context(lock(gpu_lock, current,
                    on_wait=lambda: heartbeat(state, state_path, root, None, None, spec),
                    deadline=timestamp(spec["deadline_utc"]),
                    heartbeat_interval=float(spec.get("heartbeat_seconds", 30))))
            except TimeoutError:
                heartbeat(state, state_path, root, None, None, spec)
                state.update(status="TIME_BUDGET_EXHAUSTED", updated_at=utc())
                atomic_json(state_path, state)
                return state
        state["status"] = "RUNNING"
        state["owner"] = current
        atomic_json(state_path, state)
        stage_owner = None
        while True:
            pending = [task for task in spec["tasks"]
                       if state["tasks"][task["id"]]["status"] == "PENDING"]
            if not pending:
                break
            ready = [task for task in pending if all(state["tasks"][dep]["status"] in SUCCESS
                                                     for dep in task["dependencies"])]
            if not ready:
                for task in pending:
                    failed = [dep for dep in task["dependencies"]
                              if state["tasks"][dep]["status"].startswith("FAILED")]
                    if failed:
                        state["tasks"][task["id"]].update(status="BLOCKED", reason=f"failed dependencies: {failed}")
                if not any(value["status"] in {"PENDING", "RETRYABLE"} for value in state["tasks"].values()):
                    break
                state.update(status="PARTIAL", updated_at=utc())
                atomic_json(state_path, state)
                return state
            task = ready[0]
            stage_owner = task
            if task["stage"] == "train" and state["tasks"][task["id"]]["attempts"] > 0:
                config_path = Path(task["cwd"]) / task["argv"][task["argv"].index("--config") + 1]
                config = read_json(config_path)
                core = config["cores"][0]
                arm_root = (Path(task["cwd"]) / config["output_dir"] / config["run_name"] /
                            ("p" / Path(config["run_name"]) if core == "P" else
                             "e" / "ecore" / Path(config["run_name"])))
                try:
                    saved, _ = load_resume(arm_root)
                    recipe = read_json(arm_root / "recipe.json")
                except FileNotFoundError:
                    saved = None
                if saved is not None:
                    if (saved["core"] != core or saved["recipe"] != recipe
                            or saved["run_seed"] != (config[core.lower()].get("run_seed", config["seed"]))
                            or saved["step"] >= config[core.lower()]["updates"]):
                        raise ValueError(f"resume does not match the frozen task contract: {task['id']}")
                    task = {**task, "argv": [*task["argv"], "--resume"]}
                elif state["tasks"][task["id"]]["attempts"] > 0:
                    raise RuntimeError(f"partial train has no valid full resume: {task['id']}")
            heavy = task["stage"] in {"train", "generate", "score"}
            cutoff = timestamp(spec["deadline_utc"])
            if heavy and time.time() >= cutoff - spec["protected_final_seconds"]:
                state["tasks"][task["id"]].update(status="SKIPPED_BUDGET", reason="protected finalization window")
                continue
            if time.time() >= cutoff:
                state.update(status="TIME_BUDGET_EXHAUSTED", updated_at=utc())
                break
            estimated = task.get("estimated_bytes", 0)
            if tree_size(root) + estimated > spec["artifact_cap_bytes"]:
                state["tasks"][task["id"]].update(status="SKIPPED_BUDGET", reason="artifact cap would be exceeded")
                continue
            attempts = state["tasks"][task["id"]]["attempts"]
            attempt = attempts + 1
            state["tasks"][task["id"]]["attempts"] = attempt
            atomic_json(state_path, state)
            runner = run_train_with_resume if task["stage"] == "train" else run_task
            returncode, detail, result = runner(task, attempt, root, spec, state, state_path)
            entry = state["tasks"][task["id"]]
            entry.update(last_exit_code=returncode, detail=detail, finished_at=utc())
            if returncode == 0:
                entry.update(status=STAGES[task["stage"]], **result)
            elif detail.startswith("TIME_BUDGET_EXHAUSTED"):
                entry.update(status="SKIPPED_BUDGET")
                state.update(status="TIME_BUDGET_EXHAUSTED")
            else:
                resumable = False
                if task["stage"] == "train":
                    config_path = Path(task["cwd"]) / task["argv"][task["argv"].index("--config") + 1]
                    config = read_json(config_path)
                    core = config["cores"][0]
                    arm_root = (Path(task["cwd"]) / config["output_dir"] / config["run_name"] /
                                ("p" / Path(config["run_name"]) if core == "P" else
                                 "e" / "ecore" / Path(config["run_name"])))
                    try:
                        resumed, _ = load_resume(arm_root)
                        recipe = read_json(arm_root / "recipe.json")
                    except FileNotFoundError:
                        resumed = None
                    frozen = read_json(arm_root / "resume_request.json")
                    if frozen != config:
                        raise ValueError(f"failed task config differs from frozen request: {task['id']}")
                    if resumed is not None and (resumed["core"] != core or resumed["recipe"] != recipe
                            or resumed["run_seed"] != config[core.lower()].get("run_seed", config["seed"])
                            or resumed["step"] >= config[core.lower()]["updates"]):
                        raise ValueError(f"failed task resume identity mismatch: {task['id']}")
                    resumable = resumed is not None and attempt <= spec["max_retries"]
                if resumable:
                    entry.update(status="PENDING", detail=f"RECOVERABLE_{detail}")
                    state.update(status="RUNNING")
                else:
                    entry.update(status="FAILED_INTERRUPTED" if returncode < 0 or detail == "TASK_TIMEOUT"
                                 else "FAILED")
                    state.update(status="FAILED")
                    for later in spec["tasks"]:
                        if task["id"] in later["dependencies"]:
                            state["tasks"][later["id"]].update(status="BLOCKED",
                                                                 reason=f"failed dependency: {task['id']}")
            atomic_json(state_path, state)
            heartbeat(state, state_path, root, None, None, spec)
            if state["status"] in {"FAILED", "TIME_BUDGET_EXHAUSTED"}:
                break
        if state["status"] == "RUNNING":
            if all(value["status"] in SUCCESS or value["status"].startswith("SKIPPED")
                   for value in state["tasks"].values()):
                state["status"] = "COMPLETE" if all(value["status"] in SUCCESS
                                                      for value in state["tasks"].values()) else "PARTIAL"
            else:
                state["status"] = "PARTIAL"
        state["updated_at"] = utc()
        state["owner"] = current
        atomic_json(state_path, state)
    return state


def status(run_root: Path) -> dict:
    spec, digest = load_spec(run_root / "spec.json")
    state = read_json(run_root / "state.json")
    if state["spec_sha256"] != digest:
        raise ValueError("state/spec hash mismatch")
    corrupted = validate_receipts(spec, state, run_root)
    if corrupted:
        state.update(status="FAILED", updated_at=utc(), corrupted_artifacts=corrupted)
        atomic_json(run_root / "state.json", state)
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "run"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--spec", type=Path, required=True)
        sub.add_argument("--run-root", type=Path)
    for name in ("resume", "status"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "preflight":
        result = preflight(args.spec, args.run_root)
    elif args.command == "status":
        result = status(args.run_root)
    elif args.command == "resume":
        result = execute(args.run_root / "spec.json", args.run_root)
    else:
        result = execute(args.spec, args.run_root)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result.get("status") in {"FAILED", "TIME_BUDGET_EXHAUSTED"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
