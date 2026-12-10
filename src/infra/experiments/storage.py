"""Durable experiment identity, artifacts and Linux process ownership."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import socket
import time


SUCCESS = {"TRAINED", "GENERATED", "SCORED", "VERIFIED"}
STAGES = {"train": "TRAINED", "generate": "GENERATED", "score": "SCORED",
          "verify": "VERIFIED", "finalize": "VERIFIED", "cpu": "VERIFIED"}


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def timestamp(value: str) -> float:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("timestamps must include a timezone")
    return result.timestamp()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    if os.name != "nt":
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def process_identity(pid: int) -> dict | None:
    if os.name == "nt":
        import psutil

        process = psutil.Process(pid)
        return {"pid": pid, "start_ticks": str(process.create_time()), "state": "R"}
    path = Path(f"/proc/{pid}/stat")
    try:
        fields = path.read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return {"pid": pid, "start_ticks": fields[19], "state": fields[0]}


def alive(identity: dict) -> bool:
    if os.name == "nt":
        import psutil

        try:
            actual = psutil.Process(identity["pid"])
        except psutil.NoSuchProcess:
            return False
        return str(actual.create_time()) == identity["start_ticks"] and actual.status() != psutil.STATUS_ZOMBIE
    actual = process_identity(identity["pid"])
    return (actual is not None and actual["state"] != "Z"
            and actual["start_ticks"] == identity["start_ticks"])


def group_alive(pgid: int) -> bool:
    if os.name == "nt":
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def owner(spec: dict, digest: str) -> dict:
    boot_id = (Path("/proc/sys/kernel/random/boot_id").read_text().strip() if os.name != "nt"
               else str(__import__("psutil").boot_time()))
    return {**process_identity(os.getpid()), "boot_id": boot_id,
            "host": socket.gethostname(), "run_id": spec["run_id"], "spec_sha256": digest,
            "started_at": utc()}


@contextmanager
def lock(path: Path, identity: dict, *, on_wait=None, deadline: float | None = None,
         heartbeat_interval: float = 30):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            if not stream.read(1):
                stream.seek(0)
                stream.write(" ")
                stream.flush()
            while True:
                stream.seek(0)
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if deadline is not None and time.time() >= deadline:
                        raise TimeoutError("GPU lock wait reached the immutable run deadline")
                    if on_wait is not None:
                        on_wait()
                    time.sleep(1)
        else:
            import fcntl
            last_update = time.monotonic()
            while True:
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if on_wait is not None and time.monotonic() - last_update >= heartbeat_interval:
                        on_wait()
                        last_update = time.monotonic()
                    if deadline is not None and time.time() >= deadline:
                        raise TimeoutError("GPU lock wait reached the immutable run deadline")
                    time.sleep(.5)
        stream.seek(1 if os.name == "nt" else 0)
        stream.truncate()
        json.dump(identity, stream)
        stream.flush()
        os.fsync(stream.fileno())
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def load_spec(path: Path) -> tuple[dict, str]:
    spec = read_json(path)
    for key in ("run_id", "started_at", "deadline_utc", "gpu_uuid", "output_dir",
                "gpu_lock_dir", "artifact_cap_bytes", "protected_final_seconds", "grace_seconds", "max_retries", "tasks"):
        spec[key]
    duration = timestamp(spec["deadline_utc"]) - timestamp(spec["started_at"])
    if (spec["schema_version"] != 1 or duration <= 0 or spec["artifact_cap_bytes"] <= 0
            or not 0 <= spec["protected_final_seconds"] < duration
            or spec["grace_seconds"] < 0 or not 0 <= spec["max_retries"] <= 2):
        raise ValueError("invalid queue schema, budget, deadline or retry policy")
    if any(spec.get(key, False) for key in ("adopt_verified_completed_tasks", "verified_prior_full_arm")):
        raise ValueError("generic completed-task adoption is not supported")
    identifiers = [task["id"] for task in spec["tasks"]]
    if (len(set(identifiers)) != len(identifiers)
            or re.fullmatch(r"[A-Za-z0-9_.-]+", spec["run_id"]) is None
            or any(re.fullmatch(r"[A-Za-z0-9_.-]+", identifier) is None for identifier in identifiers)):
        raise ValueError("invalid or duplicate run/task ID")
    ready = set()
    pending = list(spec["tasks"])
    for task in pending:
        if any(task.get(key, False) for key in ("reuse_completed", "adopt_verified_online")):
            raise ValueError(f"generic task reuse is not supported: {task['id']}")
        if any(task.get(key, False) for key in ("adopt_completed_training", "reuse_completed", "adopt_verified_online")):
            raise ValueError(f"training/evaluation artifact reuse is disabled: {task['id']}")
        if (task["stage"] not in STAGES or not task["argv"] or task["timeout_seconds"] <= 0
                or not all(isinstance(value, str) for value in task["argv"])
                or not Path(task["cwd"]).is_dir() or set(task["dependencies"]) - set(identifiers)):
            raise ValueError(f"invalid task contract: {task['id']}")
        for artifact in task["expected_artifacts"]:
            if artifact["min_bytes"] < 0 or not artifact["path"]:
                raise ValueError("negative artifact size")
            artifact_path(task, artifact, Path(spec["output_dir"]))
        if task.get("estimated_bytes", 0) < 0:
            raise ValueError(f"negative artifact estimate for {task['id']}")
    heavy = [task for task in spec["tasks"] if task["stage"] in {"train", "generate", "score"}]
    required_seconds = sum(task.get("estimated_seconds", 0)
                           + task.get("startup_seconds", 0) for task in heavy)
    available_seconds = duration
    if required_seconds > available_seconds:
        raise ValueError(f"serial heavy-stage ETA exceeds available budget: {required_seconds}>{available_seconds}")
    while pending:
        next_tasks = [task for task in pending if set(task["dependencies"]) <= ready]
        if not next_tasks:
            raise ValueError("cyclic task dependencies")
        ready.update(task["id"] for task in next_tasks)
        pending = [task for task in pending if task not in next_tasks]
    encoded = json.dumps(spec, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return spec, sha256(encoded).hexdigest()


def artifact_receipt(task: dict, root: Path) -> list[dict]:
    result = []
    for artifact in task["expected_artifacts"]:
        path = artifact_path(task, artifact, root)
        size = path.stat().st_size
        if not path.is_file() or size < artifact["min_bytes"]:
            raise ValueError(f"incomplete artifact: {path}")
        digest = digest_file(path)
        if "sha256" in artifact and digest != artifact["sha256"]:
            raise ValueError(f"declared artifact SHA mismatch: {path}")
        result.append({"path": str(path), "bytes": size, "sha256": digest})
    return result


def artifact_path(task: dict, artifact: dict, root: Path) -> Path:
    base = Path(task.get("artifact_root", root)).resolve()
    resolved = (base / artifact["path"]).resolve()
    if base not in resolved.parents:
        raise ValueError(f"artifact path escapes its declared base: {resolved}")
    return resolved
