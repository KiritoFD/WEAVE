"""Summarize queue telemetry without loading checkpoints, torch, or trainers."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time


def parse_train_step(line: str, arm_id: str) -> tuple[int, int, float] | None:
    """Parse the newest trainer progress line for one arm."""
    match = re.search(
        rf"^\[{re.escape(arm_id.replace('-', '_'))}\]\s+(\d+)/(\d+)\s+[^\n]*?\(([\d.]+)s/st\)",
        line,
    )
    if not match:
        return None
    return int(match[1]), int(match[2]), float(match[3])


def _latest_step(log_text: str, arm_id: str) -> tuple[int, int, float] | None:
    latest = None
    for line in log_text.splitlines():
        latest = parse_train_step(line, arm_id) or latest
    return latest


def _checkpoint_progress(arm_dir: Path, now: float) -> tuple[dict | None, float | None]:
    paths = list(arm_dir.glob("*/*/train_progress.json"))
    if not paths:
        return None, None
    path = max(paths, key=lambda candidate: candidate.stat().st_mtime)
    return json.loads(path.read_text(encoding="utf-8")), round(max(0, now - path.stat().st_mtime), 1)


def _active_arm(arm_id: str, arm_dir: Path, log_text: str, now: float) -> dict:
    progress, progress_age = _checkpoint_progress(arm_dir, now)
    item = {"arm": arm_id, "status": "RUNNING", "phase": "preparing_or_evaluating"}
    if progress is not None:
        item["checkpoint_progress"] = progress
        item["checkpoint_progress_age_sec"] = progress_age
    step_record = _latest_step(log_text, arm_id)
    final_files = list(arm_dir.glob("*/*/*_final.pt"))
    if final_files:
        item["phase"] = "evaluating_or_finalizing"
        item["final_checkpoint"] = str(final_files[0].relative_to(arm_dir.parents[0]))
        return item
    if step_record is not None and step_record[0] == step_record[1]:
        item["phase"] = "evaluating_or_finalizing"
        return item
    progress_step = int(progress["step"]) if progress else 0
    if progress is not None and progress_step > (step_record[0] if step_record else 0):
        step, updates = progress_step, int(progress["updates"])
        item.update(phase="training", step=step, updates=updates)
        if progress.get("elapsed_sec", 0) > 0 and step > 0:
            rate = progress["elapsed_sec"] / step
            item.update(seconds_per_step=round(rate, 3),
                        training_remaining_sec_at_last_log=round(max(0, updates - step) * rate, 1))
        return item
    if step_record is not None:
        step, updates, seconds_per_step = step_record
        item.update(phase="training", step=step, updates=updates)
        # Ignore first-step timing because it includes kernel/model startup.
        if step >= min(50, updates):
            item.update(seconds_per_step=seconds_per_step,
                        training_remaining_sec_at_last_log=round(max(0, updates - step) * seconds_per_step, 1))
        else:
            item["eta_note"] = "waiting for steady-state timing; first update includes startup"
    elif progress is not None:
        step, updates = int(progress["step"]), int(progress["updates"])
        item.update(phase="training", step=step, updates=updates)
        if progress.get("elapsed_sec", 0) > 0 and step > 0:
            rate = progress["elapsed_sec"] / step
            item.update(seconds_per_step=round(rate, 3),
                        training_remaining_sec_at_last_log=round(max(0, updates - step) * rate, 1))
    return item


DEFAULT_RUN = Path("runs/r4_recipe_tuning")


def log_tail(path: Path, max_bytes: int = 65536) -> str:
    """Read only a bounded suffix, dropping a partial leading line."""
    if not path.is_file():
        return ""
    with path.open("rb") as stream:
        stream.seek(0, 2)
        start = max(0, stream.tell() - max_bytes)
        stream.seek(start)
        data = stream.read(max_bytes)
    if start:
        data = data.partition(b"\n")[2]
    return data.decode("utf-8", errors="replace")


def _timestamp(value: float | None) -> str | None:
    if value is None:
        return None
    return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()


def queue_snapshot(run_dir: Path, *, now: float | None = None) -> dict:
    """Return observed state; a quiet log alone never means a dead worker."""
    now = time.time() if now is None else now
    state_path = run_dir / "queue_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    arms = state.get("arms", {})
    log_path = run_dir / "logs/queue.log"
    tail = log_tail(log_path)
    active = []
    for arm_id, entry in arms.items():
        if entry.get("status") != "RUNNING":
            continue
        active.append(_active_arm(arm_id, run_dir / arm_id, tail, now))
    deadline = state.get("deadline_unix")
    return {
        "observed_at_utc": _timestamp(now), "run_dir": str(run_dir),
        "status": state.get("status"), "worker_pid": state.get("worker_pid"),
        "stop_requested": state.get("stop_requested", False),
        "deadline_utc": _timestamp(deadline),
        "budget_remaining_sec": round(max(0, deadline - now), 1) if deadline else None,
        "state_age_sec": round(max(0, now - state_path.stat().st_mtime), 1),
        "state_saved_at_utc": _timestamp(state_path.stat().st_mtime),
        "log_age_sec": round(max(0, now - log_path.stat().st_mtime), 1) if log_path.exists() else None,
        "arm_counts": dict(Counter(entry.get("status", "UNKNOWN") for entry in arms.values())),
        "active": active,
        "problems": {key: {"status": value.get("status"),
                            "reason": value.get("error") or value.get("reason")}
                     for key, value in arms.items() if value.get("status") in {"FAILED", "BLOCKED"}},
        "queue_error": state.get("error"),
    }


def format_snapshot(snapshot: dict) -> str:
    lines = [f"Observed UTC: {snapshot['observed_at_utc']}",
             f"Queue: {snapshot['status']}; PID {snapshot['worker_pid']}; {snapshot['arm_counts']}",
             f"Deadline UTC: {snapshot['deadline_utc']}",
             f"State last saved UTC: {snapshot['state_saved_at_utc']}",
             f"Log age: {snapshot['log_age_sec']} sec; state age: {snapshot['state_age_sec']} sec"]
    for item in snapshot["active"]:
        text = f"{item['arm']}: {item['phase']}"
        if "step" in item:
            text += f" {item['step']}/{item['updates']}"
        if "seconds_per_step" in item:
            text += (f"; {item['seconds_per_step']:.3f} sec/step; training remainder at last sample "
                     f"~{item['training_remaining_sec_at_last_log'] / 60:.1f} min (evaluation extra)")
        elif item.get("eta_note"):
            text += f"; {item['eta_note']}"
        lines.append(text)
    for arm, problem in snapshot["problems"].items():
        lines.append(f"{arm}: {problem['status']} {problem['reason']}")
    if snapshot["queue_error"]:
        lines.append(f"Queue error: {snapshot['queue_error']}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    snapshot = queue_snapshot(args.run_dir)
    print(json.dumps(snapshot, indent=2, ensure_ascii=False) if args.json else format_snapshot(snapshot))


if __name__ == "__main__":
    main()
