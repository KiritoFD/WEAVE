"""Continue F1 serially after the existing core queue releases its GPU lock.

This queue keeps its own log/status and never replaces the running core worker.
It scores preserved core outputs, runs the prepared external methods, and
computes source/artist paired statistics on unified score files.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from .common import ROOT, read, sha, write
from .f1_continuation import BASE, CORE_ARMS, _environment, _safe_base

SESSION = "cleave-r3-f1-followthrough"


def _utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _compute_pids():
    return subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()


def _core_complete(base):
    """An ended process is insufficient; require the actual generation outputs."""
    done = read(base / "generation_complete.json")
    spec = base / "artist_holdout_750_spec.pt"
    if (done.get("status") != "complete" or done.get("n_images") != 9000
            or done.get("spec_sha256") != sha(spec) or done.get("arms") != CORE_ARMS):
        raise ValueError("Core generation has not verified all 12 x 750 outputs")
    queue = read(base / "queue_status.json")
    needed = ("generate", "measure", "instances", "lpips")
    if (queue.get("state") != "finished" or any(
            queue.get("stages", {}).get(name, {}).get("status") != "complete" for name in needed)):
        raise ValueError("Core queue stopped before its generation/scoring stages completed")


def _command(module, *args):
    return [sys.executable, "-u", "-m", module, *map(str, args)]


def _stage(base, state, name, command, *, lock_gpu=True, tolerate_failure=False):
    import fcntl
    status = base / "followthrough_status.json"
    previous = state["stages"].get(name)
    if previous and previous.get("status") == "complete":
        return True
    started = time.monotonic()
    lock = None
    if lock_gpu:
        lock = (base / "queue.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX)
        busy = _compute_pids()
        if busy:
            lock.close()
            raise RuntimeError("GPU has a compute process outside the F1 lock: " + busy)
    state.update(state="running", current=name, updated_utc=_utc())
    state["stages"][name] = {"status": "running", "started_utc": _utc(), "command": command}
    write(status, state)
    try:
        with (base / ("followthrough_" + name + ".log")).open("a", encoding="utf-8") as stream:
            child = subprocess.Popen(command, cwd=ROOT, env=_environment(), stdout=stream, stderr=subprocess.STDOUT)
            state["stages"][name]["pid"] = child.pid
            write(status, state)
            code = child.wait()
    finally:
        if lock is not None:
            lock.close()
    state["stages"][name].update(status="complete" if code == 0 else "failed", exit_code=code,
                                 elapsed_seconds=time.monotonic() - started, finished_utc=_utc())
    write(status, state)
    print("F1_FOLLOWTHROUGH", name, code, flush=True)
    if code and not tolerate_failure:
        raise RuntimeError(f"F1 followthrough stage failed: {name}; preserved log and outputs")
    return code == 0


def _paired(base, state, baseline):
    spec = base / "artist_holdout_750_spec.pt"
    # Wrong-reference arms are counterfactual controls, not same-reference pairs.
    candidates = [arm for arm in CORE_ARMS if not arm.endswith("wrong")]
    for candidate in candidates:
        name = f"stats_{candidate}_vs_{baseline}"
        _stage(base, state, name, _command("exp.paper_evidence.f1_statistics", "--spec", spec,
               "--candidate-eval", base / "measured_unified" / candidate / "eval.json",
               "--baseline-eval", base / "measured_unified" / baseline / "eval.json",
               "--output", base / "statistics" / (candidate + "_vs_" + baseline + ".json")), lock_gpu=False)


def run(base):
    import fcntl
    base.mkdir(parents=True, exist_ok=True)
    guard = (base / "followthrough.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = base / "followthrough_status.json"
    prior = read(status) if status.is_file() else {}
    state = {"scope": "Fresh deterministic-rebuilt F1 only", "pid": os.getpid(),
             "state": "waiting_for_core_lock", "current": None,
             "stages": prior.get("stages", {}), "updated_utc": _utc()}
    write(status, state)
    # Wait without owning a CUDA context. The existing queue remains untouched.
    with (base / "queue.lock").open("a") as core_lock:
        fcntl.flock(core_lock, fcntl.LOCK_EX)
        _core_complete(base)
    core_scored = _stage(base, state, "unified_core",
                         _command("exp.paper_evidence.f1_score_unified", "--base", base),
                         tolerate_failure=True)
    external_failures = [] if core_scored else ["core unified scoring"]
    scored_baselines = []
    # The short deterministic baseline yields an independent comparison before
    # StyleGallery's much longer fixed 28 x 3 optimization begins.
    if importlib.util.find_spec("exp.paper_evidence.f1_light_baselines") is not None:
        ok = _stage(base, state, "stytr2_generate", _command("exp.paper_evidence.f1_light_baselines",
                    "--base", base, "--generate"), lock_gpu=False, tolerate_failure=True)
        if ok:
            if _stage(base, state, "stytr2_unified", _command("exp.paper_evidence.f1_score_unified",
                      "--base", base, "--arm", "F1_StyTr2"), tolerate_failure=True):
                scored_baselines.append("F1_StyTr2")
            else:
                external_failures.append("StyTr2 unified scoring")
        else:
            external_failures.append("StyTr2")
    else:
        external_failures.append("StyTr2 module not synced")
    if importlib.util.find_spec("exp.paper_evidence.f1_aespa") is not None:
        ok = _stage(base, state, "aespa_generate", _command("exp.paper_evidence.f1_aespa",
                    "--base", base, "--generate"), lock_gpu=False, tolerate_failure=True)
        if ok:
            if _stage(base, state, "aespa_unified", _command("exp.paper_evidence.f1_score_unified",
                      "--base", base, "--arm", "F1_AesPA"), tolerate_failure=True):
                scored_baselines.append("F1_AesPA")
            else:
                external_failures.append("AesPA unified scoring")
        else:
            external_failures.append("AesPA")
    else:
        external_failures.append("AesPA module not synced")
    ok = _stage(base, state, "sg_generate", _command("exp.paper_evidence.f1_sg", "--base", base,
                "--python", sys.executable, "--run", "--no-score"), tolerate_failure=True)
    if ok:
        if _stage(base, state, "sg_unified", _command("exp.paper_evidence.f1_score_unified",
                  "--base", base, "--arm", "F1_StyleGallery"), tolerate_failure=True):
            scored_baselines.append("F1_StyleGallery")
        else:
            external_failures.append("StyleGallery unified scoring")
    else:
        external_failures.append("StyleGallery")
    # Complete the GPU work before CPU-only cluster bootstraps, so the next
    # generator never waits for ten repeated statistics/provenance passes.
    if core_scored:
        for baseline in scored_baselines:
            _paired(base, state, baseline)
    state.update(state="partial" if external_failures else "complete",
                 current=None, updated_utc=_utc(), failed_or_unavailable=external_failures,
                 outstanding=external_failures)
    write(status, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    base = _safe_base(args.base)
    if args.launch:
        if subprocess.run(["tmux", "has-session", "-t", SESSION], capture_output=True).returncode == 0:
            raise SystemExit("Existing followthrough tmux; inspect instead of duplicating")
        command = shlex.join(_command("exp.paper_evidence.f1_followthrough", "--base", base))
        command += " > " + shlex.quote(str(base / "followthrough_queue.log")) + " 2>&1"
        subprocess.run(["tmux", "new-session", "-d", "-s", SESSION, "-c", str(ROOT), command],
                       env=_environment(), check=True)
        print("QUEUED", SESSION, "waiting for existing core to release queue.lock", flush=True)
    else:
        run(base)


if __name__ == "__main__":
    main()
