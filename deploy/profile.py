"""Measure stage costs on the accepted deployment path without changing its math."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from deploy.runtime import FROZEN, ROOT, load_config, make_pipeline
from exp.deploy_v35.parity import load_rgb01_from_rel


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def summary(values, batch):
    values = np.asarray(values, dtype=np.float64) / batch
    return {"mean_ms_img": float(values.mean()), "p50_ms_img": float(np.median(values)),
            "p95_ms_img": float(np.percentile(values, 95)), "n": len(values)}


class Stages:
    def __init__(self):
        self.pending = []
        self.events = {}
        for name in ("h2d", "d2h", "a0_encoder", "conditioning", "ecore",
                     "pcore_trajectory", "s10_decoder", "target_routing", "a3", "total"):
            pair = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for event in pair:
                event.record()
            self.events[name] = pair
        torch.cuda.synchronize()

    @contextmanager
    def record(self, name):
        start, end = self.events[name]
        start.record()
        try:
            yield
        finally:
            end.record()
            self.pending.append((name, start, end))

    def wrap(self, name, function):
        def call(*args, **kwargs):
            with self.record(name):
                return function(*args, **kwargs)
        return call

    def read(self):
        result = defaultdict(float)
        for name, start, end in self.pending:
            result[name] += start.elapsed_time(end)
        self.pending.clear()
        return dict(result)


def measure(pipe, batch, mode, strength, tasks, warmup, repeats):
    rows = [task for task in tasks if task["is_cross"]][:batch]
    cpu_rgb = torch.stack([load_rgb01_from_rel(row["source_rel_path"]) for row in rows]).pin_memory()
    target = torch.tensor([row["target_style_id"] for row in rows], device="cuda")
    eps = torch.randn((batch, 4, 64, 64), generator=torch.Generator().manual_seed(20261201)).cuda()
    run = pipe.run_e_only if mode == "e_only" else pipe.run_e_to_p

    def invoke(stages=None):
        if stages is None:
            rgb = cpu_rgb.to("cuda", non_blocking=True)
            return run(rgb, target, strength, eps).cpu()
        with stages.record("h2d"):
            rgb = cpu_rgb.to("cuda", non_blocking=True)
        out = run(rgb, target, strength, eps)
        with stages.record("d2h"):
            return out.cpu()

    with torch.inference_mode():
        for _ in range(warmup):
            invoke()
        torch.cuda.synchronize()
        wall = []
        for _ in range(repeats):
            started = time.perf_counter()
            invoke()
            torch.cuda.synchronize()
            wall.append((time.perf_counter() - started) * 1000)
        stages = Stages()
        methods = {"_encode_a0": "a0_encoder", "_extract_conditioning": "conditioning",
                   "_run_ecore": "ecore", "_integrate_zero_sync": "pcore_trajectory",
                   "_decode_s10": "s10_decoder"}
        originals = {name: getattr(pipe, name) for name in methods}
        for name, label in methods.items():
            setattr(pipe, name, stages.wrap(label, originals[name]))
        # These calls sit outside compiled networks, so their event boundaries
        # cannot change a captured graph or the mathematical inference path.
        from exp.deploy_v35 import pipeline as module
        helpers = {"match_cnx_k8_submode": "target_routing", "reconstruct_analytic_draft": "a3"}
        helper_originals = {name: getattr(module, name) for name in helpers}
        for name, label in helpers.items():
            setattr(module, name, stages.wrap(label, helper_originals[name]))
        samples, total, instrumented_wall = [], [], []
        pipe.stats.reset()
        try:
            for _ in range(3):
                invoke(stages)
                torch.cuda.synchronize()
                stages.read()
            pipe.stats.reset()
            for _ in range(repeats):
                start, end = stages.events["total"]
                started = time.perf_counter()
                start.record()
                invoke(stages)
                end.record()
                torch.cuda.synchronize()
                instrumented_wall.append((time.perf_counter() - started) * 1000)
                elapsed = start.elapsed_time(end)
                sample = stages.read()
                sample["other_scheduling"] = elapsed - sum(sample.values())
                samples.append(sample)
                total.append(elapsed)
        finally:
            for name, function in originals.items():
                setattr(pipe, name, function)
            for name, function in helper_originals.items():
                setattr(module, name, function)
    names = sorted({name for row in samples for name in row})
    by_stage = {name: summary([row.get(name, 0) for row in samples], batch) for name in names}
    total_summary = summary(total, batch)
    for row in by_stage.values():
        row["share_percent"] = row["mean_ms_img"] / total_summary["mean_ms_img"] * 100
    return {"mode": mode, "strength": strength, "batch": batch,
            "task_ids": [row["task_id"] for row in rows],
            "host_uninstrumented": summary(wall, batch),
            "host_instrumented": summary(instrumented_wall, batch),
            "stream_instrumented": total_summary, "stages": by_stage,
            "calls_per_request": {key: value / repeats for key, value in pipe.stats.as_dict().items()},
            "samples_ms_batch": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ROOT / "runs/deploy_3060/package/bundle")
    parser.add_argument("--config", type=Path, default=ROOT / "runs/deploy_3060/package/config.json")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/deploy_3060/components/profile.json")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock_env = os.environ.get("CLEAVE_DEPLOY_GPU_LOCK")
    if lock_env:
        lock_path = Path(lock_env)
    else:
        repo_lock = ROOT / "runs/paper_evidence_r3/f1/queue.lock"
        package_lock = ROOT / "runs/deploy_3060/queue.lock"
        lock_path = repo_lock if repo_lock.exists() else package_lock
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        busy = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
        if busy:
            raise RuntimeError(f"GPU already has active compute processes: {busy}")
        contract = {"bundle_manifest_sha256": sha(args.bundle / "manifest.json"),
                    "frozen_manifest_sha256": sha(FROZEN / "freeze_manifest.json"),
                    "config_sha256": sha(args.config), "runtime_sha256": sha(Path(__file__).with_name("runtime.py")),
                    "profiler_sha256": sha(Path(__file__))}
        contract["config_semantic_sha256"] = hashlib.sha256(json.dumps(
            load_config(args.config), sort_keys=True).encode()).hexdigest()
        contract["runtime_lf_sha256"] = hashlib.sha256(
            Path(__file__).with_name("runtime.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        tasks = json.loads((ROOT / "eval_protocol/tasks_750.json").read_text())["tasks"]
        result = {"schema": "cleave_deploy_components_v1", "contract": contract,
                  "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
                  "method": "Non-nested CUDA events at stage boundaries; synchronize only after a complete request. "
                            "Shares use mean instrumented stream time; uninstrumented host latency reported separately. "
                            "Fixed real cross tasks, RGB transfers included, no file I/O or compile warm-up in samples.",
                  "warmup": args.warmup, "repeats": args.repeats, "measurements": {}}
        pipe = make_pipeline(args.bundle, load_config(args.config), load_pcore=True)
        for mode, strength in (("e_only", .75), ("e_to_p", .72)):
            for batch in (1, 4):
                key = f"{mode}_b{batch}"
                row = measure(pipe, batch, mode, strength, tasks, args.warmup, args.repeats)
                result["measurements"][key] = row
                args.out.with_suffix(".partial.json").write_text(json.dumps(result, indent=2) + "\n")
                print(key, json.dumps({name: round(stage["share_percent"], 2)
                                      for name, stage in row["stages"].items()}), flush=True)
        for key, path in (("bundle_manifest_sha256", args.bundle / "manifest.json"),
                          ("frozen_manifest_sha256", FROZEN / "freeze_manifest.json")):
            if sha(path) != contract[key]:
                raise RuntimeError(f"Profile source/weight contract changed: {path}")
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print("PROFILE_DONE", args.out, flush=True)


if __name__ == "__main__":
    main()
