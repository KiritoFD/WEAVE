"""3060 probe and full Test750 quality gate for selective exact-path optimizations."""
from __future__ import annotations

import argparse
import fcntl
import json
import time
from pathlib import Path

import numpy as np
import torch

from deploy.runtime import CONFIGS, FROZEN, ROOT, load_config, make_pipeline
from exp.deploy_v35.eval_gate import generate_test750_arm, paired_cluster_bootstrap
from exp.deploy_v35.parity import load_rgb01_from_rel
from src.eval.measure import measure_batch
from src.utils.runtime import read_json, save_json, utc

BUNDLE = ROOT / "runs/deploy_bundle_v35"
OUT = ROOT / "runs/deploy_3060"
TASKS = ROOT / "eval_protocol/tasks_750.json"
S3 = ROOT / "runs/paper_evidence_r3/s3"


def _summarize_times(values, batch):
    arr = np.asarray(values, dtype=np.float64)
    p50, p95 = float(np.percentile(arr, 50)), float(np.percentile(arr, 95))
    mean = float(arr.mean())
    return {"n_runs": len(arr), "batch_size": batch, "batch_p50_ms": p50, "batch_p95_ms": p95,
            "batch_mean_ms": mean, "per_img_p50_ms": p50 / batch, "per_img_p95_ms": p95 / batch,
            "per_img_mean_ms": mean / batch, "throughput_img_s": batch * 1000.0 / p50}


def _bench(pipe, batch: int, mode: str, knob: float, warmup=8, repeats=30):
    tasks = read_json(TASKS)["tasks"]
    rows = [t for t in tasks if t["is_cross"]][:batch]
    rgb_cpu = torch.stack([load_rgb01_from_rel(t["source_rel_path"]) for t in rows]).pin_memory()
    tid = torch.tensor([t["target_style_id"] for t in rows], device="cuda")
    eps = torch.randn((batch, 4, 64, 64), generator=torch.Generator().manual_seed(20261201)).cuda()

    def call():
        value = rgb_cpu.to("cuda", non_blocking=True)
        out = pipe.run_e_only(value, tid, knob, eps) if mode == "e_only" else pipe.run_e_to_p(value, tid, knob, eps)
        return out.cpu()

    with torch.inference_mode():
        call()
        torch.cuda.synchronize()
        for _ in range(warmup):
            call()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        pipe.stats.reset()
        gpu_ms, wall_ms = [], []
        for _ in range(repeats):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0 = time.perf_counter(); s.record(); call(); e.record()
            torch.cuda.synchronize()
            wall_ms.append((time.perf_counter() - t0) * 1000)
            gpu_ms.append(float(s.elapsed_time(e)))
    return {
        "gpu": _summarize_times(gpu_ms, batch), "wall": _summarize_times(wall_ms, batch),
        "peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mb": torch.cuda.max_memory_reserved() / 2**20,
        "stats_per_call": {k: v / repeats for k, v in pipe.stats.as_dict().items()},
    }


def _source_contract():
    return {"bundle_sha256": __import__("hashlib").sha256((BUNDLE / "manifest.json").read_bytes()).hexdigest(),
            "frozen_sha256": __import__("hashlib").sha256((FROZEN / "freeze_manifest.json").read_bytes()).hexdigest(),
            "device": torch.cuda.get_device_name()}


def probe(config_names):
    from exp.deploy_v35.pipeline import CleaveDeployPipeline
    from exp.deploy_v35.parity import compare_pipelines
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"schema": "cleave_deploy_3060_probe_v1", "utc": utc(), "source_contract": _source_contract(),
           "baseline": {}, "configs": {}}
    base = make_pipeline(BUNDLE, "baseline", batch=4, load_pcore=True)
    for mode, knob in (("e_only", .75), ("e_to_p", .72)):
        for batch in (1, 4):
            key = f"{mode}_b{batch}"
            out["baseline"][key] = _bench(base, batch, mode, knob)
            print(f"[probe] baseline {key}: {out['baseline'][key]['wall']['per_img_p50_ms']:.2f} ms/img wall",
                  flush=True)
    del base; torch.cuda.empty_cache()
    for name in config_names:
        print(f"[probe] {name}: loading", flush=True)
        ref = make_pipeline(BUNDLE, "baseline", batch=4, load_pcore=True)
        cand = make_pipeline(BUNDLE, name, batch=4, load_pcore=True)
        if name.startswith("compile") or name == "graphs":
            cand.warmup((1, 4))
        # S3 baseline is the uncompiled FP16/NS10 optimized production path.
        parity = compare_pipelines(ref, cand, n_samples=8, p_knobs=(), batch_size=4)
        del ref; torch.cuda.empty_cache()
        # Include RGB upload/download on wall measurements and CUDA event GPU time.
        rows = {}
        for mode, knob in (("e_only", .75), ("e_to_p", .72)):
            for batch in (1, 4):
                key = f"{mode}_b{batch}"
                rows[key] = _bench(cand, batch, mode, knob)
                print(f"[probe] {name} {key}: {rows[key]['wall']['per_img_p50_ms']:.2f} ms/img wall, "
                      f"{rows[key]['gpu']['per_img_p50_ms']:.2f} GPU; "
                      f"peak {rows[key]['peak_allocated_mb']:.0f} MiB", flush=True)
        out["configs"][name] = {"parity": parity, "timing": rows}
        save_json(OUT / "probe.partial.json", out)
        del cand; torch.cuda.empty_cache()
    save_json(OUT / "probe.json", out)
    print("PROBE_DONE", OUT / "probe.json", flush=True)


def _baseline_raw(mode):
    tag = "optimized_e_l075" if mode == "e_only" else "optimized_p_s072"
    return S3 / "raw" / tag, S3 / "measured" / tag, tag


def full(config_path):
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = ROOT / config_file
    config_name = config_file.stem
    config = load_config(config_file)
    tasks = read_json(TASKS)["tasks"]
    results = {"schema": "cleave_deploy_3060_acceptance_v1", "candidate": config_name,
               "status": "running", "utc": utc(), "source_contract": _source_contract(), "arms": {}}
    save_json(OUT / "acceptance.partial.json", results)
    for mode, kind, knob in (("e_only", "e", .75), ("e_to_p", "p", .72)):
        cand_tag = f"deploy_{config_name}_{'e_l075' if kind == 'e' else 'p_s072'}"
        pipe = make_pipeline(BUNDLE, config, batch=4, load_pcore=(kind == "p"))
        raw = generate_test750_arm(pipe, cand_tag, OUT / "raw", mode=mode, knob=knob, batch_size=4)
        del pipe; torch.cuda.empty_cache()
        measured = OUT / "measured" / cand_tag
        before = {p for p in measured.glob("*" ) if p.is_file()} if measured.exists() else set()
        try:
            measure_batch([(raw, measured)], device="cuda", write_png=False)
        except Exception:
            after = {p for p in measured.glob("*") if p.is_file()} if measured.exists() else set()
            if after - before:
                raise
            # A killed/failed referee may have left only a partial cache. It is
            # ignored and regenerated from the preserved full raw images.
            measure_batch([(raw, measured)], device="cuda", write_png=False)
        base_raw, base_measured, base_tag = _baseline_raw(mode)
        gate = paired_cluster_bootstrap(measured / "eval.json", base_measured / "eval.json", n_boot=2000)
        results["arms"][cand_tag] = {"n_tasks": len(tasks), "baseline_arm": base_tag, "paired_gate": gate}
        results["status"] = "running"
        save_json(OUT / "acceptance.partial.json", results)
        print(f"[gate] {cand_tag} {gate['status']} {json.dumps(gate['checks'])}", flush=True)
    results["full_test750"] = all(v["n_tasks"] == 750 for v in results["arms"].values())
    results["status"] = "passed" if results["full_test750"] and all(
        v["paired_gate"]["status"] == "pass" for v in results["arms"].values()) else "rejected"
    import hashlib
    results["candidate_config_sha256"] = hashlib.sha256(config_file.read_bytes()).hexdigest()
    results["frozen_manifest_sha256"] = hashlib.sha256((FROZEN / "freeze_manifest.json").read_bytes()).hexdigest()
    results["bundle_manifest_sha256"] = hashlib.sha256((BUNDLE / "manifest.json").read_bytes()).hexdigest()
    save_json(OUT / "acceptance.json", results)
    print("ACCEPTANCE_DONE", results["status"], OUT / "acceptance.json", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("probe", "full"), required=True)
    p.add_argument("--configs", nargs="+", default=["nchw", "compile_s10", "compile_ps"])
    p.add_argument("--candidate", default="deploy/configs/compile_ps.json")
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    lock_path = ROOT / "runs/paper_evidence_r3/f1/queue.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"3060 GPU queue is already locked: {lock_path}") from exc
        if a.stage == "probe":
            probe(a.configs)
        else:
            full(a.candidate)


if __name__ == "__main__":
    main()
