"""Verify scored online checkpoint aliases against recorded online snapshots."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import torch


ALIASES = (
    ("E01_pixel8_attempt4", 2000, "derived/online_s2000.pt"),
    ("E01_pixel8_attempt4", 2500, "derived/online_s2500.pt"),
    ("E01_pixel8_attempt4", 2800, "online.pt"),
    ("E06_adv075_frozen", 2000, "derived/online_s2000.pt"),
    ("E06_adv075_frozen", 2500, "derived/online_s2500.pt"),
    ("E06_adv075_frozen", 2800, "online.pt"),
    ("P00_b64_frozen", 3500, "online.pt"),
    ("P05_pool25_frozen", 3500, "online.pt"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.threads <= 2:
        raise ValueError("identity check is limited to one or two CPU threads")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    start, cpu_start = time.perf_counter(), time.process_time()
    rows = []
    for arm, step, alias_relative in ALIASES:
        core = arm[0]
        run = args.runs_root / arm / ("e/ecore" if core == "E" else "p") / arm
        manifest_path = run / "online/manifest.json"
        manifest = json.loads(manifest_path.read_text())
        names = tuple(manifest["contract"]["parameter_names"])
        snapshot_row = next(row for row in manifest["snapshots"] if row["step"] == step)
        snapshot = run / snapshot_row["path"]
        alias = run / alias_relative
        if snapshot.stat().st_size != snapshot_row["size"] or sha256(snapshot) != snapshot_row["sha256"]:
            raise ValueError(f"online manifest size/SHA mismatch: {snapshot}")
        left = torch.load(alias, map_location="cpu", mmap=True, weights_only=False)
        right = torch.load(snapshot, map_location="cpu", mmap=True, weights_only=False)
        if (left["step"] != step or right["step"] != step or right["weight_type"] != "online"
                or right["contract_sha256"] != manifest["contract_sha256"]
                or tuple(right["parameter_names"]) != names or set(left["ema"]) != set(right["ema"]) or set(left["ema"]) != set(names)):
            raise ValueError(f"checkpoint path/step/contract mismatch: {arm} step {step}")
        max_abs = 0.0
        count = 0
        for name in names:
            a, b = left["ema"][name], right["ema"][name]
            if a.shape != b.shape or a.dtype != b.dtype or a.device.type != "cpu" or b.device.type != "cpu":
                raise ValueError(f"tensor schema/device mismatch: {arm} {step} {name}")
            if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
                raise ValueError(f"nonfinite parameter: {arm} {step} {name}")
            max_abs = max(max_abs, float((a - b).abs().max()))
            count += a.numel()
        if max_abs != 0:
            raise ValueError(f"alias state differs from manifest snapshot: {arm} {step}, max_abs={max_abs}")
        rows.append({"arm": arm, "core": core, "step": step, "alias_path": str(alias),
                     "snapshot_path": str(snapshot), "alias_sha256": sha256(alias),
                     "snapshot_sha256": sha256(snapshot), "alias_bytes": alias.stat().st_size,
                     "snapshot_bytes": snapshot.stat().st_size, "parameter_tensors": len(names),
                     "parameters": count, "max_abs_difference": max_abs, "exact_parameter_match": True,
                     "snapshot_contract_sha256": manifest["contract_sha256"]})
        del left, right
        print(f"{arm} step={step}: exact, {count} parameters", flush=True)
    audit = {"status": "PASS", "records": rows, "record_count": len(rows),
             "wall_sec": time.perf_counter() - start, "cpu_sec": time.process_time() - cpu_start,
             "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             "threads": args.threads, "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
             "cuda_initialized": torch.cuda.is_initialized(), "torch_version": torch.__version__,
             "source_path": str(Path(__file__).resolve()), "source_sha256": sha256(Path(__file__).resolve()),
             "limits": ["Full generator parameter states are compared exactly.",
                        "Optimizer, RNG, and E discriminator state are not compared."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"PASS {len(rows)} aliases; wall={audit['wall_sec']:.3f}s; CUDA={audit['cuda_initialized']}")


if __name__ == "__main__":
    main()
