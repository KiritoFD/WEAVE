"""CPU-only statistics of saved online weights and causal snapshot EMA states."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def group_name(name: str) -> str:
    if name.startswith(("out.", "out_conv.", "out_norm.")):
        return "output"
    if name.startswith(("stats.", "cond.", "cond_mlp.", "dino_proj.", "q_proj.")) or ".film" in name or ".spade." in name:
        return "conditioning"
    return "backbone"


def sqnorm(value: torch.Tensor) -> float:
    return float(torch.sum(value.square(), dtype=torch.float64))


def csv_write(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.threads <= 2:
        raise ValueError("CPU analysis requires one or two threads")
    import resource

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    started, cpu_started = time.perf_counter(), time.process_time()
    arm_records, observations, layers, files, checks = [], [], [], [], []
    progress = args.output / "weights_progress.jsonl"
    with progress.open("w", encoding="utf-8") as stream:
        for arm in args.arms:
            arm_started = time.perf_counter()
            core = arm[0]
            if core not in {"E", "P"}:
                raise ValueError(f"unknown core in arm: {arm}")
            run = args.runs_root / arm / ("e/ecore" if core == "E" else "p") / arm
            manifest_path = run / "online/manifest.json"
            manifest = json.loads(manifest_path.read_text())
            contract = manifest["contract"]
            names = tuple(contract["parameter_names"])
            if contract["core"] != core or contract["buffer_names"]:
                raise ValueError("unexpected core/buffer contract")
            snapshots = manifest["snapshots"]
            steps = [row["step"] for row in snapshots]
            if steps[0] != 0 or steps != sorted(set(steps)):
                raise ValueError("trajectory must start at zero and have unique increasing steps")
            beta = contract["metadata"]["posthoc_beta"]
            suffix = f"b{int(round(beta * 1000)):03d}"
            previous, previous_delta, ema, last_step = None, None, None, None
            nparams = sum(math.prod(contract["state_schema"][name][0]) for name in names)
            for row in snapshots:
                step = row["step"]
                path = run / row["path"]
                if path.stat().st_size != row["size"] or sha256(path) != row["sha256"]:
                    raise ValueError(f"snapshot size/hash mismatch: {path}")
                payload = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
                if (payload["step"] != step or payload["weight_type"] != "online"
                        or payload["contract_sha256"] != manifest["contract_sha256"]
                        or tuple(payload["parameter_names"]) != names):
                    raise ValueError(f"snapshot identity mismatch: {path}")
                state = payload["ema"]
                if set(state) != set(names):
                    raise ValueError(f"state keys mismatch: {path}")
                files.append({"arm": arm, "step": step, "kind": "online", "path": str(path),
                              "bytes": row["size"], "sha256": row["sha256"]})
                delta = {}
                if previous is None:
                    ema = {name: state[name].clone() for name in names}
                else:
                    alpha = 1 - beta ** (step - last_step)
                    for name in names:
                        ema[name].lerp_(state[name], alpha)
                groups = {key: {"weight_sq": 0., "previous_sq": 0., "delta_sq": 0., "gap_sq": 0.,
                                "prev_delta_sq": 0., "dot_delta": 0., "nparams": 0}
                          for key in ("global", "conditioning", "output", "backbone")}
                for name in names:
                    value = state[name]
                    shape, dtype = contract["state_schema"][name]
                    if list(value.shape) != shape or str(value.dtype) != dtype or value.device.type != "cpu":
                        raise ValueError(f"tensor schema/device mismatch: {path} {name}")
                    if not bool(torch.isfinite(value).all()):
                        raise ValueError(f"nonfinite tensor: {path} {name}")
                    values = {"weight_sq": sqnorm(value), "previous_sq": 0., "delta_sq": 0.,
                              "gap_sq": sqnorm(value - ema[name]), "prev_delta_sq": 0., "dot_delta": 0.,
                              "nparams": value.numel()}
                    if previous is not None:
                        delta[name] = value - previous[name]
                        values["previous_sq"] = sqnorm(previous[name])
                        values["delta_sq"] = sqnorm(delta[name])
                    if previous_delta is not None:
                        values["prev_delta_sq"] = sqnorm(previous_delta[name])
                        values["dot_delta"] = float(torch.sum(delta[name] * previous_delta[name], dtype=torch.float64))
                    group = group_name(name)
                    for key in ("global", group):
                        for metric, number in values.items():
                            groups[key][metric] += number
                    layers.append({"arm": arm, "core": core, "step": step, "parameter": name, "group": group,
                                   "nparams": value.numel(), "weight_norm": math.sqrt(values["weight_sq"]),
                                   "delta_norm": math.sqrt(values["delta_sq"]),
                                   "relative_drift": math.sqrt(values["delta_sq"] / values["previous_sq"])
                                   if values["previous_sq"] > 0 else None,
                                   "ema_gap_norm": math.sqrt(values["gap_sq"])})
                for group, numbers in groups.items():
                    den = math.sqrt(numbers["delta_sq"] * numbers["prev_delta_sq"])
                    observations.append({"arm": arm, "core": core, "step": step, "previous_step": last_step,
                        "step_gap": step - last_step if last_step is not None else None,
                        "group": group, "nparams": int(numbers["nparams"]), "beta": beta,
                        "weight_norm": math.sqrt(numbers["weight_sq"]), "delta_norm": math.sqrt(numbers["delta_sq"]),
                        "relative_drift": math.sqrt(numbers["delta_sq"] / numbers["previous_sq"])
                        if numbers["previous_sq"] > 0 else None,
                        "relative_drift_per_step": math.sqrt(numbers["delta_sq"] / numbers["previous_sq"]) / (step - last_step)
                        if numbers["previous_sq"] > 0 else None,
                        "delta_cosine": numbers["dot_delta"] / den if den > 0 else None,
                        "ema_gap_relative": math.sqrt(numbers["gap_sq"] / numbers["weight_sq"])
                        if numbers["weight_sq"] > 0 else None,
                        "weight_type": "online_vs_causal_right_endpoint_snapshot_ema"})
                derived = run / "derived" / (f"snapshot_ema_{suffix}.pt" if step == steps[-1]
                                              else f"snapshot_ema_s{step}_{suffix}.pt")
                if derived.is_file():
                    stored = torch.load(derived, map_location="cpu", mmap=True, weights_only=False)
                    if (stored["step"] != step or stored["weight_type"] != "posthoc_snapshot_ema"
                            or stored["exact_per_update_ema"] is not False or stored["beta"] != beta
                            or stored["snapshot_steps"] != [s for s in steps if s <= step]):
                        raise ValueError(f"stored snapshot EMA identity mismatch: {derived}")
                    maxdiff = max(float((stored["ema"][name] - ema[name]).abs().max()) for name in names)
                    if maxdiff != 0:
                        raise ValueError(f"reconstructed EMA is not exact stored sparse EMA: {derived}, diff={maxdiff}")
                    checks.append({"arm": arm, "step": step, "path": str(derived), "max_abs_difference": maxdiff,
                                   "exact_per_update_ema": False, "snapshot_count": len(stored["snapshot_steps"])})
                    files.append({"arm": arm, "step": step, "kind": "posthoc_snapshot_ema", "path": str(derived),
                                  "bytes": derived.stat().st_size, "sha256": sha256(derived)})
                    del stored
                event = {"arm": arm, "step": step, "wall_sec": time.perf_counter() - started}
                stream.write(json.dumps(event) + "\n")
                stream.flush()
                print(json.dumps(event), flush=True)
                previous, previous_delta, last_step = state, delta if previous is not None else None, step
                del payload
            arm_records.append({"arm": arm, "core": core, "manifest_path": str(manifest_path),
                                "manifest_sha256": sha256(manifest_path), "contract_sha256": manifest["contract_sha256"],
                                "snapshot_count": len(steps), "steps": steps, "nparams": nparams,
                                "beta": beta, "wall_sec": time.perf_counter() - arm_started})
            del previous, previous_delta, ema
    csv_write(args.output / "weights_dynamics.csv", observations)
    csv_write(args.output / "weights_layers.csv", layers)
    csv_write(args.output / "weights_inputs.csv", files)
    audit = {"status": "COMPLETE", "wall_sec": time.perf_counter() - started,
             "cpu_sec": time.process_time() - cpu_started, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             "threads": args.threads, "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
             "cuda_initialized": torch.cuda.is_initialized(), "torch_version": torch.__version__,
             "source_sha256": sha256(Path(__file__)), "arms": arm_records,
             "stored_ema_checks": checks, "rows": {"dynamics": len(observations), "layers": len(layers), "inputs": len(files)},
             "formulas": {"relative_drift": "||theta_t-theta_prev||2 / ||theta_prev||2",
                          "relative_drift_per_step": "relative_drift / (t-prev)",
                          "ema_gap_relative": "||theta_t-EMA_t||2 / ||theta_t||2",
                          "delta_cosine": "<delta_t,delta_prev> / (||delta_t||2*||delta_prev||2)",
                          "snapshot_ema": "EMA_t = beta**(t-prev)*EMA_prev + (1-beta**(t-prev))*theta_t"},
             "limits": ["Saved online generator weights only; no discriminator weights, optimizer gradient history, or model forward/backward.",
                        "Snapshot EMA is right-endpoint sparse reconstruction; it is not exact per-update EMA.",
                        "Parameter groups are naming-based tensor partitions, not per-loss gradient geometry."]}
    (args.output / "weights_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({key: audit[key] for key in ("status", "wall_sec", "cpu_sec", "peak_rss_kib", "rows")}))


if __name__ == "__main__":
    main()
