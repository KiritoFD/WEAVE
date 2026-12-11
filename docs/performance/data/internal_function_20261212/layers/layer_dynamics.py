"""CPU-only module update directions and five-interval parameter path efficiency."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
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


def module_name(name: str) -> str:
    root = name.split(".")[0]
    if root in {"mid1", "mid2"}:
        part = name.split(".")[1]
        if part == "spade":
            leaf = name.split(".")[2]
            return root + ".spatial." + ("norm" if leaf == "1" else "conv")
        return root + "." + ("film" if part == "film" else "norm" if part.startswith("norm") else "conv")
    if root in {"enc32", "enc64", "dec32", "dec64"}:
        part = name.split(".")[2]
        return root + (".film" if part.startswith("film") else ".norm" if part.startswith("norm") else ".conv")
    if root == "mid_attn":
        part = name.split(".")[1]
        return "mid_attn.norm" if part == "norm" else "mid_attn.attention"
    return root


def learning_rate(recipe: dict, core: str, step: int) -> float:
    warmup = recipe["warmup_steps"] if core == "E" else recipe["warmup"]
    peak = recipe["lr"]
    floor = peak * recipe["min_lr_ratio"] if core == "E" else recipe["min_lr"]
    if step <= warmup:
        return peak * step / warmup
    phase = (step - warmup) / (recipe["updates"] - warmup)
    return floor + .5 * (peak - floor) * (1 + math.cos(math.pi * phase))


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def norm_sq(tensor: torch.Tensor) -> float:
    return float(torch.sum(tensor.square(), dtype=torch.float64))


def save_progress(output: Path, rows: list[dict], inputs: list[dict], modules: list[dict],
                  checkpoints: list[dict], arm_audits: list[dict]) -> None:
    if not rows:
        return
    write_csv(output / "module_dynamics.partial.csv", rows)
    write_csv(output / "inputs.partial.csv", inputs)
    (output / "checkpoint_contents.partial.json").write_text(json.dumps(checkpoints, indent=2) + "\n")
    (output / "module_schema.partial.json").write_text(json.dumps(modules, indent=2) + "\n")
    (output / "progress.json").write_text(json.dumps({"completed_arms": arm_audits,
        "completed_snapshots": len(inputs), "module_rows": len(rows)}, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.threads <= 2:
        raise ValueError("analysis requires one or two CPU threads")
    import resource

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    started, cpu_started = time.perf_counter(), time.process_time()
    rows, inputs, modules, checkpoints, arm_audits = [], [], [], [], []
    for arm in args.arms:
        core = arm[0]
        run = args.runs_root / arm / ("e/ecore" if core == "E" else "p") / arm
        manifest_path = run / "online/manifest.json"
        manifest = json.loads(manifest_path.read_text())
        contract = manifest["contract"]
        names = tuple(contract["parameter_names"])
        if contract["core"] != core or contract["buffer_names"]:
            raise ValueError(f"unexpected model/buffer contract: {arm}")
        recipe_path = run / "recipe.json"
        recipe = json.loads(recipe_path.read_text())
        snapshots = manifest["snapshots"]
        steps = [row["step"] for row in snapshots]
        if steps != list(range(0, recipe["updates"] + 1, 100)):
            raise ValueError(f"noncontiguous 100-update trajectory: {arm}")
        grouped = defaultdict(list)
        for name in names:
            grouped[module_name(name)].append(name)
        module_sizes = {group: sum(math.prod(contract["state_schema"][name][0]) for name in keys)
                        for group, keys in grouped.items()}
        modules.extend({"arm": arm, "core": core, "module": group,
                        "parameter_tensors": len(keys), "parameters": module_sizes[group],
                        "parameter_names": keys} for group, keys in grouped.items())
        history, interval_norms = deque(maxlen=6), defaultdict(lambda: deque(maxlen=5))
        previous_delta = None
        snapshot_payload_keys = set()
        for saved in snapshots:
            step, path = saved["step"], run / saved["path"]
            digest = sha256(path)
            if digest != saved["sha256"] or path.stat().st_size != saved["size"]:
                raise ValueError(f"snapshot SHA/size mismatch: {path}")
            payload = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
            snapshot_payload_keys.update(payload)
            if (payload["step"] != step or payload["weight_type"] != "online"
                    or payload["contract_sha256"] != manifest["contract_sha256"]
                    or tuple(payload["parameter_names"]) != names):
                raise ValueError(f"snapshot identity mismatch: {path}")
            state = payload["ema"]
            if set(state) != set(names):
                raise ValueError(f"non-parameter state entries: {path}")
            for name, value in state.items():
                shape, dtype = contract["state_schema"][name]
                if list(value.shape) != shape or str(value.dtype) != dtype or value.device.type != "cpu":
                    raise ValueError(f"schema/device mismatch: {path} {name}")
                if not bool(torch.isfinite(value).all()):
                    raise ValueError(f"nonfinite parameter: {path} {name}")
            inputs.append({"arm": arm, "core": core, "step": step, "path": str(path),
                           "bytes": saved["size"], "sha256": digest})
            previous = history[-1][1] if history else None
            old500 = history[-5][1] if len(history) >= 5 else None
            delta = {name: state[name] - previous[name] for name in names} if previous is not None else None
            stats = {}
            for group, keys in {"global": names, **grouped}.items():
                weight_sq = sum(norm_sq(state[name]) for name in keys)
                prev_sq = sum(norm_sq(previous[name]) for name in keys) if previous is not None else None
                delta_sq = sum(norm_sq(delta[name]) for name in keys) if delta is not None else None
                delta_norm = math.sqrt(delta_sq) if delta_sq is not None else None
                if delta_norm is not None:
                    interval_norms[group].append(delta_norm)
                prev_delta_sq = sum(norm_sq(previous_delta[name]) for name in keys) if previous_delta is not None else None
                dot = sum(float(torch.sum(delta[name] * previous_delta[name], dtype=torch.float64))
                          for name in keys) if previous_delta is not None else None
                cosine = dot / math.sqrt(delta_sq * prev_delta_sq) if dot is not None and delta_sq * prev_delta_sq > 0 else None
                lr_sum100 = sum(learning_rate(recipe, core, t) for t in range(step-99, step+1)) if step else None
                relative = delta_norm / math.sqrt(prev_sq) if prev_sq else None
                net_sq = sum(norm_sq(state[name] - old500[name]) for name in keys) if old500 is not None else None
                old_sq = sum(norm_sq(old500[name]) for name in keys) if old500 is not None else None
                path_length = sum(interval_norms[group]) if len(interval_norms[group]) == 5 else None
                efficiency = math.sqrt(net_sq) / path_length if net_sq is not None and path_length else None
                if efficiency is not None and not 0 <= efficiency <= 1 + 1e-6:
                    raise ValueError(f"invalid path efficiency: {arm} {step} {group}: {efficiency}")
                relative500 = math.sqrt(net_sq / old_sq) if old_sq else None
                lr_sum500 = sum(learning_rate(recipe, core, t) for t in range(step-499, step+1)) if old500 is not None else None
                stats[group] = {"arm": arm, "core": core, "step": step, "module": group,
                    "parameters": sum(module_sizes.values()) if group == "global" else module_sizes[group],
                    "weight_norm": math.sqrt(weight_sq), "delta100_norm": delta_norm,
                    "relative_drift100": relative, "lr_sum100": lr_sum100,
                    "lr_normalized_drift100": relative / lr_sum100 if relative is not None else None,
                    "adjacent_update_cosine": cosine, "cosine_center_step": step-100 if cosine is not None else None,
                    "cosine_available_at_step": step if cosine is not None else None,
                    "path_efficiency500": efficiency, "net500_norm": math.sqrt(net_sq) if net_sq is not None else None,
                    "path500_length": path_length, "relative_net_drift500": relative500,
                    "lr_sum500": lr_sum500,
                    "lr_normalized_net_drift500": relative500 / lr_sum500 if relative500 is not None else None}
                rows.append(stats[group])
            history.append((step, state))
            previous_delta = delta
            print(json.dumps({"arm": arm, "step": step, "modules": len(grouped),
                              "wall_sec": time.perf_counter()-started}), flush=True)
            del payload
        optimizer_keys = {"opt", "optimizer", "opt_g", "opt_d", "optimizer_g", "optimizer_d"}
        disc_keys = {"disc", "discriminator", "disc_state_dict", "discriminator_state_dict"}
        checkpoints.append({"arm": arm, "kind": "online_trajectory", "files": len(snapshots),
            "payload_keys_union": sorted(snapshot_payload_keys), "optimizer_present": bool(snapshot_payload_keys & optimizer_keys),
            "discriminator_present": bool(snapshot_payload_keys & disc_keys), "buffers": contract["buffer_names"]})
        resume_files = sorted((run / "resume").glob("*.pt"))
        for path in resume_files:
            payload = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
            fields = []
            for key in sorted(optimizer_keys & set(payload)):
                optimizer = payload[key]
                states = optimizer["state"]
                counts = {field: sum(field in value for value in states.values()) for field in ("exp_avg", "exp_avg_sq", "step")}
                fields.append({"key": key, "state_entries": len(states), "field_counts": counts,
                               "param_groups": len(optimizer["param_groups"])})
            checkpoints.append({"arm": arm, "kind": "resume", "path": str(path), "bytes": path.stat().st_size,
                "sha256": sha256(path), "payload_keys": sorted(payload), "optimizer_fields": fields,
                "discriminator_keys": sorted(disc_keys & set(payload))})
            del payload
        arm_audit = {"arm": arm, "core": core, "manifest_path": str(manifest_path),
            "manifest_sha256": sha256(manifest_path), "recipe_path": str(recipe_path), "recipe_sha256": sha256(recipe_path),
            "snapshots": len(steps), "first_step": steps[0], "last_step": steps[-1],
            "parameters": sum(module_sizes.values()), "modules": len(grouped), "buffer_count": len(contract["buffer_names"]),
            "resume_files_found_in_run_resume_dir": len(resume_files)}
        arm_audits.append(arm_audit)
        print(json.dumps({"arm_complete": arm, "snapshot_count": len(inputs),
                          "module_rows": len(rows), "wall_sec": time.perf_counter()-started}), flush=True)
        save_progress(args.output, rows, inputs, modules, checkpoints, arm_audits)
        del state, previous, old500, delta, previous_delta, history
    focus = [row for row in rows if row["core"] == "P" and 2500 <= row["step"] <= 3500]
    windows = []
    for arm in args.arms:
        for module in sorted({row["module"] for row in rows if row["arm"] == arm}):
            series = [row for row in rows if row["arm"] == arm and row["module"] == module]
            for end in (2500, 3000, 3500):
                matched = [row for row in series if end-300 <= row["step"] <= end
                           and row["cosine_center_step"] not in (None, "")]
                endpoint = next((row for row in series if row["step"] == end), None)
                if endpoint is None or endpoint["path_efficiency500"] is None:
                    continue
                cosines = [row["adjacent_update_cosine"] for row in matched]
                if len(cosines) != 5:
                    raise ValueError(f"five fully observed 100-step windows required: {arm} {module} {end}")
                windows.append({**endpoint, "window_start": end-500, "window_end": end,
                    "n_100_intervals": 5, "mean_adjacent_update_cosine": sum(cosines)/len(cosines),
                    "negative_adjacent_update_fraction": sum(value < 0 for value in cosines)/len(cosines),
                    "minimum_adjacent_update_cosine": min(cosines), "maximum_adjacent_update_cosine": max(cosines)})
    write_csv(args.output / "module_dynamics.csv", rows)
    write_csv(args.output / "module_windows500.csv", windows)
    write_csv(args.output / "p_focus2500_3500.csv", focus)
    write_csv(args.output / "inputs.csv", inputs)
    (args.output / "module_schema.json").write_text(json.dumps(modules, indent=2)+"\n")
    (args.output / "checkpoint_contents.json").write_text(json.dumps(checkpoints, indent=2)+"\n")
    summary = {"status": "COMPLETE", "arms": arm_audits, "snapshot_count": len(inputs),
        "module_rows": len(rows), "focus_rows": len(focus), "window_rows": len(windows),
        "threads": args.threads, "cuda_initialized": torch.cuda.is_initialized(),
        "wall_sec": time.perf_counter()-started, "cpu_sec": time.process_time()-cpu_started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "source_path": str(Path(__file__).resolve()), "source_sha256": sha256(Path(__file__).resolve()),
        "formulas": {"adjacent_update_cosine": "cos(delta(t-100,t),delta(t-200,t-100)); centered at t-100, available only at t",
            "path_efficiency500": "||theta_t-theta_(t-500)|| / sum of 5 successive absolute 100-update norm lengths",
            "relative_drift100": "||theta_t-theta_(t-100)|| / ||theta_(t-100)||",
            "lr_normalized_drift100": "relative_drift100 / sum scheduled_lr(t-99..t)"},
        "limits": ["Parameter updates are AdamW-preconditioned optimizer trajectories, not observed historical gradients or loss-gradient conflict.",
            "Forward-centered cosine a_l(t) requires theta_(t+100); path efficiency at3500 diagnoses3000-3500 only after3500.",
            "Module partition is exclusive; global is an aggregate and must not be added to module counts.",
            "No function probe, image generation, scorer, training, or GPU use; parameter motion alone cannot attribute a quality change.",
            "Online checkpoints use key ema for saved online parameter tensors; sparse EMA checkpoints are not analyzed here."]}
    output_files = sorted(path for path in args.output.iterdir() if path.is_file() and path.name != "summary.json")
    summary["outputs"] = [{"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)} for path in output_files]
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps({key: summary[key] for key in ("status", "snapshot_count", "module_rows", "wall_sec", "cpu_sec", "peak_rss_kib", "cuda_initialized")}))


if __name__ == "__main__":
    main()
