"""CPU-only schema and parameter summary for unique scored single-arm checkpoints."""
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


def state_key(payload: dict) -> str:
    for key in ("ema", "model", "state_dict", "model_state_dict"):
        if key in payload and isinstance(payload[key], dict):
            return key
    raise ValueError(f"no recognized model state in checkpoint keys={list(payload)}")


def family(name: str) -> str:
    if name.startswith(("out.", "out_conv.", "out_norm.")):
        return "output"
    if name.startswith(("stats.", "cond.", "cond_mlp.", "dino_proj.", "q_proj.")) or ".film" in name or ".spade." in name:
        return "conditioning"
    return "backbone"


def csv_write(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.threads <= 2:
        raise ValueError("analysis is limited to one or two CPU threads")
    import resource

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    with args.metrics.open(newline="", encoding="utf-8-sig") as stream:
        all_rows = list(csv.DictReader(stream))
    rows = [row for row in all_rows if row["group"] == "single_arm"]
    paths: dict[str, list[dict]] = {}
    for row in rows:
        paths.setdefault(row["ckpt_path"], []).append(row)
    summaries, contracts = [], {}
    started, cpu_started = time.perf_counter(), time.process_time()
    for index, (relative, score_rows) in enumerate(sorted(paths.items()), 1):
        path = (args.code_root / relative).resolve()
        if not path.is_relative_to(args.code_root.resolve()):
            raise ValueError(f"checkpoint path escaped code root: {relative}")
        checkpoint_hash, size = sha256(path), path.stat().st_size
        payload = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        key = state_key(payload)
        state = payload[key]
        if not state or not all(isinstance(value, torch.Tensor) for value in state.values()):
            raise TypeError(f"model state is not a nonempty tensor map: {relative} key={key}")
        file_rows = score_rows
        arms = {row["arm_or_pair"] for row in file_rows}
        steps = {int(row["step"]) for row in file_rows}
        types = {row["weight_type"] for row in file_rows}
        if len(arms) != 1 or len(steps) != 1 or len(types) != 1:
            raise ValueError(f"checkpoint path aliases inconsistent identities: {relative}")
        arm, step, weight_type = next(iter(arms)), next(iter(steps)), next(iter(types))
        payload_step = payload.get("step")
        payload_type = payload.get("weight_type")
        if payload_step is not None and int(payload_step) != step:
            raise ValueError(f"checkpoint step metadata mismatch: {relative}")
        if payload_type is not None and payload_type != weight_type:
            raise ValueError(f"checkpoint weight type mismatch: {relative}: {payload_type} != {weight_type}")
        norms = {name: {"sq": 0., "n": 0} for name in ("global", "conditioning", "backbone", "output")}
        schema = []
        for name, value in state.items():
            if value.device.type != "cpu" or not bool(torch.isfinite(value).all()):
                raise ValueError(f"non-CPU or nonfinite tensor: {relative} {name}")
            item = {"name": name, "shape": list(value.shape), "dtype": str(value.dtype)}
            schema.append(item)
            amount = float(torch.sum(value.double().square()))
            for group in ("global", family(name)):
                norms[group]["sq"] += amount
                norms[group]["n"] += value.numel()
        schema_hash = hashlib.sha256(json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        init_sha = payload.get("init_sha256")
        recipe_hash = hashlib.sha256(json.dumps(payload.get("recipe", {}), sort_keys=True, default=str).encode()).hexdigest()
        contract_hash = payload.get("contract_sha256")
        contracts[relative] = {"arm": arm, "step": step, "weight_type": weight_type, "schema_hash": schema_hash,
                               "schema": schema, "init_sha256": init_sha, "recipe_hash": recipe_hash,
                               "contract_sha256": contract_hash, "state_key": key}
        score_bss = [float(row["all750_bss"]) for row in file_rows]
        summaries.append({"arm": arm, "component": arm[0], "step": step, "weight_type": weight_type,
                          "checkpoint_path": relative, "checkpoint_sha256": checkpoint_hash,
                          "checkpoint_bytes": size, "state_key": key, "state_tensor_count": len(state),
                          "parameter_elements": norms["global"]["n"], "schema_sha256": schema_hash,
                          "init_sha256": init_sha, "recipe_payload_sha256": recipe_hash,
                          "contract_sha256": contract_hash,
                          "unique_knob_count": len({row["knob"] for row in file_rows}),
                          "score_row_count": len(file_rows), "all750_bss_mean_over_knobs": sum(score_bss)/len(score_bss),
                          "all750_bss_min_over_knobs": min(score_bss), "all750_bss_max_over_knobs": max(score_bss),
                          **{f"{group}_parameter_norm": math.sqrt(value["sq"])
                             for group, value in norms.items()},
                          **{f"{group}_parameter_elements": value["n"]
                             for group, value in norms.items()}})
        del payload, state
        print(json.dumps({"index": index, "total": len(paths), "arm": arm, "step": step,
                          "weight_type": weight_type, "checkpoint_bytes": size}), flush=True)
    pairs = []
    for online_path, online in contracts.items():
        if online["weight_type"] != "online":
            continue
        matches = [(path, meta) for path, meta in contracts.items()
                   if meta["arm"] == online["arm"] and meta["step"] == online["step"]
                   and meta["weight_type"] == "posthoc_snapshot_ema"]
        for ema_path, ema in matches:
            if ema["schema_hash"] != online["schema_hash"] or ema["init_sha256"] != online["init_sha256"]:
                continue
            online_file = torch.load((args.code_root / online_path), map_location="cpu", mmap=True, weights_only=False)
            ema_file = torch.load((args.code_root / ema_path), map_location="cpu", mmap=True, weights_only=False)
            a, b = online_file[state_key(online_file)], ema_file[state_key(ema_file)]
            diff_sq = {group: 0. for group in ("global", "conditioning", "backbone", "output")}
            dot = {group: 0. for group in diff_sq}
            on_sq = {group: 0. for group in diff_sq}
            ema_sq = {group: 0. for group in diff_sq}
            for name in a:
                av, bv = a[name].double(), b[name].double()
                group = family(name)
                diff_sq["global"] += float((av-bv).square().sum())
                dot["global"] += float((av*bv).sum())
                on_sq["global"] += float(av.square().sum())
                ema_sq["global"] += float(bv.square().sum())
                for target in (group,):
                    diff_sq[target] += float((av-bv).square().sum())
                    dot[target] += float((av*bv).sum())
                    on_sq[target] += float(av.square().sum())
                    ema_sq[target] += float(bv.square().sum())
            pairs.append({"arm": online["arm"], "component": online["arm"][0], "step": online["step"],
                          "online_path": online_path, "ema_path": ema_path,
                          "beta": ema_file.get("beta"), "exact_per_update_ema": ema_file.get("exact_per_update_ema"),
                          "online_init_sha256": online["init_sha256"], "ema_init_sha256": ema["init_sha256"],
                          **{f"{g}_relative_gap": math.sqrt(diff_sq[g]/on_sq[g]) if on_sq[g] else None
                             for g in diff_sq},
                          **{f"{g}_cosine": dot[g]/math.sqrt(on_sq[g]*ema_sq[g]) if on_sq[g] and ema_sq[g] else None
                             for g in diff_sq}})
            del online_file, ema_file
    csv_write(args.output / "single_arm_checkpoint_probe.csv", summaries)
    csv_write(args.output / "single_arm_ema_pairs.csv", pairs)
    audit = {"status": "COMPLETE", "input_csv": str(args.metrics), "input_sha256": sha256(args.metrics),
             "input_rows_all_groups": len(all_rows), "single_arm_rows": len(rows),
             "single_arm_count": len({row["arm_or_pair"] for row in rows}), "unique_weight_files": len(paths),
             "files_by_component": {component: sum(row["component"] == component for row in summaries)
                                    for component in ("E", "P")},
             "files_by_weight_type": {weight: sum(row["weight_type"] == weight for row in summaries)
                                      for weight in sorted({row["weight_type"] for row in summaries})},
             "exact_online_ema_pairs": len(pairs), "wall_sec": time.perf_counter()-started,
             "cpu_sec": time.process_time()-cpu_started,
             "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"], "cuda_initialized": torch.cuda.is_initialized(),
             "threads": args.threads,
             "limits": ["Only unique single_arm checkpoint files are loaded; knob rows are aggregated and never treated as independent weights.",
                        "Joint/fine_sweep excluded because checkpoint path names shared P weights while E varies.",
                        "Parameter norms are descriptive and confounded across initialization, training recipe, architecture, and step.",
                        "EMA-online comparisons require same arm, step, init hash, and tensor schema.",
                        "Only model parameter/state tensors are summarized; optimizer/RNG histories and all750 quality are not re-evaluated."]}
    (args.output / "single_arm_checkpoint_probe_audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    print(json.dumps({key: audit[key] for key in ("status", "single_arm_rows", "single_arm_count", "unique_weight_files",
                                                  "exact_online_ema_pairs", "wall_sec", "peak_rss_kib", "cuda_initialized")}))


if __name__ == "__main__":
    main()
