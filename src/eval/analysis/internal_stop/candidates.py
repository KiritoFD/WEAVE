"""Build a small, unscored P05 weight-candidate set using CPU-only tensors.

The script reads existing online checkpoint snapshots and writes separate model
weight candidates; it never runs a forward pass or changes a source checkpoint.
"""
from __future__ import annotations

import argparse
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


ARM = "P05_pool25_frozen"
WINDOWS = {"swa_2800_3200": (2800, 3200), "swa_3000_3500": (3000, 3500)}
ROLLBACKS = {
    "rollback_cond_mlp": lambda name: name.startswith("cond_mlp."),
    "rollback_dino_proj": lambda name: name.startswith("dino_proj."),
    "rollback_mid_film": lambda name: name.startswith(("mid1.film.", "mid2.film.")),
    "rollback_mid_spade": lambda name: name.startswith(("mid1.spade.", "mid2.spade.")),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_snapshot(run: Path, row: dict, contract: dict, names: tuple[str, ...]) -> dict:
    path = run / row["path"]
    if path.stat().st_size != row["size"] or sha256(path) != row["sha256"]:
        raise ValueError(f"manifest size/SHA mismatch: {path}")
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if (payload["step"] != row["step"] or payload["weight_type"] != "online"
            or payload["contract_sha256"] != contract["contract_sha256"]
            or tuple(payload["parameter_names"]) != names):
        raise ValueError(f"checkpoint identity mismatch: {path}")
    state = payload["ema"]
    if set(state) != set(names) or payload["buffer_names"]:
        raise ValueError(f"unexpected model-state contract: {path}")
    for name in names:
        tensor = state[name]
        shape, dtype = contract["contract"]["state_schema"][name]
        if (tensor.device.type != "cpu" or list(tensor.shape) != shape or str(tensor.dtype) != dtype
                or tensor.dtype != torch.float32 or not bool(torch.isfinite(tensor).all())):
            raise ValueError(f"invalid P05 tensor {name} at {path}")
    return payload


def accumulator(states: list[dict[str, torch.Tensor]], names: tuple[str, ...]) -> dict[str, torch.Tensor]:
    if not states:
        raise ValueError("SWA window cannot be empty")
    result = {name: states[0][name].clone() for name in names}
    for state in states[1:]:
        for name in names:
            if state[name].shape != result[name].shape or state[name].dtype != result[name].dtype:
                raise ValueError(f"SWA schema mismatch: {name}")
            result[name].add_(state[name])
    scale = 1.0 / len(states)
    for value in result.values():
        value.mul_(scale)
    return result


def compare_groups(state: dict[str, torch.Tensor], reference: dict[str, torch.Tensor], names: tuple[str, ...]) -> dict:
    groups = {"global": [], "cond_mlp": [], "dino_proj": [], "mid_film": [], "mid_spade": [],
              "mid_core": [], "encoder_decoder": [], "output": []}
    for name in names:
        if name.startswith("cond_mlp."):
            group = "cond_mlp"
        elif name.startswith("dino_proj."):
            group = "dino_proj"
        elif name.startswith(("mid1.film.", "mid2.film.")):
            group = "mid_film"
        elif name.startswith(("mid1.spade.", "mid2.spade.")):
            group = "mid_spade"
        elif name.startswith(("mid1.", "mid2.", "mid_attn.")):
            group = "mid_core"
        elif name.startswith(("out_conv.", "out_norm.")):
            group = "output"
        else:
            group = "encoder_decoder"
        delta = state[name].double() - reference[name].double()
        sq = float(delta.square().sum())
        ref_sq = float(reference[name].double().square().sum())
        for key in ("global", group):
            groups[key].append((sq, ref_sq, delta.numel()))
    output = {}
    for group, values in groups.items():
        delta_sq = sum(row[0] for row in values)
        reference_sq = sum(row[1] for row in values)
        output[group] = {"tensor_count": len(values), "parameter_count": sum(row[2] for row in values),
                         "relative_l2_from_3500": math.sqrt(delta_sq / reference_sq) if reference_sq else 0.0}
    return output


def make_candidate(name: str, template: dict, state: dict[str, torch.Tensor], *, method: str,
                   inputs: list[dict], steps: list[int], names: tuple[str, ...],
                   selected_keys: list[str], output: Path) -> dict:
    if set(state) != set(names):
        raise ValueError(f"candidate state keys changed: {name}")
    for key in names:
        tensor = state[key]
        if tensor.shape != template["ema"][key].shape or tensor.dtype != torch.float32 or not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"candidate tensor invalid: {name}/{key}")
    payload = {key: value for key, value in template.items()}
    payload["ema"] = state
    payload["weight_type"] = "derived_candidate_unevaluated"
    payload["step"] = None
    payload["candidate_metadata"] = {"candidate_id": name, "method": method, "steps": steps,
                                      "quality_status": "UNEVALUATED", "selected_parameter_names": selected_keys,
                                      "source_arm": ARM, "source_weight_type": "online"}
    destination = output / f"{name}.pt"
    temporary = destination.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    verify = torch.load(temporary, map_location="cpu", mmap=True, weights_only=False)
    if (verify["candidate_metadata"]["quality_status"] != "UNEVALUATED"
            or verify["weight_type"] != "derived_candidate_unevaluated" or verify["step"] is not None
            or set(verify["ema"]) != set(names)):
        raise ValueError(f"candidate save verification failed: {name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary.replace(destination)
    used_inputs = [row for row in inputs if row["step"] in steps]
    record = {"candidate_id": name, "path": str(destination), "bytes": destination.stat().st_size,
              "sha256": sha256(destination), "quality_status": "UNEVALUATED", "method": method,
              "steps": steps, "source_inputs": used_inputs, "source_contract_sha256": template["contract_sha256"],
              "init_sha256": template["init_sha256"], "selected_parameter_count": sum(state[k].numel() for k in selected_keys),
              "parameter_count": sum(state[k].numel() for k in names),
              "distance_from_step3500": compare_groups(state, template["ema"], names),
              "notes": "No model forward, image generation, All750 scoring, or quality inference was run."}
    del verify, payload
    return record


def candidate_states(snapshots: dict[int, dict], names: tuple[str, ...]) -> list[tuple[str, dict, str, list[int], list[str]]]:
    state3000 = snapshots[3000]["ema"]
    state3500 = snapshots[3500]["ema"]
    candidates = []
    for name, (start, stop) in WINDOWS.items():
        steps = list(range(start, stop + 1, 100))
        states = [snapshots[step]["ema"] for step in steps]
        candidates.append((name, accumulator(states, names), "uniform SWA mean across same-trajectory online snapshots",
                           steps, list(names)))
    for candidate_name, selector in ROLLBACKS.items():
        selected = [name for name in names if selector(name)]
        if not selected:
            raise ValueError(f"rollback module selection is empty: {candidate_name}")
        state = {name: (state3000[name].clone() if name in selected else state3500[name].clone()) for name in names}
        candidates.append((candidate_name, state, "step3500 base with selected named module restored from step3000",
                           [3000, 3500], selected))
    midpoint = {name: .5 * state3000[name] + .5 * state3500[name] for name in names}
    candidates.append(("interp_3000_3500_alpha050", midpoint, "0.5 linear interpolation of same-trajectory online states",
                       [3000, 3500], list(names)))
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.threads <= 2:
        raise ValueError("candidate construction is limited to one or two CPU threads")
    import resource

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    arm_run = args.runs_root / ARM
    run = arm_run / "p" / ARM
    manifest_path = run / "online" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    contract = manifest["contract"]
    names = tuple(contract["parameter_names"])
    rows = {int(row["step"]): row for row in manifest["snapshots"]}
    candidate_steps = sorted({step for step in range(2800, 3201, 100)} | {step for step in range(3000, 3501, 100)})
    if not {2800, 3000, 3200, 3500}.issubset(rows) or not all(rows[step]["step"] == step for step in candidate_steps):
        raise ValueError("P05 online manifest lacks a required candidate checkpoint")
    started = time.perf_counter()
    loaded = {}
    source_files = []
    for step in candidate_steps:
        row = rows[step]
        payload = load_snapshot(run, row, manifest, names)
        loaded[step] = payload
        source_files.append({"step": step, "path": str(run / row["path"]), "bytes": row["size"],
                             "sha256": row["sha256"]})
        print(f"verified source snapshot step={step}", flush=True)
    if manifest["contract_sha256"] != loaded[3500]["contract_sha256"]:
        raise ValueError("source checkpoint contracts differ")
    candidates = candidate_states(loaded, names)
    init_sha256 = loaded[3500]["init_sha256"]
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for name, state, method, steps, selected in candidates:
        template = loaded[steps[-1]]
        records.append(make_candidate(name, template, state, method=method, inputs=source_files,
                                      steps=steps, names=names, selected_keys=selected,
                                      output=args.output))
        print(f"saved candidate {name}", flush=True)
        del state
    loaded.clear()
    manifest_out = {"schema": "p05_same_trajectory_cpu_candidates_v1", "arm": ARM,
                    "source_contract_sha256": manifest["contract_sha256"], "init_sha256": init_sha256,
                    "source_manifest": str(manifest_path), "source_manifest_sha256": sha256(manifest_path),
                    "source_files": source_files, "module_contract": {name: shape for name, shape in
                        [(group, [key for key in names if selector(key)]) for group, selector in ROLLBACKS.items()]},
                    "cpu_only": True, "cuda_initialized": torch.cuda.is_initialized(), "threads": args.threads,
                    "wall_seconds": time.perf_counter() - started,
                    "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "quality_status": "UNEVALUATED", "candidate_count": len(records), "candidates": records,
                    "limitations": ["Same P05 trajectory only; no cross-arm averaging.",
                                    "Candidate construction is parameter-space interpolation, not evidence of functional improvement.",
                                    "Optimizer and RNG state are not preserved for resumed training.",
                                    "No model forward, training, image generation, GPU kernel, or All750 evaluation was run."]}
    (args.output / "candidate_manifest.json").write_text(json.dumps(manifest_out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE_UNEVALUATED", "candidates": len(records),
                      "wall_seconds": manifest_out["wall_seconds"], "cuda_initialized": manifest_out["cuda_initialized"],
                      "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
