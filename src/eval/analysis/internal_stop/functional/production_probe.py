"""CPU-only P-Core condition-response diagnostics on training-valid K8 inputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import torch
import torch.nn.functional as F


ARMS = ("P00_b64_frozen", "P05_pool25_frozen")
STEPS = (2500, 3000, 3500)
TAU = 0.5
DELTA_T = 0.01


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def fixed_panel(root: Path, seed: int, taus: tuple[float, ...] = (TAU,)) -> tuple[dict, list[dict]]:
    from src.model.blocks import project_latent_y16_lcn
    from src.train.core.assets import load_cache

    ccf = load_cache(root / "runs/v18/cache/ccf_pool_cache.pt", mmap=True)
    cnx = load_cache(root / "runs/v32_nodino/cache/cnx_stiefel_cache.pt", mmap=True)
    bank = load_cache(root / "runs/v32_nodino/cache/k8_cnx417_bank.pt", mmap=True)
    cases = []
    indices = []
    use_exemplar = []
    substyles = []
    for style, rows in enumerate(bank["core_idx_per_style"]):
        index = int(rows[(seed + 97 * style) % len(rows)])
        substyle = (seed + 31 * style) % 8
        for exemplar_branch in (True, False):
            indices.append(index)
            use_exemplar.append(exemplar_branch)
            substyles.append(substyle)
            cases.append({"target_style": style, "source_style": style, "source_index": index,
                          "tau": TAU, "condition_kind": "source_exemplar" if exemplar_branch else "target_substyle",
                          "substyle": substyle})

    index = torch.tensor(indices, dtype=torch.long)
    style_ids = torch.arange(5).repeat_interleave(2)
    if not torch.equal(ccf["train"]["sid"][index].long(), style_ids):
        raise ValueError("selected latent rows are not aligned to their target style IDs")
    z1 = ccf["train"]["z"][index].float()
    y16 = project_latent_y16_lcn(z1, ccf["luma_proj"]["w"], ccf["luma_proj"]["b"])
    q32 = cnx["train"]["q32"][index].float()
    exemplar = bank["norm_417_all"][index].float()
    target = style_ids
    substyle = torch.tensor(substyles, dtype=torch.long)
    sub = bank["sub_raw417"][target, substyle].float()
    u_style = torch.stack([exemplar[i] if use_exemplar[i] else sub[i] for i in range(10)])
    noise_base = torch.randn((5, *z1.shape[1:]), generator=torch.Generator().manual_seed(seed + 1))
    noise = noise_base.repeat_interleave(2, dim=0)
    tau = torch.full((10,), TAU, dtype=torch.float32)
    z_tau = ((1 - TAU) * noise + TAU * z1).contiguous(memory_format=torch.channels_last)
    tensors = {"z1": z1, "noise": noise, "z_tau": z_tau, "y16": y16,
               "q32": q32, "u_style": u_style, "tau": tau}
    if taus != (TAU,):
        tensors = {key: value.repeat_interleave(len(taus), dim=0) for key, value in tensors.items()}
        cases = [{**case, "tau": value} for case in cases for value in taus]
        tensors["tau"] = torch.tensor([case["tau"] for case in cases], dtype=torch.float32)
        mix = tensors["tau"][:, None, None, None]
        tensors["z_tau"] = ((1 - mix) * tensors["noise"] + mix * tensors["z1"]).contiguous(
            memory_format=torch.channels_last)
    if any(tensor.device.type != "cpu" or not bool(torch.isfinite(tensor).all()) for tensor in tensors.values()):
        raise ValueError("functional probe panel must contain finite CPU tensors")
    return tensors, cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--budget-sec", type=float, default=240)
    parser.add_argument("--taus", type=float, nargs="+", default=[TAU])
    parser.add_argument("--exclude-candidates", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    root, candidate_root, out = args.code_root.resolve(), args.candidate_root.resolve(), args.output.resolve()
    sys.path.insert(0, str(root))
    out.mkdir(parents=True, exist_ok=False)
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    if len(set(args.taus)) != len(args.taus) or any(not 0 < value < 1 - DELTA_T for value in args.taus):
        raise ValueError("probe tau values must be unique and remain inside (0, 1-delta_t)")
    tensors, cases = fixed_panel(root, args.seed, tuple(args.taus))
    tensor_hashes = {key: hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()
                     for key, value in tensors.items()}
    write_json(out / "panel.json", {"schema": "training_valid_k8_paired_v2", "seed": args.seed,
                                     "cases": cases, "tensor_sha256": tensor_hashes,
                                     "contract": "one source row per target class; the exact same source, noise, tau, Q32 and Y16 are paired with both legal K8 vectors: its source exemplar and a fixed target substyle; no convex interpolation",
                                     "limits": ["one fixed training-domain source per style, two legal K8 branches per source and requested tau; not a held-out quality set",
                                                "balanced branch panel is not the production 75/25 frequency and does not reproduce its sampling variance",
                                                "no Pool-C, E draft, A3, decoder, images, or external quality labels"]})

    candidate_manifest_path = candidate_root / "candidate_manifest.json"
    candidate_manifest = json.loads(candidate_manifest_path.read_text(encoding="utf-8-sig"))
    if candidate_manifest["quality_status"] != "UNEVALUATED" or candidate_manifest["candidate_count"] != 7:
        raise ValueError("expected the seven unscored P05 candidates")
    states = []
    for arm in ARMS:
        run = root / "runs/tuning_24h_seed42" / arm / "p" / arm
        manifest = json.loads((run / "online/manifest.json").read_text(encoding="utf-8-sig"))
        for step in STEPS:
            item = next(row for row in manifest["snapshots"] if int(row["step"]) == step)
            states.append({"candidate_id": f"{arm}_online_{step}", "path": run / item["path"],
                           "bytes": item["size"], "sha256": item["sha256"], "step": step,
                           "weight_type": "online", "quality_status": "previously_scored_original",
                           "contract_sha256": manifest["contract_sha256"], "source_arm": arm})
    for row in ([] if args.exclude_candidates else candidate_manifest["candidates"]):
        path = candidate_root / f"{row['candidate_id']}.pt"
        states.append({"candidate_id": row["candidate_id"], "path": path, "bytes": row["bytes"],
                       "sha256": row["sha256"], "step": None,
                       "weight_type": "derived_candidate_unevaluated", "quality_status": "UNEVALUATED",
                       "contract_sha256": candidate_manifest["source_contract_sha256"], "source_arm": "P05_pool25_frozen"})
    for state in states:
        if state["path"].stat().st_size != state["bytes"] or sha256(state["path"]) != state["sha256"]:
            raise ValueError(f"checkpoint identity mismatch: {state['candidate_id']}")

    baseline = torch.load(states[0]["path"], map_location="cpu", mmap=True, weights_only=False)
    cfg = baseline["cfg"]
    from src.model.p_core import PCoreSLFUNet

    model = PCoreSLFUNet(base_dim=int(cfg["base_dim"]), u_dim=int(cfg["u_dim"]),
                         cond_dim=int(cfg["cond_dim"]), use_gamma=True, normalize_u=True,
                         y16_input=True, q32_input=True, source32_adapter=False, source32_input=True)
    model.eval().requires_grad_(False)
    names = tuple(baseline["parameter_names"])
    model.load_state_dict(baseline["ema"], strict=True)
    del baseline
    target = torch.tensor([row["target_style"] for row in cases], dtype=torch.long)
    count = len(cases)

    @torch.inference_mode()
    def measure(payload: dict, state: dict) -> tuple[list[dict], list[dict]]:
        if tuple(payload["parameter_names"]) != names or set(payload["ema"]) != set(names):
            raise ValueError(f"model state schema differs: {state['candidate_id']}")
        model.load_state_dict(payload["ema"], strict=True)

        def run(*, q: bool = True, y: bool = True, drop_style: bool = False,
                z: torch.Tensor = tensors["z_tau"], tau: torch.Tensor = tensors["tau"]) -> torch.Tensor:
            model.q32_input, model.y16_input = q, y
            return model(z, tensors["y16"], tensors["q32"], target, tensors["u_style"], tau,
                         drop_style=torch.full((count,), drop_style, dtype=torch.bool),
                         drop_content=torch.zeros(count, dtype=torch.bool), layout_scale=torch.ones(count),
                         gamma=torch.ones(count)).float()

        full = run()
        branches = {"null_style": run(drop_style=True), "q32_off": run(q=False), "y16_off": run(y=False)}
        later_tau = tensors["tau"] + DELTA_T
        later = run(z=(tensors["z_tau"] + DELTA_T * full).contiguous(memory_format=torch.channels_last),
                    tau=later_tau)
        denominator = full.flatten(1).norm(dim=1).clamp_min(1e-12)
        responses = []
        for branch, output in branches.items():
            delta = (full - output).flatten(1).norm(dim=1)
            cosine = F.cosine_similarity(full.flatten(1), output.flatten(1), dim=1)
            for i, case in enumerate(cases):
                responses.append({"candidate_id": state["candidate_id"], "source_arm": state["source_arm"],
                                  "step": state["step"], "quality_status": state["quality_status"],
                                  **case, "branch": branch, "full_velocity_norm": float(denominator[i]),
                                  "delta_norm": float(delta[i]), "response_ratio": float(delta[i] / denominator[i]),
                                  "cosine": float(cosine[i])})
        flow = (full - later).flatten(1).norm(dim=1) / denominator
        flows = [{"candidate_id": state["candidate_id"], "source_arm": state["source_arm"],
                  "step": state["step"], "quality_status": state["quality_status"], **case,
                  "delta_t": DELTA_T, "relative_velocity_change": float(flow[i])}
                 for i, case in enumerate(cases)]
        return responses, flows

    probe_start = time.perf_counter()
    pilot_payload = torch.load(states[0]["path"], map_location="cpu", mmap=True, weights_only=False)
    if (pilot_payload["weight_type"] != states[0]["weight_type"] or pilot_payload["step"] != states[0]["step"]
            or pilot_payload["contract_sha256"] != states[0]["contract_sha256"]):
        raise ValueError("pilot checkpoint wrapper differs from online manifest")
    pilot_rows, pilot_flow = measure(pilot_payload, states[0])
    pilot_sec = time.perf_counter() - probe_start
    estimated_sec = pilot_sec * len(states) + time.perf_counter() - wall_start
    write_json(out / "preflight.json", {"states": len(states), "pilot_state_sec": pilot_sec,
                                         "estimated_total_sec": estimated_sec, "budget_sec": args.budget_sec,
                                         "decision": "continue" if estimated_sec <= args.budget_sec else "stop"})
    if estimated_sec > args.budget_sec:
        write_json(out / "summary.json", {"status": "PREFLIGHT_ONLY", "cuda_initialized": torch.cuda.is_initialized(),
                                           "estimated_total_sec": estimated_sec})
        return
    response_rows, flow_rows = list(pilot_rows), list(pilot_flow)
    records = [{key: value for key, value in state.items() if key != "path"} | {"path": str(state["path"])}
               for state in states]
    for state in states[1:]:
        payload = torch.load(state["path"], map_location="cpu", mmap=True, weights_only=False)
        if payload["weight_type"] != state["weight_type"] or payload["step"] != state["step"]:
            raise ValueError(f"checkpoint wrapper differs: {state['candidate_id']}")
        if payload["contract_sha256"] != state["contract_sha256"]:
            raise ValueError(f"checkpoint contract differs: {state['candidate_id']}")
        rows, flows = measure(payload, state)
        response_rows.extend(rows)
        flow_rows.extend(flows)
        del payload
        if time.perf_counter() - wall_start > args.budget_sec:
            break
    write_csv(out / "responses.csv", response_rows)
    write_csv(out / "flow.csv", flow_rows)
    modules = [name for name, module in sys.modules.items() if name.startswith(("src.model", "src.utils.structure"))
               and getattr(module, "__file__", None)]
    source_records = []
    source_root = out / "source_snapshot"
    for name in modules:
        source = Path(sys.modules[name].__file__).resolve()
        relative = source.relative_to(root)
        target_path = source_root / relative
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target_path)
        source_records.append({"module": name, "relative_path": relative.as_posix(), "bytes": source.stat().st_size,
                              "sha256": sha256(source)})
    shutil.copy2(Path(__file__), source_root / "production_probe.py")
    source_records.append({"module": "internal_stop.production_probe", "relative_path": "production_probe.py",
                           "bytes": Path(__file__).stat().st_size, "sha256": sha256(Path(__file__))})
    write_json(out / "source_manifest.json", {"code_root": str(root), "files": source_records})
    cache_paths = ("runs/v18/cache/ccf_pool_cache.pt", "runs/v32_nodino/cache/cnx_stiefel_cache.pt",
                   "runs/v32_nodino/cache/k8_cnx417_bank.pt")
    write_json(out / "cache_manifest.json", [{"relative_path": path, "bytes": (root/path).stat().st_size,
                                              "sha256": sha256(root/path)} for path in cache_paths])
    torch.save(tensors, out / "panel.pt")
    import resource

    rows_per_state = len(cases) * 3
    write_json(out / "summary.json", {"status": "COMPLETE" if len(response_rows) == len(states)*rows_per_state else "PARTIAL_BUDGET",
                                       "states_expected": len(states), "states_completed": len(response_rows)//rows_per_state,
                                       "response_rows": len(response_rows), "flow_rows": len(flow_rows),
                                       "wall_sec": time.perf_counter()-wall_start,
                                       "cpu_sec": time.process_time()-cpu_start,
                                       "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                       "cuda_initialized": torch.cuda.is_initialized(), "threads": 2,
                                       "checkpoints": records, "panel_sha256": tensor_hashes})


if __name__ == "__main__":
    main()
