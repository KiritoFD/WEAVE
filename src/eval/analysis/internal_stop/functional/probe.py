"""Superseded synthetic vector-blend P-Core probe; retained for its historical output only.

Its 75/25 condition was a convex vector blend, not the production Bernoulli K8
choice. Do not run it or interpret its outputs as production-condition results.
Use production_probe.py for training-valid target-style conditions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import torch


ARMS = ("P05_pool25_frozen",)
STEPS = (3000, 3500)
TAUS = (.2, .5, .8)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def make_panel(code_root: Path, seed: int) -> dict:
    from src.model.blocks import project_latent_y16_lcn
    from src.train.core.assets import load_cache

    v18 = load_cache(code_root / "runs/v18/cache/ccf_pool_cache.pt", mmap=True)
    layout = load_cache(code_root / "runs/v32_nodino/cache/cnx_stiefel_cache.pt", mmap=True)
    bank = load_cache(code_root / "runs/v32_nodino/cache/k8_cnx417_bank.pt", mmap=True)
    pool_c = torch.load(code_root / "runs/v28_unified/pools/pool_C.pt", map_location="cpu", mmap=True,
                        weights_only=False)
    train = v18["train"]
    # Keep each source latent, target condition, and seed noise fixed across tau.
    self_cases = [(target, 0) for target in range(5)]
    tid_rows = []
    for target, replicate in self_cases:
        source_style = (target + replicate + 1) % 5
        core = bank["core_idx_per_style"][source_style]
        source_index = int(core[replicate * 23 + target * 7])
        for tau in TAUS:
            tid_rows.append({"target_style": target, "source_style": source_style,
                             "source_index": source_index, "tau": tau, "substyle": replicate % 2,
                             "kind": "self_core_train", "is_pool_c": False,
                             "condition_index": source_index,
                             "condition_kind": "production_75_25_k8_fixed_draw",
                             "condition_replicate": replicate})
    pstyle = pool_c["tid"].long()
    # Pool C contains target styles 0 and 4 only; pair one source per class across tau.
    for target in (0, 4):
        pids = (pstyle == target).nonzero().flatten()
        pid = int(pids[37])
        ridx = int(pool_c["real_idx"][pid])
        for tau in TAUS:
            tid_rows.append({"target_style": target, "source_style": -1, "source_index": ridx,
                             "pool_c_index": pid, "tau": tau, "substyle": -1, "kind": "pool_c_train",
                             "is_pool_c": True, "condition_index": ridx,
                             "condition_kind": "pool_c_real_source_feature", "condition_replicate": 0})
    counts = {style: sum(not row["is_pool_c"] and row["target_style"] == style for row in tid_rows)
              for style in range(5)}
    pool_counts = {style: sum(row["is_pool_c"] and row["target_style"] == style for row in tid_rows)
                   for style in range(5)}
    if counts != {style: 3 for style in range(5)} or pool_counts != {0: 3, 1: 0, 2: 0, 3: 0, 4: 3} or len(tid_rows) != 21:
        raise ValueError(f"unexpected functional panel coverage: self={counts}, pool_c={pool_counts}, n={len(tid_rows)}")
    index = torch.tensor([row["source_index"] for row in tid_rows], dtype=torch.long)
    pool_c_mask = torch.tensor([row["is_pool_c"] for row in tid_rows], dtype=torch.bool)
    z1 = train["z"][index].float()
    w_luma, b_luma = v18["luma_proj"]["w"], v18["luma_proj"]["b"]
    y16 = project_latent_y16_lcn(z1, w_luma, b_luma)
    q32 = layout["train"]["q32"][index].float()
    u_style = torch.stack([
        .75 * bank["norm_417_all"][row["condition_index"]].float()
        + .25 * bank["sub_raw417"][row["target_style"], row["substyle"]].float()
        if row["condition_kind"] == "production_75_25_k8_fixed_draw"
        else bank["norm_417_all"][row["condition_index"]].float()
        for row in tid_rows
    ])
    pool_rows = pool_c_mask.nonzero().flatten()
    pool_ids = torch.tensor([row["pool_c_index"] for row in tid_rows if row["is_pool_c"]], dtype=torch.long)
    z1[pool_rows] = pool_c["z_real"][pool_ids].float()
    y16[pool_rows] = project_latent_y16_lcn(z1[pool_rows], w_luma, b_luma)
    q32[pool_rows] = pool_c["q_32"][pool_ids].float()
    z1 = z1.contiguous(memory_format=torch.channels_last)
    tau = torch.tensor([row["tau"] for row in tid_rows], dtype=torch.float32)
    noise = torch.randn(z1.shape, generator=torch.Generator().manual_seed(seed))
    # Reuse each source-index noise across its three tau observations.
    for i in range(0, len(tid_rows), 3):
        noise[i+1:i+3] = noise[i:i+1].expand(2, -1, -1, -1)
    z_tau = ((1 - tau[:, None, None, None]) * noise + tau[:, None, None, None] * z1).contiguous(memory_format=torch.channels_last)
    return {"meta": tid_rows, "z1": z1, "noise": noise, "z_tau": z_tau, "y16": y16,
            "q32": q32, "u_style": u_style, "tau": tau,
            "cache_sha256": {"ccf_pool": sha256(code_root / "runs/v18/cache/ccf_pool_cache.pt"),
                             "cnx_stiefel": sha256(code_root / "runs/v32_nodino/cache/cnx_stiefel_cache.pt"),
                             "k8_bank": sha256(code_root / "runs/v32_nodino/cache/k8_cnx417_bank.pt"),
                             "pool_c": sha256(code_root / "runs/v28_unified/pools/pool_C.pt")}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--forward-budget-sec", type=float, default=180)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(args.code_root))
    from src.model.p_core import PCoreSLFUNet

    root = args.code_root.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    started, cpu_started = time.perf_counter(), time.process_time()
    progress = out / "progress.jsonl"

    def event(stage, **items):
        record = {"stage": stage, "wall_sec": time.perf_counter() - started, **items}
        with progress.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    event("PANEL_BUILD_START", cuda_initialized=torch.cuda.is_initialized())
    panel = make_panel(root, args.seed)
    records = panel.pop("meta")
    tensors = {key: value for key, value in panel.items() if torch.is_tensor(value)}
    write_json(out / "panel.json", {"schema": "training_domain_p_response_v1", "seed": args.seed,
                                    "records": records, "tensor_hashes": {key: hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()
                                                                             for key, value in tensors.items()},
                                    "cache_sha256": panel["cache_sha256"],
                                    "limits": ["training-domain only; no test750 features or labels",
                                               "self samples repeat the identical source and epsilon across tau strata",
                                               "SUPERSEDED: synthetic source/target convex-vector blend; not the production K8 Bernoulli choice",
                                               "6/21 rows are Pool-C: one real example for target styles0/4 repeated over tau; this pool has no other target labels",
                                               "Pool-C conditioning uses its real source feature; panel proportions differ from the production 15% pool mixture"]})
    torch.save(tensors, out / "panel.pt")
    event("PANEL_READY", count=len(records))

    ckpt_paths = {}
    for arm in ARMS:
        run = root / "runs/tuning_24h_seed42" / arm / "p" / arm
        manifest_path = run / "online/manifest.json"
        manifest = json.loads(manifest_path.read_text())
        ckpt_paths[arm] = {}
        for step in STEPS:
            row = next(s for s in manifest["snapshots"] if s["step"] == step)
            ckpt_paths[arm][step] = {"path": run / row["path"], "sha256": row["sha256"], "bytes": row["size"],
                                     "manifest": manifest, "contract_sha256": manifest["contract_sha256"]}
    architecture_item = ckpt_paths["P05_pool25_frozen"][3000]
    architecture_path = architecture_item["path"]
    if architecture_path.stat().st_size != architecture_item["bytes"] or sha256(architecture_path) != architecture_item["sha256"]:
        raise ValueError(f"manifest SHA/size mismatch: {architecture_path}")
    pckpt = torch.load(architecture_path, map_location="cpu", mmap=True, weights_only=False)
    cfg = pckpt["cfg"]
    model = PCoreSLFUNet(base_dim=int(cfg["base_dim"]), u_dim=int(cfg["u_dim"]),
                         cond_dim=int(cfg["cond_dim"]), use_gamma=True, normalize_u=True,
                         y16_input=True, q32_input=True, source32_adapter=False, source32_input=True)
    model = model.eval().requires_grad_(False)
    model.load_state_dict(pckpt["ema"], strict=True)
    del pckpt
    x = {key: tensors[key] for key in ("z_tau", "z1", "noise", "y16", "q32", "u_style", "tau")}
    tid = torch.tensor([r["target_style"] for r in records], dtype=torch.long)

    import torch.nn.functional as F

    @torch.inference_mode()
    def run(sl, kind):
        n = sl.stop - sl.start
        if kind == "full":
            style_drop, content_drop, scale, qflag, yflag = False, False, 1., True, True
        elif kind == "null_style":
            style_drop, content_drop, scale, qflag, yflag = True, False, 1., True, True
        elif kind == "null_layout":
            style_drop, content_drop, scale, qflag, yflag = False, True, 0., True, True
        elif kind == "q32_off":
            style_drop, content_drop, scale, qflag, yflag = False, False, 1., False, True
        elif kind == "y16_off":
            style_drop, content_drop, scale, qflag, yflag = False, False, 1., True, False
        model.q32_input, model.y16_input = qflag, yflag
        return model(x["z_tau"][sl], x["y16"][sl], x["q32"][sl], tid[sl], x["u_style"][sl], x["tau"][sl],
                     drop_style=torch.full((n,), style_drop), drop_content=torch.full((n,), content_drop),
                     layout_scale=torch.full((n,), scale), gamma=torch.ones(n)).float()

    pilot_sl = slice(0, min(len(records), args.batch))
    begin = time.perf_counter()
    for kind in ("full", "null_style", "q32_off", "y16_off", "null_layout"):
        run(pilot_sl, kind)
    for delta_t in (.01, .02):
        velocity = run(pilot_sl, "full")
        later_tau = x["tau"][pilot_sl] + delta_t
        if bool((later_tau > 1).any()):
            raise ValueError("functional flow probe advances tau beyond 1")
        shifted = (x["z_tau"][pilot_sl] + delta_t * velocity).contiguous(memory_format=torch.channels_last)
        model(shifted,x["y16"][pilot_sl],x["q32"][pilot_sl],tid[pilot_sl],x["u_style"][pilot_sl],later_tau,
              drop_style=torch.zeros(len(later_tau),dtype=torch.bool),drop_content=torch.zeros(len(later_tau),dtype=torch.bool),
              layout_scale=torch.ones(len(later_tau)),gamma=torch.ones(len(later_tau))).float()
    pilot = time.perf_counter() - begin
    projected_states = len(ARMS) * len(STEPS) * math.ceil(len(records)/args.batch) * pilot
    write_json(out / "preflight.json", {"batch_size": pilot_sl.stop - pilot_sl.start, "pilot_forward_sec": pilot,
                                        "samples": len(records), "forwards_per_sample": 9,
                                        "projected_state_sec": projected_states,
                                        "budget_sec": args.forward_budget_sec,
                                        "full_state_count": 4,
                                        "decision": "continue" if projected_states <= args.forward_budget_sec else "preflight_only"})
    event("PREFLIGHT_DONE", sec=pilot, projected_sec=projected_states)
    if projected_states > args.forward_budget_sec:
        write_json(out / "summary.json", {"status": "PREFLIGHT_ONLY", "preflight_sec": pilot,
                                           "projected_sec": projected_states, "cuda_initialized": torch.cuda.is_initialized(),
                                           "reason": "budget_exceeded"})
        return

    response_rows, flow_rows, checkpoint_records = [], [], []
    probe_start = time.perf_counter()
    for arm in ARMS:
        for step in STEPS:
            item = ckpt_paths[arm][step]
            path = item["path"]
            if path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
                raise ValueError(f"manifest SHA/size mismatch: {path}")
            saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
            if saved["step"] != step or saved["weight_type"] != "online" or saved["contract_sha256"] != item["contract_sha256"]:
                raise ValueError(f"snapshot identity mismatch: {path}")
            model.load_state_dict(saved["ema"], strict=True)
            checkpoint_records.append({"arm": arm, "step": step, "path": str(path),
                                       "sha256": item["sha256"], "contract_sha256": item["contract_sha256"]})
            for begin in range(0, len(records), args.batch):
                if time.perf_counter() - probe_start > args.forward_budget_sec:
                    write_csv(out / "responses.csv", response_rows)
                    write_csv(out / "flow.csv", flow_rows)
                    write_json(out / "summary.json", {"status": "PARTIAL_BUDGET", "rows": len(response_rows),
                              "flow_rows": len(flow_rows), "checkpoints": checkpoint_records,
                              "wall_sec": time.perf_counter() - started, "cpu_sec": time.process_time()-cpu_started,
                              "cuda_initialized": torch.cuda.is_initialized()})
                    event("PARTIAL_BUDGET", rows=len(response_rows))
                    return
                sl = slice(begin, min(begin + args.batch, len(records)))
                full = run(sl, "full")
                branches = {key: run(sl, key) for key in ("null_style", "q32_off", "y16_off", "null_layout")}
                per_sample = lambda tensor: tensor.flatten(1).norm(dim=1)
                denominator = per_sample(full).clamp_min(1e-12)
                for i, info in enumerate(records[sl]):
                    target_velocity = x["z1"][sl] - x["noise"][sl]
                    error = full[i] - target_velocity[i]
                    phuber = torch.sqrt(error.square().mean() + .05**2) - .05
                    row = {"arm": arm, "step": step, **info, "velocity_norm": float(denominator[i]),
                           "phuber_train_bridge_diagnostic": float(phuber)}
                    for key, output in branches.items():
                        row[key+"_delta_norm"] = float(per_sample(full-output)[i])
                        row[key+"_response_ratio"] = row[key+"_delta_norm"] / row["velocity_norm"]
                        row[key+"_cosine"] = float(F.cosine_similarity(full[i].flatten(), output[i].flatten(), dim=0))
                    response_rows.append(row)
                dt=torch.tensor([.01,.02],dtype=torch.float32)
                for delta_t in dt.tolist():
                    # This local Euler-direction field diagnostic is not an integrator error estimate.
                    second = run(sl, "full")
                    shifted = (x["z_tau"][sl] + delta_t*second).contiguous(memory_format=torch.channels_last)
                    later_tau = x["tau"][sl] + delta_t
                    if bool((later_tau > 1).any()):
                        raise ValueError("functional flow probe advances tau beyond 1")
                    later = model(shifted,x["y16"][sl],x["q32"][sl],tid[sl],x["u_style"][sl],later_tau,
                        drop_style=torch.zeros(len(later_tau),dtype=torch.bool),drop_content=torch.zeros(len(later_tau),dtype=torch.bool),
                        layout_scale=torch.ones(len(later_tau)),gamma=torch.ones(len(later_tau))).float()
                    for i,info in enumerate(records[sl]):
                        flow_rows.append({"arm":arm,"step":step,**info,"delta_t":delta_t,
                                          "relative_velocity_change":float(per_sample(second-later)[i]/per_sample(second)[i].clamp_min(1e-12))})
                event("BATCH",arm=arm,step=step,rows=len(response_rows),elapsed=time.perf_counter()-probe_start)
            del saved
            write_csv(out/"responses.csv",response_rows)
            write_csv(out/"flow.csv",flow_rows)
    write_csv(out/"responses.csv",response_rows);write_csv(out/"flow.csv",flow_rows)
    summary={"status":"SUPERSEDED_SYNTHETIC_CONDITION_BLEND","panel_count":len(records),"states":len(STEPS)*len(ARMS),
             "conditions_per_state":9,"preflight_sec":pilot,"projected_sec":projected_states,
             "forward_wall_sec":time.perf_counter()-probe_start,"wall_sec":time.perf_counter()-started,
             "cpu_sec":time.process_time()-cpu_started,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             "cuda_initialized":torch.cuda.is_initialized(),"threads":2,"checkpoints":checkpoint_records,
             "source_sha256":sha256(Path(__file__)),"model_source_sha256":sha256(root/"src/model/p_core.py"),
             "limits":["train-domain diagnostic panel, not held-out quality","response magnitude is not image quality",
                       "fixed target-class exemplar vectors are not the full production K8 mix or source-scene retrieval",
                       "null_layout jointly drops Q32/Y16 and changes global conditioning flags; interpret as a combined content-path ablation",
                       "flow comparison varies latent and tau, not numerical integrator error","no E draft or A3 for these intermediate P checkpoints"]}
    write_json(out/"summary.json",summary)
    event("COMPLETE",rows=len(response_rows),wall=summary["forward_wall_sec"])


if __name__=="__main__":
    main()
