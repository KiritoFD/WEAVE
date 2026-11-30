"""Recover only frozen N1 candidates: saved RGB first, then saved latent or P8 replay.

The CPU preflight inventories known paths. GPU work keeps the shared queue lock;
the 60 input IDs, full-test noise indices, model weights and schedule stay fixed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import os
from pathlib import Path

from PIL import Image

from .common import ROOT, read, sha, write
from .n1_inputs import BASE, F1, export_raw, rank_key, require, task_rows

LATENT = ROOT / "runs/v35_final/p9/cached_p8_latents/p8_s085.pt"
LATENT_SHA = "2150ab675f464f2c2f2633954a51830f3ce3b9f1ffd636a15432f58a074507cc"
PCORE = ROOT / "runs/v34_frontier/stage_c/C2_44m_q32/C2_44m_q32_final.pt"
PCORE_SHA = "50bcbb4fbc3daf527a0349d2e68b604914c216fae3ac9746b2a49efb3c36ad4c"
S10 = ROOT / "deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt"
S10_SHA = "ac0bf25007d28b2234aa6afcfeab3dd35242f5aef69f9ed49194a9a2ba83a58d"
ARMS = ("VC1", "VC2", "VC3", "VC4", "VI1")
RAW_PATHS = {
    "VC1": ("runs/paper_evidence_r3/s3/raw/optimized_e_l075",),
    "VC2": ("runs/v35_final/raw/P8_CLEAVE_Final_s085", "runs/v35_final/raw/P9B_p8_s085_D2_s10b"),
    "VC3": ("runs/v35_final/raw/P8_CLEAVE_Final_s125",),
    "VC4": ("runs/paper_evidence_r3/s3/raw/optimized_p_s072",),
    "VI1": ("runs/paper_evidence_r3/s2/matched_one/raw/Matched_One_50",
             "runs/paper_evidence_r3/matched_one/raw/Matched_One_50"),
}


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def selected(base, arm):
    doc = read(base / "inputs_manifest.json")
    pairs = [p for p in doc["pairs"] if p["pair_id"] == arm]
    require(len(pairs) == 60 and len({p["task_id"] for p in pairs}) == 60,
            f"Need exactly 60 fixed N1 tasks for {arm}")
    return pairs


def raw_inventory(arm, pairs):
    wanted = {p["task_id"] for p in pairs}
    records = []
    for relative in RAW_PATHS[arm]:
        raw = ROOT / relative
        meta = raw / "meta.json"
        available = set()
        if meta.is_file():
            for batch in read(meta).get("batches", []):
                if (raw / batch["file"]).is_file():
                    available.update(wanted.intersection(batch["ids"]))
        records.append({"path": str(raw), "n_available": len(available),
                        "meta_sha256": sha(meta) if meta.is_file() else None})
    return records


def preflight(base=BASE):
    base = Path(base)
    rows = {}
    for arm in ARMS:
        pairs = selected(base, arm)
        inventory = raw_inventory(arm, pairs)
        ready = any(r["n_available"] == 60 for r in inventory)
        if not ready and arm == "VC2":
            ready = LATENT.is_file() and sha(LATENT) == LATENT_SHA and S10.is_file() and sha(S10) == S10_SHA
        if not ready and arm == "VC3":
            ready = PCORE.is_file() and sha(PCORE) == PCORE_SHA
        rows[arm] = {"status": "ready" if ready else "missing_asset", "n": 60,
                     "raw": inventory, "recovery": "saved RGB / saved P.85 latent / fixed P1.25 replay"}
    result = {"schema": "n1_reconstruction_preflight_v2", "arms": rows,
              "status": "ready" if all(r["status"] == "ready" for r in rows.values()) else "partial",
              "manifest_sha256": sha(base / "inputs_manifest.json"),
              "S10_sha256": sha(S10) if S10.is_file() else None,
              "cuda_initialized": False, "code_sha256": sha(Path(__file__)), "utc": now()}
    write(base / "reconstruction_preflight.json", result)
    return result


def _save(rgb, pairs, directory, provenance):
    import torch
    require(rgb.shape == (len(pairs), 3, 512, 512) and torch.isfinite(rgb).all(), "Invalid RGB output")
    rgb = (rgb.detach().cpu().float().clamp(0, 1) * 255).round().byte()
    directory.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for pixels, pair in zip(rgb, pairs):
        image = Image.fromarray(pixels.permute(1, 2, 0).contiguous().numpy())
        path = directory / (rank_key(pair["task_id"]) + ".png")
        image.save(path, format="PNG", compress_level=1)
        outputs[pair["task_id"]] = {"path": str(path), "resolved": True, "sha256": sha(path),
            "rgb_hwc_sha256": hashlib.sha256(image.tobytes()).hexdigest(), "image_side": 512,
            "preprocess": "fixed endpoint; scaled latent through decode_s10; round RGB01 to uint8 PNG",
            "recovery_source": provenance}
    return outputs


def _decode_p085(pairs, directory):
    import torch
    from src.utils import load_s10_decoder, decode_s10
    require(sha(LATENT) == LATENT_SHA and sha(S10) == S10_SHA, "Frozen latent/decoder SHA differs")
    payload = torch.load(LATENT, map_location="cpu", weights_only=False)
    ids = [t["task_id"] for t in task_rows()]
    require(payload["ids"] == ids and payload["z"].shape == (750, 4, 64, 64), "Saved endpoint IDs/shape differ")
    positions = {tid: i for i, tid in enumerate(ids)}
    decoder = load_s10_decoder("cuda")
    outputs = {}
    with torch.inference_mode():
        for start in range(0, 60, 4):
            batch = pairs[start:start + 4]
            z = payload["z"][[positions[p["task_id"]] for p in batch]].cuda().float()
            rgb = decode_s10(decoder, z, batch=4, output_cpu=True)
            outputs.update(_save(rgb, batch, directory, {
                "method": "decode exact saved P8 s.85 endpoint; zero P-Core calls",
                "latent_path": str(LATENT), "latent_sha256": LATENT_SHA, "decoder_sha256": S10_SHA}))
    return outputs


def _replay_p125(pairs, directory):
    """Verbatim P8 final latent protocol, restricted to the original 60 positions."""
    import torch
    from exp.v35_final import common as original
    from src.utils.protocol import EVAL_SEED
    from src.utils import load_s10_decoder, decode_s10
    require(sha(PCORE) == PCORE_SHA and sha(S10) == S10_SHA, "Frozen P-Core/decoder SHA differs")
    report_path = ROOT / "runs/v35_final/p8_final_report.json"
    cfg = read(report_path)["final_schedule_cfg"]
    frozen = read(report_path)
    require(frozen["locked_weight"] == "ema" and
            frozen["locked_ckpt"].replace("\\", "/").endswith("runs/v34_frontier/stage_c/C2_44m_q32/C2_44m_q32_final.pt"),
            "P8 locked model/weight differs")
    require(int(cfg["steps"]) == 6, "P8 schedule steps changed")
    tasks, zsrc, _ = original.tasks_and_sources()
    require([t["task_id"] for t in tasks] == [t["task_id"] for t in task_rows()], "Source order differs")
    positions = {t["task_id"]: i for i, t in enumerate(tasks)}
    noise = torch.randn(zsrc.shape, generator=torch.Generator().manual_seed(EVAL_SEED))
    assets = original.build_or_load_cnx_assets(device="cuda")
    q32 = assets["stiefel"]["test750"]["q32"].float()
    gray = assets["stiefel"]["test750"]["cnx_gray"].float()
    pool = original.load_cache("runs/v18/cache/ccf_pool_cache.pt")
    struct = original.load_cache("runs/v18/cache/test750_struct_cache.pt")
    y16 = original.project_latent_y16_lcn(zsrc.float(), pool["luma_proj"]["w"].float(), pool["luma_proj"]["b"].float())
    ecore, stats, priors_ec, priors_a = original.load_v32_ecore_and_priors(device="cuda")
    pcore, _ = original.load_pcore_v35(PCORE, weight_key="ema", device="cuda")
    decoder = load_s10_decoder("cuda")
    schedule = original.make_v35_schedule(1.25, ws_mul=cfg["ws_mul"], wc_mul=cfg["wc_mul"], dtau0=cfg["dtau0"])
    lam = round(float(schedule["draft_lambda"]), 3)
    kwargs = {k: v for k, v in schedule.items() if k != "draft_lambda"}
    outputs = {}
    with torch.inference_mode():
        for start in range(0, 60, 4):
            batch = pairs[start:start + 4]
            index = torch.tensor([positions[p["task_id"]] for p in batch])
            tid = torch.tensor([tasks[i]["target_style_id"] for i in index.tolist()], device="cuda")
            eps, q = noise[index].cuda().float(), q32[index].cuda().float()
            ze = ecore(zsrc[index].cuda().float(), struct["c_64"][index].cuda().float(), q,
                       tid, torch.full((len(batch),), lam, device="cuda"), stats, priors_ec, noise=eps)
            # Original P8 caches E output in fp16 before constructing A3.
            ze = ze.half().float()
            draft = original.build_pcore_startpoint(ze, tid, priors_a, alpha_y=cfg["alpha_y"], alpha_c=cfg["alpha_c"])
            u = original.match_cnx_k8_submode(gray[index].cuda().float(), tid, assets["bank"])
            z = original.integrate_v33_trajectory(pcore, draft, eps, y16[index].cuda().float(), q,
                tid, u, steps=6, solver="dpm2m", **kwargs)
            rgb = decode_s10(decoder, z, batch=4, output_cpu=True)
            outputs.update(_save(rgb, batch, directory, {"method": "fixed P8 s1.25 targeted replay",
                "checkpoint_sha256": PCORE_SHA, "decoder_sha256": S10_SHA,
                "final_report_sha256": sha(report_path), "schedule": schedule,
                "original_task_indices": index.tolist(), "seed": EVAL_SEED,
                "steps": 6, "boundary": "Targeted deterministic materialization; original input/noise contract; no new quality sweep."}))
    return outputs


def run_arm(base, arm):
    import fcntl
    base = Path(base)
    pairs = selected(base, arm)
    require(arm in ARMS, "Unknown reconstruction arm")
    doc = read(base / "inputs_manifest.json")
    outputs = {}
    destination = base / "images" / pairs[0].get("comparison", {}).get("CLEAVE", arm)
    for row in raw_inventory(arm, pairs):
        if row["n_available"] == 60:
            outputs = export_raw(Path(row["path"]), pairs, destination)
            break
    if not outputs:
        require(arm in ("VC2", "VC3"), f"Required exact saved RGB missing for {arm}")
        with (F1 / "queue.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            follow = read(F1 / "followthrough_status.json")
            require(follow.get("state") == "complete" or
                    follow.get("stages", {}).get("sg_unified", {}).get("status") == "complete",
                    "F1 GPU work is not complete")
            import subprocess
            busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
            require(not busy, "GPU still owned: " + busy)
            outputs = _decode_p085(pairs, destination) if arm == "VC2" else _replay_p125(pairs, destination)
    require(set(outputs) == {p["task_id"] for p in pairs} and all(r["resolved"] for r in outputs.values()), "Incomplete fixed 60")
    receipt_path = base / f"{arm}_reconstruction.json"
    write(receipt_path, {"schema": "n1_targeted_reconstruction_receipt_v2", "arm": arm, "n_verified": 60,
                        "outputs": outputs, "utc": now(), "code_sha256": sha(Path(__file__))})
    for pair in doc["pairs"]:
        if pair["pair_id"] == arm:
            pair["images"]["candidate_a"] = outputs[pair["task_id"]]
    doc.setdefault("targeted_reconstruction_receipts", {})[arm] = {"path": str(receipt_path), "sha256": sha(receipt_path), "n": 60}
    doc["coverage"]["unresolved_images"] = sum(not r.get("resolved") for p in doc["pairs"] + doc["calibrations"] for r in p["images"].values())
    write(base / "inputs_manifest.json", doc)
    return {"arm": arm, "status": "complete", "n": 60, "receipt_sha256": sha(receipt_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    require(args.preflight or args.arm, "Choose CPU --preflight or explicit --arm")
    import json
    print(json.dumps(preflight(args.base) if args.preflight else run_arm(args.base, args.arm), indent=2), flush=True)


if __name__ == "__main__":
    main()
