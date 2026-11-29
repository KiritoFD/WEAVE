"""Build a fresh F1 spec from the recovered fixed selection, never resample.

The missing original spec and its historical scores are not reproduced. This
creates a new evaluation input using the exact recovered 150-source order.
Generation conditions retain the original A0/CNX/ref150 contract. Referee
reference features use original RGB, not S10 reconstructions.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath

from .common import ROOT, read, sha, write

RECOVERY = ROOT / "runs/paper_evidence_r3/recovery/f1_original_inputs_20261129"
OUT = ROOT / "runs/paper_evidence_r3/f1/rebuilt_v1"
STYLES = ("Early_Renaissance", "Impressionism", "Minimalism", "Rococo", "Ukiyo_e")
CODE_SHA = "761ff356ced1f905850c74baf4444472416132963cfcba818460191a0e1f0594"
CANDIDATE_SHA = "9b1b930ae3ff5e4b258a57b54d50618f761b0ac981e89925d30ec55fc696dea7"
IDENTITY_SHA = "f4ead8561aff7c95eb4c15600ef14f325cf1b942c8e53f4ca08fb7201fac422f"
FILENAMES_SHA = "178f7df50618046bc07a6158bef19635a5cb09a3b0375a4669ba17b72e2cf125"
IDS_SHA = "2d89c9561c04a4ca956eb6e434f5e7fe0ea599888b43458779416c3613a28866"
V18_SHA = "1da54ebb4f084818487aebe894430808aba74766c7fb16943ed3aa0f1ad1fdd2"
CACHE_SHA = "850e214a99cc9ad34ba2e0365568825893d1f959af502db9b5aea4ae90ce8439"
DEFAULT_CACHE = ROOT / "runs/v36_art_foundation/cache/v36_eval_assets.pt"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json_sha(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _slug(value):
    return "-".join(str(value).strip().lower().replace("-", " ").replace("_", " ").split())


def validate_candidate(candidate_path, history_path, source_hash_path):
    """Validate the pinned CPU replay and its complete historical audit only."""
    for path in (candidate_path, history_path, source_hash_path):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing recovered F1 input: {path}")
    _require(sha(candidate_path) == CANDIDATE_SHA, "Candidate bytes differ from frozen I-input CPU replay")
    candidate, history, source_hashes = read(candidate_path), read(history_path), read(source_hash_path)
    records = candidate.get("selected_records", [])
    _require(candidate.get("status") == "deterministic_candidate_selection_only_not_original_spec"
             and candidate.get("selection_seed") == 20261128, "Candidate is not the fixed original selection replay")
    _require(len(records) == 150 and len({r["filename"] for r in records}) == 150, "Expected 150 unique frozen sources")
    artists = {r["art_slug"] for r in records}
    movements = sorted({r["style"] for r in records})
    _require(len(artists) == 38 and len(movements) == 29, "Expected 38 artists and 29 source movements")
    _require(all(_slug(r["artist"]) == r["art_slug"] and r["style"] not in STYLES for r in records),
             "Candidate source artist/movement identity mismatch")
    _require(_json_sha([{k: v for k, v in r.items() if k != "path"} for r in records]) == IDENTITY_SHA,
             "Candidate ordered source identity hash differs")
    _require(hashlib.sha256("\n".join(r["filename"] for r in records).encode()).hexdigest() == FILENAMES_SHA,
             "Candidate ordered source filenames differ")
    audit = candidate.get("audit", {})
    _require(audit == history.get("audit"), "Candidate audit differs from historical aggregate audit")
    for key, expected in (("n_sources", 150), ("n_tasks", 750), ("n_unique_source_artists", 38),
                          ("unique_source_movements", movements), ("overlap_train4400_artists", 0),
                          ("overlap_v36_seen_artists", 0), ("overlap_test750_artists", 0),
                          ("overlap_refs_artists", 0), ("overlap_pids", 0)):
        _require(audit.get(key) == expected, f"Recovered audit mismatch: {key}")
    inputs = candidate["inputs"]
    _require(inputs.get("code_sha256") == CODE_SHA and inputs.get("v18_cache_sha256") == V18_SHA
             and inputs.get("v18_train_ordered_ids_sha256") == IDS_SHA,
             "Candidate source code/V18 input fingerprints differ")
    _require(inputs.get("historical_summary_sha256") == sha(history_path), "Historical summary bytes changed")
    hashes = source_hashes.get("records", [])
    _require(len(hashes) == 150 and all(r["source_pos"] == i and r["filename"] == records[i]["filename"]
             and r.get("exists") is True and isinstance(r.get("sha256"), str) and len(r["sha256"]) == 64
             for i, r in enumerate(hashes)), "Frozen current original-source hash order differs")
    _require(source_hashes.get("ordered_pixel_source_sha256")
             == hashlib.sha256("\n".join(r["sha256"] for r in hashes).encode()).hexdigest(),
             "Frozen current original-source aggregate hash differs")
    return candidate, hashes


def source_path(recorded, *, root=ROOT):
    """Resolve only the exact recorded path, explicit drive mount or WEAVE root."""
    raw = str(recorded)
    candidates = [Path(raw)]
    normalized = raw.replace("\\", "/")
    win = PureWindowsPath(raw)
    if os.name != "nt" and win.drive and len(win.drive) == 2:
        candidates.append(Path("/mnt") / win.drive[0].lower() / Path(*win.parts[1:]))
    for marker in ("/WEAVE/", "WEAVE/"):
        if marker in normalized:
            candidates.append(Path(root) / normalized.split(marker, 1)[1])
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Recorded source has no exact mapped file: {recorded}; no stem search")


def input_contract(candidate_path, history_path, source_hash_path, cache_path, out):
    candidate, hashes = validate_candidate(candidate_path, history_path, source_hash_path)
    original_dir = ROOT / "runs/paper_audit/f1_artist_holdout"
    _require(not Path(out).resolve().is_relative_to(original_dir.resolve()), "Fresh output must not use the historical F1 directory")
    files = {
        "original_code": ROOT / "exp/paper_audit/f1_artist_holdout.py",
        "tasks": ROOT / "eval_protocol/tasks_750.json",
        "references": ROOT / "eval_protocol/references_v1.json",
        "curation": ROOT / "runs/v36_art_foundation/cache/curation_manifest.json",
        "v18": ROOT / "runs/v18/cache/ccf_pool_cache.pt",
        "v36_cache": Path(cache_path), "a0": ROOT / "runs/a0/a0_encoder_only.pt",
        "stiefel": ROOT / "runs/v32_nodino/cache/cnx_stiefel_cache.pt",
        "s10": ROOT / "deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt",
    }
    checked = {}
    for name, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required fresh F1 asset missing: {path}")
        checked[name] = {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha(path)}
    for name, expected in (("original_code", CODE_SHA), ("tasks", candidate["inputs"]["tasks_sha256"]),
                           ("references", candidate["inputs"]["references_sha256"]),
                           ("curation", candidate["inputs"]["manifest_sha256"]), ("v18", V18_SHA), ("v36_cache", CACHE_SHA)):
        _require(checked[name]["sha256"] == expected, f"Fresh F1 {name} fingerprint differs")
    source_rows, records = [], []
    for position, (record, expected) in enumerate(zip(candidate["selected_records"], hashes)):
        path = source_path(record["path"])
        digest = sha(path)
        _require(digest == expected["sha256"], f"Source bytes differ from recovered current original: {path}")
        records.append({**record, "recorded_original_path": record["path"], "path": str(path)})
        source_rows.append({"source_pos": position, "filename": record["filename"], "path": str(path),
                            "recorded_path": record["path"], "sha256": digest, "bytes": path.stat().st_size})
    refs = read(files["references"])["references"]
    ordered = [r for style in STYLES for r in refs[style]]
    _require(len(ordered) == 150, "Expected 150 original RGB references")
    references = []
    for record in ordered:
        path = ROOT / record["rel_path"]
        _require(path.is_file() and sha(path) == record["sha256"], f"Original reference RGB/hash mismatch: {path}")
        references.append({"path": str(path.resolve()), "sha256": record["sha256"], "stem": record["stem"]})
    contract = {"schema": "f1_fresh_rebuild_v1", "selection_status": "deterministically_recovered_selection",
                "claim_boundary": "Fresh evaluation from recovered selection; not the missing original spec or old result reproduction",
                "candidate": {"path": str(Path(candidate_path).resolve()), "sha256": sha(candidate_path)},
                "history": {"path": str(Path(history_path).resolve()), "sha256": sha(history_path)},
                "source_hash_manifest": {"path": str(Path(source_hash_path).resolve()), "sha256": sha(source_hash_path)},
                "ordered_source_identity_sha256": IDENTITY_SHA, "audit": candidate["audit"],
                "inputs": checked, "sources": source_rows, "references": references,
                "code_sha256": {"rebuild": sha(Path(__file__)), "original": CODE_SHA},
                "source_preprocess": "PIL RGB direct 512 BICUBIC; no crop; RGB01; scaled latent .18215",
                "reference_condition": "Exact frozen V36 refs150.z_ref/stat_1561 ordered records",
                "referee_reference": "Original RGB center-square crop + BILINEAR512; fresh protocol; no S10-rendered references"}
    return candidate, records, contract


def _features(candidate, records, contract, cache_path, *, device, batch):
    """Original source feature flow with small batches; raw-RGB referee references."""
    import gc
    import numpy as np
    import torch
    from PIL import Image
    from exp.v25.r14_e2e_benchmark import load_a0_encoder
    from exp.v32_nodino.cnx_layout import ConvNeXtTinyStage3Extractor
    from exp.v20.slf_flow import project_latent_y16_lcn
    from exp.v21.stiefel_ref_cache import stiefel_polar_quotient
    from src.utils import FeatureStack
    from src.utils.structure import rgb_to_structure_64
    from .f1_reference_contract import _canonical_rgb, validate_cached_reference_records
    rgb = []
    for record in records:
        with Image.open(record["path"]) as image:
            arr = np.asarray(image.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC), dtype=np.float32) / 255.
        rgb.append(torch.from_numpy(arr).permute(2, 0, 1))
    rgb = torch.stack(rgb)
    src_u8 = (rgb * 255).round().clamp(0, 255).to(torch.uint8)
    for item, tensor in zip(contract["sources"], src_u8):
        item["rgb512_chw_sha256"] = hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()
    v18 = torch.load(contract["inputs"]["v18"]["path"], map_location="cpu", weights_only=False)
    ids = [str(x) for x in v18["train"]["ids"]]
    _require(hashlib.sha256("\n".join(ids).encode()).hexdigest() == IDS_SHA, "Loaded V18 ordered train IDs differ")
    w_luma, b_luma = v18["luma_proj"]["w"].to(device).float(), v18["luma_proj"]["b"].to(device).float()
    del v18
    stiefel = torch.load(contract["inputs"]["stiefel"]["path"], map_location="cpu", weights_only=False)
    w_stiefel = stiefel["W_stiefel_cnx"].to(device).float()
    del stiefel
    a0, cnx = load_a0_encoder(device).float(), ConvNeXtTinyStage3Extractor(device=device).eval()
    collected = {k: [] for k in ("z_src", "c64_src", "y16_src", "q32_src", "cg_src")}
    with torch.inference_mode():
        for start in range(0, 150, batch):
            xb = rgb[start:start + batch].to(device)
            z = (a0.encode(xb * 2 - 1).latent_dist.mean * .18215).float()
            cg = cnx.extract_gray_layout(xb)
            values = dict(z_src=z, c64_src=rgb_to_structure_64(xb),
                          y16_src=project_latent_y16_lcn(z, w_luma, b_luma),
                          q32_src=stiefel_polar_quotient(cg, w_stiefel), cg_src=cg)
            for key, tensor in values.items():
                collected[key].append(tensor.cpu())
            print(f"[F1 rebuild] source features {min(start + batch, 150)}/150", flush=True)
    del a0, cnx, w_luma, b_luma, w_stiefel, rgb
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    assets = torch.load(cache_path, map_location="cpu", weights_only=False)
    refs150 = assets["refs150"]
    refs_doc = read(ROOT / "eval_protocol/references_v1.json")["references"]
    validate_cached_reference_records(refs150["records"], [r for style in STYLES for r in refs_doc[style]])
    for key, shape in (("z_ref", (150, 4, 64, 64)), ("stat_1561", (150, 1561))):
        _require(tuple(refs150[key].shape) == shape and torch.isfinite(refs150[key]).all(), f"Invalid frozen reference tensor: {key}")
    source_images = [Image.fromarray(t.permute(1, 2, 0).numpy()) for t in src_u8]
    reference_images = [Image.fromarray(_canonical_rgb(Path(row["path"]))) for row in contract["references"]]
    stack = FeatureStack(device)
    sf = stack.extract(source_images, batch=min(batch, 4))
    rf = stack.extract(reference_images, batch=min(batch, 4))
    proto = torch.as_tensor(np.asarray(stack.csd_prototypes)).cpu()
    del stack
    ref_clip = torch.stack([rf["clip"][s * 30:(s + 1) * 30].mean(0) for s in range(5)])
    ref_clip = (ref_clip / ref_clip.norm(dim=-1, keepdim=True).clamp_min(1e-8)).cpu()
    tasks = []
    for pos, record in enumerate(records):
        stem = f"art_ho_{pos:03d}__{record['art_slug']}__{Path(record['path']).stem}"
        for target, style in enumerate(STYLES):
            tasks.append(dict(task_id=f"f1_{pos * 5 + target:04d}", source_pos=pos, source_stem=stem,
                              source_artist=record["art_slug"], source_style=record["style"], source_style_id=5,
                              target_style_id=target, target_style=style, is_cross=True,
                              source_sha256=contract["sources"][pos]["sha256"]))
    return {"audit": candidate["audit"], "selected_records": records, "tasks": tasks, "src_u8": src_u8,
            **{key: torch.cat(parts) for key, parts in collected.items()},
            "src_dino": sf["dino"].cpu(), "src_csd": torch.as_tensor(sf["csd"]).cpu(),
            "ref_dino": [rf["dino"][s * 30:(s + 1) * 30].clone().cpu() for s in range(5)],
            "ref_clip": ref_clip, "csd_proto": proto, "refs150_z": refs150["z_ref"],
            "refs150_stat": refs150["stat_1561"], "ref_csd_original": torch.as_tensor(rf["csd"]).cpu(),
            "ref_dino_original": rf["dino"].cpu(), "ref_clip_original": rf["clip"].cpu(),
            "rebuild_contract": contract}


def build(candidate_path, history_path, source_hash_path, cache_path, out, *, dry_run=False, device="cuda", batch=8):
    _require(batch > 0, "Positive batch required")
    candidate, records, contract = input_contract(candidate_path, history_path, source_hash_path, cache_path, out)
    if dry_run:
        return {"status": "fresh_rebuild_inputs_verified_no_gpu_no_write", "n_sources": 150, "n_artists": 38,
                "n_movements": 29, "n_tasks": 750, "contract": contract}
    out = Path(out)
    spec_path, audit_path, provenance_path = [out / name for name in
        ("artist_holdout_750_spec.pt", "artist_holdout_audit.json", "rebuild_provenance.json")]
    _require(not any(path.exists() for path in (spec_path, audit_path, provenance_path)), "Fresh rebuilt_v1 output exists; refusing overwrite")
    import torch
    payload = _features(candidate, records, contract, cache_path, device=device, batch=batch)
    for key, value in payload.items():
        if isinstance(value, torch.Tensor):
            _require(torch.isfinite(value).all(), f"Nonfinite rebuilt feature tensor: {key}")
    for info in contract["inputs"].values():
        _require(sha(info["path"]) == info["sha256"], f"Build input changed: {info['path']}")
    out.mkdir(parents=True, exist_ok=True)
    temp = spec_path.with_suffix(".pt.tmp")
    torch.save(payload, temp)
    temp.replace(spec_path)
    write(audit_path, candidate["audit"])
    provenance = {"status": "fresh_spec_complete", "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                  "device": device, "batch": batch, "contract": contract,
                  "spec": {"path": str(spec_path.resolve()), "sha256": sha(spec_path)},
                  "audit": {"path": str(audit_path.resolve()), "sha256": sha(audit_path)},
                  "claim_boundary": "Recovered deterministic source selection; newly computed features and future outputs, not original artifact or historical score reproduction"}
    write(provenance_path, provenance)
    return {"status": "fresh_spec_complete", "spec": str(spec_path), "audit": str(audit_path), "provenance": str(provenance_path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=RECOVERY / "candidate_selection_I_original_inputs_3060.json")
    parser.add_argument("--source-hashes", type=Path, default=RECOVERY / "candidate_I_source_hashes.json")
    parser.add_argument("--history", type=Path, default=ROOT / "runs/paper_audit/f1_summary.json")
    parser.add_argument("--v36-cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = build(args.candidate, args.history, args.source_hashes, args.v36_cache, args.out,
                       dry_run=args.dry_run, device=args.device, batch=args.batch)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}, ensure_ascii=False), flush=True)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
