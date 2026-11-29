"""Targeted N1 external RGB transfer and CPU inventory of existing F1 outputs."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from pathlib import Path, PurePosixPath
import tarfile

from .common import ROOT, read, sha, write
from .n1_inputs import BASE, F1, _external_path, export_raw, task_rows


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pack_external(base=BASE):
    """Read only the recorded 60 task IDs and known external method paths."""
    base = Path(base)
    manifest = read(base / "inputs_manifest.json")
    selected = {row["task_id"] for row in manifest["pairs"] if row["pair_id"] == "VC1"}
    require(len(selected) == 60, "Need the fixed 60 class tasks")
    tasks = task_rows()
    selected_tasks = [(index, task) for index, task in enumerate(tasks) if task["task_id"] in selected]
    require(len(selected_tasks) == 60, "Selected tasks do not map one-to-one to tasks750")
    records, missing = [], []
    bundle = base / "external_rgb_bundle.tgz"
    with tarfile.open(bundle, "w:gz", compresslevel=1) as archive:
        for method in ("Qwen-Image-2.1-Turbo", "Seedream 4.5"):
            for index, task in selected_tasks:
                source = _external_path(method, task, index)
                relative = source.relative_to(ROOT).as_posix()
                row = {"method": method, "task_id": task["task_id"], "index": index,
                       "relative_path": relative}
                if not source.is_file():
                    missing.append(row)
                    continue
                row.update(bytes=source.stat().st_size, sha256=sha(source))
                records.append(row)
                archive.add(source, arcname=relative, recursive=False)
    receipt = {"schema": "n1_targeted_rgb_transfer_v1", "selection_manifest_sha256": sha(base / "inputs_manifest.json"),
               "n_selected_tasks": 60, "files": records, "missing_originals": missing,
               "bundle": {"name": bundle.name, "bytes": bundle.stat().st_size, "sha256": sha(bundle)},
               "selection_policy": "Exact frozen manifest task IDs; no replacement, regeneration, or directory scan",
               "method_counts": dict(Counter(row["method"] for row in records)),
               "missing_counts": dict(Counter(row["method"] for row in missing))}
    write(base / "external_rgb_transfer.json", receipt)
    return receipt


def apply_external(base=BASE):
    """Extract only the receipt-listed files, verify bytes, preserve raw paths."""
    base = Path(base)
    receipt = read(base / "external_rgb_transfer.json")
    bundle = base / receipt["bundle"]["name"]
    require(sha(bundle) == receipt["bundle"]["sha256"], "External RGB bundle SHA mismatch")
    expected = {row["relative_path"]: row for row in receipt["files"]}
    require(len(expected) == len(receipt["files"]), "Duplicate external RGB target")
    restored = []
    with tarfile.open(bundle, "r:gz") as archive:
        members = archive.getmembers()
        require(len(members) == len(expected), "Unexpected archive file count")
        for member in members:
            relative = PurePosixPath(member.name)
            require(member.isfile() and not relative.is_absolute() and ".." not in relative.parts
                    and member.name in expected, "Unexpected or unsafe RGB bundle member")
            record = expected[member.name]
            target = ROOT / Path(*relative.parts)
            require(target.resolve().is_relative_to(ROOT.resolve()), "RGB target escapes workspace")
            if target.is_file() and sha(target) == record["sha256"]:
                restored.append({**record, "path": str(target), "verified": True, "action": "existing_exact"})
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            data = archive.extractfile(member).read()
            require(len(data) == record["bytes"] and hashlib.sha256(data).hexdigest() == record["sha256"],
                    "Archived RGB file differs from fixed local source")
            temporary = target.with_suffix(target.suffix + ".n1-tmp")
            temporary.write_bytes(data)
            temporary.replace(target)
            restored.append({**record, "path": str(target), "verified": sha(target) == record["sha256"],
                             "action": "restored_exact_local_bytes"})
    require(all(row["verified"] for row in restored), "Incomplete exact RGB restoration")
    result = {"schema": "n1_targeted_rgb_applied_v1", "files": restored,
              "n_verified": len(restored), "missing_originals": receipt["missing_originals"],
              "method_counts": dict(Counter(r["method"] for r in restored)),
              "missing_counts": receipt["missing_counts"], "bundle_sha256": sha(bundle)}
    write(base / "external_rgb_applied.json", result)
    return result


def inventory_f1(base=BASE):
    """Export the requested existing candidates without freezing H workpoints."""
    import torch
    torch.set_num_threads(1)
    base = Path(base)
    manifest = read(base / "inputs_manifest.json")
    tasks = [r for r in manifest["pairs"] if r["pair_id"] == "HI1"]
    require(len(tasks) == 60 and len({r["task_id"] for r in tasks}) == 60, "Expected fixed H60 task IDs")
    arms = ("F1_CLEAVE_PE_s085", "F1_CLEAVE_One_t50")
    result = {"schema": "n1_f1_candidate_inventory_v1", "status": "existing_candidates_only",
              "formal_workpoints_selected": False, "generator_calls": 0,
              "cuda_initialized": torch.cuda.is_initialized(), "arms": {}}
    require(not result["cuda_initialized"], "CPU-only materialization unexpectedly initialized CUDA")
    for arm in arms:
        images = export_raw(F1 / "raw" / arm, tasks, base / "candidate_inventory" / arm)
        result["arms"][arm] = {"n_expected": 60, "n_resolved": sum(r["resolved"] for r in images.values()),
                               "images": images,
                               "status": "candidate_only_pending_full_SG_score_workpoint_selection"}
    calibration = read(base / "calibrations.json")
    checked = []
    for pair in calibration["calibrations"]:
        for role, image in pair["images"].items():
            path = Path(image["path"])
            checked.append({"pair_id": pair["pair_id"], "role": role, "path": str(path),
                            "sha256": image["sha256"],
                            "verified": path.is_file() and sha(path) == image["sha256"]})
    require(len(checked) == 48 and all(row["verified"] for row in checked), "N0 frozen PNG validation failed")
    result["n0"] = {"n_image_roles": 48, "n_verified": sum(r["verified"] for r in checked),
                    "calibration_manifest_sha256": sha(base / "calibrations.json"), "images": checked}
    write(base / "candidate_inventory.json", result)
    return result


def recover_existing_p_rgb(base=BASE):
    """CPU-export exact P.85 RGB512 for frozen VC2 tasks from P9b's S10B D2 raw."""
    import torch
    torch.set_num_threads(1)
    base = Path(base)
    manifest = read(base / "inputs_manifest.json")
    formal = {row["task_id"]: row for row in manifest["pairs"] if row["pair_id"] == "VC2"}
    require(len(formal) == 60, "VC2 fixed sample must contain 60 task IDs")
    source = ROOT / "runs/v35_final/raw/P9B_p8_s085_D2_s10b"
    meta_path = source / "meta.json"
    require(meta_path.is_file(), "P9b D2 raw meta missing")
    meta = read(meta_path)
    require(meta.get("arm") == "P9B_p8_s085_D2_s10b" and meta.get("n_tasks") == 750
            and meta.get("latent_source") == "p8_s085", "P9b D2 source contract changed")
    saved_meta = read(ROOT / "runs/v35_final/raw/P8_CLEAVE_Final_s085/meta.json")
    require(saved_meta.get("arm") == "P8_CLEAVE_Final_s085"
            and saved_meta.get("n_tasks") == 750 and saved_meta.get("steps") == 6,
            "P8 s.85 original arm contract differs")
    saved_c2 = ROOT / "runs/v35_final/p9/cached_p8_latents/p8_s085.pt"
    require(saved_c2.is_file() and sha(saved_c2) == "2150ab675f464f2c2f2633954a51830f3ce3b9f1ffd636a15432f58a074507cc",
            "Frozen P8 .85 latent endpoint changed")
    outdir = base / "images/P8_CLEAVE_Final_s085"
    outdir.mkdir(parents=True, exist_ok=True)
    found, files = set(), []
    for batch in meta["batches"]:
        wanted = set(batch["ids"]) & set(formal)
        if not wanted:
            continue
        batch_path = source / batch["file"]
        require(batch_path.is_file(), f"Missing saved P9b D2 RGB batch {batch_path}")
        payload = torch.load(batch_path, map_location="cpu", weights_only=False)
        require(payload["ids"] == batch["ids"], "P9b D2 meta/batch IDs differ")
        pixels = payload.get("rgb_u8")
        require(isinstance(pixels, torch.Tensor) and pixels.dtype == torch.uint8
                and tuple(pixels.shape[1:]) == (3, 512, 512), "P9b D2 must retain uint8 RGB512")
        batch_sha = sha(batch_path)
        for offset, tid in enumerate(payload["ids"]):
            if tid not in wanted:
                continue
            image = Image.fromarray(pixels[offset].permute(1, 2, 0).contiguous().numpy())
            destination = outdir / (hashlib.sha256(tid.encode()).hexdigest() + ".png")
            image.save(destination, format="PNG", compress_level=1)
            row = {"task_id": tid, "path": str(destination), "sha256": sha(destination),
                   "rgb_hwc_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                   "source_batch": str(batch_path), "source_batch_sha256": batch_sha,
                   "batch_index": offset, "source_meta_sha256": sha(meta_path),
                   "source_raw_arm": meta["arm"], "latent_source_sha256": sha(saved_c2),
                   "relation": "exact previously saved P9b D2 S10B RGB from matching frozen P8 .85 latent endpoint",
                   "GPU_used": False, "regenerated": False}
            files.append(row)
            found.add(tid)
    require(found == set(formal), f"P.85 D2 raw lacks fixed VC2 IDs: {sorted(set(formal)-found)[:3]}")
    result = {"schema": "n1_existing_rgb_recovery_v1", "arm": "VC2_P8_CLEAVE_Final_s085",
              "n_expected": 60, "n_restored": len(files), "task_ids": sorted(found), "files": files,
              "source_raw_meta_sha256": sha(meta_path), "P8_original_meta_sha256": sha(ROOT / "runs/v35_final/raw/P8_CLEAVE_Final_s085/meta.json"),
              "P9b_D2_meta_sha256": sha(meta_path), "P8_s085_latent_endpoint_sha256": sha(saved_c2),
              "decoder": "S10B; exact existing uint8 RGB, no recomputation", "CUDA_initialized": torch.cuda.is_initialized()}
    require(not result["CUDA_initialized"], "CPU exact RGB export initialized CUDA")
    write(base / "existing_rgb_recovery.json", result)
    # Update only the frozen VC2 candidate image file records; task IDs/order are invariant.
    updated = read(base / "inputs_manifest.json")
    for pair in updated["pairs"]:
        if pair["pair_id"] != "VC2":
            continue
        item = next(row for row in files if row["task_id"] == pair["task_id"])
        pair["images"]["candidate_a"].update(path=item["path"], resolved=True,
            sha256=item["sha256"], rgb_hwc_sha256=item["rgb_hwc_sha256"], image_side=512,
            preprocess="existing P9b D2 uint8 RGB512; lossless PNG; exact endpoint reuse",
            recovery_source={"path": item["source_batch"], "sha256": item["source_batch_sha256"],
                             "batch_index": item["batch_index"], "raw_arm": item["source_raw_arm"],
                             "latent_source_sha256": item["latent_source_sha256"],
                             "relation": item["relation"]})
    updated["coverage"]["unresolved_images"] = sum(not image.get("resolved")
        for pair in updated["pairs"] + updated["calibrations"] for image in pair["images"].values())
    updated["existing_rgb_recovery_sha256"] = sha(base / "existing_rgb_recovery.json")
    write(base / "inputs_manifest.json", updated)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--pack-external", action="store_true")
    parser.add_argument("--apply-external", action="store_true")
    parser.add_argument("--inventory-f1", action="store_true")
    parser.add_argument("--recover-existing-p", action="store_true")
    args = parser.parse_args()
    require(sum((args.pack_external, args.apply_external, args.inventory_f1, args.recover_existing_p)) == 1,
            "Select one explicit CPU operation")
    result = (pack_external(args.base) if args.pack_external else apply_external(args.base)
              if args.apply_external else inventory_f1(args.base) if args.inventory_f1 else recover_existing_p_rgb(args.base))
    import json
    summary = {k: v for k, v in result.items() if k not in ("files", "arms", "n0")}
    if "arms" in result:
        summary["arms"] = {k: {n: v[n] for n in ("n_expected", "n_resolved", "status")} for k, v in result["arms"].items()}
        summary["n0_verified_image_roles"] = result["n0"]["n_verified"]
    if "files" in result:
        summary["n_restored"] = len(result["files"])
        summary["source_raw_meta_sha256"] = result.get("source_raw_meta_sha256")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
