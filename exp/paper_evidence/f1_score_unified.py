"""Score fresh F1 core and external outputs with one explicit referee contract.

Generation runs separately. This evaluator never samples tasks or references,
and preserves all native score files. Its output lives in measured_unified/.
"""
from __future__ import annotations

import argparse
import datetime as dt
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .common import ROOT, read, sha, write
from .f1_continuation import CORE_ARMS
from .f1_shared_protocol import (
    check_evaluation_contract, feature_contract, validate_features, validate_output_u8,
)

BASE = ROOT / "runs/paper_evidence_r3/f1/rebuilt_v1"
STYLES = ("Early_Renaissance", "Impressionism", "Minimalism", "Rococo", "Ukiyo_e")


def _pixel_sha(tensor):
    return hashlib.sha256(tensor.contiguous().cpu().numpy().tobytes()).hexdigest()


def _spec(base):
    import torch
    path = base / "artist_holdout_750_spec.pt"
    provenance = read(base / "rebuild_provenance.json")
    digest = sha(path)
    if provenance.get("status") != "fresh_spec_complete" or provenance["spec"]["sha256"] != digest:
        raise ValueError("Fresh F1 spec is not tied to its completed rebuild receipt")
    spec = torch.load(path, map_location="cpu", weights_only=False)
    tasks = spec["tasks"]
    if (len(tasks) != 750 or len({t["task_id"] for t in tasks}) != 750
            or len({t["source_artist"] for t in tasks}) != 38):
        raise ValueError("Require exactly 750 tasks and 38 source artists")
    return spec, {"path": str(path), "sha256": digest}


def output_records(base, arm, spec, spec_sha):
    """Return actual files in canonical task order; no aggregate score reuse."""
    tasks = spec["tasks"]
    ids = [t["task_id"] for t in tasks]
    if arm == "F1_StyleGallery":
        receipt_path = base / "sg_artist750_provenance.json"
        receipt = read(receipt_path)
        if (receipt.get("status") != "complete" or receipt.get("n_success") != 750
                or receipt.get("spec_sha256") != spec_sha or set(receipt["images"]) != set(ids)):
            raise ValueError("StyleGallery requires its complete same-input 750 execution receipt")
        execution = base / "sg_artist750/execution.jsonl"
        if sha(execution) != receipt["execution_sha256"]:
            raise ValueError("StyleGallery execution changed after verification")
        rows = [{"task_id": tid, "source_pos": i // 5, "output_path": receipt["images"][tid]["path"],
                 "output_sha256": receipt["images"][tid]["sha256"], "kind": "png"}
                for i, tid in enumerate(ids)]
        upstream = {"path": str(receipt_path), "sha256": sha(receipt_path)}
    else:
        raw = base / "raw" / arm
        meta_path = raw / "meta.json"
        meta = read(meta_path)
        if meta.get("n_tasks") != 750 or meta.get("arm") != arm:
            raise ValueError(f"{arm}: incomplete raw metadata")
        rows = []
        for batch in meta["batches"]:
            path = (raw / batch["file"]).resolve()
            if not path.is_relative_to(raw.resolve()):
                raise ValueError("Raw batch escapes its arm directory")
            digest = sha(path)
            for index, tid in enumerate(batch["ids"]):
                rows.append({"task_id": tid, "output_path": str(path), "output_sha256": digest,
                             "raw_batch_file": str(path), "batch_index": index, "kind": "raw_u8"})
        if [r["task_id"] for r in rows] != ids:
            raise ValueError(f"{arm}: raw task order differs from the fresh spec")
        upstream = {"path": str(meta_path), "sha256": sha(meta_path), "decoder": meta.get("decoder")}
    if [r["task_id"] for r in rows] != ids:
        raise ValueError("Output records must preserve exact fresh task IDs")
    for row, task in zip(rows, tasks):
        row["source_pos"] = task["source_pos"]
        source = spec["rebuild_contract"]["sources"][task["source_pos"]]
        row["source_path"] = source["path"]
        row["source_sha256"] = source["sha256"]
        row["source_pixel_sha256_CHW"] = _pixel_sha(spec["src_u8"][task["source_pos"]])
    return rows, upstream


def _reader():
    import torch
    from PIL import Image

    @lru_cache(maxsize=2)
    def load(path, digest, kind):
        path = Path(path)
        if sha(path) != digest:
            raise ValueError(f"Generated output file changed: {path}")
        if kind == "raw_u8":
            return torch.load(path, map_location="cpu", weights_only=False)
        with Image.open(path) as image:
            if image.size != (512, 512) or image.mode != "RGB":
                raise ValueError(f"Generated external PNG must already be RGB512: {path}")
            return torch.from_numpy(np.array(image, dtype=np.uint8)).permute(2, 0, 1).unsqueeze(0)

    def pixels(row):
        data = load(row["output_path"], row["output_sha256"], row["kind"])
        if row["kind"] == "raw_u8":
            index = row["batch_index"]
            if data["ids"][index] != row["task_id"]:
                raise ValueError("Raw payload/meta task IDs differ")
            result = data["rgb_u8"][index:index + 1]
        else:
            result = data
        validate_output_u8(result)
        return result[0]

    return pixels


def _verified_existing(path, manifest_path, evaluator_hash):
    if not path.is_file():
        return None
    provenance = read(path.with_name("eval.provenance.json"))
    data = read(path)
    if (provenance.get("status") != "complete" or provenance["output"]["sha256"] != sha(path)
            or data["inputs"]["output_manifest"]["sha256"] != sha(manifest_path)
            or data["evaluator_contract"]["evaluator_hash"] != evaluator_hash
            or len(data["rows"]) != 750):
        raise ValueError("Existing unified evaluation contract changed; refusing overwrite")
    check_evaluation_contract(data["evaluator_contract"])
    return data


def score_arm(base, arm, spec, spec_record, stack, envelope, *, batch_size=4):
    import torch
    from PIL import Image
    if batch_size < 1:
        raise ValueError("Positive scoring batch required")
    records, upstream = output_records(base, arm, spec, spec_record["sha256"])
    get_pixels = _reader()
    # Bind every observed output pixel to the original file before evaluating.
    for item in records:
        item["pixel_sha256"] = _pixel_sha(get_pixels(item))
    directory = base / "measured_unified" / arm
    manifest_path = directory / "output_manifest.json"
    manifest = {"schema": "f1_unified_output_manifest_v1", "arm": arm,
                "spec_sha256": spec_record["sha256"], "n_tasks": 750,
                "pixel_hash_layout": "uint8 CHW RGB512", "upstream": upstream, "rows": records}
    if manifest_path.is_file():
        if read(manifest_path) != manifest:
            raise ValueError(f"{arm}: frozen unified output manifest changed")
    else:
        write(manifest_path, manifest)
    output_path = directory / "eval.json"
    existing = _verified_existing(output_path, manifest_path, envelope["evaluator_hash"])
    if existing:
        return existing
    inputs = {"spec": spec_record, "output_manifest": {"path": str(manifest_path), "sha256": sha(manifest_path)}}
    partial_path = directory / "eval.partial.json"
    rows = []
    if partial_path.is_file():
        partial = read(partial_path)
        if partial["inputs"] != inputs or partial["evaluator_hash"] != envelope["evaluator_hash"]:
            raise ValueError("Interrupted unified scorer inputs changed")
        rows = partial["rows"]
        if [r["task_id"] for r in rows] != [t["task_id"] for t in spec["tasks"][:len(rows)]]:
            raise ValueError("Interrupted unified scorer task IDs changed")
    with torch.inference_mode():
        identity = float(stack.lpips_vs(spec["src_u8"][:1], spec["src_u8"][:1].float() / 255., batch=1)[0])
    if not np.isfinite(identity) or abs(identity) > 1e-6:
        raise ValueError(f"LPIPS identity failed: {identity}")
    proto = np.asarray(stack.csd_prototypes)
    refs_dino = [r.float().cpu().numpy() for r in spec["ref_dino"]]
    refs_clip = spec["ref_clip"].float().cpu().numpy()
    refd = spec["ref_dino_original"].float().cpu().numpy()
    refc = spec["ref_csd_original"].float().cpu().numpy()
    srcd = spec["src_dino"].float().cpu().numpy()
    srcc = spec["src_csd"].float().cpu().numpy()
    reference_records = spec["rebuild_contract"]["references"]
    started = time.monotonic()
    for start in range(len(rows), 750, batch_size):
        group = spec["tasks"][start:start + batch_size]
        pixels = torch.stack([get_pixels(r) for r in records[start:start + len(group)]])
        images = [Image.fromarray(x.permute(1, 2, 0).numpy()) for x in pixels]
        features = stack.extract(images, batch=batch_size)
        validate_features(features, len(group))
        df = features["dino"].float().cpu().numpy()
        cf = np.asarray(features["csd"])
        clf = features["clip"].float().cpu().numpy()
        cscores = cf @ proto.T
        source = torch.stack([spec["src_u8"][t["source_pos"]] for t in group])
        perceptual = stack.lpips_vs(pixels, source.float() / 255., batch=batch_size).cpu().tolist()
        for j, task in enumerate(group):
            index, target, pos = start + j, task["target_style_id"], task["source_pos"]
            requested = (target + 2) % 5 if arm.endswith("wrong") else target
            actual_ref = requested * 30 + index % 30
            expected_ref = target * 30 + index % 30
            ref = reference_records[actual_ref]
            style_scores = [float((df[j] @ bank.T).max()) for bank in refs_dino]
            pred = int(cscores[j].argmax())
            rows.append({"task_id": task["task_id"], "source_pos": pos,
                "src_stem": task["source_stem"], "src_artist": task["source_artist"],
                "src_style": task["source_style"], "src_style_id": 5,
                "tgt_style": task["target_style"], "tgt_style_id": target, "is_cross": True,
                "pred_class": pred, "csd_scores_5": cscores[j].tolist(),
                "style_scores_5": style_scores, "clip_scores_5": (clf[j] @ refs_clip.T).tolist(),
                "dino_c": float(df[j] @ srcd[pos]), "dino_s": style_scores[target],
                "target_top1": int(pred == target), "lpips": float(perceptual[j]),
                "target_margin": float(cscores[j, target] - np.delete(cscores[j], target).max()),
                "dT": float(cscores[j, target] - srcc[pos] @ proto[target]),
                "ref_index": actual_ref, "ref_id": ref["stem"], "ref_original_sha256": ref["sha256"],
                "expected_correct_ref_index": expected_ref, "run_target_style_id": requested,
                "inst_dino_s": float(df[j] @ refd[actual_ref]), "inst_csd": float(cf[j] @ refc[actual_ref]),
                "expected_reference_dino_s": float(df[j] @ refd[expected_ref]),
                "expected_reference_csd": float(cf[j] @ refc[expected_ref]),
                "output_pixel_sha256": records[index]["pixel_sha256"],
                "evaluator_hash": envelope["evaluator_hash"]})
        write(partial_path, {"inputs": inputs, "evaluator_hash": envelope["evaluator_hash"], "rows": rows})
        write(base / "unified_score_progress.json", {"arm": arm, "completed": len(rows), "total": 750,
              "newly_scored_elapsed_seconds": time.monotonic() - started,
              "utc": dt.datetime.now(dt.timezone.utc).isoformat()})
        if start == 0 or len(rows) % 100 < batch_size or len(rows) == 750:
            print(f"F1_UNIFIED {arm} {len(rows)}/750", flush=True)
    output = {"schema": "f1_unified_eval_v1", "arm": arm,
        "scope": "Deterministically rebuilt fresh F1; independent new scores, not historical reproduction",
        "n_total": 750, "n_cross": 750, "n_same": 0, "inputs": inputs,
        "evaluator_contract": envelope, "evaluator_hash": envelope["evaluator_hash"],
        "lpips_contract": {"schema": "f1_fresh_lpips_v1", "net": "alex", "input_range": "RGB01 -> [-1,1]",
            "model_state_sha256": envelope["contract"]["models"]["lpips"]["sha256"],
            "identity_lpips": identity, "source_pixels": envelope["contract"]["inputs"]["source_pixels"],
            "n_tasks": 750, "raw_output_manifest_sha256": sha(manifest_path)},
        "summary": {m: float(np.mean([r[m] for r in rows])) for m in
                    ("dino_c", "dino_s", "target_top1", "lpips", "inst_dino_s", "inst_csd")},
        "rows": rows}
    write(output_path, output)
    write(directory / "eval.provenance.json", {"status": "complete", "schema": "f1_unified_score_provenance_v1",
          "inputs": inputs, "evaluator_hash": envelope["evaluator_hash"],
          "output": {"path": str(output_path), "sha256": sha(output_path), "n_tasks": 750},
          "code": {"files": [{"path": str(Path(__file__)), "sha256": sha(Path(__file__))},
                   {"path": str(Path(__file__).with_name("f1_shared_protocol.py")),
                    "sha256": sha(Path(__file__).with_name("f1_shared_protocol.py"))}]},
          "elapsed_seconds": time.monotonic() - started})
    return output


def run(base, arms, *, batch_size=4):
    import torch
    from src.utils.features import FeatureStack
    base = Path(base).resolve()
    spec, record = _spec(base)
    # Explicit precision is shared across every driver and resume.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    stack = FeatureStack("cuda")
    for model in (stack.csd, stack.dino, stack.clip, stack.lpips):
        model.eval().requires_grad_(False)
    envelope = feature_contract(stack, spec)
    check_evaluation_contract(envelope)
    result = {}
    for arm in arms:
        result[arm] = score_arm(base, arm, spec, record, stack, envelope, batch_size=batch_size)["summary"]
    write(base / "unified_score_summary.json", {"scope": "fresh F1 only", "arms": result,
          "evaluator_hash": envelope["evaluator_hash"]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--arm", action="append", help="Exact completed arm; repeat (default: 12 core arms)")
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    run(args.base, args.arm or CORE_ARMS, batch_size=args.batch)


if __name__ == "__main__":
    main()
