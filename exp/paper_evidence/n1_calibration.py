"""Export twelve input-selected N0 controls from existing F1 raw RGB on CPU.

The held-out artist-balanced sources are reserved for formal H comparisons.
Nothing is generated or scored here. Structural corruption is a deterministic
PIL tile permutation of an existing correct output, with the intact output A.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .common import ROOT, read, sha, write

F1 = ROOT / "runs/paper_evidence_r3/f1/rebuilt_v1"
OUT = ROOT / "runs/paper_evidence_r3/n1_3060"
SEED = 20261130
CORRECT = "F1_CLEAVE_PE_s100"
WRONG = "F1_CLEAVE_PE_s100_wrong"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _records(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def select_controls(base, formal_manifest=None):
    """Freeze on input identities only; reserve all artist-balanced190 sources."""
    rows = _records(base / "f1_reference_contract.jsonl")
    _require(len(rows) == 750 and len({r["task_id"] for r in rows}) == 750,
             "Expected complete F1 reference contract")
    balanced_path = base / "report/artist_balanced190.json"
    balanced = read(balanced_path)
    reserved_positions = {row["source_pos"] for row in balanced["sources"]}
    _require(len(reserved_positions) == 38, "Expected 38 reserved formal sources")
    formal = read(formal_manifest) if formal_manifest else {}
    excluded_ids = {p["task_id"] for p in formal.get("pairs", [])}
    excluded_sources = {p["source_id"] for p in formal.get("pairs", [])}
    candidates = [r for r in rows if r["source_pos"] not in reserved_positions
                  and r["task_id"] not in excluded_ids and r["source_id"] not in excluded_sources]
    sources = sorted({r["source_pos"] for r in candidates}, key=lambda pos: (
        hashlib.sha256(f"{SEED}\nN0\n{pos}".encode()).hexdigest(), pos))
    _require(len(sources) >= 12, "Need twelve disjoint non-formal F1 sources")
    lookup = {(r["source_pos"], r["target_style_id"]): r for r in candidates}
    result = []
    for index, pos in enumerate(sources[:12]):
        # Each set of four controls spans four target styles; no output inspection.
        target = index % 5
        _require((pos, target) in lookup, "Selected input excluded from formal set")
        result.append(lookup[pos, target])
    return result, {"selection_rule": "SHA256(seed LF N0 LF source_pos); first 12 distinct sources outside artist_balanced190; target=index mod 5",
                    "seed": SEED, "score_access": "none", "reserved_formal_source_positions": sorted(reserved_positions),
                    "formal_manifest_sha256": sha(formal_manifest) if formal_manifest else None,
                    "reference_contract_sha256": sha(base / "f1_reference_contract.jsonl"),
                    "balanced190_sha256": sha(balanced_path)}


def _extract(base, arm, selected):
    import torch
    path = base / "raw" / arm
    meta = read(path / "meta.json")
    wanted = {r["task_id"] for r in selected}
    images, evidence = {}, {}
    for batch in meta["batches"]:
        if not (wanted & set(batch["ids"])):
            continue
        file = path / batch["file"]
        payload = torch.load(file, map_location="cpu", weights_only=False)
        _require(payload["ids"] == batch["ids"], "Raw batch/meta ID disagreement")
        rgb = payload["rgb_u8"]
        _require(rgb.dtype == torch.uint8 and rgb.ndim == 4 and rgb.shape[1] == 3,
                 "Expected original uint8 RGB batch")
        file_sha = sha(file)
        for index, tid in enumerate(payload["ids"]):
            if tid in wanted:
                images[tid] = rgb[index].permute(1, 2, 0).contiguous().numpy().copy()
                evidence[tid] = {"arm": arm, "path": str(file), "sha256": file_sha,
                                 "batch_index": index, "task_id": tid}
    _require(set(images) == wanted, "Missing selected existing raw output")
    return images, evidence


def _save_image(image, path, recovery_source):
    path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(path, format="PNG", compress_level=1)
    return {"path": str(path), "sha256": sha(path), "resolved": True,
            "rgb_hwc_sha256": hashlib.sha256(image.convert("RGB").tobytes()).hexdigest(),
            "image_side": 512, "preprocess": "PIL_RGB_BICUBIC512_lossless_PNG",
            "recovery_source": recovery_source}


def _scramble(image):
    """An explicit cyclic grid permutation; no stochastic image generation."""
    from PIL import Image
    image = image.convert("RGB")
    _require(image.size == (512, 512), "N0 output must be RGB512")
    count, tile = 4, 128
    # Every tile moves, including every corner; preserve all pixels and colors.
    permutation = [5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11, 0]
    result = Image.new("RGB", image.size)
    for destination, source in enumerate(permutation):
        sx, sy = source % count * tile, source // count * tile
        dx, dy = destination % count * tile, destination // count * tile
        result.paste(image.crop((sx, sy, sx + tile, sy + tile)), (dx, dy))
    return result, {"method": "PIL_RGB_4x4_tile_permutation", "tile_size": tile,
                    "destination_to_source_indices": permutation,
                    "pixel_multiset_preserved": True, "preserves_all_pixels": True}


def build(base=F1, output=OUT, formal_manifest=None, *, selection_only=False):
    from PIL import Image
    from .f1_reference_contract import _canonical_rgb, PREPROCESS_ID
    base, output = Path(base), Path(output)
    selected, selection = select_controls(base, formal_manifest)
    ids = [r["task_id"] for r in selected]
    if selection_only:
        return {"schema": "n0_calibration_selection_v1", "task_ids": ids, "selection": selection,
                "source_ids": [r["source_id"] for r in selected]}
    previous_path = output / "calibrations.json"
    previous = read(previous_path) if previous_path.is_file() else None
    if previous is not None:
        # N0 has not run; preserve the superseded metadata before correcting
        # canonical reference pixels to match the actual frozen F1 conditions.
        history = output / "calibration_metadata_history" / (sha(previous_path) + ".json")
        if not history.exists():
            write(history, previous)
    correct, provenance = _extract(base, CORRECT, selected)
    target_rows = selected[4:8]
    wrong, wrong_provenance = _extract(base, WRONG, target_rows)
    pairs = []
    for index, row in enumerate(selected):
        tid = row["task_id"]
        kind = ("identical", "target", "structure")[index // 4]
        pair_id = f"N0_{kind}_{index % 4 + 1:02d}"
        folder = output / "calibration_images" / pair_id
        source_path = Path(row["source_path"])
        reference_path = ROOT / row["ref_rel_path"]
        _require(sha(source_path) == row["source_rgb_sha256"], "N0 source file changed")
        _require(sha(reference_path) == row["ref_original_sha256"], "N0 reference file changed")
        with Image.open(source_path) as original:
            source = original.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)
            _require(hashlib.sha256(source.tobytes()).hexdigest() == row["spec_rgb512_sha256"],
                     "N0 source pixels differ from actual frozen F1 source")
            source_item = _save_image(source, folder / "source.png", {"path": str(source_path),
                                      "sha256": row["source_rgb_sha256"], "preprocess": "PIL_RGB_direct_BICUBIC512",
                                      "frozen_spec_rgb512_sha256": row["spec_rgb512_sha256"]})
        canonical = _canonical_rgb(reference_path)
        canonical_sha = hashlib.sha256(canonical.tobytes()).hexdigest()
        _require(canonical_sha == row["canonical_rgb_sha256"],
                 "N0 reference pixels differ from actual frozen F1 reference")
        reference = Image.fromarray(canonical)
        reference_item = _save_image(reference, folder / "reference.png", {
            "path": str(reference_path), "sha256": row["ref_original_sha256"],
            "ref_id": row["ref_id"], "preprocess": PREPROCESS_ID,
            "frozen_canonical_rgb_sha256": row["canonical_rgb_sha256"]})
        image_a = Image.fromarray(correct[tid])
        a = _save_image(image_a, folder / "a.png", provenance[tid])
        if kind == "identical":
            b = dict(a)
            expected = {"axis": "overall_winner", "winner": "TIE"}
        elif kind == "target":
            b = _save_image(Image.fromarray(wrong[tid]), folder / "b.png", wrong_provenance[tid])
            expected = {"axis": "style_winner", "winner": "A"}
        else:
            image_b, corruption = _scramble(image_a)
            b = _save_image(image_b, folder / "b.png", {"original": provenance[tid], "corruption": corruption})
            expected = {"axis": "content_winner", "winner": "A"}
        pairs.append({"pair_id": pair_id, "task_id": tid, "source_id": row["source_id"],
                      "source_artist": row["source_artist"], "track": "H-I", "layer": "calibration",
                      "target_style": row["target_style"], "target_style_id": row["target_style_id"],
                      "calibration_kind": kind, "expected": expected,
                      "images": {"source": source_item, "reference": reference_item,
                                 "candidate_a": a, "candidate_b": b},
                      "original_task_id": tid, "ref_id": row["ref_id"],
                      "reference_original_sha256": row["ref_original_sha256"]})
    _require(Counter(p["calibration_kind"] for p in pairs) == {"identical": 4, "target": 4, "structure": 4},
             "Need four controls of each kind")
    manifest = {"schema": "n0_calibration_inputs_v1", "calibrations": pairs, "n_pairs": 12,
                "artifact_revision": 2, "supersedes_manifest_sha256": sha(previous_path) if previous else None,
                "n_ordered_calls": 24, "task_ids": ids, "source_ids": [r["source_id"] for r in selected],
                "selection": selection, "generator_calls": 0, "cuda_initialized": False,
                "boundary": "Existing F1 correct/wrong control RGB; source-disjoint from reserved artist-balanced190 formal H sources; no scores inspected",
                "code_sha256": sha(Path(__file__)),
                "reference_revision_note": "Before judging, corrected displayed references to actual F1 canonical JPEG-draft/center-crop/BILINEAR512 pixels; previous metadata retained under calibration_metadata_history"}
    write(output / "calibrations.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=F1)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--formal-manifest", type=Path)
    parser.add_argument("--selection-only", action="store_true")
    args = parser.parse_args()
    result = build(args.base, args.output, args.formal_manifest, selection_only=args.selection_only)
    print(json.dumps({k: v for k, v in result.items() if k != "calibrations"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
