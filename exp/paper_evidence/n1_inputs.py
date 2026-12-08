"""Freeze N1 task IDs and CPU-materialize preserved RGB evidence.

Task selection is input-only and never inspects VLM responses. Missing source
images remain explicit unresolved records with a recovery path. No generation,
training, GPU initialization, or score-driven sampling occurs here.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .common import ROOT, read, sha, write

BASE = ROOT / "runs/paper_evidence_r3/n1_3060"
F1 = ROOT / "runs/paper_evidence_r3/f1/rebuilt_v1"
STYLES = ("Early_Renaissance", "Impressionism", "Minimalism", "Rococo", "Ukiyo_e")
SEED = 20261130
COMPARISONS = ("VC1", "VC2", "VC3", "VC4", "VI1", "HC1", "HI1")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rank_key(*parts):
    return hashlib.sha256("\n".join(map(str, (SEED, *parts))).encode()).hexdigest()


def jsonl(path):
    return [json.loads(row) for row in Path(path).read_text(encoding="utf-8-sig").splitlines() if row]


def resolve_recorded(path):
    path = Path(path)
    if path.is_file():
        return path
    text = str(path).replace("\\", "/")
    if text.startswith("/mnt/") and len(text.split("/")) > 3:
        _, _, drive, *parts = text.split("/")
        if len(drive) == 1 and drive.isalpha():
            candidate = Path(f"{drive.upper()}:/") / Path(*parts)
            if candidate.is_file():
                return candidate
    if "/WEAVE/" in text:
        return ROOT / text.split("/WEAVE/", 1)[1]
    return path


def task_rows():
    tasks = read(ROOT / "eval_protocol/tasks_750.json")["tasks"]
    require(len(tasks) == 750 and len({t["task_id"] for t in tasks}) == 750,
            "Canonical task file must contain 750 unique records")
    return tasks


def select_cross(tasks, eligible_ids=None):
    """Choose three deterministic rows in each ordered source/target stratum."""
    strata = defaultdict(list)
    for task in tasks:
        if task["is_cross"]:
            strata[(task["source_style_id"], task["target_style_id"])].append(task)
    require(len(strata) == 20 and all(len(v) == 30 for v in strata.values()),
            "Expected 20 complete 30-task ordered Cross600 strata")
    chosen, used_sources = [], set()
    for stratum in sorted(strata):
        rows = sorted(strata[stratum], key=lambda r: (rank_key("C", r["task_id"]), r["task_id"]))
        eligible = [r for r in rows if eligible_ids is None or r["task_id"] in eligible_ids]
        current = []
        for row in eligible:
            if row["source_stem"] not in used_sources:
                current.append(row)
                used_sources.add(row["source_stem"])
                if len(current) == 3:
                    break
        for row in eligible:
            if len(current) == 3:
                break
            if row not in current:
                current.append(row)
        for index, row in enumerate(current):
            chosen.append({**row, "source_id": row["source_stem"],
                           "layer": "core40" if index < 2 else "extension20"})
    require(len(chosen) == 60 and Counter(r["layer"] for r in chosen) == {"core40": 40, "extension20": 20},
            "Cross600 selection must contain exactly 40 core and 20 extension tasks")
    return chosen


def select_holdout(f1_rows, balanced, calibration):
    """Select 38 artist anchors plus 22 hash-filled rows, 12 per target."""
    allowed = {task["task_id"] for source in balanced["sources"] for task in source["tasks"]}
    bad_ids, bad_sources = set(calibration["task_ids"]), set(calibration["source_ids"])
    candidates = [r for r in f1_rows if r["task_id"] in allowed and r["task_id"] not in bad_ids
                  and r["source_id"] not in bad_sources]
    artists = defaultdict(list)
    for row in candidates:
        artists[row["artist_id"]].append(row)
    require(len(artists) == 38, "H must retain all 38 balanced artists after N0 exclusion")
    counts, selected = Counter(), []
    for artist in sorted(artists, key=lambda a: (rank_key("H-artist", a), a)):
        options = sorted(artists[artist], key=lambda r: (counts[r["target_style_id"]], rank_key("H-anchor", r["task_id"])))
        row = next(r for r in options if counts[r["target_style_id"]] < 12)
        selected.append(row)
        counts[row["target_style_id"]] += 1
    used = {r["task_id"] for r in selected}
    for row in sorted(candidates, key=lambda r: (rank_key("H-fill", r["task_id"]), r["task_id"])):
        if row["task_id"] not in used and counts[row["target_style_id"]] < 12:
            selected.append(row)
            counts[row["target_style_id"]] += 1
            used.add(row["task_id"])
    require(len(selected) == 60 and set(counts.values()) == {12}, "H selection must have 12 per target")
    require(len({r["artist_id"] for r in selected}) == 38, "H selection must cover 38 artists")
    return [{**r, "layer": "holdout60"} for r in selected]


def _source_path(task):
    return ROOT / task["source_rel_path"]


def _external_path(method, task, index):
    tid = task["task_id"]
    if method == "StyleGallery":
        name = f"{index:04d}_{hashlib.sha256(tid.encode()).hexdigest()[:10]}.png"
        candidates = (ROOT / "docs/baseline/StyleGallery/images" / name,
                      ROOT.parent / "StyleGallery_src/StyleGallery-main/sg750_run" / name)
        return next((p for p in candidates if p.is_file()), candidates[0])
    if method == "Qwen-Image-2.1-Turbo":
        return ROOT / "docs/baseline/QwenImage21Turbo/images" / (tid.replace("/", "__") + ".png")
    folder = "styleshot" if method == "StyleShot" else "seedream"
    if method == "StyleShot":
        name = f"{task['source_style']}__{task['target_style']}__{task['source_stem']}_to_{task['target_style']}.jpg"
    else:
        name = f"{task['source_style']}_{task['source_stem']}_to_{task['target_style']}.jpg"
    return ROOT / "docs/performance/images/baselines_D5_512/jpg" / folder / name


def _mean_dino(path, cross=True, expected=750):
    doc = read(path)
    rows = doc["rows"]
    require(len(rows) == expected and len({r["task_id"] for r in rows}) == expected,
            f"Workpoint requires full saved rows: {path}")
    rows = [r for r in rows if r.get("is_cross", True)] if cross else rows
    if cross and not all(r["task_id"].startswith("f1_") for r in doc["rows"]):
        require(len(rows) == 600, "Workpoint selection requires complete Cross600")
    return float(np.mean([r["dino_c"] for r in rows]))


def _choose(items, anchor, rule):
    selected = min(items, key=lambda x: (abs(x["dino_c"] - anchor), x["tie_order"]))
    return {"status": "frozen", "arm": selected["arm"], "dino_c": selected["dino_c"],
            "baseline_dino_c": anchor, "delta_c": selected["dino_c"] - anchor,
            "rule": rule, "candidates": items, "score_access": "complete saved DINO-C only; no VLM votes"}


def select_workpoints():
    compact_path = ROOT / "runs/paper_evidence_r3/s1/input_cache/cleave_rows.json"
    compact = read(compact_path)
    sg_path = ROOT / "docs/baseline/StyleGallery/eval_stylegallery.json"
    sg_anchor = _mean_dino(sg_path)
    p_rows = []
    for item in compact:
        if not item["arm"].startswith("P8_CLEAVE_Final_s"):
            continue
        rows = [r for r in item["rows"] if r["is_cross"]]
        require(len(rows) == 600, "P arm Cross600 incomplete")
        p_rows.append({"arm": item["arm"], "dino_c": float(np.mean([r["dino_c"] for r in rows])),
                       "tie_order": int(item["arm"].rsplit("s", 1)[1]), "score_path": item["source"],
                       "score_sha256": item["sha256"]})
    require(p_rows, "No frozen P-arm metric records")
    vc2 = _choose(p_rows, sg_anchor, "nearest complete Cross600 DINO-C to SG; ties weaker P edit")
    vc2.update(baseline_score_sha256=sha(sg_path), compact_score_sha256=sha(compact_path))

    matched_path = ROOT / "runs/paper_evidence_r3/s2/matched_one/matched_one_metrics.json"
    matched = read(matched_path)
    matched_sg_path = ROOT / "docs/archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/evidence/s2_matched_one_instance.json"
    matched_sg = read(matched_sg_path)["sg_rescored"]["cross600"]["dino_c"]["mean"]
    vi_items = [{"arm": name, "dino_c": value["metrics"]["dino_c"]["cross600"]["mean"],
                 "tie_order": -int(name.rsplit("_", 1)[1]), "score_path": str(matched_path),
                 "score_sha256": sha(matched_path)} for name, value in matched["arms"].items()]
    vi1 = _choose(vi_items, matched_sg, "nearest shared-score Cross600 DINO-C to SG; ties higher tau/weaker edit")
    vi1["baseline_score_sha256"] = sha(matched_sg_path)
    points = {"VC1": {"status": "frozen", "arm": "P9_E_A0_l075", "rule": "fixed E lambda .75"},
              "VC2": vc2,
              "VC3": {"status": "frozen", "arm": "P8_CLEAVE_Final_s125", "rule": "fixed P s1.25"},
              "VC4": {"status": "frozen", "arm": "P8_CLEAVE_Final_s072", "rule": "fixed P s.72"},
              "VI1": vi1}
    sg_f1 = F1 / "measured_unified/F1_StyleGallery/eval.json"
    choices = (("HC1", [f"F1_CLEAVE_E_l{x}" for x in ("050", "075", "100")] +
                        [f"F1_CLEAVE_PE_s{x}" for x in ("060", "085", "100", "150")]),
               ("HI1", [f"F1_CLEAVE_One_t{x}" for x in ("35", "50", "65")]))
    for pair_id, arms in choices:
        rule = ("nearest complete F1-750 DINO-C to unified SG; ties E branch first then weaker edit" if pair_id == "HC1"
                else "nearest complete F1-750 DINO-C to unified SG; ties higher tau/weaker edit")
        if not sg_f1.is_file():
            points[pair_id] = {"status": "pending_full_F1_SG_score", "arm": None, "candidate_arms": arms,
                               "rule": rule, "required_score": str(sg_f1),
                               "production_plan": "Wait for current F1 SG750 generation, unified scoring, and report; rerun CPU workpoint freezer"}
            continue
        anchor = _mean_dino(sg_f1, cross=False)
        candidates = []
        for index, arm in enumerate(arms):
            score = F1 / "measured_unified" / arm / "eval.json"
            tie = -int(arm.rsplit("t", 1)[1]) if pair_id == "HI1" else index
            candidates.append({"arm": arm, "dino_c": _mean_dino(score, cross=False), "tie_order": tie,
                               "score_path": str(score), "score_sha256": sha(score)})
        points[pair_id] = _choose(candidates, anchor, rule)
        points[pair_id]["baseline_score_sha256"] = sha(sg_f1)
    return points


def _image_item(path, *, recovery=None, expected_pixel=None, expected_file_sha=None,
                destination=None, preprocess=None):
    path = resolve_recorded(path)
    dest = Path(destination) if destination else path
    recovery = recovery or {"path": str(path)}
    if not path.is_file():
        return {"path": str(dest), "resolved": False, "sha256": None, "image_side": 512,
                "recovery_source": recovery,
                "production_plan": "Recover exact existing RGB/raw batch by recorded task ID; no substitutions"}
    if expected_file_sha is not None:
        require(sha(path) == expected_file_sha, f"Frozen image file SHA mismatch: {path}")
    with Image.open(path) as original:
        image = original.convert("RGB")
        if image.size != (512, 512):
            image = image.resize((512, 512), Image.Resampling.BICUBIC)
        pixels = hashlib.sha256(image.tobytes()).hexdigest()
        require(expected_pixel is None or pixels == expected_pixel, f"Frozen condition RGB hash mismatch: {path}")
        if destination:
            dest.parent.mkdir(parents=True, exist_ok=True)
            image.save(dest, format="PNG", compress_level=1)
    return {"path": str(dest), "resolved": True, "sha256": sha(dest), "rgb_hwc_sha256": pixels,
            "image_side": 512, "preprocess": "PIL RGB; BICUBIC512 if needed; lossless PNG",
            "condition_preprocess": preprocess, "recovery_source": recovery}


def export_raw(raw, tasks, directory):
    """Export selected existing RGB tensors once per intersecting raw batch."""
    import torch
    meta_path = raw / "meta.json"
    wanted = {r["task_id"] for r in tasks}
    if not meta_path.is_file():
        return {tid: {"path": str(directory / (rank_key(tid) + ".png")), "resolved": False,
                      "sha256": None, "recovery_source": {"raw_directory": str(raw), "task_id": tid},
                      "production_plan": "Resolve exact raw RGB batch or preserved z_final/S10; inspect queue before any GPU generation"}
                for tid in wanted}
    torch.set_num_threads(1)
    meta = read(meta_path)
    out = {}
    for batch in meta.get("batches", []):
        if not (wanted & set(batch["ids"])):
            continue
        file = raw / batch["file"]
        if not file.is_file():
            continue
        payload = torch.load(file, map_location="cpu", weights_only=False)
        require(payload["ids"] == batch["ids"], f"Raw image ID mismatch in {file}")
        file_sha = sha(file)
        for index, tid in enumerate(payload["ids"]):
            if tid not in wanted:
                continue
            image = Image.fromarray(payload["rgb_u8"][index].permute(1, 2, 0).contiguous().numpy())
            dest = directory / (rank_key(tid) + ".png")
            dest.parent.mkdir(parents=True, exist_ok=True)
            image.save(dest, format="PNG", compress_level=1)
            out[tid] = {"path": str(dest), "resolved": True, "sha256": sha(dest),
                        "rgb_hwc_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                        "image_side": 512, "preprocess": "existing uint8 RGB512 raw; lossless PNG",
                        "recovery_source": {"path": str(file), "sha256": file_sha,
                                            "meta_sha256": sha(meta_path), "batch_index": index, "task_id": tid}}
    for tid in wanted - set(out):
        out[tid] = {"path": str(directory / (rank_key(tid) + ".png")), "resolved": False,
                    "sha256": None, "recovery_source": {"raw_directory": str(raw), "task_id": tid},
                    "production_plan": "Recover exact saved output; meta without batch RGB is insufficient"}
    return out


def _dhash(path):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
    return np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes()


def _near(a, b):
    return sum((x ^ y).bit_count() for x, y in zip(a, b)) <= 6


def build_montages(base, formal_tasks, sg_reference_paths):
    """Select three admissible original artworks by medoid + farthest coverage."""
    import torch
    torch.set_num_threads(1)
    refs = read(ROOT / "eval_protocol/references_v1.json")["references"]
    feature_path = ROOT / "eval_protocol/cache/references_v1_features.pt"
    features = torch.load(feature_path, map_location="cpu", weights_only=False)["styles"]
    f1_rows = jsonl(F1 / "f1_reference_contract.jsonl")
    f1_by_id = {r["task_id"]: r for r in f1_rows}
    known = {Path(v).stem for v in sg_reference_paths.values()}
    known.update(f1_by_id[tid]["ref_id"] for tid in (read(BASE / "calibrations.json")["task_ids"]))
    sg_reference_files = {Path(v).stem: resolve_recorded(v) for v in sg_reference_paths.values()}
    content = json.loads((ROOT / "runs/paper_evidence_r3/s1/input_cache/comparison.json").read_text(encoding="utf-8"))
    s2_refs = read(ROOT / "runs/paper_evidence_r3/s2/matched_one_instance_comparison.remote.json")["reference_hashes"]
    sg_reference_files.update({Path(record["id"]).stem: ROOT / "datasets/wikiart_new_512" / style / (record["id"] + ".jpg")
                               for style, record in s2_refs.items()})
    for records in read(ROOT / "eval_protocol/references_v1.json")["references"].values():
        for item in records:
            if item["stem"] in known:
                sg_reference_files[item["stem"]] = ROOT / item["rel_path"]
    for baseline in content.get("baselines", []):
        if baseline.get("name") != "Seedream 4.5":
            continue
        # Its known five fixed originals are recorded by the canonical baseline manifest.
        seedream_manifest = ROOT / "docs/baseline/StyleGallery/sg750_manifest.csv"
        with seedream_manifest.open(encoding="utf-8-sig", newline="") as stream:
            seedream_rows = list(csv.DictReader(stream))
        # All methods in the development table used the same five fixed class references.
        for style in STYLES:
            row = next(r for r in seedream_rows if r["target_style"] == style)
            p = resolve_recorded(row["style_paths"].split(";")[0])
            known.add(p.stem)
            sg_reference_files[p.stem] = p
    for task in formal_tasks:
        if task["task_id"].startswith("f1_"):
            row = f1_by_id[task["task_id"]]
            known.add(row["ref_id"])
    output, decisions = {}, {}
    for style in STYLES:
        exclusions = []
        baselines = list(sg_reference_files.values())
        formal_refs = []
        for task in formal_tasks:
            if task.get("target_style") == style and task["task_id"].startswith("f1_"):
                formal_refs.append(resolve_recorded(f1_by_id[task["task_id"]]["ref_path"]))
        blocked = baselines + formal_refs
        hashes = [_dhash(p) for p in blocked if p.is_file()]
        eligible = []
        for index, row in enumerate(refs[style]):
            image = ROOT / row["rel_path"]
            if not image.is_file() or sha(image) != row["sha256"]:
                exclusions.append({"id": row["stem"], "reason": "original missing or SHA mismatch"})
                continue
            if row["stem"] in known or any(_near(_dhash(image), h) for h in hashes):
                exclusions.append({"id": row["stem"], "reason": "known reference input or dHash64 Hamming distance <=6"})
                continue
            eligible.append(index)
        dest = base / "movement_examples" / f"{style}.png"
        if len(eligible) < 3:
            output[style] = {"path": str(dest), "resolved": False, "sha256": None,
                             "recovery_source": {"eligible_count": len(eligible), "exclusions": exclusions},
                             "production_plan": "Acquire three admissible original RGB works; never use generated substitutes"}
            continue
        vectors = features[style]["dino_cls"].float().numpy()
        require(vectors.shape == (30, 384), "DINO feature cache does not align to 30 original references")
        vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        distance = 1 - vectors @ vectors.T
        medoid = min(eligible, key=lambda i: (float(distance[i, eligible].mean()), rank_key("medoid", refs[style][i]["stem"])))
        selected = [medoid]
        while len(selected) < 3:
            remaining = [i for i in eligible if i not in selected]
            selected.append(min(remaining, key=lambda i: (-float(distance[i, selected].min()),
                                                           rank_key("coverage", refs[style][i]["stem"]))))
        canvas = Image.new("RGB", (512, 512), (242, 242, 242))
        positions = ((0, 0), (256, 0), (128, 256))
        works = []
        for index, position in zip(selected, positions):
            row = refs[style][index]
            with Image.open(ROOT / row["rel_path"]) as original:
                thumb = original.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)
            canvas.paste(thumb, position)
            works.append({**row, "display_rgb256_sha256": hashlib.sha256(thumb.tobytes()).hexdigest()})
        dest.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(dest, format="PNG", compress_level=1)
        output[style] = {"path": str(dest), "resolved": True, "sha256": sha(dest),
                         "rgb_hwc_sha256": hashlib.sha256(canvas.tobytes()).hexdigest(),
                         "image_side": 512, "preprocess": "3 originals, each BICUBIC256, fixed 512 montage, lossless PNG",
                         "recovery_source": {"works": works, "exclusions": exclusions,
                             "feature_cache_sha256": sha(feature_path),
                             "rule": "DINO L2 cls medoid then greedy farthest-point coverage; SHA tie breaks"}}
        decisions[style] = output[style]["recovery_source"]
    write(base / "movement_examples.json", {"schema": "n1_movement_examples_v1", "styles": output,
          "known_reference_ids_excluded": sorted(known), "selection": decisions,
          "near_duplicate_rule": "dHash64 Hamming distance <=6 from known fixed SG and formal H references"})
    return output


def _sg_rows():
    with (ROOT / "docs/baseline/StyleGallery/sg750_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        return {r["task_id"]: r for r in csv.DictReader(stream)}


def _raw_candidates(arm, ids, output):
    return export_raw(ROOT / "runs/v35_final/raw" / arm, ids, output)


def _pair_rows(pair_id, selected, tasks, examples, points, *, materialize):
    indices = {t["task_id"]: i for i, t in enumerate(tasks)}
    sg = _sg_rows()
    f1_rows = {r["task_id"]: r for r in jsonl(F1 / "f1_reference_contract.jsonl")} if any(
        r["task_id"].startswith("f1_") for r in selected) else {}
    f1_images = {}
    if f1_rows:
        with (F1 / "sg_fresh_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
            f1_images = {r["task_id"]: r for r in csv.DictReader(stream)}
    point = points[pair_id]
    if point.get("status") != "frozen":
        return []
    arm = point["arm"]
    if pair_id in ("VC1", "VC2", "VC3", "VC4"):
        ours_arm = arm
        ext = {"VC1": "Qwen-Image-2.1-Turbo", "VC2": "StyleGallery",
               "VC3": "StyleShot", "VC4": "Seedream 4.5"}[pair_id]
        ours = _raw_candidates(ours_arm, selected, BASE / "images" / ours_arm) if materialize else {}
        results = []
        for task in selected:
            i = indices[task["task_id"]]
            source = _source_path(task)
            ext_path = _external_path(ext, task, i)
            a_path = BASE / "images" / ours_arm / (rank_key(task["task_id"]) + ".png")
            if task["task_id"] not in ours and materialize:
                ours = _raw_candidates(ours_arm, selected, BASE / "images" / ours_arm)
            a = ours.get(task["task_id"], {"path": str(a_path), "resolved": False, "sha256": None,
                "recovery_source": {"raw_directory": str(ROOT / "runs/v35_final/raw" / ours_arm), "task_id": task["task_id"]},
                "production_plan": "Recover matching raw batch or preserved latent; serialize GPU work after active queue"})
            b = _image_item(ext_path, recovery={"method": ext, "expected_path": str(ext_path),
                                                "task_id": task["task_id"], "index": i}) if materialize else {
                "path": str(ext_path), "resolved": ext_path.is_file(), "sha256": sha(ext_path) if ext_path.is_file() else None}
            src = _image_item(source, recovery={"task_id": task["task_id"], "source_sha256": task["source_sha256"]})
            results.append({"pair_id": pair_id, "task_id": task["task_id"], "source_id": task["source_stem"],
                            "source_artist": task.get("source_artist"), "track": "C", "layer": task["layer"],
                            "target_style": task["target_style"],
                            "images": {"source": src, "reference": examples[task["target_style"]],
                                       "candidate_a": a, "candidate_b": b},
                            "comparison": {"CLEAVE": ours_arm, "external": ext}})
        return results

    if pair_id == "VI1":
        ours_arm = arm
        matched_dir = ROOT / "runs/paper_evidence_r3/s2/matched_one"
        ours = export_raw(matched_dir / "raw" / ours_arm, selected, BASE / "images" / ours_arm) if materialize else {}
        sg_root = ROOT.parent / "StyleGallery_src/StyleGallery-main/sg750_run"
        results = []
        for task in selected:
            i = indices[task["task_id"]]
            ref = resolve_recorded(sg[task["task_id"]]["style_paths"].split(";")[0])
            ref_sha = sha(ref) if ref.is_file() else None
            sg_path = sg_root / f"{i:04d}_{hashlib.sha256(task['task_id'].encode()).hexdigest()[:10]}.png"
            a = ours.get(task["task_id"], {"path": str(BASE / "images" / ours_arm / (rank_key(task["task_id"]) + ".png")),
                "resolved": False, "sha256": None, "recovery_source": {"raw_directory": str(matched_dir / "raw" / ours_arm),
                "task_id": task["task_id"]}, "production_plan": "Recover exact matched V36 raw batch; do not regenerate"})
            results.append({"pair_id": pair_id, "task_id": task["task_id"], "source_id": task["source_stem"],
                "track": "I", "layer": task["layer"], "target_style": task["target_style"],
                "images": {"source": _image_item(_source_path(task), recovery={"source_sha256": task["source_sha256"]}),
                    "reference": _image_item(ref, expected_file_sha=ref_sha,
                    recovery={"StyleGallery_fixed_reference": str(ref), "sha256": ref_sha, "task_id": task["task_id"]}),
                    "candidate_a": a, "candidate_b": _image_item(sg_path,
                    recovery={"method": "StyleGallery", "task_id": task["task_id"], "expected_index": i})}})
        return results

    # Artist-holdout inputs use the recovered F1 source/reference contract.
    results = []
    if pair_id == "HC1":
        ours = export_raw(F1 / "raw" / arm, selected, BASE / "images" / arm) if materialize else {}
        sg_exec = F1 / "sg_artist750/execution.jsonl"
        sg = {r["task_id"]: resolve_recorded(r["result"]) for r in jsonl(sg_exec)
              if r.get("success") and r.get("returncode") == 0} if sg_exec.is_file() else {}
    else:
        ours = export_raw(F1 / "raw" / arm, selected, BASE / "images" / arm) if materialize else {}
        sg_exec = F1 / "sg_artist750/execution.jsonl"
        sg = {r["task_id"]: resolve_recorded(r["result"]) for r in jsonl(sg_exec)
              if r.get("success") and r.get("returncode") == 0} if sg_exec.is_file() else {}
    for task in selected:
        row = f1_rows[task["task_id"]]
        image_row = f1_images[task["task_id"]]
        source_image_path = resolve_recorded(image_row["source_path"])
        reference_image_path = resolve_recorded(image_row["style_paths"])
        a = ours.get(task["task_id"], {"path": str(BASE / "images" / arm / (rank_key(task["task_id"]) + ".png")),
            "resolved": False, "sha256": None, "recovery_source": {"raw_directory": str(F1 / "raw" / arm),
            "task_id": task["task_id"]}, "production_plan": "Recover exact RGB or latent from saved F1 batch"})
        bpath = sg.get(task["task_id"], ROOT / "docs/baseline/StyleGallery/images" / "missing_f1_sg.png")
        b = _image_item(bpath, recovery={"method": "F1 StyleGallery", "task_id": task["task_id"],
                                         "execution_manifest": str(sg_exec)}) if materialize else {
            "path": str(bpath), "resolved": bpath.is_file(), "sha256": sha(bpath) if bpath.is_file() else None}
        source = _image_item(source_image_path, expected_pixel=row["spec_rgb512_sha256"],
                             expected_file_sha=image_row["source_png_sha256"],
                             recovery={"f1_task_id": task["task_id"], "original_source_sha256": row["source_rgb_sha256"],
                                       "spec_rgb512_sha256": row["spec_rgb512_sha256"],
                                       "original_source_path": row["source_path"]})
        reference = _image_item(reference_image_path, expected_pixel=row["canonical_rgb_sha256"],
                                expected_file_sha=image_row["ref_png_sha256"],
                                recovery={"f1_task_id": task["task_id"], "ref_id": row["ref_id"],
                                          "ref_original_sha256": row["ref_original_sha256"],
                                          "canonical_rgb_sha256": row["canonical_rgb_sha256"],
                                          "preprocess": row["preprocess_id"], "original_ref_path": row["ref_path"]})
        track = "H-I" if pair_id == "HI1" else "H-C"
        results.append({"pair_id": pair_id, "task_id": task["task_id"], "source_id": row["source_id"],
            "source_artist": row["artist_id"], "track": track, "layer": "holdout60",
            "target_style": task["target_style"], "comparison": {"CLEAVE": arm, "external": "StyleGallery"},
            "images": {"source": source, "reference": reference if track == "H-I" else examples[task["target_style"]],
                       "candidate_a": a, "candidate_b": b}})
    return results


def build(base=BASE, *, materialize=True):
    base = Path(base)
    calibration = read(base / "calibrations.json")
    require(len(calibration["calibrations"]) == 12, "N0 calibration set must contain 12 pairs")
    tasks = task_rows()
    baseline_available = {"Qwen-Image-2.1-Turbo": [], "StyleGallery": [], "StyleShot": [], "Seedream 4.5": []}
    for index, task in enumerate(tasks):
        for method in baseline_available:
            if _external_path(method, task, index).is_file():
                baseline_available[method].append(task["task_id"])
    # Task IDs are frozen independently of output availability. Missing external
    # RGB is recorded per role below; dropping rows would alter the preregistered
    # style-stratum sample and its 40+20 core/extension blocks.
    eligible = set.intersection(*(set(v) for v in baseline_available.values()))
    cross = select_cross(tasks)
    f1_contract = jsonl(F1 / "f1_reference_contract.jsonl")
    balanced = read(F1 / "report/artist_balanced190.json")
    holdout = select_holdout(f1_contract, balanced, calibration)
    points = select_workpoints()
    sg_manifest = _sg_rows()
    sg_references = {style: sg_manifest[next(t["task_id"] for t in tasks if t["target_style"] == style)]["style_paths"].split(";")[0]
                     for style in STYLES}
    examples = build_montages(base, holdout, sg_references)
    selected = {name: cross for name in COMPARISONS[:5]}
    selected["HC1"] = holdout
    selected["HI1"] = holdout
    formal = []
    for pair_id in COMPARISONS:
        if points[pair_id].get("status") != "frozen":
            # Preserve a fully specified selection and output recovery plan while
            # the already-running F1 SG queue computes its frozen score rows.
            provisional = ("F1_CLEAVE_E_l075" if pair_id == "HC1" else "F1_CLEAVE_One_t50")
            saved = points[pair_id]
            formal.extend(_pair_rows(pair_id, selected[pair_id], tasks, examples,
                                     {**points, pair_id: {"status": "frozen", "arm": provisional}},
                                     materialize=materialize))
            for row in formal[-len(selected[pair_id]):]:
                row["workpoint_status"] = saved
                row["images"]["candidate_a"].update(resolved=False, sha256=None,
                    production_plan="Working point selection is pending complete F1 SG750 DINO-C; rerun n1_inputs CPU to replace provisional path")
        else:
            formal.extend(_pair_rows(pair_id, selected[pair_id], tasks, examples, points, materialize=materialize))
    require(len(formal) == 420 and len({(r["pair_id"], r["task_id"]) for r in formal}) == 420,
            "N1 requires seven comparisons of 60 unique task pairs")
    formal_ids = {r["task_id"] for r in formal}
    calibration_ids = {r["task_id"] for r in calibration["calibrations"]}
    require(not formal_ids & calibration_ids, "N0 and formal task IDs overlap")
    manifest = {"schema": "n1_vlm_inputs_v1", "selection_seed": SEED,
        "selection": {"class_instance_rule": "3 input-only SHA-ranked tasks in each of 20 source-target style strata; first two strata rows form core40, third extension20; task selection independent of RGB output presence",
                      "artist_rule": "one task for each of 38 artists then hash fill to 12 per target; excludes 12 N0 sources and tasks",
                      "external_rgb_availability": {name: {"n_present": len(ids), "missing": 750-len(ids)}
                                                     for name, ids in baseline_available.items()},
                      "common_external_rgb_tasks": len(eligible),
                      "selection_available_task_ids_sha256": hashlib.sha256("\n".join(sorted(eligible)).encode()).hexdigest(),
                      "formal_pair_count": 420, "ordered_call_count": 840},
        "workpoints": points, "comparison_plan": {
            "VC1": "E lambda .75 vs Qwen-Image-2.1-Turbo", "VC2": "selected P branch point vs StyleGallery",
            "VC3": "P s1.25 vs StyleShot", "VC4": "P s.72 vs Seedream 4.5",
            "VI1": "selected Matched-One tau vs StyleGallery with same original reference",
            "HC1": "selected F1 closed arm vs F1 StyleGallery with shared movement montage",
            "HI1": "selected F1 One arm vs F1 StyleGallery with exact same per-task reference"},
        "montage_path": str(base / "movement_examples.json"), "pairs": formal,
        "calibrations": calibration["calibrations"], "calibration_manifest_sha256": sha(base / "calibrations.json"),
        "n_formal_pairs": len(formal), "n_calibrations": 12, "n_ordered_calls": 840,
        "source_disjoint_n0_h": True, "generated_images": 0, "cuda_initialized": False,
        "coverage": {"formal_tasks": len(formal_ids), "unique_sources": len({p["source_id"] for p in formal}),
                     "holdout_tasks": len(holdout), "holdout_artists": len({r["artist_id"] for r in holdout}),
                     "holdout_target_counts": dict(Counter(r["target_style"] for r in holdout)),
                     "unresolved_images": sum(not image.get("resolved") for p in formal + calibration["calibrations"]
                                              for image in p["images"].values())},
        "code_sha256": sha(Path(__file__)),
        "missing_output_policy": "Keep all selected task IDs and exact recovery path; do not replace difficult/missing examples."
    }
    write(base / "inputs_manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--no-materialize", action="store_true")
    args = parser.parse_args()
    report = build(args.base, materialize=not args.no_materialize)
    print(json.dumps({k: v for k, v in report.items() if k not in ("pairs", "calibrations")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
