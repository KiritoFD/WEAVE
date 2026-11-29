"""Targeted synthetic CPU validation; no original F1 result is constructed."""
import copy
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_lpips_repair import original_f1  # Reuse the existing frozen-schema fixture.
from exp.paper_evidence import f1_statistics as stats
from exp.paper_evidence import lpips_repair as repair


def test_cluster_multiplicity_and_equal_artist_macro_are_distinct():
    a, b = np.asarray([1., 1., 0.]), np.zeros(3)
    clustered = stats._paired_bootstrap(a, b, ["A", "A", "B"], seed=7)
    macro = stats._paired_bootstrap(a, b, ["A", "A", "B"], seed=7, macro=True)
    draws = np.random.default_rng(7).integers(0, 2, size=(2000, 2))
    expected = np.asarray([2., 0.])[draws].sum(1) / np.asarray([2, 1])[draws].sum(1)
    assert clustered["candidate"]["mean"] == pytest.approx(2 / 3)
    assert clustered["candidate"]["ci95"] == pytest.approx(np.percentile(expected, [2.5, 97.5]))
    assert macro["candidate"]["mean"] == .5
    assert macro["n_clusters"] == 2


def test_full_task_join_missing_metrics_and_original_identity(original_f1, monkeypatch):
    base, arm, spec_path, _, _, evaluation = original_f1

    def forbidden(*args, **kwargs):
        raise AssertionError("CPU statistics must not initialize LPIPS or CUDA")

    monkeypatch.setitem(sys.modules, "lpips", SimpleNamespace(LPIPS=forbidden))
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    baseline = base / "measured" / arm / "eval.json"
    candidate = base / "candidate.json"
    changed = copy.deepcopy(evaluation)
    changed["rows"] = changed["rows"][57:] + changed["rows"][:57]
    for row in changed["rows"]:
        row["dino_c"] += .1
    repair.write(candidate, changed)
    result = stats.run(spec_path=spec_path, candidate_eval=candidate, baseline_eval=baseline,
                       output=base / "statistics.json")
    metric = result["metrics"]["dino_c"]
    assert result["n_source_clusters"] == 150 and result["n_artist_clusters"] == 38
    assert metric["source_cluster"]["n_clusters"] == 150
    assert metric["artist_cluster"]["n_clusters"] == 38
    assert metric["artist_macro"]["bootstrap_draws"] == 2000
    assert metric["artist_macro"]["delta_candidate_minus_baseline"]["mean"] == pytest.approx(.1)
    assert result["metrics"]["lpips"]["status"] == "invalid"
    assert result["metrics"]["lpips"]["artist_macro"] is None
    assert result["metrics"]["inst_dino_s"]["coverage"]["candidate"]["n_missing"] == 750
    assert result["metrics"]["inst_csd"]["status"] == "missing"
    changed["rows"][0]["src_artist"] = "wrong-artist"
    repair.write(candidate, changed)
    with pytest.raises(ValueError, match="source/artist/target mapping"):
        stats.load_scores(candidate, repair.validate_spec(spec_path))


def test_lpips_requires_matching_complete_versioned_provenance(original_f1):
    base, arm, spec_path, _, _, evaluation = original_f1
    frozen = repair.validate_spec(spec_path)
    inputs = repair.preflight_arm(frozen, base, arm)
    output = inputs.eval_path.with_name(repair.OUTPUT_NAME)
    provenance_path = inputs.eval_path.with_name(repair.PROVENANCE_NAME)
    repair.write(output, evaluation)
    provenance = {**inputs.manifest, "status": "complete", "identity_lpips": 0.,
                  "model_state_sha256": "1" * 64,
                  "code": {**inputs.manifest["code"], "git_head": "a" * 40},
                  "output": {"path": str(output), "sha256": repair.sha(output), "n_tasks": 750}}
    repair.write(provenance_path, provenance)
    valid_contract = stats.lpips_contract(output, repair.sha(output), frozen)
    assert valid_contract["status"] == "valid", valid_contract
    provenance["spec"]["sha256"] = "0" * 64
    repair.write(provenance_path, provenance)
    # Keep the in-memory original spec hash separate from the deliberately changed record.
    fresh = repair.validate_spec(spec_path)
    rejected = stats.lpips_contract(output, repair.sha(output), fresh)
    assert rejected["status"] == "invalid" and "spec hash differs" in rejected["reason"]


def test_fresh_lpips_requires_common_real_pixels_features_and_output_provenance(original_f1):
    from pathlib import Path
    from exp.paper_evidence import f1_shared_protocol as shared
    from exp.paper_evidence.f1_score_unified import _pixel_sha

    base, arm, spec_path, spec, _, evaluation = original_f1
    unit = lambda n, d: torch.nn.functional.normalize(torch.ones(n, d), dim=-1)
    features = {key: unit(150, dimension) for key, dimension in shared.DIMENSIONS.items()}
    source_path = base / "original_source.jpg"
    reference_path = base / "original_reference.jpg"
    source_path.write_bytes(b"fresh source bytes")
    reference_path.write_bytes(b"fresh reference bytes")
    source_sha = repair.sha(source_path)
    reference_sha = repair.sha(reference_path)
    spec["rebuild_contract"] = {
        "schema": "f1_fresh_rebuild_v1",
        "sources": [{"path": str(source_path), "sha256": source_sha} for _ in range(150)],
        "references": [{"stem": f"ref-{i}", "path": str(reference_path), "sha256": reference_sha}
                       for i in range(150)],
    }
    spec.update(rebuild_contract={"schema": "f1_fresh_rebuild_v1"},
                src_dino=features["dino"], src_csd=features["csd"],
                ref_dino_original=features["dino"], ref_csd_original=features["csd"],
                ref_clip_original=features["clip"], ref_clip=unit(5, 512), csd_proto=unit(5, 768))
    spec["rebuild_contract"].update(sources=[{"path": str(source_path), "sha256": source_sha} for _ in range(150)],
                                     references=[{"stem": f"ref-{i}", "path": str(reference_path),
                                                  "sha256": reference_sha} for i in range(150)])
    torch.save(spec, spec_path)
    frozen = repair.validate_spec(spec_path)
    common_inputs = {
        "source_pixels": shared._tensor_record(spec["src_u8"]),
        "source_features": {k: shared._tensor_record(features[k]) for k in ("dino", "csd")},
        "original_reference_features": shared.validate_features(features, 150),
        "original_reference_pixels": [{"index": i} for i in range(150)],
        "style_order": list(shared.STYLES),
        "movement_clip_bank": shared._tensor_record(spec["ref_clip"]),
        "csd_prototypes": shared._tensor_record(spec["csd_proto"]),
    }
    payload = {"models": {name: {"source": "actual_loaded_state_dict", "n_tensors": 1,
                                 "sha256": "a" * 64} for name in ("dino", "csd", "clip", "lpips")},
               "code": {}, "packages": {}, "precision": {}, "preprocess": {}, "inputs": common_inputs}
    envelope = {"schema": shared.SCHEMA, "contract": payload, "evaluator_hash": shared._json_hash(payload)}
    raw = base / "raw" / arm / "batch_00000.pt"
    raw_sha, pixel_sha = repair.sha(raw), _pixel_sha(spec["src_u8"][0])
    manifest_rows = []
    manifest_refs = spec["rebuild_contract"]["references"]
    for index, task in enumerate(spec["tasks"]):
        ref_index = task["target_style_id"] * 30 + index % 30
        ref = manifest_refs[ref_index]
        manifest_rows.append({"task_id": task["task_id"], "source_pos": task["source_pos"],
                              "source_path": str(source_path), "source_sha256": source_sha,
                              "output_path": str(raw), "output_sha256": raw_sha,
                              "kind": "raw_u8", "batch_index": index, "pixel_sha256": pixel_sha,
                              "source_pixel_sha256_CHW": pixel_sha,
                              "ref_index": ref_index, "ref_id": ref["stem"],
                              "ref_original_sha256": ref["sha256"]})
    directory = base / "measured_unified" / "StyTr2"
    directory.mkdir(parents=True)
    manifest_path, path = directory / "output_manifest.json", directory / "eval.json"
    repair.write(manifest_path, {"schema": "f1_unified_output_manifest_v1", "arm": "StyTr2",
                                "spec_sha256": frozen.manifest["spec"]["sha256"], "n_tasks": 750,
                                "pixel_hash_layout": "uint8 CHW RGB512", "rows": manifest_rows})
    inputs = {"spec": frozen.manifest["spec"],
              "output_manifest": {"path": str(manifest_path), "sha256": repair.sha(manifest_path)}}
    fresh = copy.deepcopy(evaluation)
    fresh.update(schema="f1_unified_eval_v1", evaluator_contract=envelope, inputs=inputs,
                 arm="StyTr2", evaluator_hash=envelope["evaluator_hash"],
                 lpips_contract={"schema": "f1_fresh_lpips_v1", "net": "alex",
                                 "input_range": "RGB01 -> [-1,1]", "model_state_sha256": "a" * 64,
                                 "identity_lpips": 0., "source_pixels": common_inputs["source_pixels"],
                                 "n_tasks": 750, "raw_output_manifest_sha256": repair.sha(manifest_path)})
    for row in fresh["rows"]:
        index = int(row["task_id"].split("_")[1])
        task = spec["tasks"][index]
        ref_index = task["target_style_id"] * 30 + index % 30
        ref = manifest_refs[ref_index]
        row.update(lpips=.123, evaluator_hash=envelope["evaluator_hash"], output_pixel_sha256=pixel_sha,
                   ref_index=ref_index, ref_id=ref["stem"], ref_original_sha256=ref["sha256"])
    repair.write(path, fresh)
    sidecar = directory / "eval.provenance.json"

    def receipt():
        repair.write(sidecar, {"status": "complete", "schema": "f1_unified_score_provenance_v1", "inputs": inputs,
                               "evaluator_hash": envelope["evaluator_hash"],
                               "output": {"path": str(path), "sha256": repair.sha(path), "n_tasks": 750},
                               "code": [{"path": str(Path(stats.__file__).resolve()),
                                         "sha256": repair.sha(stats.__file__)}]})

    receipt()
    valid = stats.lpips_contract(path, repair.sha(path), frozen)
    assert valid["status"] == "valid", valid
    rows, provenance = stats.load_scores(path, frozen)
    assert len(rows) == 750 and provenance["evaluator_hash"] == envelope["evaluator_hash"]
    bad = copy.deepcopy(fresh)
    bad["rows"][0]["evaluator_hash"] = "b" * 64
    repair.write(path, bad)
    with pytest.raises(ValueError, match="row/common evaluator"):
        stats.load_scores(path, frozen)
    repair.write(path, fresh)
    changed = copy.deepcopy(fresh)
    changed["lpips_contract"]["source_pixels"]["sha256"] = "b" * 64
    changed["evaluator_contract"]["contract"]["inputs"]["source_pixels"]["sha256"] = "b" * 64
    changed["evaluator_contract"]["evaluator_hash"] = shared._json_hash(changed["evaluator_contract"]["contract"])
    changed["evaluator_hash"] = changed["evaluator_contract"]["evaluator_hash"]
    for row in changed["rows"]:
        row["evaluator_hash"] = changed["evaluator_hash"]
    repair.write(path, changed)
    rejected = stats.lpips_contract(path, repair.sha(path), frozen)
    assert rejected["status"] == "invalid" and "source pixels differ" in rejected["reason"]
