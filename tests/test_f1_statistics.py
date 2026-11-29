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
