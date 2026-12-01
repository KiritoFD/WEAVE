"""CPU identity/assembly tests for the real train-pair teacher production path."""
import hashlib
import json

import pytest
import torch

from exp.r4_recipe_tuning.continuation.teacher import (
    assemble_pool, pair_noise, paired_source_bootstrap,
    select_balanced_cross_pairs, validate_pool,
)


def _pool(sources=25):
    source = torch.arange(sources).repeat_interleave(5)
    target = torch.arange(5).repeat(sources)
    sid = torch.arange(sources) % 5
    train = {"ids": [f"training-{i}" for i in range(sources)], "sid": sid}
    pool = {"src": source, "tid": target, "same": sid[source] == target,
            "hiC": torch.zeros(sources * 5, 4, 64, 64, dtype=torch.float16),
            "hiS": torch.ones(sources * 5, 4, 64, 64, dtype=torch.float16)}
    return train, pool


def test_pair_selection_is_balanced_unique_train_only_and_reproducible():
    train, pool = _pool()
    manifest = validate_pool(train, pool)
    rows = select_balanced_cross_pairs(train, pool, per_target=10, seed=91)
    assert manifest["source_count"] == 25 and manifest["pair_count"] == 125
    assert len(rows) == len(rows.unique()) == 50
    assert not bool(pool["same"][rows].any())
    assert torch.bincount(pool["tid"][rows], minlength=5).tolist() == [10] * 5
    assert torch.equal(rows, select_balanced_cross_pairs(train, pool, per_target=10, seed=91))
    broken = {**pool, "same": ~pool["same"]}
    with pytest.raises(ValueError, match="same identity"):
        validate_pool(train, broken)


def test_pair_noise_does_not_depend_on_batch_partition_or_strength():
    rows = torch.tensor([91, 24, 6, 103])
    combined = pair_noise(rows, (4, 8, 8), 12)
    split = torch.cat([pair_noise(rows[:1], (4, 8, 8), 12), pair_noise(rows[1:], (4, 8, 8), 12)])
    assert torch.equal(combined, split)
    assert not torch.equal(combined[0], combined[1])


def test_atomic_pool_assembly_rejects_missing_rows_contract_drift_and_bad_same_identity():
    train, pool = _pool(sources=10)
    rows = torch.arange(50)
    contract = {"seed": 1, "ecore_sha256": "e", "pcore_sha256": "p"}
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    chunks = [{"rows": rows[start:start + 13], "contract_sha256": digest,
               "hiC": pool["hiC"][start:start + 13], "hiS": pool["hiS"][start:start + 13]}
              for start in range(0, len(rows), 13)]
    result = assemble_pool(train, pool, rows, chunks, contract)
    assert torch.equal(result["src"], pool["src"])
    assert torch.equal(result["tid"], pool["tid"])
    assert torch.equal(result["same"], pool["same"])
    assert result["hiC"].dtype == torch.float16 and len(result["hiC"]) == 50
    with pytest.raises(ValueError, match="cover"):
        assemble_pool(train, pool, rows, chunks[:-1], contract)
    bad = [dict(chunk) for chunk in chunks]
    bad[0]["contract_sha256"] = "different"
    with pytest.raises(ValueError, match="different contract"):
        assemble_pool(train, pool, rows, bad, contract)


def test_teacher_bootstrap_is_paired_by_true_source_and_requires_identical_pairs():
    a = [{"pair_row": i, "source_row": i // 3, "dino_c": .7, "dino_s": .5,
          "target_top1": 0., "source_lock": 1., "lpips": .4, "gray_l1": .1,
          "oklab_mean_l1": .1} for i in range(30)]
    b = [{**row, "dino_s": row["dino_s"] + .01, "target_top1": 1.} for row in a]
    result = paired_source_bootstrap(a, b, seed=1, replicates=40)
    assert result["source_clusters"] == 10
    assert result["ci95"]["dino_s"][0] > 0
    assert result["supports_style_gain"]
    with pytest.raises(ValueError, match="identical"):
        paired_source_bootstrap(a, b[1:], seed=1, replicates=40)
