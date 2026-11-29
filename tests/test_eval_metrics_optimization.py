"""Exact statistical parity for report-local bootstrap preparation reuse."""
from __future__ import annotations

import numpy as np
import pytest

from src.eval import metrics


def _reference_ci(values, clusters, *, n_boot=64, seed=17, draws=None):
    """Frozen pre-refactor scalar algorithm; preserve duplicate source draws."""
    values, clusters = np.asarray(values, float), np.asarray(clusters, str)
    names, inverse = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(names))
    counts = np.bincount(inverse, minlength=len(names))
    if draws is None:
        draws = np.random.default_rng(seed).integers(0, len(names), size=(n_boot, len(names)))
    sampled = sums[draws].sum(1) / counts[draws].sum(1).clip(min=1)
    lo, hi = np.percentile(sampled, [2.5, 97.5])
    return {"mean": float(values.mean()), "ci95": [float(lo), float(hi)],
            "n": len(values), "n_clusters": len(names),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def _rows():
    rng = np.random.default_rng(47)
    rows = []
    for source in range(150):
        sid = source % 5
        for tid, style in enumerate(metrics.STYLES):
            scores, clip = rng.random(5).tolist(), rng.random(5).tolist()
            rows.append({
                "task_id": f"source_{source:03d}/{style}", "src_stem": f"source_{source:03d}",
                "src_style": metrics.STYLES[sid], "src_style_id": sid,
                "tgt_style": style, "tgt_style_id": tid, "is_cross": sid != tid,
                "style_scores_5": scores, "clip_scores_5": clip,
                "dino_s": scores[tid], "dino_c": float(rng.random()),
                "lpips": float(rng.random()), "target_top1": int(rng.integers(2)),
                "target_margin": float(rng.normal()), "dT": float(rng.normal()),
            })
    return rows


@pytest.mark.parametrize("supplied_draws", [False, True])
def test_scalar_bootstrap_exact_parity_with_uneven_source_multiplicity(supplied_draws):
    values = [1.0, 2.0, -0.25, -3.0, 0.125, 0.5]
    clusters = ["b", "b", "a", "c", "c", "c"]
    draws = np.array([[0, 0, 1], [2, 2, 2], [0, 1, 2]]) if supplied_draws else None
    assert metrics.bootstrap_source_ci(values, clusters, n_boot=64, seed=17, draws=draws) == (
        _reference_ci(values, clusters, draws=draws))


def test_full750_summary_reuses_draws_and_matches_every_legacy_interval(monkeypatch):
    rows = _rows()
    original_rng, calls = np.random.default_rng, []

    def counted_rng(seed):
        calls.append(seed)
        return original_rng(seed)

    monkeypatch.setattr(np.random, "default_rng", counted_rng)
    report = metrics.summarize_rows(rows, require_full=True, n_boot=64, seed=17)
    # The complete report uses 150-, 120- and 30-source groups. Each reuses
    # identical seeded draws; no persistent cache or cross-report coupling.
    assert calls == [17, 17, 17]
    monkeypatch.setattr(np.random, "default_rng", original_rng)
    enriched = metrics.enrich_rows(rows, require_full=True)
    cross = [row for row in enriched if row["is_cross"]]
    groups = [(report["cross600"], cross),
              (report["same150"], [row for row in enriched if not row["is_cross"]])]
    groups.extend((report["per_target"][style], [row for row in cross if row["tgt_style"] == style])
                  for style in metrics.STYLES)
    groups.extend((report["routes"][f"{source}->{target}"],
                   [row for row in cross if row["src_style"] == source and row["tgt_style"] == target])
                  for source in metrics.STYLES for target in metrics.STYLES if source != target)
    for block, group in groups:
        for key, actual in block["source_ci"].items():
            assert actual == _reference_ci([row[key] for row in group], [row["src_stem"] for row in group])
        for key, actual in block["means"].items():
            values = [row[key] for row in group if key in row]
            assert actual == (float(np.mean(values)) if values else None)


def test_partial_summary_preserves_missing_metric_policy():
    rows = _rows()[:15]
    del rows[1]["lpips"]
    report = metrics.summarize_rows(rows, n_boot=64, seed=17)
    assert "lpips" not in report["cross600"]["source_ci"]
    expected = np.mean([row["lpips"] for row in rows if row["is_cross"] and "lpips" in row])
    assert report["cross600"]["means"]["lpips"] == expected
    assert report["routes"]["Rococo->Ukiyo_e"] == {"n": 0, "means": {}, "source_ci": {}}


def test_paired_intervals_keep_task_join_and_share_one_draw_sequence(monkeypatch):
    rows_a = _rows()
    rows_b = [dict(row, dino_c=row["dino_c"] - 0.005 * (index % 3))
              for index, row in enumerate(rows_a)]
    original_rng, calls = np.random.default_rng, []

    def counted_rng(seed):
        calls.append(seed)
        return original_rng(seed)

    monkeypatch.setattr(np.random, "default_rng", counted_rng)
    actual = metrics.paired_cluster_ci(rows_a, list(reversed(rows_b)),
                                      metrics=("target_top1", "dino_c"), n_boot=64, seed=17)
    assert calls == [17]
    monkeypatch.setattr(np.random, "default_rng", original_rng)
    pairs = [(a, b) for a, b in zip(rows_a, rows_b) if a["is_cross"]]
    for key in actual:
        assert actual[key] == _reference_ci(
            [float(a[key]) - float(b[key]) for a, b in pairs], [a["src_stem"] for a, _ in pairs])
