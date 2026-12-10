"""Metric enrichment, target specificity, target-switch response and statistics.

Pure functions over per-task rows. No model, GPU or filesystem dependency.
Bootstrap resamples SOURCE clusters with replacement and keeps duplicate draws.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

import numpy as np

STYLES = ("Early_Renaissance", "Impressionism", "Minimalism", "Rococo", "Ukiyo_e")
QUALITY = ("dino_s", "dino_c", "lpips", "target_top1", "target_margin", "dT",
           "G", "clip_s", "style_affinity", "pred_eq_src", "pred_eq_imp", "extra_specificity")
CI_METRICS = ("target_top1", "target_margin", "dT", "G", "dino_s",
              "clip_s", "style_affinity", "dino_c", "lpips")


def _styles(styles=None):
    values = tuple(STYLES if styles is None else styles)
    if len(values) != 5 or len(set(values)) != 5:
        raise ValueError("exactly five unique style names in score order required")
    return values


def enrich_rows(rows: Iterable[Mapping], styles=None, *, require_full=False,
                expected_sources: int = 150) -> list[dict]:
    """Add G, clip_s and style_affinity; validate the score vectors."""
    styles = _styles(styles)
    out, ids, per_source = [], set(), defaultdict(set)
    for row in rows:
        r = dict(row)
        tid = r.get("task_id")
        if tid is None or tid in ids:
            raise ValueError(f"missing/duplicate task_id: {tid!r}")
        ids.add(tid)
        sv = r.get("style_scores_5")
        cv = r.get("clip_scores_5")
        if not isinstance(sv, (list, tuple)) or len(sv) != 5:
            raise ValueError("style_scores_5 must have five entries")
        if not isinstance(cv, (list, tuple)) or len(cv) != 5:
            raise ValueError("clip_scores_5 must have five entries")
        ti = styles.index(r["tgt_style"]) if r["tgt_style"] in styles else None
        if ti is None:
            raise ValueError(f"unknown target style {r['tgt_style']!r}")
        others = [v for j, v in enumerate(sv) if j != ti]
        r["G"] = float(sv[ti] - np.mean(others))
        r["extra_specificity"] = [float(sv[ti] - v) for j, v in enumerate(sv) if j != ti]
        r["clip_s"] = float(cv[ti])
        r["style_affinity"] = float((r["dino_s"] + r["clip_s"]) / 2.0)
        if "pred_class" not in r and "csd_scores_5" in r and len(r["csd_scores_5"]) == 5:
            r["pred_class"] = int(np.argmax(r["csd_scores_5"]))
        if "pred_class" in r and "src_style_id" in r:
            r["pred_eq_src"] = int(int(r["pred_class"]) == int(r["src_style_id"]))
            r["pred_eq_imp"] = int(int(r["pred_class"]) == 1)
        if abs(float(sv[ti]) - float(r["dino_s"])) > 1e-6:
            raise ValueError("dino_s must equal the requested target's style score")
        out.append(r)
        per_source[r["src_stem"]].add(r["tgt_style"])
    if require_full:
        if len(out) != expected_sources * len(styles):
            raise ValueError(f"full protocol needs {expected_sources * len(styles)} rows, got {len(out)}")
        if len(per_source) != expected_sources:
            raise ValueError(f"expected {expected_sources} sources, got {len(per_source)}")
        for stem, targets in per_source.items():
            if len(targets) != 5:
                raise ValueError(f"source {stem!r} does not have five targets")
        cross = sum(bool(r["is_cross"]) for r in out)
        if cross != expected_sources * (len(styles) - 1):
            raise ValueError(f"cross-style count expected {expected_sources * (len(styles) - 1)}, got {cross}")
    return out


def target_switch_response(rows: Sequence[Mapping], styles=None) -> dict:
    """I = mean_t S_t(y_t) - mean_{u != t} S_t(y_u), per source then averaged.

    A model that ignores the target and returns the same image for all four
    cross targets scores exactly 0.
    """
    styles = _styles(styles)
    groups, src_style = defaultdict(list), {}
    for r in rows:
        src_style[r["src_stem"]] = r["src_style"]
        if r["is_cross"]:
            groups[r["src_stem"]].append(r)
    per_source, per_source_target = {}, {}
    for stem, src in src_style.items():
        group = groups[stem]
        expected = set(styles) - {src}
        if len(group) != 4 or {r["tgt_style"] for r in group} != expected:
            raise ValueError(f"target-switch I needs exactly four cross outputs for {stem!r}")
        contrasts = {}
        for r in group:
            j = styles.index(r["tgt_style"])
            others = [u["style_scores_5"][j] for u in group if u["tgt_style"] != r["tgt_style"]]
            contrasts[r["tgt_style"]] = float(r["style_scores_5"][j] - np.mean(others))
        per_source_target[stem] = contrasts
        per_source[stem] = float(np.mean(list(contrasts.values())))
    return {"mean": float(np.mean(list(per_source.values()))) if per_source else None,
            "n_sources": len(per_source), "per_source": per_source,
            "per_source_target": per_source_target}


class _SourceBootstrap:
    """Reuse source grouping and identical seeded draws within one report."""

    def __init__(self, clusters, *, n_boot, seed, draws=None, draw_cache=None):
        clusters = np.asarray(clusters, str)
        names, self.inverse = np.unique(clusters, return_inverse=True)
        self.n_clusters = len(names)
        self.n_rows = len(clusters)
        self.counts = np.bincount(self.inverse, minlength=self.n_clusters)
        if draws is None:
            if draw_cache is not None and self.n_clusters in draw_cache:
                draws = draw_cache[self.n_clusters]
            else:
                draws = np.random.default_rng(seed).integers(
                    0, self.n_clusters, size=(n_boot, self.n_clusters))
                if draw_cache is not None:
                    draw_cache[self.n_clusters] = draws
        self.draws = draws
        self.denominators = self.counts[draws].sum(1).clip(min=1)

    def confidence_interval(self, values) -> dict:
        values = np.asarray(values, float)
        if values.ndim != 1 or len(values) != self.n_rows or len(values) == 0:
            raise ValueError("non-empty 1-D values and clusters of equal length required")
        if not np.isfinite(values).all():
            raise ValueError("bootstrap values must be finite")
        sums = np.bincount(self.inverse, weights=values, minlength=self.n_clusters)
        picked = sums[self.draws].sum(1) / self.denominators
        lo, hi = np.percentile(picked, [2.5, 97.5])
        return {"mean": float(values.mean()), "ci95": [float(lo), float(hi)],
                "n": len(values), "n_clusters": self.n_clusters,
                "excludes_zero": bool(lo > 0 or hi < 0)}


def bootstrap_source_ci(values, clusters, *, n_boot: int = 4000, seed: int = 0,
                        draws=None) -> dict:
    """Mean CI by resampling sources with replacement (duplicates preserved)."""
    values = np.asarray(values, float)
    clusters = np.asarray(clusters, str)
    if values.ndim != 1 or clusters.shape != values.shape or len(values) == 0:
        raise ValueError("non-empty 1-D values and clusters of equal length required")
    if not np.isfinite(values).all():
        raise ValueError("bootstrap values must be finite")
    return _SourceBootstrap(clusters, n_boot=n_boot, seed=seed, draws=draws).confidence_interval(values)


def summarize_rows(rows, styles=None, *, require_full=False, n_boot: int = 4000,
                   seed: int = 0, expected_sources: int = 150) -> dict:
    styles = _styles(styles)
    rows = enrich_rows(rows, styles, require_full=require_full,
                       expected_sources=expected_sources)
    # Every metric previously recreated the same RNG and source grouping. Keep
    # this cache report-local: no global arrays survive between evaluations.
    draw_cache = {}

    def block(group):
        if not group:
            return {"n": 0, "means": {}, "source_ci": {}}
        columns = {key: [row[key] for row in group if key in row] for key in QUALITY}
        bootstrap = _SourceBootstrap([row["src_stem"] for row in group],
                                     n_boot=n_boot, seed=seed, draw_cache=draw_cache)
        return {"n": len(group),
                "means": {key: float(np.mean(values)) if values else None
                          for key, values in columns.items()},
                "source_ci": {key: bootstrap.confidence_interval(columns[key])
                              for key in CI_METRICS if len(columns[key]) == len(group)}}

    cross, same = [], []
    target_rows, route_rows = defaultdict(list), defaultdict(list)
    for row in rows:
        if row["is_cross"]:
            cross.append(row)
            target_rows[row["tgt_style"]].append(row)
            route_rows[(row["src_style"], row["tgt_style"])].append(row)
        else:
            same.append(row)
    per_target = {s: block(target_rows[s]) for s in styles}
    routes = {f"{a}->{b}": block(route_rows[(a, b)])
              for a in styles for b in styles if a != b}
    switch = {"mean": None, "per_source": {}}
    try:
        switch = target_switch_response(rows, styles)
    except ValueError:
        pass
    confusion = None
    if all("pred_class" in r for r in cross):
        confusion = np.zeros((5, 5), int)
        for r in cross:
            confusion[styles.index(r["tgt_style"]), int(r["pred_class"])] += 1
        confusion = confusion.tolist()
    return {"n_total": len(rows), "n_cross": len(cross), "n_same": len(same),
            "style_order": list(styles), "cross600": block(cross),
            "same150": block(same), "per_target": per_target, "routes": routes,
            "target_switch_I": switch, "csd_confusion_matrix": confusion,
            "hard_styles": {s: per_target[s] for s in ("Early_Renaissance", "Ukiyo_e")
                            if s in per_target},
            "visual_review": "PENDING",
            "note": "all statistics are in-development-set paired results on "
                    "tasks_750; no blind-test claim"}


def paired_cluster_ci(
    rows_a: Sequence[Mapping],
    rows_b: Sequence[Mapping],
    *,
    metrics: Sequence[str] = ("target_top1", "target_margin", "dino_s", "style_affinity", "dino_c", "lpips"),
    cross_only: bool = True,
    n_boot: int = 4000,
    seed: int = 20261118,
) -> dict:
    """Paired source-cluster bootstrap 95% CI for differences (A - B)."""
    ea = enrich_rows(rows_a)
    eb_map = {r["task_id"]: r for r in enrich_rows(rows_b)}
    sub = [r for r in ea if (bool(r["is_cross"]) if cross_only else True)]
    if not sub:
        raise ValueError("no matching rows for paired_cluster_ci")
    clusters = [str(r["src_stem"]) for r in sub]
    bootstrap = None
    out = {}
    for m in metrics:
        diffs = [float(r[m]) - float(eb_map[r["task_id"]][m]) for r in sub]
        if bootstrap is None:
            bootstrap = _SourceBootstrap(clusters, n_boot=n_boot, seed=seed)
        out[m] = bootstrap.confidence_interval(diffs)
    return out
