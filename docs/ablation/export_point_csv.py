"""Export one row of accepted Cross600/Same150 metrics per ablation point."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REPORTS = (
    "docs/ablation/data/phase_a_verified.json",
    "docs/ablation/data/trained/b1_seed42_batch96/verified.json",
    "docs/ablation/data/trained/b2_seed42_batch96/verified.json",
    "docs/ablation/data/trained/b1_seed42_batch32/verified.json",
    "docs/ablation/data/trained/b2_seed42_batch32/verified.json",
    "docs/ablation/data/trained/b1_seed43_batch32/verified.json",
)
METRICS = ("csd_top1", "csd_margin", "dino_c", "dino_s", "clip_s", "style_affinity", "lpips")
FIELDS = ("family", "arm", "train_batch", "train_seed", "weight_type",
          "checkpoint_sha256", "eval_sha256", "cross_n", "same_n") + tuple(
              f"{scope}_{metric}" for scope in ("cross", "same") for metric in METRICS)
OUT = ROOT / "docs/ablation/data/ablation_point_metrics_20261208.csv"

seen = set()
with OUT.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=FIELDS)
    writer.writeheader()
    for path in REPORTS:
        report = json.loads((ROOT / path).read_text(encoding="utf-8-sig"))
        assert report["status"] in ("verified", "complete_matrix")
        assert len(report["points"]) == report["verified_arms"]
        for point in report["points"]:
            identity = (point["family"], point["label"])
            assert identity not in seen, identity
            seen.add(identity)
            cross, same = point["cross600"], point["same150"]
            assert cross["n"] == 600 and same["n"] == 150
            row = {"family": point["family"], "arm": point["label"],
                   "eval_sha256": point["eval_sha256"], "cross_n": 600, "same_n": 150,
                   "train_batch": "", "train_seed": "", "weight_type": "",
                   "checkpoint_sha256": ""}
            if "checkpoint" in point:
                checkpoint = point["checkpoint"]
                row.update(train_batch=point["training_request"]["e"]["batch_size"],
                           train_seed=checkpoint["seed"], weight_type=checkpoint["weight_type"],
                           checkpoint_sha256=checkpoint["sha256"])
            for scope, values in (("cross", cross), ("same", same)):
                row.update({f"{scope}_{metric}": values[metric] for metric in METRICS})
            writer.writerow(row)
assert len(seen) == 357
print(f"{OUT}: {len(seen)} points, {OUT.stat().st_size} bytes")
