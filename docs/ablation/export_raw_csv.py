"""Export accepted per-task scalar scores as one CSV without changing source JSON."""

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REPORTS = [
    "docs/ablation/data/phase_a_verified.json",
    "docs/ablation/data/trained/b1_seed42_batch96/verified.json",
    "docs/ablation/data/trained/b2_seed42_batch96/verified.json",
    "docs/ablation/data/trained/b1_seed42_batch32/verified.json",
    "docs/ablation/data/trained/b2_seed42_batch32/verified.json",
    "docs/ablation/data/trained/b1_seed43_batch32/verified.json",
]
FIELDS = ("family", "arm", "train_seed", "weight_type", "task_id",
          "src_style", "tgt_style", "is_cross", "pred_class",
          "target_top1", "target_margin", "dino_c", "dino_s", "clip_s",
          "style_affinity", "lpips", "dT", "G", "pred_eq_src", "pred_eq_imp")
OUT = ROOT / "docs/ablation/data/ablation_raw_task_scores_20261208.csv"

with OUT.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=FIELDS)
    writer.writeheader()
    points = 0
    for report_path in REPORTS:
        report = json.loads((ROOT / report_path).read_text(encoding="utf-8-sig"))
        assert report["status"] in ("verified", "complete_matrix")
        for point in report["points"]:
            source = ROOT / point["eval_source"]
            assert hashlib.sha256(source.read_bytes()).hexdigest() == point["eval_sha256"], source
            rows = json.loads(source.read_text(encoding="utf-8-sig"))["rows"]
            assert len(rows) == 750 and len({row["task_id"] for row in rows}) == 750
            ckpt = point.get("checkpoint", {})
            for row in rows:
                writer.writerow({**{key: row[key] for key in FIELDS if key in row},
                                 "family": point["family"], "arm": point["label"],
                                 "train_seed": ckpt.get("seed", ""),
                                 "weight_type": ckpt.get("weight_type", "")})
            points += 1
print(f"{OUT}: {points} arms, {points * 750} task rows, {OUT.stat().st_size} bytes")
