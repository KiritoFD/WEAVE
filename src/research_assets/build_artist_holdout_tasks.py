"""Build the 750-task Artist-Holdout protocol from the frozen F1 reference contract.

The holdout reuses the F1 rebuilt-v1 contract (150 artist-disjoint sources x 5 target
movements) and rewrites only the source path so the phase-A ablation runner can load the
same 512px RGB inputs it uses for Test750.  Every task is cross-movement, so the emitted
file deliberately has ``num_tasks_cross == 750``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

STYLES = ["Early_Renaissance", "Impressionism", "Minimalism", "Rococo", "Ukiyo_e"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    parser.add_argument("--source-root", type=Path, required=True,
                        help="directory that already holds the 150 holdout source JPEGs")
    parser.add_argument("--rel-prefix", default="data/holdout")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.contract.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 750:
        raise ValueError(f"expected 750 contract rows, got {len(rows)}")
    if len({row["source_id"] for row in rows}) != 150:
        raise ValueError("expected 150 unique holdout sources")

    tasks, sources = [], {}
    for index, row in enumerate(rows):
        name = Path(row["source_path"]).name
        image = args.source_root / name
        digest = sha256_file(image)
        source_rel = f"{args.rel_prefix}/{name}"
        sources[row["source_id"]] = {
            "source_id": row["source_id"],
            "artist": row["source_artist"],
            "style": row["source_style"],
            "style_id": int(row["source_style_id"]),
            "source_rel_path": source_rel,
            "source_sha256": digest,
            "contract_source_path": row["source_path"],
        }
        if int(row["target_style_id"]) not in range(len(STYLES)) or STYLES[int(row["target_style_id"])] != row["target_style"]:
            raise ValueError(f"target style id mismatch on row {index}: {row['target_style']}")
        tasks.append({
            "task_id": f"ho_{index:04d}",
            "source_style": row["source_style"],
            "source_style_id": int(row["source_style_id"]),
            "source_stem": row["source_id"],
            "source_filename": name,
            "source_rel_path": source_rel,
            "source_sha256": digest,
            "target_style": row["target_style"],
            "target_style_id": int(row["target_style_id"]),
            "is_cross": True,
            "holdout_source_id": row["source_id"],
            "holdout_artist": row["source_artist"],
            "contract_task_id": row["task_id"],
            "contract_ref_id": row["ref_id"],
        })

    payload = {
        "description": "F1 Artist-Holdout-750 (38 unseen source artists, 150 sources x 5 movements)",
        "num_sources": 150,
        "num_tasks_total": len(tasks),
        "num_tasks_cross": len(tasks),
        "num_tasks_same": 0,
        "styles": STYLES,
        "contract": str(args.contract),
        "contract_sha256": sha256_file(args.contract),
        "sources": list(sources.values()),
        "tasks": tasks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {args.output} tasks={len(tasks)} sources={len(sources)}")


if __name__ == "__main__":
    main()
