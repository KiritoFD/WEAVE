"""Recompute paired equal-content contrasts from the historical P8/P9 scores."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    prefixes = {
        "raw": "P9_Ponly_raw_src",
        "raw_a3": "P9_Ponly_full_a3",
        "e_a3": "P8_CLEAVE_Final",
    }
    anchors = [0.50, 0.61, 0.70]
    repeats, seed = 2000, 20261206
    inputs, curves, ordered_ids = {}, {}, ()
    with tarfile.open(args.archive, "r:gz") as archive:
        for variant, prefix in prefixes.items():
            strengths = []
            for member in sorted(archive.getmembers(), key=lambda entry: entry.name):
                arm = Path(member.name).parent.name
                if not arm.startswith(prefix + "_s"):
                    continue
                raw = archive.extractfile(member).read()
                rows = json.loads(raw)["rows"]
                ids = tuple(row["task_id"] for row in rows)
                assert len(ids) == len(set(ids)) == 750, arm
                if not ordered_ids:
                    ordered_ids = ids
                assert ids == ordered_ids, arm

                clusters: dict[str, list[list[float]]] = {}
                for row in rows:
                    if row["is_cross"]:
                        clusters.setdefault(row["src_stem"], []).append(
                            [row["dino_c"], row["target_top1"]]
                        )
                assert len(clusters) == 150 and all(len(c) == 4 for c in clusters.values()), arm
                strengths.append(np.array([clusters[key] for key in sorted(clusters)]).mean(axis=1))
                inputs[arm] = hashlib.sha256(raw).hexdigest()
            assert len(strengths) == (10 if variant == "e_a3" else 6), variant
            curves[variant] = np.stack(strengths)

    rng = np.random.default_rng(seed)
    draws = np.vstack((np.arange(150), rng.integers(150, size=(repeats, 150))))
    interpolated = {}
    for variant, curve in curves.items():
        values = []
        for draw in draws:
            points = curve[:, draw, :].mean(axis=1)
            points = points[np.argsort(points[:, 0])]
            assert points[0, 0] < anchors[0] and points[-1, 0] > anchors[-1], variant
            values.append(np.interp(anchors, points[:, 0], 100 * points[:, 1]))
        interpolated[variant] = np.array(values)

    contrasts = {}
    for treatment, control in (("e_a3", "raw"), ("e_a3", "raw_a3"), ("raw_a3", "raw")):
        delta = interpolated[treatment] - interpolated[control]
        contrasts[f"{treatment}_minus_{control}"] = {
            "delta_pp": delta[0].round(4).tolist(),
            "ci95_pp": np.quantile(delta[1:], [0.025, 0.975], axis=0).T.round(4).tolist(),
        }
    result = {
        "source": "Historical runs/v35_final/measured archive recovered from 4090",
        "file_sha256": inputs,
        "c_anchors": anchors,
        "cross600_top1_pct": {key: val[0].round(4).tolist() for key, val in interpolated.items()},
        "bootstrap": {"clusters": 150, "draws": repeats, "seed": seed},
        "contrasts": contrasts,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
