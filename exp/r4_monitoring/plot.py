"""Overlay verified R4 All750 points on a new copy of the paper triptych.

The published renderer and baseline snapshot are reused without editing either.
R4 throughput is not inferred from training speed or inherited from older models.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import html
import importlib.util
import json
from pathlib import Path

from .evidence import load_rows as _load_rows
from .report import _evaluation_file, collect_report
from .status import DEFAULT_RUN


ROOT = Path(__file__).resolve().parents[2]
PAPER_ROOT = ROOT / "docs/performance/protocol_comparison"
DEFAULT_OUTPUT = PAPER_ROOT / "r4_recipe_tuning/figures"
R4_COLOR = "#8e358e"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(path: Path, canonical: dict[str, bool]) -> list[dict]:
    """Compatibility entrypoint with strict plotting metric validation."""
    return _load_rows(path, canonical, require_quality=True)


def nondominated(points: list[dict], metric: str) -> list[int]:
    return [i for i, point in enumerate(points) if not any(
        other["dc"] >= point["dc"] and other[metric] >= point[metric]
        and (other["dc"] > point["dc"] or other[metric] > point[metric])
        for j, other in enumerate(points) if i != j)]


def select_candidates(points: list[dict], limit: int) -> list[dict]:
    """Use the union of both quality frontiers, with coverage across content."""
    if limit < 4:
        raise ValueError("At least four points are needed to retain quality-axis extremes")
    eligible = set(nondominated(points, "ds")) | set(nondominated(points, "t1"))
    if not eligible:
        return []
    ordered = sorted(eligible, key=lambda i: (points[i]["dc"], points[i]["name"]))
    selected = {ordered[0], ordered[-1],
                max(ordered, key=lambda i: points[i]["ds"]),
                max(ordered, key=lambda i: points[i]["t1"])}
    while len(selected) < min(limit, len(eligible)):
        # Spread remaining labels across the observed content range.
        chosen = max(eligible - selected, key=lambda i: min(
            abs(points[i]["dc"] - points[j]["dc"]) for j in selected))
        selected.add(chosen)
    return [points[i] for i in ordered if i in selected]


def _renderer():
    path = PAPER_ROOT / "plot.py"
    spec = importlib.util.spec_from_file_location("r4_paper_triptych_source", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def collect_points(run_dir: Path, paper) -> tuple[list[dict], list[dict]]:
    evidence_rows = {}
    report = collect_report(run_dir, verify_rows=True, evidence_rows=evidence_rows)
    if report["status"] == "RUNNING" or any(
            count for status, count in report["arm_counts"].items() if status in {"RUNNING", "PENDING"}):
        raise ValueError("Tuning is unfinished; defer figure generation until all arms are accounted for")
    points = []
    for row in report["rows"]:
        if row["arm"].startswith("R0-") or row["arm"] == "R1-schedule-legacy":
            continue
        path = _evaluation_file(run_dir, row["evaluation_path"])
        if path is None:
            raise FileNotFoundError(row["evaluation_path"])
        raw_rows = evidence_rows[row["evaluation_path"]]
        points.append({"name": f"{row['arm']}/{row['level']}",
                       "arm": row["arm"], "level": row["level"],
                       **paper.aggregate(raw_rows, "all750"),
                       "source": str(path), "sha256": digest(path),
                       "throughput_img_sec": None})
    return points, report["excluded_rows"]


def short_label(point: dict) -> str:
    arm = point["arm"].replace("R1-schedule-lambda", "R1-λ").replace(
        "R1-schedule-tau0", "R1-τ").replace("R1-schedule-both", "R1-both")
    knob = point["level"]
    if len(knob) > 1 and knob[1:].isdigit():
        knob = ("s" if knob.startswith("s") else "λ") + f"{int(knob[1:]) / 100:.2f}"
    return f"{arm} {knob}"


def matched_p_comparison(point: dict, original: list[dict]) -> dict | None:
    """Interpolation is descriptive; it is not a new measured or paired point."""
    curve = sorted((row for row in original if row["branch"] == "P"), key=lambda row: row["dc"])
    if not curve or not curve[0]["dc"] <= point["dc"] <= curve[-1]["dc"]:
        return None
    for left, right in zip(curve, curve[1:]):
        if left["dc"] <= point["dc"] <= right["dc"]:
            weight = (point["dc"] - left["dc"]) / (right["dc"] - left["dc"])
            baseline = {metric: left[metric] + weight * (right[metric] - left[metric]) for metric in ("ds", "t1")}
            return {"kind": "interpolation of original P-Core at matched All750 DINO-C; no paired CI",
                    "bracket": [left["name"], right["name"]],
                    "baseline_dino_s": baseline["ds"], "baseline_top1_percent": baseline["t1"],
                    "delta_dino_s": point["ds"] - baseline["ds"],
                    "delta_top1_pp": point["t1"] - baseline["t1"]}
    return None


def render_copy(run_dir: Path, output: Path, limit: int = 6) -> dict:
    original_files = [PAPER_ROOT / "plot.py", PAPER_ROOT / "comparison.json",
                      PAPER_ROOT / "figures/all750_triptych.png",
                      PAPER_ROOT / "figures/all750_triptych.svg"]
    originals = {str(path.relative_to(ROOT)): digest(path) for path in original_files}
    if output.resolve() == (PAPER_ROOT / "figures").resolve():
        raise ValueError("Choose a separate output directory; original paper figures are protected")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty/new output directory: {output}")
    paper = _renderer()
    data = json.loads((PAPER_ROOT / "comparison.json").read_text(encoding="utf-8"))
    candidates, excluded = collect_points(run_dir, paper)
    if not candidates:
        raise ValueError("No completed R4 candidates with canonical All750 evidence available")
    old_points = paper.points(data, "all750", "ours")
    for point in candidates:
        point["original_p_at_matched_content"] = matched_p_comparison(point, old_points)
    selected = select_candidates(candidates, limit)
    for point in selected:
        point["original_frontier_dominates"] = {metric: any(
            ref["dc"] >= point["dc"] and ref[metric] >= point[metric]
            and (ref["dc"] > point["dc"] or ref[metric] > point[metric])
            for ref in old_points) for metric in ("ds", "t1")}
    place_original_labels = paper._place_labels

    def add_overlay(figure, axes):
        from matplotlib.lines import Line2D

        for axis, metric in zip(axes[:2], ("ds", "t1")):
            axis.scatter([point["dc"] for point in selected], [point[metric] for point in selected],
                         s=58, marker="X", color=R4_COLOR, edgecolors="white", linewidths=.65, zorder=8)
            for point in selected:
                axis.annotate(short_label(point), (point["dc"], point[metric]),
                              xytext=(6, 6), textcoords="offset points",
                              fontsize=7.0, color=R4_COLOR, fontweight="bold", zorder=9)
            # Preserve the paper bounds unless a new measured point needs more room.
            xmin, xmax = axis.get_xlim()
            ymin, ymax = axis.get_ylim()
            axis.set_xlim(min(xmin, min(p["dc"] for p in selected) - .02),
                          max(xmax, max(p["dc"] for p in selected) + .02))
            padding = .02 if metric == "ds" else 2
            axis.set_ylim(min(ymin, min(p[metric] for p in selected) - padding),
                          max(ymax, max(p[metric] for p in selected) + padding))
        legend = axes[0].get_legend()
        handles = list(legend.legend_handles)
        labels = [text.get_text() for text in legend.get_texts()]
        handles.append(Line2D([], [], color=R4_COLOR, marker="X", lw=0, markersize=6))
        labels.append("R4 selected (new)")
        axes[0].legend(handles, labels, ncol=2, loc="upper right", bbox_to_anchor=(.99, .9),
                       frameon=False, fontsize=8, handlelength=2)
        axes[2].text(.975, .77, "R4 throughput unmeasured\nNew points in (a,b) only",
                     transform=axes[2].transAxes, fontsize=7.2, color=R4_COLOR,
                     ha="right", va="top")
        place_original_labels(figure, axes)

    paper._place_labels = add_overlay
    paper.FIGURES = output
    try:
        paper.draw(data, "all750")
    finally:
        paper._place_labels = place_original_labels
    for path in original_files:
        if digest(path) != originals[str(path.relative_to(ROOT))]:
            raise RuntimeError(f"Original paper artifact changed unexpectedly: {path}")
    manifest = {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "All750: unweighted means of 750 unique canonical task rows",
        "counts": {"total": 750, "cross": 600, "same": 150},
        "selection": "Union of candidate C/S and C/Top-1 nondominated points, retaining quality extremes and content coverage",
        "limits": ["Original P/E curves and historical timing metadata are unchanged.",
                   "R4 has no measured RGB-to-RGB throughput; no R4 point is added to panel (c).",
                   "Selection is exploratory on this same test750, not independent validation.",
                   "A selected candidate is not automatically an improvement over original P-Core."],
        "original_files_sha256": originals, "candidates": candidates,
        "selected": selected, "excluded_rows": excluded,
    }
    (output / "points.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    svg = (output / "all750_triptych.svg").read_text(encoding="utf-8")
    table = "".join(f"<tr><td>{html.escape(p['name'])}</td><td>{p['dc']:.4f}</td>"
                    f"<td>{p['ds']:.4f}</td><td>{p['t1']:.2f}%</td></tr>" for p in selected)
    comparisons = "".join(
        f"<tr><td>{html.escape(p['name'])}</td><td>{p['original_p_at_matched_content']['delta_dino_s']:+.4f}</td>"
        f"<td>{p['original_p_at_matched_content']['delta_top1_pp']:+.2f}</td></tr>"
        for p in selected if p.get("original_p_at_matched_content"))
    page = ("<!doctype html><html><head><meta charset='utf-8'><title>R4 All750 paper triptych copy</title>"
            "<style>body{font:14px var(--font-sans,sans-serif);margin:0;color:var(--foreground,#263746)}"
            "svg{display:block;width:100%;height:auto}table{border-collapse:collapse;width:100%}"
            "td,th{padding:6px 8px;text-align:left;border-bottom:1px solid var(--border,#ddd)}</style>"
            "</head><body>" + svg[svg.index("<svg"):] +
            "<p>All750 only. New R4 points use complete task rows; original paper curves remain unchanged. "
            "R4 throughput is unmeasured. Selection does not establish a better frontier.</p>"
            "<table><tr><th>Candidate</th><th>DINO-C</th><th>DINO-S</th><th>CSD Top-1</th></tr>" + table +
            "</table><p>Against original P-Core at matched DINO-C (linear interpolation only; no paired confidence interval):</p>"
            "<table><tr><th>Candidate</th><th>Delta DINO-S</th><th>Delta Top-1 (pp)</th></tr>" + comparisons +
            "</table><p>Full selection and provenance: points.json</p></body></html>")
    (output / "comparison.html").write_text(page, encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-points", type=int, default=6)
    args = parser.parse_args()
    manifest = render_copy(args.run_dir, args.output, args.max_points)
    print(f"Wrote All750 copy with {len(manifest['selected'])}/{len(manifest['candidates'])} candidate points: {args.output}")


if __name__ == "__main__":
    main()
