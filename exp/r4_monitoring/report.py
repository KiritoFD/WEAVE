"""Export complete R4 quality rows, including R1 points omitted by the old report."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from .evidence import canonical_tasks, evaluation_file, load_rows
from .status import DEFAULT_RUN

# Compatibility for callers of the initial report-only implementation.
_evaluation_file = evaluation_file


def collect_report(run_dir: Path, *, verify_rows: bool = False,
                   evidence_rows: dict[str, list[dict]] | None = None) -> dict:
    state = json.loads((run_dir / "queue_state.json").read_text(encoding="utf-8"))
    canonical = canonical_tasks() if verify_rows else None
    arms = state.get("arms", {})
    rows, excluded, controls = [], [], []
    for arm_id, entry in arms.items():
        result = entry.get("result", {})
        for field in ("levels", "points", "full750_levels"):
            for point in result.get(field, []):
                level = point.get("level", point.get("arm"))
                metrics = point.get("metrics", point.get("summary", {}))
                reason = None
                if entry.get("status") != "DONE":
                    reason = "arm is not DONE"
                elif tuple(point.get("counts", ())) != (750, 600, 150):
                    reason = "missing or incomplete 750/600/150 counts"
                elif not metrics:
                    reason = "missing metrics"
                if verify_rows and reason is None:
                    path = evaluation_file(run_dir, point.get("evaluation_path"))
                    if path is None:
                        reason = "evaluation file unavailable"
                    else:
                        try:
                            task_rows = load_rows(path, canonical, require_quality=evidence_rows is not None)
                        except ValueError as exc:
                            reason = str(exc)
                        else:
                            if evidence_rows is not None:
                                evidence_rows[point["evaluation_path"]] = task_rows
                if reason:
                    excluded.append({"arm": arm_id, "level": level, "reason": reason})
                    continue
                rows.append({"arm": arm_id, "level": level, "status": entry["status"],
                             "metrics": metrics, "counts": point["counts"],
                             "evaluation_path": point.get("evaluation_path"),
                             "verification": "file_rows_checked" if verify_rows else "queue_counts_checked"})
        if result.get("wrong_control"):
            controls.append({"arm": arm_id, "metrics": result["wrong_control"]})
    baselines = {(row["arm"], row["level"]): row for row in rows
                 if row["arm"] in {"R0-P-original", "R0-E-original"}}
    comparisons = []
    for row in rows:
        arm_id = row["arm"]
        baseline_id = ("R0-P-original" if arm_id.startswith(("R2-P-", "R4-P-")) else
                       "R0-E-original" if arm_id.startswith(("R3-E-", "R5-E-")) else None)
        baseline = baselines.get((baseline_id, row["level"]))
        if baseline:
            deltas = {key: value - baseline["metrics"][key]
                      for key, value in row["metrics"].items()
                      if isinstance(value, (int, float)) and not isinstance(value, bool)
                      and isinstance(baseline["metrics"].get(key), (int, float))}
            comparisons.append({"arm": arm_id, "level": row["level"],
                                "baseline": baseline_id, "metric_deltas": deltas})
    plan_path = run_dir / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else {}
    return {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "state_saved_at_utc": datetime.fromtimestamp(
            (run_dir / "queue_state.json").stat().st_mtime, timezone.utc).isoformat(),
        "queue_worker_pid": state.get("worker_pid"),
        "stop_requested": state.get("stop_requested", False),
        "status": state.get("status"), "deadline_unix": state.get("deadline_unix"),
        "arm_counts": dict(Counter(entry.get("status", "UNKNOWN") for entry in arms.values())),
        "protocol": {"n_total": 750, "n_cross": 600, "n_same": 150, "decoder": "S10",
                     "primary_metrics_subset": "Cross600"},
        "rows": rows, "wrong_controls": controls, "excluded_rows": excluded,
        "baseline_comparisons": comparisons,
        "incomplete_arms": {key: {"status": value.get("status"),
                                   "reason": value.get("error") or value.get("reason")}
                            for key, value in arms.items() if value.get("status") not in {"DONE", "SKIPPED"}},
        "unimplemented_in_plan": {arm["id"]: arm.get("reason")
                                  for arm in plan.get("arms", []) if not arm.get("implemented", True)},
    }


def markdown_report(report: dict) -> str:
    lines = ["# CLEAVE R4.1 observed results", "",
             f"Observed UTC: {report['observed_at_utc']}",
             f"State last saved UTC: {report['state_saved_at_utc']}",
             f"Queue status: {report['status']}; arms: {report['arm_counts']}", "",
             "Full test750 = Cross600 + Same150; decoder S10. Primary metrics below use Cross600.",
             "This is a snapshot. A running, blocked or pending arm is not a completed experiment.",
             "A Top-1 gain alone does not establish a Pareto improvement; content metrics must also be compared.", "",
             "| Arm | Level | DINO-C | DINO-S | CSD Top-1 | LPIPS | Same150 Top-1 | Verification |",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    def fmt(value: float | None, percent: bool = False) -> str:
        if value is None:
            return "missing"
        return f"{value * 100:.2f}%" if percent else f"{value:.4f}"
    for row in report["rows"]:
        m = row["metrics"]
        values = [fmt(m.get(key), percent) for key, percent in
                  (("dino_c", False), ("dino_s", False), ("csd_top1", True),
                   ("lpips", False), ("same150_top1", True))]
        lines.append(f"| {row['arm']} | {row['level']} | " + " | ".join(values) + f" | {row['verification']} |")
    lines += ["", "## Differences from the original checkpoint at the same knob", "",
              "These comparisons measure each complete arm, including its schedule. They do not isolate objective effects when schedules differ.", "",
              "| Arm | Level | Baseline | Delta DINO-C | Delta DINO-S | Delta Top-1 (pp) | Delta LPIPS |",
              "|---|---|---|---:|---:|---:|---:|"]
    for row in report["baseline_comparisons"]:
        d = row["metric_deltas"]
        values = [f"{d[key] * scale:+.4f}" if key in d else "missing"
                  for key, scale in (("dino_c", 1), ("dino_s", 1), ("csd_top1", 100), ("lpips", 1))]
        lines.append(f"| {row['arm']} | {row['level']} | {row['baseline']} | " + " | ".join(values) + " |")
    lines += ["", "## Incomplete arms", ""]
    lines.extend(f"- `{arm}`: {item['status']}; {item['reason'] or 'not completed at observation time'}"
                 for arm, item in report["incomplete_arms"].items())
    lines += ["", "## Declared implementation limits", ""]
    lines.extend(f"- `{arm}`: {reason}" for arm, reason in report["unimplemented_in_plan"].items())
    lines += ["", "## Excluded quality rows", ""]
    lines.extend(f"- `{row['arm']}/{row['level']}`: {row['reason']}" for row in report["excluded_rows"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--verify-rows", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", type=Path, help="Optional new report path; stdout by default.")
    args = parser.parse_args()
    report = collect_report(args.run_dir, verify_rows=args.verify_rows)
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n" if args.json else markdown_report(report)
    if args.output:
        if args.output.exists():
            parser.error("output exists; choose a new path to preserve prior evidence")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
