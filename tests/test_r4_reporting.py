"""Focused contracts for independent R4 telemetry and complete quality exports."""
import json
from pathlib import Path

import pytest

from exp.r4_monitoring.report import collect_report, markdown_report
from exp.r4_monitoring.status import _latest_step, log_tail, queue_snapshot


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_report_includes_schedule_points_and_flags_incomplete_evidence(tmp_path):
    metrics = {"dino_c": 0.6, "dino_s": 0.5, "csd_top1": 0.7, "lpips": 0.4}
    point = {"level": "s085", "metrics": metrics, "counts": [750, 600, 150]}
    _write(tmp_path / "queue_state.json", {"status": "RUNNING", "arms": {
        "R0-P-original": {"status": "DONE", "result": {"levels": [point]}},
        "R1-schedule-both": {"status": "DONE", "result": {"points": [point]}},
        "R2-P-F0": {"status": "DONE", "result": {"levels": [dict(point, metrics=dict(metrics, csd_top1=0.72))]}},
        "bad": {"status": "DONE", "result": {"points": [dict(point, counts=[100, 80, 20])]}},
        "next": {"status": "PENDING"}}})
    report = collect_report(tmp_path)
    assert len(report["rows"]) == 3
    assert report["excluded_rows"][0]["arm"] == "bad"
    assert report["incomplete_arms"]["next"]["status"] == "PENDING"
    delta = report["baseline_comparisons"][0]["metric_deltas"]["csd_top1"]
    assert abs(delta - 0.02) < 1e-10
    assert "R1-schedule-both" in markdown_report(report)
    assert "missing" in markdown_report(report)


def test_verify_rows_checks_downloaded_evidence_instead_of_trusting_counts(tmp_path):
    run = tmp_path / "renamed_local_snapshot"
    evaluation = run / "evaluation/measured/example/eval.json"
    protocol = json.loads((Path(__file__).resolve().parents[1] / "eval_protocol/tasks_750.json").read_text(encoding="utf-8-sig"))
    rows = [{"task_id": item["task_id"], "is_cross": item["is_cross"]} for item in protocol["tasks"]]
    _write(evaluation, {"n_total": 750, "n_cross": 600, "n_same": 150, "rows": rows})
    point = {"level": "l050", "metrics": {"dino_c": 0.6}, "counts": [750, 600, 150],
             "evaluation_path": "/remote/r4_run/evaluation/measured/example/eval.json"}
    _write(run / "queue_state.json", {"arms": {"R0-E-original": {"status": "DONE", "result": {"levels": [point]}}}})
    assert collect_report(run, verify_rows=True)["rows"][0]["verification"] == "file_rows_checked"
    _write(evaluation, {"n_total": 750, "n_cross": 600, "n_same": 150, "rows": [{}]})
    report = collect_report(run, verify_rows=True)
    assert not report["rows"]
    assert report["excluded_rows"]
    _write(evaluation, {"n_total": 750, "n_cross": 600, "n_same": 150, "rows": [rows[0]] * 750})
    report = collect_report(run, verify_rows=True)
    assert "duplicate" in report["excluded_rows"][0]["reason"]
    wrong_split = [dict(row) for row in rows]
    first_cross, first_same = next(i for i, row in enumerate(rows) if row["is_cross"]), next(
        i for i, row in enumerate(rows) if not row["is_cross"])
    wrong_split[first_cross]["is_cross"], wrong_split[first_same]["is_cross"] = False, True
    _write(evaluation, {"n_total": 750, "n_cross": 600, "n_same": 150, "rows": wrong_split})
    report = collect_report(run, verify_rows=True)
    assert "canonical" in report["excluded_rows"][0]["reason"]


def test_snapshot_separates_finished_training_from_evaluation(tmp_path):
    _write(tmp_path / "queue_state.json", {"status": "RUNNING", "deadline_unix": 2000,
           "worker_pid": 12, "arms": {"R2-P-F0": {"status": "RUNNING"}}})
    log = tmp_path / "logs/queue.log"
    log.parent.mkdir()
    log.write_text("[R2_P_F0] 400/600 phuber=0.7 (0.750s/st)\n", encoding="utf-8")
    snapshot = queue_snapshot(tmp_path, now=1000)
    assert snapshot["budget_remaining_sec"] == 1000
    assert snapshot["active"][0]["training_remaining_sec_at_last_log"] == 150
    final = tmp_path / "R2-P-F0/pcore/R2_P_F0/R2_P_F0_final.pt"
    final.parent.mkdir(parents=True)
    final.touch()
    snapshot = queue_snapshot(tmp_path, now=1000)
    assert snapshot["active"][0]["phase"] == "evaluating_or_finalizing"
    assert "training_remaining_sec_at_last_log" not in snapshot["active"][0]
    final.unlink()
    log.write_text("[R2_P_F0] 1/600 phuber=0.7 (22.947s/st)\n", encoding="utf-8")
    snapshot = queue_snapshot(tmp_path, now=1000)
    assert "seconds_per_step" not in snapshot["active"][0]
    assert "startup" in snapshot["active"][0]["eta_note"]
    _write(final.parent / "train_progress.json", {"step": 200, "updates": 600, "elapsed_sec": 160})
    snapshot = queue_snapshot(tmp_path, now=1000)
    assert snapshot["active"][0]["step"] == 200
    assert snapshot["active"][0]["training_remaining_sec_at_last_log"] == 320


def test_log_tail_is_bounded_and_drops_partial_first_line(tmp_path):
    path = tmp_path / "queue.log"
    path.write_bytes(b"long old line\nlatest\n")
    assert log_tail(path, max_bytes=12) == "latest\n"


def test_train_progress_parser_matches_multibyte_arm_logs():
    line = "[R2_P_F3]  400/600 phuber=0.7788 (0.760s/st)"
    assert _latest_step(line, "R2-P-F3") == (400, 600, 0.760)
    assert _latest_step(line.replace("R2_P_F3", "R2_P_F3_端点"), "R2-P-F3") is None


