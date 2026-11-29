"""CPU contracts for independent visual judging, not fabricated quality votes."""
import json

import pytest

from exp.paper_evidence import n1_vlm as judge


def test_vote_parser_and_position_mapping_rejects_missing_axes():
    parsed = {axis: "X" for axis in judge.AXES}
    parsed["reason"] = "Visible brushwork."
    assert judge.parse_reply(json.dumps(parsed)) == parsed
    assert set(judge.normalize_votes(parsed, 0).values()) == {"A"}
    assert set(judge.normalize_votes(parsed, 1).values()) == {"B"}
    parsed.pop("repainting_winner")
    with pytest.raises(ValueError, match="rubric"):
        judge.parse_reply(json.dumps(parsed))


def test_calibration_rejects_position_bias_and_accepts_consistent_controls():
    pairs, rows = [], []
    for i in range(12):
        kind = ("identical", "target", "structure")[i // 4]
        expected = "TIE" if kind == "identical" else "A"
        axis = {"identical": "overall_winner", "target": "style_winner", "structure": "content_winner"}[kind]
        pair = {"pair_id": f"N0-{i}", "task_id": f"control-{i}", "calibration_kind": kind,
                "expected": {"axis": axis, "winner": expected}}
        pairs.append(pair)
        for order in (0, 1):
            raw = {key: ("TIE" if expected == "TIE" else ("X" if order == 0 else "Y"))
                   for key in judge.AXES}
            rows.append({"pair_id": pair["pair_id"], "task_id": pair["task_id"], "order": order,
                         "raw": raw, "votes": judge.normalize_votes(raw, order), "elapsed_seconds": 1.})
    attempts = [{**row, "attempt": 1, "status": "valid", "response_text": "{}"} for row in rows]
    assert judge.calibration_summary(pairs, rows, attempts)["status"] == "pass"
    attempts[0].update(status="failed", response_text=None)
    attempts[1].update(status="failed", response_text=None)
    retried = [{**attempts[i], "attempt": 2, "status": "valid", "response_text": "{}"}
               for i in (0, 1)]
    failed_first = judge.calibration_summary(pairs, rows, attempts + retried)
    assert failed_first["status"] == "reject"
    assert failed_first["checks"]["first_response_json_valid"] is False
    for row in rows:
        row["raw"] = {axis: "X" for axis in judge.AXES}
        row["votes"] = judge.normalize_votes(row["raw"], row["order"])
    rejected = judge.calibration_summary(pairs, rows, attempts)
    assert rejected["status"] == "reject"
    assert rejected["checks"]["position_bias"] is False


def test_partial_positions_never_become_complete_visual_evidence():
    pair = {"pair_id": "VC1", "task_id": "one", "track": "C", "source_id": "source"}
    row = {"pair_id": "VC1", "task_id": "one", "order": 0,
           "votes": {axis: "A" for axis in judge.AXES}}
    result = judge.summarize([pair], [row])
    assert result["status"] == "partial"
    assert result["comparisons"]["VC1"]["valid_two_position_pairs"] == 0
    assert result["comparisons"]["VC1"]["missing_pair_task_ids"] == ["one"]


def test_cluster_bootstrap_keeps_unequal_cluster_weighting_distinct():
    task_weighted = judge.cluster_ci([1., 1., 1., 0.], ["artist-a"] * 3 + ["artist-b"])
    artist_weighted = judge.cluster_ci([1., 1., 1., 0.], ["artist-a"] * 3 + ["artist-b"], macro=True)
    assert task_weighted["mean"] == .75
    assert artist_weighted["mean"] == .5
