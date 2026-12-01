"""CPU contracts for independent visual judging, not fabricated quality votes."""
import json

import pytest

from exp.paper_evidence import n1_vlm as judge
from exp.paper_evidence import n1_score10 as score10


def test_vote_parser_and_position_mapping_rejects_missing_axes():
    parsed = {axis: "X" for axis in judge.AXES}
    parsed["reason"] = "Visible brushwork."
    assert judge.parse_reply(json.dumps(parsed)) == parsed
    assert set(judge.normalize_votes(parsed, 0).values()) == {"A"}
    assert set(judge.normalize_votes(parsed, 1).values()) == {"B"}
    parsed.pop("repainting_winner")
    with pytest.raises(ValueError, match="rubric"):
        judge.parse_reply(json.dumps(parsed))


@pytest.mark.parametrize("scores", [
    {"style_score": 1, "content_score": 10, "reason": "Distinct ratings."},
    {"style_score": 5, "content_score": 5, "reason": "Middle ratings."},
    {"style_score": 10, "content_score": 1, "reason": "Distinct ratings."},
])
def test_score10_parser_accepts_separate_integer_dimensions(scores):
    assert score10.parse_scores(json.dumps(scores)) == scores


@pytest.mark.parametrize("bad", [
    {"style_score": 0, "content_score": 5, "reason": "bad"},
    {"style_score": 11, "content_score": 5, "reason": "bad"},
    {"style_score": 5.5, "content_score": 5, "reason": "bad"},
    {"style_score": True, "content_score": 5, "reason": "bad"},
    {"style_score": 5, "content_score": 5, "reason": "bad", "overall_winner": "TIE"},
])
def test_score10_parser_rejects_noninteger_out_of_range_or_comparison_output(bad):
    with pytest.raises(ValueError):
        score10.parse_scores(json.dumps(bad))


def test_labelled_transport_follows_swapped_roles_and_disables_prompt_cache(monkeypatch):
    monkeypatch.setattr(judge, "image_uri", lambda item: (item["path"], {"id": item["path"]}))
    pair = {"track": "I", "target_style": "Impressionism", "images": {
        role: {"path": role} for role in ("source", "reference", "candidate_a", "candidate_b")}}
    runtime = {"generation": {"max_tokens": 384, "image_labels": True, "cache_prompt": False}}
    body, receipt = judge.request_body(pair, 1, runtime)
    content = body["messages"][0]["content"]
    assert content[4] == {"type": "text", "text": "Image 3: Candidate X"}
    assert content[5]["image_url"]["url"] == "candidate_b"
    assert content[7]["image_url"]["url"] == "candidate_a"
    assert body["cache_prompt"] is False
    assert receipt["image_order"][-2:] == ["candidate_b", "candidate_a"]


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


def test_preverified_missing_input_skips_both_positions_without_api_attempts(tmp_path):
    pair_id, task_id, role, relative = sorted(judge.EXPECTED_MISSING_INPUTS)[0]
    pair = {"pair_id": pair_id, "task_id": task_id, "track": "C", "source_id": "source",
            "images": {role: {"resolved": False, "path": "/mnt/i/Latent_Style/WEAVE/" + relative}}}
    assert judge.run_pairs(tmp_path, [pair], {}, {"protocol_hash": "fixed"}, "formal") == []
    skipped = judge.records(tmp_path / "missing_inputs.jsonl")
    assert len(skipped) == 2 and {row["order"] for row in skipped} == {0, 1}
    assert not (tmp_path / "formal_attempts.jsonl").exists()
    report = judge.summarize([pair], [], {(pair_id, task_id)})
    assert report["status"] == "partial"
    assert report["n_expected_calls"] == 840
    assert report["n_preverified_missing_calls"] == 2
    pair["images"][role]["path"] = "/mnt/i/Latent_Style/WEAVE/unexpected.jpg"
    with pytest.raises(ValueError, match="Unexpected unresolved"):
        judge.run_pairs(tmp_path, [pair], {}, {"protocol_hash": "fixed"}, "formal")
