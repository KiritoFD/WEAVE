"""CPU-only contracts for the fresh F1 report; no output score is fabricated."""
from exp.paper_evidence import f1_report as report


def _tasks():
    tasks = []
    for source in range(150):
        artist = f"artist-{source % 38}"
        for target in range(5):
            index = source * 5 + target
            tasks.append({"task_id": f"f1_{index:04d}", "source_pos": source,
                          "source_stem": f"source_{source:03d}", "source_artist": artist,
                          "target_style_id": target})
    return tasks


def test_balanced190_is_input_only_deterministic_and_keeps_original_order():
    tasks = _tasks()
    first = report.balanced190(tasks, "a" * 64)
    second = report.balanced190(list(reversed(tasks)), "a" * 64)
    assert first == second
    assert first["n_tasks"] == 190 and first["n_artists"] == 38
    assert first["score_access"] == "none; input-only deterministic selection"
    assert len(first["tasks"]) == 190
    assert [row["original_task_index"] for row in first["tasks"]] == sorted(
        row["original_task_index"] for row in first["tasks"])
    assert all(sum(row["source_pos"] == source for row in first["tasks"]) == 5
               for source in {row["source_pos"] for row in first["tasks"]})


def test_completion_never_calls_partial_queue_complete():
    coverage = {f"arm{i}": {"status": "complete"} for i in range(15)}
    fixed = [{"status": "complete"} for _ in range(30)]
    matched = {f"m{i}": {"status": "complete"} for i in range(8)}
    matched["m8"] = {"status": "descriptive_or_no_bracket", "no_bracket_or_ambiguity_recorded": True,
                     "coverage_complete": True, "no_bracket_draws": 2000}
    controls = {"a": {"status": "complete"}, "b": {"status": "complete"}}
    status, gaps = report.completion(coverage, fixed, matched, controls, "complete")
    assert status == "complete" and not gaps
    status, gaps = report.completion(coverage, fixed, matched, controls, "partial")
    assert status == "partial" and any("queue state" in gap for gap in gaps)


def test_no_bracket_matched_content_can_be_complete_when_coverage_is_accounted():
    coverage = {f"arm{i}": {"status": "complete"} for i in range(15)}
    fixed = [{"status": "complete"} for _ in range(30)]
    matched = {f"m{i}": {"status": "complete"} for i in range(8)}
    matched["m8"] = {"status": "descriptive_or_no_bracket", "no_bracket_or_ambiguity_recorded": True,
                     "coverage_complete": True, "no_bracket_draws": 2000}
    controls = {"a": {"status": "complete"}, "b": {"status": "complete"}}
    status, gaps = report.completion(coverage, fixed, matched, controls, "complete")
    assert status == "complete" and not gaps

