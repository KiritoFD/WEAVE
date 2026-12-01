"""Small checks for canonical rows and quality-based point selection."""
import json

import pytest

from exp.r4_monitoring.plot import collect_points, load_rows, select_candidates


def test_all750_evidence_rejects_duplicates_and_wrong_splits(tmp_path):
    canonical = {str(i): i < 600 for i in range(750)}
    rows = [{"task_id": str(i), "is_cross": i < 600, "dino_c": .7,
             "dino_s": .5, "target_top1": i % 2} for i in range(750)]
    path = tmp_path / "eval.json"
    payload = {"n_total": 750, "n_cross": 600, "n_same": 150, "rows": rows}
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert len(load_rows(path, canonical)) == 750
    rows[-1]["task_id"] = rows[0]["task_id"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate evaluation task identities"):
        load_rows(path, canonical)
    rows[-1]["task_id"] = "749"
    rows[0]["dino_s"] = float("nan")
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="DINO score"):
        load_rows(path, canonical)


def test_selection_keeps_style_specificity_and_content_extremes():
    points = [
        {"name": "content", "dc": .9, "ds": .4, "t1": 20},
        {"name": "style", "dc": .5, "ds": .8, "t1": 40},
        {"name": "top1", "dc": .4, "ds": .5, "t1": 90},
        {"name": "dominated", "dc": .3, "ds": .3, "t1": 10},
    ]
    assert {p["name"] for p in select_candidates(points, 4)} == {"content", "style", "top1"}


def test_plot_refuses_unfinished_tuning_without_loading_renderer(tmp_path):
    (tmp_path / "queue_state.json").write_text(json.dumps({
        "status": "RUNNING", "arms": {"next": {"status": "PENDING"}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Tuning is unfinished"):
        collect_points(tmp_path, paper=None)
