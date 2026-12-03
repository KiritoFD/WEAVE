"""CPU-only numeric and state-machine contracts for retrospective diagnostics."""
import pytest
from pathlib import Path

from src.eval.analysis.r6_early_stop import analyze, replay_gate, spearman


def test_rank_order_ties_and_constant_are_explicit():
    assert spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1)
    assert spearman([1, 2, 3], [30, 20, 10]) == pytest.approx(-1)
    assert spearman([1, 1, 3], [1, 1, 3]) == pytest.approx(1)
    with pytest.raises(ValueError, match="constant"):
        spearman([1, 1, 1], [1, 2, 3])


def test_gate_requires_both_conditions_and_minimum_epoch():
    rows = [{"epoch": 1, "gate": .1, "ratio": 2., "stop": False},
            {"epoch": 2, "gate": .2, "ratio": 1., "stop": False},
            {"epoch": 3, "gate": .19, "ratio": .5, "stop": False},
            {"epoch": 4, "gate": .21, "ratio": .25, "stop": True}]
    result = replay_gate(rows)
    assert result["replayed_first_epoch"] == result["recorded_first_epoch"] == 4
    assert [r["replayed_fired"] for r in result["transitions"]] == [False, False, True]


def test_replayed_selection_does_not_claim_a_recorded_stop():
    rows = [{"epoch": 2, "gate": .1, "ratio": 1., "stop": False},
            {"epoch": 3, "gate": .2, "ratio": .5, "stop": False}]
    result = replay_gate(rows)
    assert result["replayed_first_epoch"] == 3
    assert result["recorded_first_epoch"] is None


def test_cpu_analysis_marks_oracle_and_retrospective_history():
    result = analyze(Path(__file__).resolve().parents[2])
    assert result["curve"]["retrospective_common_step_minimax"]["step"] == 2800
    assert result["curve"]["retrospective_common_step_minimax"]["observed_max_q_regret"] == pytest.approx(.0038429869425788965)
    signal = result["panel_signal"]
    assert signal["all_five_descriptive"]["rho_rms_formal_q"] == pytest.approx(1.)
    assert signal["all_five_descriptive"]["rho_step_formal_q"] == pytest.approx(1.)
    history = result["historical_gate"]["traces"]
    assert history["canonical_seed42"]["recorded_first_epoch"] == 4
    assert history["seed7"]["retrospective_selected_epoch"] == 4
    assert history["seed7"]["recorded_first_epoch"] is None
    assert history["seed123"]["recorded_first_epoch"] == 3
