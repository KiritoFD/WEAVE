from __future__ import annotations

import pytest

from deploy.helios.pipeline import I09, i09_schedule


def test_i09_schedule_matches_frozen_midpoint_formula() -> None:
    actual = i09_schedule()
    assert len(actual) == 6
    assert [row["need_midpoint"] for row in actual] == [True, False, False, False, False, False]
    assert actual[0]["t0"] == pytest.approx(I09["tau0"])
    assert actual[0]["dt"] == pytest.approx((1.0 - I09["tau0"]) / I09["steps"])
    assert actual[0]["ws0"] + actual[0]["wsp0"] == pytest.approx(4.65864)
    assert actual[3]["ws0"] + actual[3]["wsp0"] == pytest.approx(4.900251428571429)
    assert actual[-1]["ws0"] + actual[-1]["wsp0"] == pytest.approx(5.2224)
    assert all(row["ratio_prev"] == pytest.approx(1.0) for row in actual[1:])
