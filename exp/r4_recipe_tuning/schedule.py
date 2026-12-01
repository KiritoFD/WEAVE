"""Continuous inference schedule candidate, isolated from production defaults."""
from __future__ import annotations

import bisect

from exp.v35_final.common import make_v35_schedule


S_KNOTS = (0.50, 0.60, 0.65, 0.68, 0.70, 0.72, 0.75, 0.85, 1.00, 1.25, 1.50)
LAMBDA_KNOTS = (0.45, 0.50, 0.55, 0.58, 0.60, 0.62, 0.65, 0.75, 0.90, 1.00, 1.00)
TAU_KNOTS = (0.870, 0.845, 0.820, 0.8095, 0.8025, 0.7955, 0.785, 0.740, 0.585, 0.450, 0.310)


def _interp(knots: tuple[float, ...], values: tuple[float, ...], x: float) -> float:
    if len(knots) != len(values) or not knots:
        raise ValueError("schedule knots and values must have equal nonzero length")
    if x < knots[0] or x > knots[-1]:
        raise ValueError(f"knob {x} outside calibrated interval [{knots[0]}, {knots[-1]}]")
    right = bisect.bisect_left(knots, x)
    if right < len(knots) and abs(knots[right] - x) <= 1e-12:
        return float(values[right])
    left = right - 1
    frac = (x - knots[left]) / (knots[right] - knots[left])
    return float(values[left] + frac * (values[right] - values[left]))


def continuous_lambda_tau(knob: float) -> tuple[float, float]:
    """Return the R4.1 monotone piecewise-linear (draft_lambda, tau0) candidate."""
    x = float(knob)
    if x <= 0:
        raise ValueError("zero knob keeps original identity semantics and has no draft schedule")
    if x < S_KNOTS[0] or x > S_KNOTS[-1]:
        value = frozen_final_schedule(x)
        return value["draft_lambda"], value["tau0"]
    return _interp(S_KNOTS, LAMBDA_KNOTS, x), _interp(S_KNOTS, TAU_KNOTS, x)


def frozen_final_schedule(knob: float) -> dict:
    """Frozen deployed final mapping; the historical helper defaults to dtau0=0."""
    return make_v35_schedule(float(knob), wc_mul=1.2, dtau0=-0.05)


def make_continuous_candidate_schedule(knob: float, **base_kwargs) -> dict:
    """Preserve all V35 schedule fields except the explicitly tuned lambda/tau0 pair."""
    if float(knob) <= 0.0:
        return make_v35_schedule(float(knob), **base_kwargs)
    draft_lambda, tau0 = continuous_lambda_tau(float(knob))
    # Candidate table already includes the final -.05 shift: apply the shift
    # only to the frozen base, then overwrite tau0 with the table value once.
    result = make_v35_schedule(float(knob), wc_mul=1.2, dtau0=-0.05, **base_kwargs)
    result["draft_lambda"] = round(draft_lambda, 6)
    result["tau0"] = round(tau0, 6)
    return result
