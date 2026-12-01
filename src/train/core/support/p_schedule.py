"""Calibrated P-Core training and inference schedules."""
from __future__ import annotations

from typing import Any

PCORE_HANDOFF_S = 0.60

# (s, draft_lambda, tau0, ws, wc, wsp, rescale_phi, gamma, lscale)
_SCHEDULE_KNOTS = (
    (0.60, 0.500, 0.8400, 3.500, 3.000, 1.925, 0.000, 1.000, 0.920),
    (0.75, 0.600, 0.7800, 3.500, 3.000, 1.925, 0.000, 1.000, 0.920),
    (0.85, 0.750, 0.7500, 3.500, 3.000, 1.925, 0.000, 1.000, 0.920),
    (1.00, 1.000, 0.6350, 2.508, 2.050, 1.500, 0.000, 1.000, 0.793),
    (1.05, 1.000, 0.6100, 2.650, 2.000, 1.600, 0.000, 1.000, 0.772),
    (1.15, 1.000, 0.5140, 3.130, 1.780, 1.960, 0.000, 0.920, 0.730),
    (1.25, 1.000, 0.4180, 3.610, 1.560, 2.320, 0.508, 0.840, 0.687),
    (1.30, 1.000, 0.3700, 3.850, 1.450, 2.500, 0.520, 0.800, 0.665),
    (1.35, 1.000, 0.2775, 4.288, 1.275, 3.012, 0.510, 0.662, 0.644),
    (1.50, 1.000, 0.0000, 5.600, 0.750, 4.550, 0.480, 0.250, 0.580),
)


def default_knob_schedule(s: float, *, use_gamma: bool = True) -> dict:
    """Unified continuous P-Core schedule for s in (0.60, 1.50]."""
    sv = max(PCORE_HANDOFF_S, min(1.50, float(s)))
    lo, hi = _SCHEDULE_KNOTS[0], _SCHEDULE_KNOTS[-1]
    for left, right in zip(_SCHEDULE_KNOTS, _SCHEDULE_KNOTS[1:]):
        if sv <= right[0] + 1e-9:
            lo, hi = left, right
            break
    span = max(hi[0] - lo[0], 1e-6)
    alpha = max(0.0, min(1.0, (sv - lo[0]) / span))
    vals = [lo[index] + alpha * (hi[index] - lo[index]) for index in range(1, len(lo))]
    draft_lam, tau0, ws, wc, wsp, phi, gamma, lscale = vals
    return {
        "draft_lambda": round(draft_lam, 3), "tau0": round(tau0, 4),
        "ws": round(ws, 3), "wc": round(wc, 3), "wsp": round(wsp, 3),
        "rescale_phi": round(phi, 3), "gamma": round(gamma, 3) if use_gamma else 1.0,
        "lscale": round(lscale, 3),
    }


def schedule_for_v34(knob_s: float) -> dict[str, Any]:
    """V32 schedule with the calibrated V34 draft and tau0 values."""
    kw = {key: value for key, value in default_knob_schedule(knob_s).items()
          if key != "draft_lambda"}
    overrides = ((0.65, 0.87, 0.55), (0.75, 0.835, 0.65), (0.85, 0.79, 0.75),
                 (1.00, 0.635, 0.90), (1.25, 0.50, 1.00), (1.50, 0.36, 1.00))
    for level, tau0, draft in overrides:
        if abs(knob_s - level) < 0.03:
            kw.update(tau0=tau0, draft_lambda=draft)
            break
    else:
        kw["draft_lambda"] = 0.75
    return kw
