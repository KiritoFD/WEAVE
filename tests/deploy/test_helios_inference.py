from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from deploy.helios.pipeline import (
    ADOPTED_SHA256,
    E_STRENGTHS,
    HeliosPipeline,
    P11_SCHEDULES,
    P_STRENGTHS,
    inference_plan,
    inference_roles,
    p11_solver_schedule,
)


def test_p11_schedule_matches_frozen_submission_strength_grid() -> None:
    frozen = json.loads((Path(__file__).resolve().parents[2] / "icme2027/submission/methods/final_configuration.json").read_text(encoding="utf-8"))
    rows = frozen["inference"]["p_schedule"]
    assert tuple(row["s"] for row in rows) == P_STRENGTHS
    for row in rows:
        actual = inference_plan("p", row["s"])
        for field in ("lambda_e", "tau0", "ws", "wsp", "rescale_phi", "w_mul", "gamma"):
            assert actual[field] == pytest.approx(row["lam"] if field == "lambda_e" else row[field])


def test_p11_solver_schedule_matches_frozen_i09_midpoint_formula() -> None:
    plan = inference_plan("p", 0.90)
    actual = p11_solver_schedule(plan)
    assert len(actual) == 6
    assert [row["need_midpoint"] for row in actual] == [True, False, False, False, False, False]
    assert actual[0]["t0"] == pytest.approx(plan["tau0"])
    assert actual[0]["dt"] == pytest.approx((1.0 - plan["tau0"]) / 6)
    assert actual[0]["ws0"] + actual[0]["wsp0"] == pytest.approx(4.65864)
    assert actual[3]["ws0"] + actual[3]["wsp0"] == pytest.approx(4.900251428571429)
    assert actual[-1]["ws0"] + actual[-1]["wsp0"] == pytest.approx(5.2224)
    assert all(row["ratio_prev"] == pytest.approx(1.0) for row in actual[1:])


def test_e_only_uses_only_e_route_assets_and_measured_strengths() -> None:
    assert inference_roles("e") == {"ecore", "a0_encoder", "s10_decoder", "convnext_tiny", "tiny_tensors"}
    assert inference_roles("p") == set(ADOPTED_SHA256)
    assert tuple(E_STRENGTHS) == (0.30, 0.40, 0.50, 0.75, 0.90, 1.00)
    assert tuple(P11_SCHEDULES) == (0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.10, 1.25)
    assert inference_plan("e", 0.75)["lambda_e"] == pytest.approx(0.75)
    assert inference_plan("p", 1.25)["gamma"] == pytest.approx(0.84)
    assert inference_plan("p", 1.25)["rescale_phi"] == pytest.approx(0.508)


def test_e_only_forward_does_not_access_p_core() -> None:
    pipe = object.__new__(HeliosPipeline)
    pipe.mode = "e"
    pipe.device = torch.device("cpu")
    pipe.encode_conditions = lambda rgb: {
        "rgb": rgb,
        "z": torch.zeros((1, 4, 64, 64)),
        "c64": torch.zeros((1, 4, 64, 64)),
        "q32": torch.zeros((1, 32, 16, 16)),
    }
    pipe.ecore = lambda z, c64, q32, tid, strength, raw_stats, priors, noise: z
    pipe.raw_stats = torch.zeros(1)
    pipe.priors_ec = {}
    pipe.s10 = lambda z: torch.zeros((1, 3, 512, 512), device=z.device)
    output = pipe.infer(torch.zeros((1, 3, 512, 512)), 1,
                        strength=0.75, noise=torch.zeros((1, 4, 64, 64)))
    assert output.shape == (1, 3, 512, 512)
    assert torch.isfinite(output).all()
    assert not hasattr(pipe, "pcore")


@pytest.mark.parametrize(("mode", "strength"), [("e", 0.6), ("p", 1.2)])
def test_inference_rejects_unmeasured_strengths(mode: str, strength: float) -> None:
    with pytest.raises(ValueError, match="strength"):
        inference_plan(mode, strength)
