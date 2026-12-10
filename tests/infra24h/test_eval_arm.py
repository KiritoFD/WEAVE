from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.infra.experiments.eval_arm import verified_training_request


@pytest.mark.parametrize("core", ["P", "E"])
def test_training_request_receipt_uses_completed_arm_status(tmp_path: Path, core: str):
    arm_root = tmp_path / "run"
    training_root = (arm_root / "p" / "P00" if core == "P"
                     else arm_root / "e" / "ecore" / "E00")
    training_root.mkdir(parents=True)
    config = {"seed": 42, "run_name": f"{core}00"}
    cfg = {"updates": 3500, "online_only": True}
    request = {"seed": 42, "run_name": f"{core}00", core.lower(): dict(cfg)}
    status_path = (arm_root / "status.json" if core == "P" else training_root / "status.json")
    status_path.write_text(json.dumps({"status": "TRAINED", "request": request}), encoding="utf-8")

    receipt = verified_training_request(core, arm_root, training_root, config, cfg)

    assert receipt == training_root / "evaluation_training_request.json"
    assert json.loads(receipt.read_text(encoding="utf-8")) == request


def test_existing_training_request_must_match_status(tmp_path: Path):
    arm_root = tmp_path / "run"
    training_root = arm_root / "p" / "P00"
    training_root.mkdir(parents=True)
    config = {"seed": 42, "run_name": "P00"}
    cfg = {"updates": 3500}
    request = {"seed": 42, "run_name": "P00", "p": cfg}
    (arm_root / "status.json").write_text(json.dumps({"status": "TRAINED", "request": request}),
                                           encoding="utf-8")
    receipt = training_root / "evaluation_training_request.json"
    receipt.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="receipt differs"):
        verified_training_request("P", arm_root, training_root, config, cfg)


def test_incomplete_training_status_is_rejected(tmp_path: Path):
    arm_root = tmp_path / "run"
    training_root = arm_root / "p" / "P00"
    training_root.mkdir(parents=True)
    config = {"seed": 42, "run_name": "P00"}
    cfg = {"updates": 3500}
    request = {"seed": 42, "run_name": "P00", "p": cfg}
    (arm_root / "status.json").write_text(json.dumps({"status": "RUNNING", "request": request}),
                                           encoding="utf-8")

    with pytest.raises(ValueError, match="completed seed42"):
        verified_training_request("P", arm_root, training_root, config, cfg)
