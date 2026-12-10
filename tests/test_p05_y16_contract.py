from dataclasses import asdict

import pytest
import torch

from src.train.config import PCoreConfig
from src.train.core.training.p_step import _y16_micro_loss


def test_y16_coefficient_config_roundtrip():
    cfg = PCoreConfig(y16_coefficient=0.05)
    cfg.validate()
    payload = asdict(cfg)
    assert payload["y16_coefficient"] == 0.05
    assert PCoreConfig(**payload).y16_coefficient == 0.05


def test_y16_coefficient_changes_only_y16_gradient():
    phuber = torch.tensor(1.0, requires_grad=True)
    st = torch.tensor(2.0, requires_grad=True)
    loss04 = phuber + 0.10 * st
    loss02 = phuber + 0.05 * st
    g04 = torch.autograd.grad(loss04, (phuber, st), retain_graph=True)
    g02 = torch.autograd.grad(loss02, (phuber, st))
    assert g04[0].item() == g02[0].item() == 1.0
    assert g04[1].item() == pytest.approx(0.10)
    assert g02[1].item() == pytest.approx(0.05)
