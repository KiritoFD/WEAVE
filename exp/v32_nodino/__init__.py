"""V32 Zero-DINO Pipeline: Full removal of DINOv2 from Q32 content, K=8 style bank, E-Core, and P-Core."""
from __future__ import annotations

from pathlib import Path

from exp.v29_biglittle import ECORE_CKPT
from src.utils.runtime import REPO as ROOT

OUT = ROOT / "runs/v32_nodino"
SEED_V32 = 20261132
V29_PCORE_CKPT = ROOT / "runs/v29_biglittle/pcore/PStar_seed0/PStar_seed0_s3500.pt"

__all__ = ["ECORE_CKPT", "OUT", "ROOT", "SEED_V32", "V29_PCORE_CKPT"]
