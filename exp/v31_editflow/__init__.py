"""V31 Paradigm Upgrade: 5-Style Reversed Pool C + Anchor-to-Target Editing Flow + RCSM + Regional Correction Distillation."""
from __future__ import annotations

from src.utils.runtime import REPO as ROOT

STYLES = ("Early_Renaissance", "Impressionism", "Minimalism", "Rococo", "Ukiyo_e")
OUT = ROOT / "runs/v31_editflow"
V29_OUT = ROOT / "runs/v29_biglittle"
ECORE_CKPT = ROOT / "runs/v28_unified/students/Adv1NFE_V22_projgan/Adv1NFE_V22_projgan_final.pt"
V29_PCORE_CKPT = V29_OUT / "pcore/PStar_seed0/PStar_seed0_s3500.pt"
SEED_V31 = 20261131
