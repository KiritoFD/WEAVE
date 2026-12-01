"""V30 Edge/Interior-Decoupled Dual-Weight Framework & Diagnostics (Zero Referee Leakage)."""
from __future__ import annotations

from pathlib import Path

from src.utils.runtime import REPO as ROOT

STYLES = ("Early_Renaissance", "Impressionism", "Minimalism", "Rococo", "Ukiyo_e")
OUT = ROOT / "runs/v30_decoupled"
V29_OUT = ROOT / "runs/v29_biglittle"
ECORE_CKPT = ROOT / "runs/v28_unified/students/Adv1NFE_V22_projgan/Adv1NFE_V22_projgan_final.pt"
PCORE_CKPT = V29_OUT / "pcore/PStar_seed0/PStar_seed0_s3500.pt"
SD0_VAE_DIR = ROOT / "runs/v26/cache/sd0_vae_full"
SEED_V30 = 20261130
