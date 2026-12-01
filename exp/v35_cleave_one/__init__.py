"""V35 CLEAVE-One: Open-Domain One-Shot Style Transfer (Zero-DINO + P-Core + S10).

Strict constraints across the entire package:
1. Inference depends ONLY on (x_content, x_ref, s, eps) — zero style ID, artist ID,
   text prompt, TTO, or training-set nearest-neighbor retrieval.
2. Zero DINOv2 anywhere in data prep, Style Encoder, P-Core, or training losses.
3. Unseen movements & unseen artists are strictly excluded from Style Encoder training,
   feature normalization stats, Stiefel fitting, and any model selection.
4. Decoding always routes through S10 (src.utils.load_s10_decoder / decode_s10).
"""
from __future__ import annotations

import os
from pathlib import Path

import paths
from src.utils.runtime import REPO as ROOT

OUT = ROOT / "runs/v35_cleave_one"
CACHE_DIR = OUT / "cache"
CKPT_DIR = OUT / "checkpoints"
MEAS_DIR = OUT / "measured"
FIG_DIR = OUT / "figures"

SEED_V35 = 20263500

CORE_5_STYLES = [
    "Early_Renaissance",
    "Impressionism",
    "Minimalism",
    "Rococo",
    "Ukiyo_e",
]

# Held-out visually distinct movements (strictly unseen during ALL training/stat-fitting)
UNSEEN_MOVEMENTS = [
    "Pointillism",
    "Cubism",
    "Pop Art",
    "Art Nouveau (Modern)",
    "Fauvism",
]

# Diverse seen movements spanning painterly, atmospheric, flat-print, geometric, baroque/romantic
SEEN_MOVEMENT_TARGETS = {
    "Impressionism": 1600,
    "Realism": 1400,
    "Romanticism": 1400,
    "Expressionism": 1400,
    "Post-Impressionism": 1400,
    "Baroque": 1400,
    "Surrealism": 1200,
    "Symbolism": 1200,
    "Rococo": 1200,
    "Northern Renaissance": 1100,
    "Naïve Art (Primitivism)": 900,
    "Abstract Expressionism": 700,
    "Neoclassicism": 1000,
    "Ukiyo-e": 900,
    "Early Renaissance": 1000,
    "Mannerism (Late Renaissance)": 800,
    "High Renaissance": 800,
    "Art Informel": 350,
    "Magic Realism": 600,
    "Abstract Art": 450,
    "Academicism": 600,
    "Color Field Painting": 320,
    "Art Deco": 450,
    "Minimalism": 200,
    "Op Art": 220,
    "Ink and wash painting": 200,
    "Divisionism": 250,
    "Luminism": 250,
    "Tenebrism": 160,
}

V32_PCORE_CKPT = ROOT / "runs/v32_nodino/pcore/PCore_NoDINO/PCore_NoDINO_s3500.pt"
V32_CNX_CACHE = ROOT / "runs/v32_nodino/cache/cnx_stiefel_cache.pt"


def find_wikiart_data_root() -> Path:
    """Resolve WikiArt all_data_info.csv + train/test root without hardcoded drive paths."""
    env_p = os.environ.get("WEAVE_WIKIART_ROOT", "").strip()
    cands = []
    if env_p:
        cands.append(Path(env_p))
    cands.extend([
        paths.datasets_root("wikiart_raw_full"),
        paths.asset_root() / "Latent_Style/Data",
        paths.asset_root() / "Data",
        ROOT.parent / "Latent_Style/Data",
    ])
    for p in cands:
        if (p / "all_data_info.csv").exists():
            return p
    raise FileNotFoundError(f"WikiArt Data root (all_data_info.csv) not found in {cands}")


__all__ = [
    "CACHE_DIR",
    "CKPT_DIR",
    "CORE_5_STYLES",
    "FIG_DIR",
    "MEAS_DIR",
    "OUT",
    "ROOT",
    "SEED_V35",
    "SEEN_MOVEMENT_TARGETS",
    "UNSEEN_MOVEMENTS",
    "V32_CNX_CACHE",
    "V32_PCORE_CKPT",
    "find_wikiart_data_root",
]
