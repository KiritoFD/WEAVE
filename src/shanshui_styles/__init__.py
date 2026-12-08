"""Multi-substyle (Photo -> Ink Wash / Light Crimson / Blue-Green) V35 Shan-shui training package."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from src.shanshui import REPO, collect_images, load_rgb512, make_comparison_grid, resolve_repo_path

DEFAULT_STYLES: tuple[str, ...] = ("ink_wash", "light_crimson", "blue_green")
# ``WEAVE_STYLES`` lets the same photo->N-style pipeline train any closed style set
# (P2A-256, R5-WikiArt, ...) without forking the trainer.  Unset keeps Shan-shui.
STYLES: tuple[str, ...] = tuple(
    name.strip() for name in os.environ.get("WEAVE_STYLES", "").split(",") if name.strip()
) or DEFAULT_STYLES
STYLE_TIDS: dict[str, int] = {name: idx for idx, name in enumerate(STYLES)}
STYLE_ZH: dict[str, str] = {
    "ink_wash": "水墨",
    "light_crimson": "浅绛",
    "blue_green": "青绿",
}


def validate_substyle_config(cfg: dict[str, Any]) -> None:
    """Validate Photo -> 3-Substyle contract (no cross-painting conversion, clean scratch init)."""
    styles = tuple(cfg.get("styles", []))
    if styles != STYLES:
        raise ValueError(f"Expected styles={STYLES}, got {styles!r}")
    if len(styles) < 2:
        raise ValueError("need at least two closed styles")
    if bool(cfg.get("allow_cross_painting_transfer", False)):
        raise ValueError("Cross-painting conversion between sub-styles must be disabled (Photo -> 3 Substyles only)")
    if not bool(cfg.get("p", {}).get("from_scratch", False)):
        raise ValueError("P-Core must train from_scratch=True so tid=0/1/2 do not inherit Core-5 Western priors")
    if not bool(cfg.get("e", {}).get("from_scratch", False)):
        raise ValueError("E-Core must train from_scratch=True so tid=0/1/2 do not inherit Core-5 Western priors")


__all__ = [
    "REPO",
    "DEFAULT_STYLES",
    "STYLES",
    "STYLE_TIDS",
    "STYLE_ZH",
    "collect_images",
    "load_rgb512",
    "make_comparison_grid",
    "resolve_repo_path",
    "validate_substyle_config",
]
