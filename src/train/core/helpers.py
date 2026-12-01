"""Backward-compatible exports for the original shared training helpers."""
from src.train.core.training.data_sampling import (
    MODE_PATTERN_2TIER,
    _compute_targets,
    _sample_duel_batch,
    _sample_strengths_and_targets,
    relaxed_l1_weight,
)

__all__ = ["MODE_PATTERN_2TIER", "_compute_targets", "_sample_duel_batch",
           "_sample_strengths_and_targets", "relaxed_l1_weight"]
