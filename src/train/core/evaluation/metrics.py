"""Backward-compatible V34 evaluation imports."""
from src.train.core.inference.p_eval import evaluate_v34_arm
from src.train.core.inference.p_style import measure_style_diversity

__all__ = ["evaluate_v34_arm", "measure_style_diversity"]
