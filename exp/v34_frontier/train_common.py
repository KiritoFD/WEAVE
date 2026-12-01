"""Compatibility entrypoint for src.train.core.p_core."""
import importlib
import sys

_impl = importlib.import_module("src.train.core.p_core")
from src.train.core.inference.p_eval import evaluate_v34_arm
from src.train.core.inference.p_style import MultiScaleTextureExtractor, measure_style_diversity
from src.train.core.support.p_schedule import schedule_for_v34

_impl.evaluate_v34_arm = evaluate_v34_arm
_impl.measure_style_diversity = measure_style_diversity
_impl.MultiScaleTextureExtractor = MultiScaleTextureExtractor
_impl.schedule_for_v34 = schedule_for_v34
sys.modules[__name__] = _impl
