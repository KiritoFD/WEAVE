"""Compatibility path for src.train.core.objectives."""
import importlib
import sys

_impl = importlib.import_module("src.train.core.objectives")
sys.modules[__name__] = _impl
