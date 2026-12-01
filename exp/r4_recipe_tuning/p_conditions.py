"""Compatibility path for src.train.core.p_conditions."""
import importlib
import sys

_impl = importlib.import_module("src.train.core.p_conditions")
sys.modules[__name__] = _impl
