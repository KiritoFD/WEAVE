"""Compatibility path for src.train.core.p_core."""
import importlib
import sys

_impl = importlib.import_module("src.train.core.p_core")
sys.modules[__name__] = _impl
