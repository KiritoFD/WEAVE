"""Compatibility path for src.train.core.checkpoint."""
import importlib
import sys

_impl = importlib.import_module("src.train.core.checkpoint")
sys.modules[__name__] = _impl
