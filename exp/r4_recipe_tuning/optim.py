"""Compatibility path for src.train.core.optim."""
import importlib
import sys

_impl = importlib.import_module("src.train.core.optim")
sys.modules[__name__] = _impl
