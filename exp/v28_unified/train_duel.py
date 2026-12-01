"""Compatibility entrypoint for src.train.core.duel."""
import importlib
import sys

_impl = importlib.import_module("src.train.core.duel")
sys.modules[__name__] = _impl
