"""Backward-compatible PRISM v25 module alias."""
from __future__ import annotations

from importlib import import_module
import sys

_implementation = import_module("src.model.prism_v25")
sys.modules[__name__] = _implementation
