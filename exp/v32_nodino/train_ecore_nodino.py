"""Compatibility entrypoint for src.train.core.e_core."""
import importlib
import sys

_impl = importlib.import_module("src.train.core.e_core")
if __name__ == "__main__":
    _impl.main()
else:
    sys.modules[__name__] = _impl
