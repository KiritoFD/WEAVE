"""Frozen training source path and direct JSON/checkpoint persistence."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(os.environ["WEAVE_ROOT"]).resolve()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def save_checkpoint(path, payload):
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def activate(source):
    import sys

    source = Path(source)
    os.environ["PYTHONPATH"] = str(source)
    sys.path.insert(0, str(source))
    for relative in ("tools/12h", "tools/legacy_root", "tools/legacy_utils"):
        sys.path.append(str(source / relative))
    os.environ["WEAVE_STAGE1_GPU_ALLOWED"] = "1"
    import importlib

    importlib.import_module("src.train.core.e_core")
    importlib.import_module("src.eval.measure")
