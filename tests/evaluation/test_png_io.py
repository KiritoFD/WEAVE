from __future__ import annotations

import hashlib
import json

import numpy as np
from PIL import Image
import torch

from src.utils.raw_io import PNGWriter, RawWriter, raw_dir_to_png


def _read_png(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def test_png_writer_manifest_and_pixel_hashes(tmp_path):
    rgb = torch.rand(2, 3, 8, 8)
    ids = ["task/a", "task_b"]
    writer = PNGWriter("arm", tmp_path, expected_tasks=2)
    writer.append(ids, rgb)
    writer.finish()

    meta = json.loads((tmp_path / "arm" / "meta.json").read_text(encoding="utf-8"))
    assert meta["storage"] == "png"
    assert meta["png_dir"] == "images"
    assert meta["batches"][0]["ids"] == ids
    expected_u8 = (rgb * 255.0).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
    for task_id, expected in zip(ids, expected_u8):
        path = tmp_path / "arm" / "images" / f"{task_id.replace('/', '__')}.png"
        actual = _read_png(path)
        assert np.array_equal(actual, expected)
        assert hashlib.sha256(actual.tobytes()).hexdigest() == meta["batches"][0]["pixel_sha256"][ids.index(task_id)]


def test_raw_dir_to_png_preserves_pixels_and_removes_batches(tmp_path):
    rgb = torch.rand(2, 3, 8, 8)
    ids = ["a", "b"]
    raw = RawWriter("arm", tmp_path / "raw", expected_tasks=2)
    raw.append(ids, rgb)
    raw_path = raw.finish()

    png_path = raw_dir_to_png(raw_path, tmp_path / "png", remove_raw=True)

    assert not raw_path.exists()
    meta = json.loads((png_path / "meta.json").read_text(encoding="utf-8"))
    assert meta["storage"] == "png"
    expected_u8 = (rgb * 255.0).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
    for task_id, expected in zip(ids, expected_u8):
        assert np.array_equal(_read_png(png_path / "images" / f"{task_id}.png"), expected)
