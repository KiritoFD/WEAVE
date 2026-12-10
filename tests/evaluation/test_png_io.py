from __future__ import annotations

import hashlib
import json

import numpy as np
from PIL import Image
import pytest
import torch

from src.utils.raw_io import PNGWriter, RawWriter, export_raw_pngs, raw_dir_to_png
from src.utils.raw_batch import (PNG_KEY, RawPayload, install_legacy_torch_load_adapter,
                                 pack_rgb_png)
from src.utils.png_storage import save_png_batch_fast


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


def test_legacy_torch_load_decodes_png_rgb_and_preserves_latent(tmp_path):
    rgb = torch.arange(2 * 3 * 8 * 8, dtype=torch.uint8).reshape(2, 3, 8, 8)
    latent = torch.arange(2 * 4 * 4 * 4, dtype=torch.float16).reshape(2, 4, 4, 4)
    path = tmp_path / "batch.pt"
    torch.save({"ids": ["a", "b"], PNG_KEY: pack_rgb_png(rgb),
        "z_final": latent}, path)
    install_legacy_torch_load_adapter()

    payload = torch.load(path, map_location="cpu", weights_only=False)

    assert isinstance(payload, RawPayload)
    assert payload["ids"] == ["a", "b"]
    assert torch.equal(payload["rgb_u8"], rgb)
    assert torch.equal(payload["z_final"], latent)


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


def test_png_writer_rejects_colliding_ids_before_write(tmp_path):
    rgb = torch.zeros(2, 3, 8, 8)
    with pytest.raises(ValueError, match="colliding"):
        save_png_batch_fast(rgb.byte(), ["a/b", "a__b"], tmp_path)
    assert not list(tmp_path.glob("*.png"))


def test_png_publish_is_atomic_and_leaves_no_temporary_file(tmp_path):
    rgb = torch.full((1, 3, 8, 8), 127, dtype=torch.uint8)
    save_png_batch_fast(rgb, ["task/a"], tmp_path)
    assert np.array_equal(_read_png(tmp_path / "task__a.png"), rgb[0].permute(1, 2, 0).numpy())
    assert not list(tmp_path.glob("*.tmp-*"))


def test_png_and_raw_writers_reject_cross_batch_filename_collisions(tmp_path):
    png = PNGWriter("arm", tmp_path / "png", expected_tasks=0)
    png.append(["a/b"], torch.zeros(1, 3, 8, 8))
    with pytest.raises(ValueError, match="colliding"):
        png.append(["a__b"], torch.zeros(1, 3, 8, 8))

    raw = RawWriter("arm", tmp_path / "raw", expected_tasks=0)
    raw.append(["a/b"], torch.zeros(1, 3, 8, 8))
    with pytest.raises(ValueError, match="colliding"):
        raw.append(["a__b"], torch.zeros(1, 3, 8, 8))


def test_export_raw_pngs_rejects_cross_batch_collisions(tmp_path):
    raw = RawWriter("arm", tmp_path / "raw", expected_tasks=0)
    raw.append(["a/b"], torch.zeros(1, 3, 8, 8))
    raw_path = raw.finish()
    second = torch.ones(1, 3, 8, 8)
    batch = {"ids": ["a__b"], "rgb_u8": (second * 255).byte()}
    torch.save(batch, raw_path / "batch_00001.pt")
    meta = json.loads((raw_path / "meta.json").read_text())
    meta["batches"].append({"offset": 1, "file": "batch_00001.pt", "ids": ["a__b"]})
    meta["n_tasks"] = 2
    (raw_path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="colliding"):
        export_raw_pngs(raw_path, tmp_path / "png")
    assert not list((tmp_path / "png").glob("*.png")) if (tmp_path / "png").exists() else True


def test_raw_conversion_refuses_overwrite_before_removing_raw(tmp_path):
    raw = RawWriter("arm", tmp_path / "raw", expected_tasks=1)
    raw.append(["a"], torch.zeros(1, 3, 8, 8))
    raw_path = raw.finish()
    existing = tmp_path / "png" / "arm"
    existing.mkdir(parents=True)
    (existing / "unrelated.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="overwrite"):
        raw_dir_to_png(raw_path, tmp_path / "png", remove_raw=True)
    assert (raw_path / "meta.json").is_file()
