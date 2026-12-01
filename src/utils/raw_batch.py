"""Read raw batches with either inline RGB tensors or lossless PNG streams."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image


PNG_KEY = "rgb_png_v1"
_TORCH_LOAD = torch.load


class RawPayload(dict):
    """Dict-compatible payload that provides ``rgb_u8`` virtually from PNGs.

    This preserves direct ``torch.load(...)["rgb_u8"]`` readers across the
    repository without extracting the PNGs or storing duplicate pixels.
    """

    def __contains__(self, key):
        return key == "rgb_u8" and PNG_KEY in self or dict.__contains__(self, key)

    def __getitem__(self, key):
        if key == "rgb_u8" and not dict.__contains__(self, key) and PNG_KEY in self:
            return unpack_rgb_png(dict.__getitem__(self, PNG_KEY))
        return dict.__getitem__(self, key)

    def get(self, key, default=None):
        return self[key] if key in self else default

    def pop(self, key, *default):
        if key == "rgb_u8" and not dict.__contains__(self, key) and PNG_KEY in self:
            return self[key]
        return dict.pop(self, key, *default)


def install_legacy_torch_load_adapter() -> None:
    """Make old torch.load readers transparent to compact RGB payloads."""
    if getattr(torch.load, "_weave_raw_png_adapter", False):
        return

    def compatible_load(*args, **kwargs):
        payload = _TORCH_LOAD(*args, **kwargs)
        if isinstance(payload, dict) and PNG_KEY in payload and not isinstance(payload, RawPayload):
            return RawPayload(payload)
        return payload

    compatible_load._weave_raw_png_adapter = True
    torch.load = compatible_load


def pack_rgb_png(rgb: torch.Tensor, *, level: int = 1) -> dict:
    if rgb.dtype != torch.uint8 or rgb.ndim != 4 or rgb.shape[1] != 3 or not rgb.shape[0]:
        raise ValueError(f"expected nonempty uint8 RGB BCHW, got {rgb.dtype} {tuple(rgb.shape)}")
    blob = bytearray()
    offsets = [0]
    for array in rgb.detach().cpu().permute(0, 2, 3, 1).numpy():
        with BytesIO() as stream:
            Image.fromarray(array).save(stream, format="PNG", compress_level=level)
            blob.extend(stream.getbuffer())
        offsets.append(len(blob))
    return {"data": torch.frombuffer(blob, dtype=torch.uint8),
            "offsets": offsets, "shape": list(rgb.shape)}


def unpack_rgb_png(packed: dict) -> torch.Tensor:
    data = memoryview(packed["data"].cpu().numpy())
    offsets = packed["offsets"]
    n, c, h, w = packed["shape"]
    if (c != 3 or len(offsets) != n + 1 or offsets[0] != 0 or offsets[-1] != len(data)):
        raise ValueError("invalid raw PNG batch index")
    result = np.empty((n, c, h, w), dtype=np.uint8)
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        if not 0 <= start < end <= len(data):
            raise ValueError("invalid raw PNG image offset")
        with Image.open(BytesIO(data[start:end]), formats=["PNG"]) as image:
            if image.mode != "RGB" or image.size != (w, h):
                raise ValueError("invalid raw PNG image shape or mode")
            result[i] = np.asarray(image).transpose(2, 0, 1)
    return torch.from_numpy(result)


def load_raw_payload(file, *, map_location="cpu", weights_only: bool = False):
    """torch.load-compatible adapter for legacy RGB readers."""
    payload = torch.load(file, map_location=map_location, weights_only=weights_only)
    if isinstance(payload, dict) and PNG_KEY in payload and not isinstance(payload, RawPayload):
        return RawPayload(payload)
    return payload


def load_raw_batch(path: Path | str, *, map_location="cpu", weights_only: bool = False) -> dict:
    payload = load_raw_payload(path, map_location=map_location, weights_only=weights_only)
    if PNG_KEY in payload:
        packed = dict.pop(payload, PNG_KEY)
        rgb = unpack_rgb_png(packed)
        payload["rgb_u8"] = rgb if map_location == "cpu" else rgb.to(packed["data"].device)
    return payload


def load_raw_file(path: Path | str, *, map_location="cpu", weights_only: bool = False) -> dict:
    """Load an eval cache, adapting only the compact PNG raw format."""
    return load_raw_payload(path, map_location=map_location, weights_only=weights_only)
