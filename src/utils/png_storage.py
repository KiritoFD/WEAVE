"""Bounded, persistent PNG encoding and atomic image publication."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import os
from pathlib import Path
import threading

from PIL import Image
import torch


_PNG_POOL = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1),
                               thread_name_prefix="weave-png")


def png_filename(task_id: str) -> str:
    if not task_id or "\0" in task_id:
        raise ValueError(f"invalid task ID for PNG filename: {task_id!r}")
    filename = task_id.replace("/", "__").replace("\\", "__") + ".png"
    return filename


def validate_png_ids(task_ids: list[str]) -> None:
    names = [png_filename(task_id) for task_id in task_ids]
    if len(set(names)) != len(names):
        raise ValueError("task IDs map to colliding PNG filenames")


def save_png_batch_fast(u8_bchw: torch.Tensor, task_ids: list[str], out_dir: Path | str,
                        *, compress_level: int = 1) -> int:
    if u8_bchw.dtype != torch.uint8 or u8_bchw.ndim != 4 or u8_bchw.shape[1] != 3:
        raise ValueError(f"expected uint8 RGB BCHW, got {u8_bchw.dtype} {tuple(u8_bchw.shape)}")
    if len(task_ids) != u8_bchw.shape[0]:
        raise ValueError(f"task ID count {len(task_ids)} != image count {u8_bchw.shape[0]}")
    validate_png_ids(task_ids)
    names = [png_filename(task_id) for task_id in task_ids]
    if not 0 <= compress_level <= 9:
        raise ValueError(f"invalid PNG compression level: {compress_level}")
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    arrays = u8_bchw.detach().cpu().permute(0, 2, 3, 1).numpy()
    token = threading.get_ident()
    written = []

    def write_one(item: tuple[str, object]) -> None:
        name, array = item
        target = destination / name
        temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}-{token}")
        try:
            Image.fromarray(array).save(temporary, format="PNG", compress_level=compress_level)
            with temporary.open("rb+") as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, target)
            written.append(target)
        finally:
            temporary.unlink(missing_ok=True)

    pairs = iter(zip(names, arrays))
    while batch := list(islice(pairs, _PNG_POOL._max_workers * 2)):
        list(_PNG_POOL.map(write_one, batch))
    if written and os.name != "nt":
        descriptor = os.open(destination, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    return len(names)
