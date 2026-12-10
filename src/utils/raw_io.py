"""Atomic raw/PNG writers and lossless image IO helpers."""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from .png_storage import png_filename, save_png_batch_fast, validate_png_ids

from .raw_batch import (PNG_KEY, RawPayload, load_raw_batch, load_raw_file,
                        load_raw_payload, pack_rgb_png,
                        install_legacy_torch_load_adapter)
from .runtime import read_json, save_json


install_legacy_torch_load_adapter()


def raw_output_identity(raw_dir: Path | str) -> tuple[list[str], str]:
    root = Path(raw_dir)
    meta_path = root / "meta.json"
    meta = read_json(meta_path)
    task_ids = [task_id for batch in meta["batches"] for task_id in batch["ids"]]
    validate_png_ids(task_ids)
    if len(set(task_ids)) != len(task_ids) or len(task_ids) != meta["n_tasks"]:
        raise ValueError(f"raw output task manifest is invalid: {meta_path}")
    digest = hashlib.sha256()
    digest.update(meta_path.read_bytes())
    png_root = meta.get("png_dir")
    if png_root is not None:
        image_root = Path(png_root)
        if not image_root.is_absolute():
            image_root = root / image_root
        paths = [image_root / png_filename(task_id) for task_id in task_ids]
    else:
        paths = [root / batch["file"] for batch in meta["batches"]]
    for identity, path in zip(task_ids if png_root is not None else
                              [batch["file"] for batch in meta["batches"]], paths):
        digest.update(identity.encode("utf-8"))
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return task_ids, digest.hexdigest()


def export_raw_pngs(raw_dir: Path | str, out_dir: Path | str, *, max_workers: int = 8) -> int:
    raw_p = Path(raw_dir)
    meta = read_json(raw_p / "meta.json")
    ids = [task_id for batch in meta["batches"] for task_id in batch["ids"]]
    validate_png_ids(ids)
    total = 0
    for b in meta["batches"]:
        payload = load_raw_batch(raw_p / b["file"])
        if payload["ids"] != b["ids"]:
            raise ValueError(f"raw batch IDs differ from manifest: {b['file']}")
        total += save_png_batch_fast(payload["rgb_u8"], list(payload["ids"]), out_dir)
    if total != len(ids) or ("n_tasks" in meta and total != meta["n_tasks"]):
        raise ValueError("raw batch count differs from manifest")
    return total


def _pixel_hashes_hwc(u8_bchw: torch.Tensor) -> list[str]:
    return [hashlib.sha256(array.tobytes()).hexdigest()
            for array in u8_bchw.detach().cpu().permute(0, 2, 3, 1).numpy()]


class PNGWriter:
    """Write one lossless PNG per task plus the manifest consumed by src.eval.measure."""

    def __init__(self, arm_name: str, png_root: Path | str, *, kind: str = "weave",
                 expected_tasks: int = 750, compress_level: int = 1):
        self.arm_name = arm_name
        self.kind = kind
        self.expected_tasks = expected_tasks
        self.compress_level = compress_level
        self.path = Path(png_root) / arm_name
        self.png_dir = self.path / "images"
        self.png_dir.mkdir(parents=True, exist_ok=True)
        if (self.path / "meta.json").exists() or any(path.is_file() for path in self.png_dir.iterdir()):
            raise FileExistsError(f"PNG arm output already exists: {self.path}")
        self.batches: list[dict] = []
        self.n = 0

    def append(self, ids: list[str], rgb01: torch.Tensor) -> None:
        prior_ids = [task_id for batch in self.batches for task_id in batch["ids"]]
        validate_png_ids(prior_ids + ids)
        u8 = (rgb01.detach().cpu().float() * 255.0).round().clamp(0, 255).byte()
        save_png_batch_fast(u8, ids, self.png_dir, compress_level=self.compress_level)
        self.batches.append({"offset": self.n, "ids": list(ids),
                             "pixel_sha256": _pixel_hashes_hwc(u8)})
        self.n += len(ids)

    def finish(self, **extra) -> Path:
        if self.expected_tasks and self.n != self.expected_tasks:
            raise ValueError(f"expected {self.expected_tasks} tasks, got {self.n}")
        all_ids = [tid for b in self.batches for tid in b["ids"]]
        validate_png_ids(all_ids)
        expected_files = {png_filename(task_id) for task_id in all_ids}
        actual_files = {path.name for path in self.png_dir.iterdir() if path.is_file()}
        if actual_files != expected_files:
            raise ValueError(f"PNG image set differs from appended tasks: {self.png_dir}")
        save_json(self.path / "meta.json", {
            **extra,
            "kind": self.kind,
            "arm": self.arm_name,
            "n_tasks": self.n,
            "decoder": "S10",
            "storage": "png",
            "png_dir": "images",
            "batches": self.batches,
        })
        return self.path


def raw_dir_to_png(raw_dir: Path | str, png_root: Path | str, *, remove_raw: bool = True) -> Path:
    """Convert a legacy RawWriter directory to PNGWriter layout, then optionally delete raw batches."""
    raw_p, png_root = Path(raw_dir), Path(png_root)
    meta = read_json(raw_p / "meta.json")
    dst = png_root / raw_p.name
    png_dir = dst / "images"
    if dst.exists() and any(dst.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing PNG conversion: {dst}")
    if remove_raw:
        expected_raw = {"meta.json", *(entry["file"] for entry in meta["batches"])}
        actual_raw = {path.name for path in raw_p.iterdir() if path.is_file()}
        if actual_raw != expected_raw:
            raise FileExistsError(f"refusing to remove raw directory with unowned files: {raw_p}")
    all_ids = [task_id for entry in meta["batches"] for task_id in entry["ids"]]
    validate_png_ids(all_ids)
    png_dir.mkdir(parents=True, exist_ok=True)
    batches = []
    for entry in meta["batches"]:
        payload = load_raw_file(raw_p / entry["file"])
        ids = list(payload["ids"])
        if ids != entry["ids"]:
            raise ValueError(f"raw batch IDs differ from manifest: {entry['file']}")
        u8 = payload["rgb_u8"]
        save_png_batch_fast(u8, ids, png_dir)
        batches.append({"offset": entry.get("offset", len(batches)), "ids": ids,
                        "pixel_sha256": _pixel_hashes_hwc(u8)})
    if len(all_ids) != meta["n_tasks"]:
        raise ValueError("raw batch count differs from manifest")
    converted = {**meta, "storage": "png", "png_dir": "images", "batches": batches}
    save_json(dst / "meta.json", converted)
    if remove_raw:
        for entry in meta["batches"]:
            (raw_p / entry["file"]).unlink(missing_ok=True)
        (raw_p / "meta.json").unlink(missing_ok=True)
        raw_p.rmdir()
    return dst


class RawWriter:
    """Atomic batch writer compatible with src.eval.measure across V15-V19."""

    def __init__(self, arm_name: str, raw_root: Path | str, *, kind: str = "weave",
                 expected_tasks: int = 750, batch_digits: int = 5,
                 png_compress_level: int | None = 1):
        self.arm_name = arm_name
        self.kind = kind
        self.expected_tasks = expected_tasks
        self.batch_digits = batch_digits
        self.png_compress_level = png_compress_level
        self.path = Path(raw_root) / arm_name
        self.path.mkdir(parents=True, exist_ok=True)
        if (self.path / "meta.json").exists() or any(self.path.glob("batch_*.pt")):
            raise FileExistsError(f"raw arm output already exists: {self.path}")
        self.batches: list[dict] = []
        self.n = 0

    def append(self, ids: list[str], rgb01: torch.Tensor, z_final: torch.Tensor | None = None) -> None:
        prior_ids = [task_id for batch in self.batches for task_id in batch["ids"]]
        validate_png_ids(prior_ids + ids)
        fname = f"batch_{self.n:0{self.batch_digits}d}.pt"
        u8 = (rgb01.detach().cpu().float() * 255.0).round().clamp(0, 255).byte()
        payload = {"ids": list(ids)}
        if self.png_compress_level is None:
            payload["rgb_u8"] = u8
        else:
            payload[PNG_KEY] = pack_rgb_png(u8, level=self.png_compress_level)
            payload = RawPayload(payload)
        if z_final is not None:
            payload["z_final"] = z_final.detach().cpu().half()
        tmp = self.path / (fname + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(self.path / fname)
        self.batches.append({"offset": self.n, "file": fname, "ids": list(ids)})
        self.n += len(ids)

    def finish(self, **extra) -> Path:
        if self.expected_tasks and self.n != self.expected_tasks:
            raise ValueError(f"expected {self.expected_tasks} tasks, got {self.n}")
        all_ids = [tid for b in self.batches for tid in b["ids"]]
        validate_png_ids(all_ids)
        meta = {
            "kind": self.kind,
            "arm": self.arm_name,
            "n_tasks": self.n,
            "decoder": "S10",
            "batches": self.batches,
            **extra,
        }
        save_json(self.path / "meta.json", meta)
        return self.path
