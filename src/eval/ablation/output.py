"""Resumable, pixel-hashed PNG output contract for ablation arms."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.utils.raw_io import _pixel_hashes_hwc, save_png_batch_fast
from src.utils.png_storage import png_filename, validate_png_ids
from src.utils.runtime import read_json, save_json


class AblationPNGWriter:
    def __init__(self, name: str, root: Path, tasks: list[dict], *, kind: str,
                 contract_sha256: str, metadata: dict, resume_unmanifested: bool = False,
                 resume_generated: bool = False):
        self.path = root / name
        self.image_dir = self.path / "images"
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.ids = [task["task_id"] for task in tasks]
        validate_png_ids(self.ids)
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("duplicate task IDs in ablation task contract")
        self.contract_sha256 = contract_sha256
        self.meta = {"kind": kind, "arm": name, "decoder": "S10", "storage": "png",
                     "png_dir": "images", "n_tasks": len(tasks), "task_ids": self.ids,
                     "ablation_contract_sha256": contract_sha256, "complete": False,
                     **metadata, "batches": []}
        meta_path = self.path / "meta.json"
        self.n = 0
        self.incomplete_without_meta = not meta_path.exists()
        if meta_path.exists():
            self.meta = read_json(meta_path)
            if (self.meta["ablation_contract_sha256"] != contract_sha256
                    or self.meta["arm"] != name or self.meta["n_tasks"] != len(tasks)
                    or self.meta.get("task_ids") != self.ids
                    or self.meta.get("storage") != "png" or self.meta.get("png_dir") != "images"):
                raise ValueError(f"ablation PNG manifest contract mismatch: {meta_path}")
            prefix = [task_id for batch in self.meta["batches"] for task_id in batch["ids"]]
            if prefix != self.ids[:len(prefix)] or len(prefix) > len(self.ids):
                raise ValueError(f"ablation PNG manifest conflicts with task order: {meta_path}")
            if self.meta["complete"] and prefix != self.ids:
                raise ValueError(f"completed ablation arm has an incomplete manifest: {meta_path}")
            if prefix and not resume_generated:
                raise FileExistsError(f"partial generated arm exists; explicit resume is disabled: {self.path}")
            self._validate_existing(prefix)
            self.n = len(prefix)
        else:
            unexpected = {path.name for path in self.image_dir.iterdir() if path.is_file()} - {
                png_filename(task_id) for task_id in self.ids}
            if unexpected:
                raise FileExistsError(f"unowned ablation PNGs exist in {self.image_dir}")
            if any(self.image_dir.iterdir()):
                if not resume_unmanifested or not resume_generated:
                    raise FileExistsError(f"unowned ablation PNGs lack a matching arm contract: {self.image_dir}")
                self._scan_unmanifested_prefix()
                self.n = 0
            save_json(meta_path, self.meta)

    def _validate_existing(self, prefix: list[str]) -> int:
        expected_offset = 0
        for batch in self.meta["batches"]:
            if batch["offset"] != expected_offset or len(batch["ids"]) != len(batch["pixel_sha256"]):
                raise ValueError(f"ablation PNG batch manifest is malformed: {self.path / 'meta.json'}")
            for task_id, expected_hash in zip(batch["ids"], batch["pixel_sha256"]):
                path = self.image_dir / png_filename(task_id)
                with Image.open(path) as image:
                    actual = sha256(np.asarray(image.convert("RGB"), dtype=np.uint8).copy().tobytes()).hexdigest()
                if actual != expected_hash:
                    raise ValueError(f"ablation PNG hash mismatch: {path}")
            expected_offset += len(batch["ids"])
        expected_files = {png_filename(task_id)
                          for task_id in self.ids[:expected_offset]}
        actual_files = {path.name for path in self.image_dir.iterdir() if path.is_file()}
        all_expected = {png_filename(task_id) for task_id in self.ids}
        if actual_files - all_expected or self.meta["complete"] and actual_files != expected_files:
            raise ValueError(f"ablation PNG files disagree with the manifest: {self.image_dir}")
        present_prefix = 0
        while (present_prefix < len(self.ids)
               and png_filename(self.ids[present_prefix]) in actual_files):
            present_prefix += 1
        if actual_files != {png_filename(task_id) for task_id in self.ids[:present_prefix]}:
            raise ValueError(f"ablation PNG set has a gap: {self.image_dir}")
        return expected_offset

    def _scan_unmanifested_prefix(self) -> int:
        actual = {path.name for path in self.image_dir.iterdir() if path.is_file()}
        prefix = 0
        while prefix < len(self.ids) and png_filename(self.ids[prefix]) in actual:
            prefix += 1
        expected_prefix = {png_filename(task_id) for task_id in self.ids[:prefix]}
        if actual != expected_prefix:
            raise ValueError(f"unmanifested PNG set is not a task prefix: {self.image_dir}")
        return prefix

    @property
    def complete(self) -> bool:
        return self.meta["complete"]

    def append(self, ids: list[str], rgb01: torch.Tensor) -> None:
        if ids != self.ids[self.n:self.n + len(ids)]:
            raise ValueError("ablation PNG writer received task ids out of order")
        u8 = (rgb01.detach().cpu().float().mul(255).round().clamp(0, 255).byte())
        hashes = _pixel_hashes_hwc(u8)
        missing, missing_ids, saw_missing = [], [], False
        for index, task_id in enumerate(ids):
            path = self.image_dir / png_filename(task_id)
            if not path.exists():
                saw_missing = True
                missing.append(u8[index:index + 1])
                missing_ids.append(task_id)
                continue
            if saw_missing:
                raise ValueError(f"ablation PNG batch contains a task-order gap at {path}")
            with Image.open(path) as image:
                pixels = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
            if sha256(pixels.tobytes()).hexdigest() != hashes[index]:
                raise ValueError(f"ablation PNG differs from deterministic output: {path}")
        if missing:
            save_png_batch_fast(torch.cat(missing), missing_ids, self.image_dir)
        self.meta["batches"].append({"offset": self.n, "ids": ids, "pixel_sha256": hashes})
        self.n += len(ids)
        self.meta["n_written"] = self.n
        save_json(self.path / "meta.json", self.meta)
        self.incomplete_without_meta = False

    def finish(self) -> Path:
        if self.n != len(self.ids):
            raise ValueError(f"ablation arm wrote {self.n}/{len(self.ids)} tasks")
        self.meta["complete"] = True
        self.meta["n_written"] = self.n
        save_json(self.path / "meta.json", self.meta)
        return self.path
