"""Synchronous CPU snapshots with atomic publication and verified identities."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import torch

from src.train.core.checkpoint import atomic_json, atomic_torch_save, sha256_file


def cpu_snapshot(value):
    if torch.is_tensor(value):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {key: cpu_snapshot(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_snapshot(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_snapshot(item) for item in value)
    return value


def contract_sha256(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def verify_file(root: Path, row: dict) -> Path:
    path = root / row["path"]
    if path.stat().st_size != row["size"] or sha256_file(path) != row["sha256"]:
        raise ValueError(f"checkpoint SHA/size mismatch: {path}")
    return path


def file_record(root: Path, path: Path, step: int) -> dict:
    return {"path": path.relative_to(root).as_posix(), "step": step,
            "size": path.stat().st_size, "sha256": sha256_file(path)}


def save_resume(run_dir: Path, payload: dict) -> Path:
    folder = run_dir / "resume"
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {"schema_version": 1}
    step = int(payload["step"])
    if "latest" in manifest:
        try:
            verify_file(folder, manifest["latest"])
        except (OSError, ValueError):
            if "previous" not in manifest:
                raise
            verify_file(folder, manifest["previous"])
            manifest["latest"] = manifest.pop("previous")
        if step < manifest["latest"]["step"]:
            raise ValueError("resume publication cannot move backwards")
        if step == manifest["latest"]["step"]:
            return verify_file(folder, manifest["latest"])
    destination = folder / f"step_{step:06d}.pt"
    atomic_torch_save(destination, cpu_snapshot({**payload, "weight_type": "full_resume", "schema_version": 1}))
    if "latest" in manifest:
        manifest["previous"] = manifest["latest"]
    manifest["latest"] = file_record(folder, destination, step)
    atomic_json(manifest_path, manifest)
    keep = {row["path"] for row in manifest.values() if isinstance(row, dict) and "path" in row}
    for old in folder.glob("step_*.pt"):
        if old.name not in keep:
            old.unlink()
    numbered = sorted((path for path in folder.glob("step_*.pt") if path.name in keep),
                      key=lambda path: int(path.stem.split("_")[1]))
    if len(numbered) > 2:
        raise RuntimeError("resume rotation retained more than latest and previous")
    return destination


def load_resume(run_dir: Path, slot: str = "latest") -> tuple[dict, Path]:
    folder = run_dir / "resume"
    manifest = json.loads((folder / "manifest.json").read_text())
    slots = [slot, "previous"] if slot == "latest" else [slot]
    for name in slots:
        try:
            row = manifest[name]
        except KeyError:
            if name == "previous":
                break
            raise
        try:
            path = verify_file(folder, row)
        except (OSError, ValueError):
            if name == "latest" and "previous" in manifest:
                continue
            raise
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload["weight_type"] != "full_resume" or payload["step"] != row["step"]:
            if name == "latest" and "previous" in manifest:
                continue
            raise ValueError("resume manifest/payload identity mismatch")
        payload["resume_slot"] = name
        return payload, path
    raise ValueError("latest and previous resume slots are both unavailable or corrupt")


class OnlineTrajectory:
    def __init__(self, run_dir: Path, model: torch.nn.Module, *, core: str, interval: int,
                 metadata: dict, resume_step: int = 0):
        if interval <= 0 or core not in {"E", "P"}:
            raise ValueError("online trajectory needs a positive interval and E/P core")
        self.root, self.interval, self.metadata = run_dir, interval, metadata
        self.path = run_dir / "online" / "manifest.json"
        self.parameter_names = tuple(name for name, _ in model.named_parameters())
        self.buffer_names = tuple(name for name, _ in model.named_buffers())
        schema = {name: [list(value.shape), str(value.dtype)] for name, value in model.state_dict().items()}
        self.contract = {"core": core, "parameter_names": list(self.parameter_names),
                         "buffer_names": list(self.buffer_names),
                         "state_schema": schema, "metadata": metadata, "interval": interval}
        self.contract_sha = contract_sha256(self.contract)
        self.rows = []
        if self.path.is_file():
            manifest = json.loads(self.path.read_text())
            if manifest["contract_sha256"] != self.contract_sha:
                raise ValueError("online trajectory contract changed")
            self.rows = manifest["snapshots"]
            later = [row for row in self.rows if row["step"] > resume_step]
            if later:
                quarantine = run_dir / "online" / "attempts" / str(time.time_ns())
                quarantine.mkdir(parents=True)
                for row in later:
                    verify_file(run_dir, row).replace(quarantine / Path(row["path"]).name)
                atomic_json(quarantine / "manifest.json", {"superseded_after_step": resume_step, "snapshots": later})
                self.rows = [row for row in self.rows if row["step"] <= resume_step]
                self._publish()
        if resume_step and (not self.rows or self.rows[0]["step"] != 0):
            raise ValueError("resumed trajectory is missing step0")
        if resume_step == 0 and not self.rows:
            self.save(model, 0)

    def _publish(self):
        atomic_json(self.path, {"schema_version": 1, "weight_type": "online", "parameter_dtype": "fp32_master",
                    "contract": self.contract, "contract_sha256": self.contract_sha, "snapshots": self.rows})

    def save(self, model: torch.nn.Module, step: int, *, force: bool = False) -> Path | None:
        if step % self.interval and not force:
            return None
        if self.rows and step <= self.rows[-1]["step"]:
            if step != self.rows[-1]["step"]:
                raise ValueError("online snapshots must be monotonic")
            return verify_file(self.root, self.rows[-1])
        if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
            raise TypeError("online trajectory requires FP32 master parameters")
        path = self.root / "online" / f"step_{step:06d}.pt"
        atomic_torch_save(path, {"ema": cpu_snapshot(model.state_dict()), "step": step,
                          "weight_type": "online", "parameter_dtype": "fp32_master",
                          "schema_version": 1, "parameter_names": self.parameter_names,
                          "buffer_names": self.buffer_names,
                          "contract_sha256": self.contract_sha, **self.metadata})
        self.rows.append(file_record(self.root, path, step))
        self._publish()
        return path
