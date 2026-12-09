"""Package the fixed-reference Qwen Turbo Test750 PNG and score delivery."""
from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

from PIL import Image


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package(dataset: str, run_root: Path) -> None:
    arm = run_root / "Qwen_Turbo_BF16_8step"
    rows = [json.loads(line) for line in (arm / "generated.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = json.loads((arm / "eval.json").read_text(encoding="utf-8"))
    generation = json.loads((run_root / "generation.json").read_text(encoding="utf-8"))
    if (len(rows) != 750 or len({row["task_id"] for row in rows}) != 750
            or len(summary["rows"]) != 750 or generation["completed"] != 750):
        raise ValueError("delivery package requires 750 generated and scored tasks")
    archive_path = run_root.parent / f"qwen_{dataset}_750_pngs.tar"
    with tarfile.open(archive_path, "w") as archive:
        for row in rows:
            path = arm / row["png"]
            if _sha256(path) != row["png_sha256"]:
                raise ValueError(f"output hash mismatch: {row['task_id']}")
            with Image.open(path) as image:
                if image.format != "PNG" or image.size != (512, 512):
                    raise ValueError(f"invalid output PNG: {row['task_id']} {image.size}")
            archive.add(path, arcname=f"images/{path.name}")
        for path in (arm / "generated.jsonl", arm / "eval.json", run_root / "generation.json"):
            archive.add(path, arcname=path.name)
    digest = _sha256(archive_path)
    archive_path.with_suffix(".tar.sha256").write_text(
        f"{digest}  {archive_path.name}\n", encoding="utf-8")
    print(f"PACKAGED {archive_path} bytes={archive_path.stat().st_size} sha256={digest}", flush=True)
