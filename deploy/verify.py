"""Verify every file in an extracted CLEAVE release without CUDA dependencies."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def verify(root: Path) -> int:
    root = root.resolve()
    lines = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    checked = 0
    for line in lines:
        expected, relative = line.split("  ", 1)
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Checksum path leaves the release: {relative}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {relative}")
        checked += 1
    print(f"Verified {checked}/{len(lines)} release files")
    return checked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parents[1])
    verify(parser.parse_args().root)


if __name__ == "__main__":
    main()
