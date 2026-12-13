"""Build or verify the adopted WikiArt V18 cache without hidden output paths."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from exp.v18 import clean_balanced_pool
from src.utils import decode_s10, load_s10_decoder
from exp.v18.structure import rgb_to_gray, rgb_to_structure_64


def smoke(pool_dir: Path, output_dir: Path, reference: Path, device: str, rows: int) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"smoke output must be empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = torch.load(reference, map_location="cpu", weights_only=False, mmap=True)["train"]
    indices = torch.linspace(0, len(cache["ids"]) - 1, rows).round().long()
    ids = [str(cache["ids"][index]) for index in indices.tolist()]
    z = cache["z"][indices].float()
    decoder = load_s10_decoder(device, dtype=torch.float32)
    rgb = decode_s10(decoder, z.to(device), batch=2, dtype=torch.float32).float()
    c64 = rgb_to_structure_64(rgb).cpu().half()
    y64 = F.avg_pool2d(rgb_to_gray(rgb), kernel_size=8, stride=8).cpu().half()
    c_error = (c64.float() - cache["c_64"][indices].float()).abs()
    y_error = (y64.float() - cache["y_64"][indices].float()).abs()
    if not torch.isfinite(c64).all() or not torch.isfinite(y64).all():
        raise ValueError("rebuilt V18 smoke tensors contain nonfinite values")
    if c_error.max() > 0.01 or y_error.max() > 0.01:
        raise ValueError(f"V18 structure parity failed: C64={c_error.max():.6g}, Y64={y_error.max():.6g}")
    payload = {"schema_version": 1, "ids": ids, "z": z.half(), "c_64": c64, "y_64": y64}
    output = output_dir / "v18_structure_smoke.pt"
    torch.save(payload, output)
    report = {"status": "SMOKE_VERIFIED", "device": device, "rows": rows,
              "source_order_matches": True, "source": "canonical V18 train.z rows",
              "c64_max_abs": float(c_error.max()),
              "y64_max_abs": float(y_error.max()), "output": str(output),
              "bytes": output.stat().st_size,
              "shapes": {key: list(payload[key].shape) for key in ("z", "c_64", "y_64")}}
    (output_dir / "receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def build(pool_dir: Path, output_root: Path, device: str) -> dict:
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"V18 build output root must be empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    import exp.v18.style_bank as builder

    builder.OUT = output_root / "runs" / "v18"
    train, test = builder.build_or_load_ccf_cache(pool_dir, 880, 60, device)
    return {"status": "BUILT", "output_root": str(output_root),
            "train_rows": len(train["train"]["ids"]), "holdout_rows": len(train["holdout"]["ids"]),
            "test750_rows": len(test["c_64"]), "device": device}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "smoke"))
    parser.add_argument("--pool-dir", type=Path, default=Path("weights_local/sd_pool_orig"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("runs/v18/cache/ccf_pool_cache.pt"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rows", type=int, default=2)
    args = parser.parse_args()
    if args.rows <= 0:
        raise ValueError("rows must be positive")
    result = (smoke(args.pool_dir, args.output_root, args.reference, args.device, args.rows)
              if args.action == "smoke" else build(args.pool_dir, args.output_root, args.device))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
