"""Pack the exact train-time CNX and A3 tensors used by final E00/P11."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from src.utils.runtime import REPO
from exp.v18 import STYLES


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def source_paths(root: Path) -> dict[str, Path]:
    return {
        "stiefel": root / "runs/v32_nodino/cache/cnx_stiefel_cache.pt",
        "k8_bank": root / "runs/v32_nodino/cache/k8_cnx417_bank.pt",
        "ec_stats": root / "runs/v32_nodino/cache/ecore_raw_stats_cnx417.pt",
        "a3_priors": root / "runs/v34_frontier/cache/v34_analytic_priors.pt",
        "v18_cache": root / "runs/v18/cache/ccf_pool_cache.pt",
    }


def pack(root: Path, output: Path) -> dict:
    paths = source_paths(root)
    stiefel, bank, ec_stats, a3, v18 = (load(paths[key]) for key in paths)
    train, holdout = v18["train"], v18["holdout"]
    if (len(train["z"]), len(holdout["z"]), len(stiefel["test750"]["q32"])) != (4400, 300, 750):
        raise ValueError("final WikiArt train/holdout/Test750 rows changed")
    if len(train["ids"]) != 4400 or len(train["sid"]) != 4400 or len(holdout["ids"]) != 300:
        raise ValueError("V18 split identities do not match final V32 feature rows")
    core_indices = [indices.long().cpu().contiguous() for indices in bank["core_idx_per_style"]]
    for sid, indices in enumerate(core_indices):
        if indices.numel() != 180 or bool((indices < 0).any()) or bool((indices >= 4400).any()):
            raise ValueError(f"K8 style {sid} indices violate the adopted 180/4400 contract")
        if not bool((train["sid"][indices] == sid).all()):
            raise ValueError(f"K8 style {sid} indices point to a different V18 style")

    train_ids = [str(value) for value in train["ids"]]
    train_ids_sha = hashlib.sha256(json.dumps(train_ids, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    source_receipt = {
        key: {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size,
              "modified_ns": path.stat().st_mtime_ns}
        for key, path in paths.items()
    }
    payload = {
        "schema_version": 1,
        "identity": "HELIOS_E00_P11_WikiArt_final_condition_assets",
        "provenance": {
            "source_files": source_receipt,
            "styles": list(STYLES),
            "rows": {"train": 4400, "holdout": 300, "test750": 750},
            "train_ids_sha256": train_ids_sha,
            "train_order": "V18 train IDs; q32 and norm_417_all use this exact row order",
            "k8_indices": "Exact adopted V32 core indices; do not replace with adaptation KNN",
            "retired_fields": ["cnx_gray", "holdout/test750 cnx_gray", "sub_scene", "sub_exemplar_z", "raw_mean", "raw_std"],
        },
        "stiefel": {
            "W_stiefel_cnx": stiefel["W_stiefel_cnx"].float().contiguous(),
            "train": {"q32": stiefel["train"]["q32"].contiguous()},
            "holdout": {"q32": stiefel["holdout"]["q32"].contiguous()},
            "test750": {"q32": stiefel["test750"]["q32"].contiguous()},
        },
        "bank": {
            "norm_417_all": bank["norm_417_all"].contiguous(),
            "sub_raw417": bank["sub_raw417"].contiguous(),
            "core_idx_per_style": core_indices,
        },
        "ec_stats": {"raw_stats": ec_stats["raw_stats"].contiguous()},
        "a3_priors": {key: value.contiguous() for key, value in a3.items()},
        "train_ids": train_ids,
        "train_sid": train["sid"].long().contiguous(),
        "holdout_ids": [str(value) for value in holdout["ids"]],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(output)
    return {"path": str(output), "bytes": output.stat().st_size, "sha256": sha256(output)}


def verify(pack_path: Path, compare_root: Path | None) -> dict:
    packed = load(pack_path)
    if packed["schema_version"] != 1 or packed["identity"] != "HELIOS_E00_P11_WikiArt_final_condition_assets":
        raise ValueError("unsupported final CNX asset contract")
    stiefel, bank, stats = packed["stiefel"], packed["bank"], packed["ec_stats"]
    tensors = {
        "W_stiefel_cnx": (stiefel["W_stiefel_cnx"], (384, 32)),
        "train.q32": (stiefel["train"]["q32"], (4400, 32, 16, 16)),
        "holdout.q32": (stiefel["holdout"]["q32"], (300, 32, 16, 16)),
        "test750.q32": (stiefel["test750"]["q32"], (750, 32, 16, 16)),
        "norm_417_all": (bank["norm_417_all"], (4400, 417)),
        "sub_raw417": (bank["sub_raw417"], (5, 8, 417)),
        "ec_stats.raw_stats": (stats["raw_stats"], (5, 417)),
    }
    for name, (tensor, shape) in tensors.items():
        if tuple(tensor.shape) != shape or not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name} shape or finite-value contract failed: {tuple(tensor.shape)}")
    if len(packed["train_ids"]) != 4400 or len(packed["holdout_ids"]) != 300:
        raise ValueError("packed V18 IDs do not cover the fixed splits")
    parity = {}
    if compare_root is not None:
        source_files = source_paths(compare_root)
        source_v18 = load(source_files["v18_cache"])
        source_ids = [str(value) for value in source_v18["train"]["ids"]]
        source_ids_sha = hashlib.sha256(json.dumps(source_ids, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        if packed["train_ids"] != source_ids or packed["provenance"]["train_ids_sha256"] != source_ids_sha:
            raise ValueError("packed training identity/order differs from the canonical V18 split")
        if not torch.equal(packed["train_sid"], source_v18["train"]["sid"].long()):
            raise ValueError("packed style labels/order differ from the canonical V18 split")

        original = load(source_files["stiefel"])
        from src.model.conditioning import extract_cnx_q32

        for split, count in (("train", 8), ("test750", 8)):
            source_gray = original[split]["cnx_gray"][:count].float()
            rebuilt = extract_cnx_q32(source_gray, stiefel["W_stiefel_cnx"]).half()
            expected = stiefel[split]["q32"][:count]
            error = (rebuilt.float() - expected.float()).abs()
            if error.max() > 0.003:
                raise ValueError(f"{split} Q32 rebuild parity failed: max_abs={error.max().item():.6g}")
            parity[split] = {"rows": count, "max_abs": float(error.max()), "mean_abs": float(error.mean())}
        if not torch.equal(stiefel["W_stiefel_cnx"], original["W_stiefel_cnx"]):
            raise ValueError("packed fitted Stiefel basis differs from its source")

        source_bank = load(source_files["k8_bank"])
        for key in ("norm_417_all", "sub_raw417"):
            if not torch.equal(bank[key], source_bank[key]):
                raise ValueError(f"packed K8 field differs from source: {key}")
        if any(not torch.equal(left, right) for left, right in zip(bank["core_idx_per_style"], source_bank["core_idx_per_style"])):
            raise ValueError("packed K8 core indices differ from the adopted V32 bank")
        source_a3 = load(source_files["a3_priors"])
        for key, value in packed["a3_priors"].items():
            if not torch.equal(value, source_a3[key]):
                raise ValueError(f"packed A3 prior differs from the deployed source: {key}")
    from src.train.core.support.analytic import reconstruct_analytic_draft

    draft = torch.zeros(2, 4, 64, 64)
    styles = torch.tensor([0, 4])
    output = reconstruct_analytic_draft(draft, styles, packed["a3_priors"], mode="A3")
    if output.shape != draft.shape or not bool(torch.isfinite(output).all()):
        raise ValueError("A3 prior application smoke failed")
    return {"status": "SMOKE_VERIFIED" if compare_root else "PACKAGE_VERIFIED", "path": str(pack_path), "bytes": pack_path.stat().st_size,
            "sha256": sha256(pack_path), "q32_parity": parity,
            "a3_smoke": {"shape": list(output.shape), "finite": True},
            "packed_tensors": {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                               for name, (value, _) in tensors.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "verify", "rebuild-a3"))
    parser.add_argument("--root", type=Path, default=REPO)
    parser.add_argument("--compare-root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/v35_final/cache/final_cnx_assets.pt"))
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else args.root / args.output
    if args.action == "pack":
        result = pack(args.root, output)
    elif args.action == "verify":
        result = verify(output, args.compare_root)
    else:
        packed = load(output)
        out_dir = args.compare_root or (args.root / "work/v32_a3_rebuild")
        bank_path = out_dir / "k8_indices.pt"
        bank_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"core_idx_per_style": packed["bank"]["core_idx_per_style"]}, bank_path)
        from src.adapt.prepare import build_a3_priors

        rebuilt_path = build_a3_priors(source_paths(args.root)["v18_cache"], out_dir, "cpu", str(bank_path))
        rebuilt = load(rebuilt_path)
        for key, value in packed["a3_priors"].items():
            if not torch.allclose(value, rebuilt[key], rtol=0, atol=2e-7):
                raise ValueError(f"rebuilt A3 prior differs from the packed final value: {key}")
        result = {"status": "REBUILT_VERIFIED", "path": str(rebuilt_path),
                  "bytes": rebuilt_path.stat().st_size, "exact_priors": list(rebuilt)}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
