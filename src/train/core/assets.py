"""Immutable training-cache access with fail-fast contracts and process reuse."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch


REPO = Path(__file__).resolve().parents[3]


@lru_cache(maxsize=32)
def load_training_cache(path: str, modified_ns: int, size_bytes: int, mmap: bool = False) -> dict:
    """Load one immutable tensor cache once per worker process.

    Checkpoints, resume files and mutable run state must use direct ``torch.load``;
    this helper is only for fixed input/conditioning datasets and feature banks.
    """
    del modified_ns, size_bytes  # Included in the cache key to invalidate changed files.
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"required training cache is missing: {source}")
    result = torch.load(source, map_location="cpu", weights_only=False, mmap=mmap)
    if not isinstance(result, dict):
        raise TypeError(f"training cache root must be a dictionary: {source}")
    return result


def load_cache(relative: str | Path, *, mmap: bool = False) -> dict:
    """Load an immutable cache relative to the repository root with process reuse."""
    path = Path(relative)
    source = path if path.is_absolute() else REPO / path
    source = source.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"required training cache is missing: {source}")
    stat = source.stat()
    return load_training_cache(str(source), stat.st_mtime_ns, stat.st_size, mmap)


def load_cnx_training_assets(*, include_bank: bool = True, include_ec_stats: bool = True,
                             include_test750: bool = False) -> dict:
    """Load only the pinned CNX features a trainer uses; never rebuild them."""
    cache_dir = REPO / "runs/v32_nodino/cache"
    paths = {"stiefel": cache_dir / "cnx_stiefel_cache.pt"}
    if include_bank:
        paths["bank"] = cache_dir / "k8_cnx417_bank.pt"
    if include_ec_stats:
        paths["ec_stats"] = cache_dir / "ecore_raw_stats_cnx417.pt"
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("required frozen ConvNeXt assets are missing: " + ", ".join(missing))
    assets = {name: load_cache(path, mmap=True) for name, path in paths.items()}
    return assets


@lru_cache(maxsize=8)
def _r5_cnx_features(path: str, modified_ns: int, size_bytes: int, split: str) -> dict:
    """Pin only the small Q32 feature split and bank tensors used by scratch training."""
    del modified_ns, size_bytes
    packed = torch.load(Path(path), map_location="cpu", weights_only=False, mmap=True)
    return {"q32": packed[split]["q32"]}


@lru_cache(maxsize=2)
def _final_cnx_pack(path: str, modified_ns: int, size_bytes: int) -> dict:
    del modified_ns, size_bytes
    return torch.load(Path(path), map_location="cpu", weights_only=False, mmap=True)


def load_final_cnx_training_assets(*, core: str) -> dict:
    """Load the compact, exact WikiArt CNX tensors pinned for final E00/P11 warm-starts."""
    if core not in {"E", "P"}:
        raise ValueError("final CNX core must be E or P")
    path = REPO / "runs/v35_final/cache/final_cnx_assets.pt"
    stat = path.stat()
    packed = _final_cnx_pack(str(path), stat.st_mtime_ns, stat.st_size)
    stiefel = packed["stiefel"]
    result = {"stiefel": {"train": stiefel["train"]}}
    if core == "E":
        result["stiefel"]["W_stiefel_cnx"] = stiefel["W_stiefel_cnx"]
        result["ec_stats"] = packed["ec_stats"]
    else:
        result["bank"] = packed["bank"]
    return result


@lru_cache(maxsize=2)
def _r5_k8_bank(path: str, modified_ns: int, size_bytes: int) -> dict:
    del modified_ns, size_bytes
    packed = torch.load(Path(path), map_location="cpu", weights_only=False, mmap=True)
    keys = ("norm_417_all", "sub_raw417", "core_idx_per_style")
    return {key: packed[key] for key in keys}


def load_r5_cnx_training_assets(*, core: str, canonical_assets: bool = False) -> dict:
    """Load standard R5 tensors or the explicit compact E00/P11 bundle."""
    if canonical_assets:
        return load_final_cnx_training_assets(core=core)
    if core not in {"P", "E"}:
        raise ValueError("R5 core must be P or E")
    cache_dir = REPO / "runs/v32_nodino/cache"
    stiefel_path = cache_dir / "cnx_stiefel_cache.pt"
    stat = stiefel_path.stat()
    stiefel = _r5_cnx_features(str(stiefel_path), stat.st_mtime_ns, stat.st_size, "train")
    result = {"stiefel": {"train": stiefel}}
    if core == "P":
        bank_path = cache_dir / "k8_cnx417_bank.pt"
        bank_stat = bank_path.stat()
        result["bank"] = _r5_k8_bank(str(bank_path), bank_stat.st_mtime_ns, bank_stat.st_size)
    else:
        stats_path = cache_dir / "ecore_raw_stats_cnx417.pt"
        result["ec_stats"] = load_cache(stats_path)
    return result


def load_adapt_cnx_training_assets(cache_dir: Path, *, core: str) -> dict:
    packed = torch.load(cache_dir / "cnx_stiefel_cache.pt", map_location="cpu", weights_only=False)
    result = {"stiefel": {"train": packed["train"]}}
    if core == "P":
        bank = torch.load(cache_dir / "k8_cnx417_bank.pt", map_location="cpu", weights_only=False)
        result["bank"] = {key: bank[key] for key in ("norm_417_all", "sub_raw417", "core_idx_per_style")}
    else:
        result["ec_stats"] = torch.load(cache_dir / "ecore_raw_stats_cnx417.pt", map_location="cpu", weights_only=False)
    return result


def load_r5_test750_q32(*, canonical_assets: bool = False) -> torch.Tensor:
    if canonical_assets:
        path = REPO / "runs/v35_final/cache/final_cnx_assets.pt"
        stat = path.stat()
        return _final_cnx_pack(str(path), stat.st_mtime_ns, stat.st_size)["stiefel"]["test750"]["q32"]
    cache_dir = REPO / "runs/v32_nodino/cache"
    path = cache_dir / "cnx_stiefel_cache.pt"
    stat = path.stat()
    return _r5_cnx_features(str(path), stat.st_mtime_ns, stat.st_size, "test750")["q32"]
