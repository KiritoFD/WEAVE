"""Single-entry config-driven runner for Photo -> 3-Substyles V35 Shan-shui training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.shanshui_styles import resolve_repo_path, validate_substyle_config
from src.shanshui_styles.eval import evaluate_substyles
from src.shanshui_styles.prepare import prepare_substyle_cache
from src.shanshui_styles.train_ecore import build_substyle_teacher_pool, train_substyle_ecore
from src.shanshui_styles.train_pcore import train_substyle_pcore


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=("all", "prepare", "pcore", "teacher", "ecore", "eval"), default="all")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    validate_substyle_config(cfg)
    out_dir = resolve_repo_path(cfg["output_dir"])
    cache_path = out_dir / "cache" / "substyles_cache.pt"
    pcore_path = out_dir / "pcore" / "pcore_substyles_final.pt"
    pool_path = out_dir / "cache" / "teacher_pool.pt"
    ecore_path = out_dir / "ecore" / "ecore_substyles_final.pt"

    if args.stage in {"all", "prepare"}:
        cache_path = prepare_substyle_cache(cfg, force=args.force)
    if args.stage in {"all", "pcore"}:
        pcore_path = train_substyle_pcore(cfg, cache_path, force=args.force)
    if args.stage in {"all", "teacher"}:
        pool_path = build_substyle_teacher_pool(cfg, cache_path, pcore_path, force=args.force)
    if args.stage in {"all", "ecore"}:
        ecore_path = train_substyle_ecore(cfg, cache_path, pool_path, force=args.force)
    if args.stage in {"all", "eval"}:
        evaluate_substyles(cfg, cache_path, pcore_path, ecore_path, force=args.force)


if __name__ == "__main__":
    main()
