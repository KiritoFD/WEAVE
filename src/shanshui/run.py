"""End-to-end CLI for V35 SWD-off Shan-shui training (prepare -> P-Core -> teacher -> E-Core -> eval)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.shanshui.eval import evaluate_shanshui
from src.shanshui.prepare import prepare_shanshui_cache
from src.shanshui.train_ecore import build_shanshui_teacher_pool, train_shanshui_ecore
from src.shanshui.train_pcore import train_shanshui_pcore


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all", choices=["all", "prepare", "pcore", "teacher", "ecore", "eval"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    st = args.stage

    cache_path = prepare_shanshui_cache(cfg, force=(args.force and st in {"all", "prepare"}))
    if st == "prepare":
        return

    pcore_ckpt = train_shanshui_pcore(cfg, cache_path, force=(args.force and st in {"all", "pcore"}))
    if st == "pcore":
        return

    pool_path = build_shanshui_teacher_pool(cfg, cache_path, pcore_ckpt, force=(args.force and st in {"all", "teacher"}))
    if st == "teacher":
        return

    ecore_ckpt = train_shanshui_ecore(cfg, cache_path, pool_path, force=(args.force and st in {"all", "ecore"}))
    if st == "ecore":
        return

    evaluate_shanshui(cfg, cache_path, pcore_ckpt, ecore_ckpt, force=(args.force and st in {"all", "eval"}))


if __name__ == "__main__":
    main()
