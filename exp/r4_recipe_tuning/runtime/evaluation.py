"""Full-test750 evaluation adapters; all candidates use the final V35 path."""
from __future__ import annotations

import gc
import json
from pathlib import Path

import torch

from exp.r4_recipe_tuning.config import RunConfig


def measured_levels(eval_root: Path, tag: str, levels: dict, labels: tuple[str, ...]) -> list[dict]:
    rows = []
    for label in labels:
        path = eval_root / "measured" / f"{tag}_{label}" / "eval.json"
        evaluation = json.loads(path.read_text(encoding="utf-8"))
        counts = tuple(evaluation.get(key) for key in ("n_total", "n_cross", "n_same"))
        if counts != (750, 600, 150) or len(evaluation.get("rows", [])) != 750:
            raise ValueError(f"incomplete full test750 evaluation: {path}")
        rows.append({"level": label, "metrics": levels[label], "counts": list(counts),
                     "evaluation_path": str(path)})
    return rows


def evaluate_p(config: RunConfig, eval_root: Path, tag: str, checkpoint: Path,
               *, ecore_checkpoint: Path | None = None, s10_path: Path | None = None,
               schedule_variant: str = "legacy") -> dict:
    from exp.v35_final.common import eval_pcore_test750, load_pcore_v35
    from exp.r4_recipe_tuning.runtime.inference import schedule_variants

    pcore, _ = load_pcore_v35(checkpoint, device=config.device)
    try:
        schedule = schedule_variants(config)[schedule_variant]
        levels = eval_pcore_test750(
            tag, pcore, knob_list=config.eval_levels_p, eval_wrong=True,
            output_root=eval_root, schedule_override=schedule,
            ecore_checkpoint=ecore_checkpoint, s10_path=s10_path, device=config.device,
        )
        labels = tuple(f"s{int(round(level * 100)):03d}" for level in config.eval_levels_p)
        return {"checkpoint": str(checkpoint), "ecore_checkpoint": str(ecore_checkpoint),
                "schedule_variant": schedule_variant,
                "levels": measured_levels(eval_root, tag, levels, labels),
                "wrong_control": levels.get("s085_wrong")}
    finally:
        del pcore
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def evaluate_e(config: RunConfig, eval_root: Path, tag: str, checkpoint: Path) -> dict:
    from exp.v27_single.bare_q32 import load_cache
    from exp.v28_unified.student_models import build_student_model
    from exp.v32_nodino.build_cnx_assets import build_or_load_cnx_assets
    from exp.v32_nodino.train_ecore_nodino import evaluate_ecore_nodino

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    raw_stats = saved["raw_stats"].to(config.device).float()
    priors = {key: value.to(config.device).float() for key, value in saved["priors"].items()}
    model = build_student_model(saved.get("arch", "unet"), raw_stats.shape[-1], device=config.device)
    model.load_state_dict(saved["ema"], strict=True)
    model.eval().requires_grad_(False)
    assets = build_or_load_cnx_assets(device=config.device)
    test = load_cache(config.assets.test750_struct)
    try:
        levels = evaluate_ecore_nodino(
            model, raw_stats, priors, test, assets["stiefel"]["test750"]["q32"],
            tag=tag, levels=config.eval_levels_e, output_root=eval_root, device=config.device,
        )
        labels = tuple(f"l{int(round(level * 100)):03d}" for level in config.eval_levels_e)
        return {"checkpoint": str(checkpoint),
                "levels": measured_levels(eval_root, tag, levels, labels),
                "wrong_control": levels.get("l100_wrong")}
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
