"""Frozen R1 schedule evaluation through the canonical V35 test750 writer."""
from __future__ import annotations

import gc
from pathlib import Path

import torch

from exp.r4_recipe_tuning.config import RunConfig
from exp.r4_recipe_tuning.schedule import continuous_lambda_tau, frozen_final_schedule, make_continuous_candidate_schedule
from exp.v35_final.common import eval_pcore_test750, load_pcore_v35
from exp.r4_recipe_tuning.checkpoint import atomic_json
from exp.r4_recipe_tuning.runtime.evaluation import measured_levels
from src.utils.runtime import sanitize_cuda_env


def schedule_variants(config: RunConfig | None = None) -> dict:
    """Explicit schedule candidates; legacy is the unchanged V35 path."""
    legacy = frozen_final_schedule
    def replace_component(knob: float, key: str, component: int) -> dict:
        result = frozen_final_schedule(knob)
        if float(knob) > 0:
            result[key] = continuous_lambda_tau(knob)[component]
        return result

    return {
        "legacy": legacy,
        "continuous_lambda": lambda knob: replace_component(knob, "draft_lambda", 0),
        "continuous_tau0": lambda knob: replace_component(knob, "tau0", 1),
        "continuous_both": make_continuous_candidate_schedule,
    }


@torch.no_grad()
def evaluate_schedule_variant(config: RunConfig, *, root: Path, device: str, variant: str) -> dict:
    import json

    sanitize_cuda_env()
    schedule_map = schedule_variants(config)
    if variant not in schedule_map:
        raise ValueError(f"unknown R1 schedule variant: {variant}")
    schedule_fn = schedule_map[variant]
    levels = config.eval_levels_r1
    pcore, _ = load_pcore_v35(root / config.assets.pcore, device=device)
    tag = f"R4_R1_{variant}"
    arm_root = root / config.output_dir / "inference"
    try:
        result = eval_pcore_test750(
            arm_name=tag, pcore=pcore, knob_list=levels, include_tau0=False, eval_wrong=True,
            alpha_y=1.0, alpha_c=1.0, ws_mul=1.0, wc_mul=1.0, dtau0=0.0,
            steps=6, schedule_override=schedule_fn, output_root=arm_root, device=device,
        )
        labels = tuple(f"s{int(round(level * 100)):03d}" for level in levels)
        points = measured_levels(arm_root, tag, result, labels)
        payload = {"variant": variant, "schedule": {str(level): schedule_fn(level) for level in levels},
                   "points": points, "wrong_control": result.get("s085_wrong")}
        atomic_json(arm_root / f"{variant}.json", payload)
        return payload
    finally:
        del pcore
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def evaluate_continuous_schedule(config: RunConfig, *, root: Path, device: str) -> dict:
    variants = schedule_variants(config)
    return {name: evaluate_schedule_variant(config, root=root, device=device, variant=name)
            for name in variants}


@torch.no_grad()
def evaluate_a3_variant(config: RunConfig, *, root: Path, device: str, mode: str) -> dict:
    """Evaluate optional K8 A3. Strict membership failure propagates as BLOCKED."""
    import json

    from exp.r4_recipe_tuning.conditioning import build_or_load_k8_candidate, make_draft_transform

    if mode not in {"K8-hard", "K8-shrunk"}:
        raise ValueError(f"unsupported K8 A3 mode: {mode}")
    sanitize_cuda_env()
    out = root / config.output_dir / "conditioning"
    candidate_path = out / "k8_a3_candidate.pt"
    candidate = build_or_load_k8_candidate(config, root=root, output=candidate_path)
    transform = make_draft_transform(candidate, mode=mode)
    pcore, _ = load_pcore_v35(root / config.assets.pcore, device=device)
    levels = (0.60, 0.85, 1.25)
    tag = f"R4_A3_{mode.lower().replace('-', '_')}"
    eval_root = root / config.output_dir / "a3"
    try:
        result = eval_pcore_test750(
            arm_name=tag, pcore=pcore, knob_list=levels, include_tau0=False, eval_wrong=True,
            alpha_y=1.0, alpha_c=1.0, steps=6, schedule_override=frozen_final_schedule,
            ecore_checkpoint=root / config.assets.ecore, draft_transform=transform,
            output_root=eval_root, device=device,
        )
        points = []
        for level in ("s060", "s085", "s125"):
            evaluation = json.loads((eval_root / "measured" / f"{tag}_{level}" / "eval.json").read_text())
            counts = tuple(evaluation.get(k) for k in ("n_total", "n_cross", "n_same"))
            if counts != (750, 600, 150) or len(evaluation.get("rows", [])) != 750:
                raise ValueError(f"A3 full test750 evaluation incomplete: {tag}_{level}")
            points.append({"level": level, "metrics": result[level], "counts": [750, 600, 150]})
        payload = {"mode": mode, "points": points, "membership": candidate["membership"],
                   "class_fallback": "original V35 class A3", "wrong_control": result.get("s085_wrong")}
        atomic_json(eval_root / f"{tag}.json", payload)
        return payload
    finally:
        del pcore
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
