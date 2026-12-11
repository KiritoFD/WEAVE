"""Frozen referee path for task-subset outputs from the aligned search."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
from PIL import Image

from src.eval.metrics import enrich_rows
from src.utils.features import FeatureStack, reference_bank
from src.utils.protocol import STYLES
from src.utils.raw_io import load_raw_file
from src.utils.runtime import REPO, read_json


def _bss(dino_c: float, dino_s: float, top1: float) -> float:
    t_norm = (top1 - 0.20) / 0.80
    terms = (math.exp(-5.0 * dino_c), math.exp(-20.0 * (dino_s - 0.411641)),
             math.exp(-5.0 * t_norm))
    return -0.2 * math.log(sum(terms) / 3.0)


def summarize(rows: list[dict]) -> dict:
    rows = enrich_rows(rows)
    groups = {"cross": [r for r in rows if r["is_cross"]],
              "same": [r for r in rows if not r["is_cross"]], "all": rows}
    result = {}
    for name, group in groups.items():
        dc = float(np.mean([r["dino_c"] for r in group]))
        ds = float(np.mean([r["dino_s"] for r in group]))
        top1 = float(np.mean([r["target_top1"] for r in group]))
        result[name] = {"n": len(group), "dino_c": dc, "dino_s": ds,
                        "top1": top1, "lpips": float(np.mean([r["lpips"] for r in group]))}
    result["all"]["bss"] = _bss(result["all"]["dino_c"], result["all"]["dino_s"],
                                  result["all"]["top1"])
    return result


def build_scorer(device: str):
    initialized = time.perf_counter()
    source = torch.load(REPO / "runs/v6_r2/cache/tasks750_source_features.pt",
                        map_location="cpu", weights_only=False)
    refs = read_json(REPO / "eval_protocol/references_v1.json")["references"]
    stack = FeatureStack(device)
    bank = reference_bank(device)
    proto = torch.as_tensor(stack.csd_prototypes, device=device)
    referee_init_sec = time.perf_counter() - initialized

    def measure(raw_root, arm_name: str, tasks: list[dict]) -> tuple[dict, float]:
        by_id = {task["task_id"]: task for task in tasks}
        raw_dir = raw_root / arm_name
        meta = read_json(raw_dir / "meta.json")
        rows = []
        started = time.perf_counter()
        for batch in meta["batches"]:
            payload = load_raw_file(raw_dir / batch["file"])
            group = [by_id[task_id] for task_id in payload["ids"]]
            u8 = payload["rgb_u8"]
            images = [Image.fromarray(image) for image in u8.permute(0, 2, 3, 1).numpy()]
            output = stack.extract(images, batch=16)
            dino, csd, clip = output["dino"], output["csd"], output["clip"]
            cs = torch.as_tensor(csd, device=device) @ proto.T
            clips = (clip @ bank["clip"].T).cpu().numpy()
            score_columns = []
            for sid, style in enumerate(STYLES):
                similarities = (dino @ bank["dino"][sid].T).cpu().numpy()
                stems = [item["stem"] for item in refs[style]]
                for index, task in enumerate(group):
                    if task["source_stem"] in stems:
                        similarities[index, stems.index(task["source_stem"])] = -1e9
                score_columns.append(similarities.max(axis=1))
            scores = np.stack(score_columns, axis=1)
            raw_rgb = torch.stack([source["raw_rgb"][task["source_stem"]] for task in group])
            lpips = stack.lpips_vs(u8, raw_rgb, batch=16).cpu().tolist()
            for i, task in enumerate(group):
                target, stem = int(task["target_style_id"]), task["source_stem"]
                cs_row = cs[i].cpu().numpy()
                pred = int(np.argmax(cs_row))
                rows.append({"task_id": task["task_id"], "src_stem": stem,
                             "src_style": task["source_style"], "tgt_style": task["target_style"],
                             "src_style_id": int(task["source_style_id"]), "tgt_style_id": target,
                             "is_cross": task["source_style_id"] != target, "pred_class": pred,
                             "style_scores_5": scores[i].tolist(), "clip_scores_5": clips[i].tolist(),
                             "csd_scores_5": cs_row.tolist(), "dino_s": float(scores[i, target]),
                             "dino_c": float(dino[i].cpu().numpy() @ source["raw_dino"][stem]),
                             "lpips": float(lpips[i]), "target_top1": int(pred == target),
                             "target_margin": float(cs_row[target] - np.delete(cs_row, target).max()),
                             "dT": float(cs_row[target] - source["raw_csd"][stem] @ proto[target].cpu().numpy())})
        rows = enrich_rows(rows)
        return {"rows": rows, "metrics": summarize(rows)}, time.perf_counter() - started

    return measure, referee_init_sec
