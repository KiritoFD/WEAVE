"""Full adapted Test750 scoring with source-excluded test reference banks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.eval.metrics import enrich_rows, summarize_rows
from src.utils.features import FeatureStack

PROTOCOL = "adapted_test_reference_leave_one_source_out"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _images(paths: list[Path]) -> list[Image.Image]:
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    return images


def _pixels(images: list[Image.Image]) -> torch.Tensor:
    arrays = [np.asarray(image.resize((512, 512), Image.Resampling.BILINEAR),
                         dtype=np.uint8).copy() for image in images]
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous()


def _features(stack: FeatureStack, paths: list[Path], batch: int) -> dict[str, torch.Tensor]:
    chunks = {key: [] for key in ("dino", "csd", "clip")}
    for start in range(0, len(paths), batch):
        features = stack.extract(_images(paths[start:start + batch]), batch=batch)
        for key in chunks:
            chunks[key].append(torch.as_tensor(features[key]).float().cpu())
    return {key: F.normalize(torch.cat(values), dim=-1) for key, values in chunks.items()}


def _tasks(path: Path, styles: list[str], data_root: Path) -> tuple[list[dict], list[str]]:
    tasks = json.loads(path.read_text(encoding="utf-8"))["tasks"]
    if len(styles) != 5 or len(set(styles)) != 5:
        raise ValueError("adapted Test750 requires exactly five unique styles")
    if len(tasks) != 750 or len({task["task_id"] for task in tasks}) != 750:
        raise ValueError("adapted Test750 requires 750 unique task IDs")
    groups = {}
    for task in tasks:
        source = Path(task["source"])
        if source.is_absolute() or ".." in source.parts:
            raise ValueError(f"source must be relative to data_root: {source}")
        if source.as_posix() != task["source"]:
            raise ValueError(f"source must use a canonical relative path: {source}")
        if any(c in task["task_id"] for c in "/\\"):
            raise ValueError("task IDs must be valid output basenames")
        if task["source_style"] not in styles or task["target_style"] not in styles:
            raise ValueError(f"unknown task style: {task}")
        cross = task["source_style"] != task["target_style"]
        if type(task["is_cross"]) is not bool or task["is_cross"] != cross:
            raise ValueError(f"incorrect is_cross: {task['task_id']}")
        if not (data_root / source).is_file():
            raise FileNotFoundError(data_root / source)
        groups.setdefault(task["source"], []).append(task)
    if len(groups) != 150 or sum(task["is_cross"] for task in tasks) != 600:
        raise ValueError("adapted Test750 requires 150 sources, Cross600 and Same150")
    for source, group in groups.items():
        if (len(group) != 5 or {task["target_style"] for task in group} != set(styles)
                or len({task["source_style"] for task in group}) != 1):
            raise ValueError(f"source must have one task per target and one source style: {source}")
    sources = list(groups)
    if len({(data_root / source).resolve() for source in sources}) != 150:
        raise ValueError("sources must resolve to 150 distinct absolute paths")
    return tasks, sources


@torch.inference_mode()
def score(out: Path, data_root: Path, tasks_path: Path, styles: list[str], device: str,
          batch: int = 8) -> dict:
    """Score every complete arm against this dataset's curated/test style folders."""
    out, data_root, tasks_path = Path(out), Path(data_root).resolve(), Path(tasks_path)
    if not str(device).startswith("cuda") or batch <= 0:
        raise ValueError("adapted scoring requires a CUDA device and positive batch size")
    tasks, sources = _tasks(tasks_path, styles, data_root)
    filenames = [f"{task['task_id']}__{task['target_style']}.png" for task in tasks]
    arm_dirs = sorted(path for path in out.iterdir() if path.is_dir())
    if not arm_dirs:
        raise ValueError(f"no generated arms in {out}")
    for arm in arm_dirs:
        actual = {path.relative_to(arm).as_posix() for path in arm.rglob("*")
                  if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES}
        if actual != set(filenames):
            raise ValueError(f"{arm.name}: missing={sorted(set(filenames) - actual)} "
                             f"extra={sorted(actual - set(filenames))}")

    reference_root = data_root / "curated/test"
    reference_paths, reference_styles = [], []
    for style_id, style in enumerate(styles):
        paths = sorted(path.resolve() for path in (reference_root / style).iterdir()
                       if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        if not paths:
            raise ValueError(f"empty reference style: {style}")
        reference_paths.extend(paths)
        reference_styles.extend([style_id] * len(paths))
    source_paths = [(data_root / source).resolve() for source in sources]
    source_lookup = {source: index for index, source in enumerate(sources)}
    source_indices = torch.tensor([source_lookup[task["source"]] for task in tasks])
    target_indices = torch.tensor([styles.index(task["target_style"]) for task in tasks])
    reference_ids = torch.tensor(reference_styles)
    different_path = torch.tensor([[source != ref for ref in reference_paths]
                                   for source in source_paths])
    masks = [different_path & (reference_ids == index) for index in range(5)]
    if any(not bool(mask.any(dim=1).all()) for mask in masks):
        raise ValueError("every class needs a reference after excluding each source absolute path")
    stack = FeatureStack(device, load_csd_prototypes=False)
    reference_features = _features(stack, reference_paths, batch)
    source_features = _features(stack, source_paths, batch)
    centers = {}
    for key in ("csd", "clip"):
        means = torch.stack([mask.float() @ reference_features[key] / mask.sum(1, keepdim=True)
                             for mask in masks], dim=1)
        if not bool((means.norm(dim=-1) > 0).all()):
            raise ValueError(f"zero-norm {key} reference center")
        centers[key] = F.normalize(means, dim=-1)
    reference_file = out / "reference_features.pt"
    torch.save({"protocol": PROTOCOL, "styles": styles, "sources": sources,
                "source_absolute_paths": [str(path) for path in source_paths],
                "reference_paths": [str(path) for path in reference_paths],
                "reference_style_ids": reference_ids, "references": reference_features,
                "source_features": source_features, "leave_one_out_centers": centers}, reference_file)

    summaries = {}
    for arm in arm_dirs:
        generated = {key: [] for key in ("dino", "csd", "clip")}
        perceptual = []
        for start in range(0, len(tasks), batch):
            images = _images([arm / name for name in filenames[start:start + batch]])
            features = stack.extract(images, batch=batch)
            for key in generated:
                generated[key].append(torch.as_tensor(features[key]).float().cpu())
            source_images = _images([data_root / task["source"] for task in tasks[start:start + batch]])
            perceptual.extend(stack.lpips_vs(_pixels(images), _pixels(source_images).float() / 255,
                                              batch=batch).cpu().tolist())
        generated = {key: F.normalize(torch.cat(values), dim=-1) for key, values in generated.items()}
        similarities = generated["dino"] @ reference_features["dino"].T
        dino_scores = torch.stack([similarities.masked_fill(~mask[source_indices], -torch.inf).max(1).values
                                   for mask in masks], dim=1)
        csd_scores = (generated["csd"][:, None] * centers["csd"][source_indices]).sum(-1)
        clip_scores = (generated["clip"][:, None] * centers["clip"][source_indices]).sum(-1)
        source_scores = (source_features["csd"][:, None] * centers["csd"]).sum(-1)
        dino_content = (generated["dino"] * source_features["dino"][source_indices]).sum(-1)
        clip_content = (generated["clip"] * source_features["clip"][source_indices]).sum(-1)
        rows = []
        for index, task in enumerate(tasks):
            target = int(target_indices[index])
            predicted = int(csd_scores[index].argmax())
            other = [j for j in range(5) if j != target]
            rows.append({"task_id": task["task_id"], "src_stem": task["source"],
                         "src_style": task["source_style"], "tgt_style": task["target_style"],
                         "src_style_id": styles.index(task["source_style"]), "tgt_style_id": target,
                         "is_cross": task["is_cross"], "pred_class": predicted,
                         "style_scores_5": dino_scores[index].tolist(),
                         "csd_scores_5": csd_scores[index].tolist(),
                         "clip_scores_5": clip_scores[index].tolist(),
                         "dino_s": float(dino_scores[index, target]), "dino_c": float(dino_content[index]),
                         "clip_content": float(clip_content[index]), "lpips": perceptual[index],
                         "target_top1": int(predicted == target),
                         "target_margin": float(csd_scores[index, target] - csd_scores[index, other].max()),
                         "dT": float(csd_scores[index, target] - source_scores[source_indices[index], target])})
        rows = enrich_rows(rows, styles=styles, require_full=True)
        summary = summarize_rows(rows, styles=styles, require_full=True)
        summary["all750"] = {"n": len(rows), "means": {
            key: float(np.mean([row[key] for row in rows])) for key in summary["cross600"]["means"]}}
        blocks = [(summary["all750"], rows),
                  (summary["cross600"], [row for row in rows if row["is_cross"]]),
                  (summary["same150"], [row for row in rows if not row["is_cross"]])]
        blocks += [(summary["per_target"][style], [row for row in rows if row["is_cross"]
                                                   and row["tgt_style"] == style]) for style in styles]
        blocks += [(block, [row for row in rows if f"{row['src_style']}->{row['tgt_style']}" == route])
                   for route, block in summary["routes"].items()]
        for block, group in blocks:
            del block["means"]["pred_eq_imp"]
            block["means"]["clip_content"] = float(np.mean([row["clip_content"] for row in group]))
        for row in rows:
            del row["pred_eq_imp"]
        summary.update(protocol=PROTOCOL, reference_root=str(reference_root),
                       reference_counts={style: reference_styles.count(i) for i, style in enumerate(styles)},
                       note="Adapted Test750 uses dataset test references with source absolute-path exclusion.")
        (arm / "eval.json").write_text(json.dumps({"protocol": PROTOCOL, "rows": rows, "summary": summary},
                                                 ensure_ascii=False, indent=2), encoding="utf-8")
        torch.save({"protocol": PROTOCOL, "task_ids": [task["task_id"] for task in tasks],
                    "source_indices": source_indices, "reference_features": str(reference_file.resolve()),
                    **generated}, arm / "features.pt")
        summaries[arm.name] = summary
        print(f"[score] {arm.name}: Cross600={summary['cross600']['means']}", flush=True)
    return summaries
