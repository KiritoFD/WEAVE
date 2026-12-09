"""Prepare, generate, and score the fixed-reference Qwen Turbo baseline."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
SEED = 42
RUN_SEED = 20261210


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pixel_sha256(path: Path) -> str:
    with Image.open(path) as image:
        image = image.convert("RGB")
        digest = hashlib.sha256()
        digest.update(f"{image.width}x{image.height}:".encode())
        digest.update(image.tobytes())
        return digest.hexdigest()


def prepare(dataset: str, release: Path, data_root: Path, refs_out: Path) -> None:
    board_path = release / f"runs/adapt_{dataset}/board_20261209/tasks_750.json"
    cache_path = release / "runs/v18/cache/ccf_pool_cache.pt"
    board = json.loads(board_path.read_text(encoding="utf-8"))
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    train = cache["train"]
    rng = random.Random(SEED)
    if (len(board["tasks"]) != 750
            or len({task["task_id"] for task in board["tasks"]}) != 750
            or len({task["source"] for task in board["tasks"]}) != 150
            or sum(task["is_cross"] for task in board["tasks"]) != 600):
        raise ValueError("reference preparation requires a 750-task board with 600 cross-style tasks")
    task_sources = {(data_root / task["source"]).resolve() for task in board["tasks"]}
    test_paths = {path.resolve() for style in board["styles"]
                  for path in (data_root / "curated/test" / style).iterdir()
                  if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES}
    if test_paths != task_sources:
        raise ValueError(f"Test750 sources and test bank differ: tasks={len(task_sources)} bank={len(test_paths)}")
    references = {}

    for style in cache["styles"]:
        split = train["style_slices"][style]
        start, end = split["train_offset"], split["train_offset"] + split["train_count"]
        train_stems = set(train["ids"][start:end])
        folder = data_root / "curated/train" / style
        candidates = sorted(path for path in folder.iterdir()
                            if path.suffix.lower() in IMAGE_SUFFIXES and path.stem in train_stems)
        if len(candidates) != split["train_count"]:
            raise ValueError(f"{style}: matched {len(candidates)} paths for {split['train_count']} train ids")
        selected = rng.sample(candidates, 1)[0]
        source_hash, source_pixels = _sha256(selected), _pixel_sha256(selected)
        for test_path in sorted(test_paths):
            if (selected.resolve() == test_path or source_hash == _sha256(test_path)
                    or source_pixels == _pixel_sha256(test_path)):
                raise ValueError(f"fixed train reference overlaps Test750: {selected} == {test_path}")
        with Image.open(selected) as image:
            width, height = image.size
        references[style] = {
            "path": selected.relative_to(data_root.resolve()).as_posix(),
            "train_count": split["train_count"],
            "width": width,
            "height": height,
            "sha256": source_hash,
            "rgb_sha256": source_pixels,
        }

    manifest = {
        "protocol": "qwen_turbo_fixed_train_reference_v1",
        "dataset": dataset,
        "seed": SEED,
        "cache_sha256": _sha256(cache_path),
        "tasks_sha256": _sha256(board_path),
        "tasks": len(board["tasks"]),
        "test_sources": len(test_paths),
        "styles": cache["styles"],
        "references": references,
        "split_note": (
            "Reference images are selected from the cache-defined training ids. "
            "P2A has 53 train/test duplicate source images by bytes and RGB pixels; "
            "none of the selected fixed references overlap the Test750 bank."
            if dataset == "p2a" else
            "R5 training and Test750 source banks have no path, byte, or RGB pixel duplicates."
        ),
    }
    refs_out.parent.mkdir(parents=True, exist_ok=True)
    refs_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {refs_out} refs={len(references)} tests={len(test_paths)}", flush=True)


def generate(dataset: str, release: Path, data_root: Path, refs_path: Path, run_root: Path,
             model: Path, base_components: Path, limit: int) -> None:
    board_path = release / f"runs/adapt_{dataset}/board_20261209/tasks_750.json"
    board = json.loads(board_path.read_text(encoding="utf-8"))
    refs = json.loads(refs_path.read_text(encoding="utf-8"))
    tasks = board["tasks"]
    if refs["protocol"] != "qwen_turbo_fixed_train_reference_v1" or refs["dataset"] != dataset:
        raise ValueError("reference manifest protocol or dataset does not match the run")
    if refs["styles"] != board["styles"] or set(refs["references"]) != set(board["styles"]):
        raise ValueError("reference styles do not match the frozen task board")
    if refs["tasks_sha256"] != _sha256(board_path):
        raise ValueError("reference manifest belongs to a different Test750 task board")
    if refs["cache_sha256"] != _sha256(release / "runs/v18/cache/ccf_pool_cache.pt"):
        raise ValueError("reference manifest belongs to a different training cache")
    task_ids = {task["task_id"] for task in tasks}
    if (len(tasks) != 750 or len(task_ids) != 750
            or len({task["source"] for task in tasks}) != 150
            or sum(task["is_cross"] for task in tasks) != 600):
        raise ValueError("Qwen generation requires the full 750-task board")
    if limit < 0 or limit > len(tasks):
        raise ValueError(f"limit must be between 0 and {len(tasks)}")
    run_root.mkdir(parents=True, exist_ok=True)
    arm = run_root / "Qwen_Turbo_BF16_8step"
    arm.mkdir(parents=True, exist_ok=True)
    journal = arm / "generated.jsonl"
    completed = {}
    if journal.is_file():
        for line in journal.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["task_id"] in completed:
                raise ValueError(f"duplicate task in generation journal: {row['task_id']}")
            completed[row["task_id"]] = row
    if not set(completed) <= task_ids:
        raise ValueError("generation journal contains task IDs absent from the frozen Test750 board")

    from diffusers import QwenImage21Pipeline

    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor
    from diffusers import AutoencoderKLQwenImage21

    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        str(base_components / "text_encoder"), torch_dtype=torch.bfloat16, local_files_only=True)
    vae = AutoencoderKLQwenImage21.from_pretrained(
        str(base_components / "vae"), torch_dtype=torch.bfloat16, local_files_only=True)
    processor = Qwen3VLProcessor.from_pretrained(
        str(base_components / "processor"), local_files_only=True)
    pipe = QwenImage21Pipeline.from_pretrained(
        str(model), dtype=torch.bfloat16, local_files_only=True,
        text_encoder=text_encoder, vae=vae, processor=processor)
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    sigmas = list(pipe.config.sample_sigmas)
    if len(sigmas) != 8:
        raise ValueError(f"Turbo checkpoint must define eight sigmas, got {len(sigmas)}")
    for reference in refs["references"].values():
        if _sha256(data_root / reference["path"]) != reference["sha256"]:
            raise ValueError(f"reference changed since preparation: {reference['path']}")
    model_hash = _sha256(model / "model_index.json")
    transformer_shards = [model / "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
                          model / "transformer/diffusion_pytorch_model-00002-of-00002.safetensors"]
    shard_manifest = [{"path": path.name, "bytes": path.stat().st_size, "sha256": _sha256(path)}
                      for path in transformer_shards]
    started = time.time()
    target = tasks[:limit] if limit else tasks

    with journal.open("a", encoding="utf-8") as log:
        for index, task in enumerate(target):
            tid, style = task["task_id"], task["target_style"]
            path = arm / f"{tid}__{style}.png"
            if tid in completed:
                row = completed[tid]
                if row["png_sha256"] != _sha256(path) or row["task_index"] != index:
                    raise ValueError(f"journal/output hash mismatch for {tid}")
                print(f"SKIP {index + 1}/750 {tid}", flush=True)
                continue

            source_path = data_root / task["source"]
            ref = refs["references"][style]
            ref_path = data_root / ref["path"]
            with Image.open(source_path) as image:
                source = image.convert("RGB")
            with Image.open(ref_path) as image:
                reference = image.convert("RGB")
            seed = RUN_SEED + index
            generator = torch.Generator(device="cpu").manual_seed(seed)
            prompt = (f"Redraw image 1 in the {style.replace('_', ' ')} artistic style, "
                      "brushwork, and color palette of image 2, keeping the scene and subjects of image 1.")
            image = pipe(prompt=prompt, image=[source, reference], width=512, height=512,
                         output_resolution=512, true_cfg_scale=1.0, use_kv_cache=True,
                         sigmas=sigmas, generator=generator).images[0].convert("RGB")
            if image.size != (512, 512):
                image = image.resize((512, 512), Image.Resampling.LANCZOS)
            temporary = path.with_suffix(".png.tmp")
            image.save(temporary, format="PNG", compress_level=1)
            temporary.replace(path)
            row = {
                "task_id": tid,
                "task_index": index,
                "source": task["source"],
                "source_sha256": _sha256(source_path),
                "target_style": style,
                "is_cross": task["is_cross"],
                "reference": ref["path"],
                "reference_sha256": ref["sha256"],
                "seed": seed,
                "png": path.name,
                "png_sha256": _sha256(path),
            }
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            completed[tid] = row
            print(f"GENERATED {index + 1}/750 {tid}", flush=True)

    if not limit and set(completed) == task_ids:
        (run_root / "generation.json").write_text(json.dumps({
            "protocol": "qwen_turbo_fixed_train_reference_v1",
            "dataset": dataset,
            "model": str(model),
            "shared_base_components": str(base_components),
            "shared_base_component_files": [
                {"path": str(path.relative_to(base_components)), "bytes": path.stat().st_size,
                 "sha256": _sha256(path)}
                for part in ("text_encoder", "vae", "processor")
                for path in sorted((base_components / part).rglob("*")) if path.is_file()
            ],
            "model_index_sha256": model_hash,
            "transformer_shards": shard_manifest,
            "dtype": "bfloat16",
            "steps": len(sigmas),
            "sigmas": sigmas,
            "output": [512, 512],
            "condition_images": "source plus one fixed seed-42 training reference per target style",
            "true_cfg_scale": 1.0,
            "kv_cache": True,
            "seed_base": RUN_SEED,
            "tasks_sha256": _sha256(board_path),
            "references_sha256": _sha256(refs_path),
            "completed": len(completed),
            "expected": len(tasks),
            "wall_seconds_this_run": round(time.time() - started, 3),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"DONE {run_root} completed={len(completed)}", flush=True)


def score_run(dataset: str, release: Path, data_root: Path, run_root: Path) -> None:
    from src.adapt.scoring import score

    board_path = release / f"runs/adapt_{dataset}/board_20261209/tasks_750.json"
    styles = json.loads(board_path.read_text(encoding="utf-8"))["styles"]
    summary = score(run_root, data_root, board_path, styles, "cuda:0")
    (run_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prep = subparsers.add_parser("prepare")
    prep.add_argument("--dataset", choices=("p2a", "r5"), required=True)
    prep.add_argument("--release", type=Path, required=True)
    prep.add_argument("--data-root", type=Path, required=True)
    prep.add_argument("--refs-out", type=Path, required=True)

    gen = subparsers.add_parser("generate")
    gen.add_argument("--dataset", choices=("p2a", "r5"), required=True)
    gen.add_argument("--release", type=Path, required=True)
    gen.add_argument("--data-root", type=Path, required=True)
    gen.add_argument("--references", type=Path, required=True)
    gen.add_argument("--run-root", type=Path, required=True)
    gen.add_argument("--model", type=Path, required=True)
    gen.add_argument("--base-components", type=Path, required=True)
    gen.add_argument("--limit", type=int, default=0)

    scoring = subparsers.add_parser("score")
    scoring.add_argument("--dataset", choices=("p2a", "r5"), required=True)
    scoring.add_argument("--release", type=Path, required=True)
    scoring.add_argument("--data-root", type=Path, required=True)
    scoring.add_argument("--run-root", type=Path, required=True)
    package_parser = subparsers.add_parser("package")
    package_parser.add_argument("--dataset", choices=("p2a", "r5"), required=True)
    package_parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.dataset, args.release, args.data_root, args.refs_out)
    elif args.command == "generate":
        generate(args.dataset, args.release, args.data_root, args.references,
                 args.run_root, args.model, args.base_components, args.limit)
    elif args.command == "score":
        score_run(args.dataset, args.release, args.data_root, args.run_root)
    else:
        from src.adapt.qwen_delivery import package
        package(args.dataset, args.run_root)


if __name__ == "__main__":
    main()
