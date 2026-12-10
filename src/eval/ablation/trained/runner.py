"""Serial generation and isolated scoring of trained E/P Test750 arms."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import os
from pathlib import Path
import time

import torch

from exp.deploy_v35 import P8_LOCKED_CFG
from exp.deploy_v35.eval_gate import _eval_eps_750
from exp.deploy_v35.parity import load_rgb01_from_rel
from exp.deploy_v35.pipeline import make_optimized_pipeline
from src.eval.ablation.analysis import check_eval
from src.eval.ablation.output import AblationPNGWriter
from src.eval.ablation.runner import contract_hash, generate_arm, random_routes
from src.eval.ablation.trained.contracts import (
    Request, checkpoint_arms, inputs_contract, prepare_bundle, prepare_manifest, resolve,
)
from src.eval.runner import run_measure_batch_subprocess
from src.utils.protocol import EVAL_SEED
from src.utils.runtime import read_json, save_json, sha256_file, utc


ROOT = Path(__file__).resolve().parents[4]


def validate_png(output: Path, arm: dict, tasks: list[dict], metadata: dict) -> bool:
    path = output / "png" / arm["name"] / "meta.json"
    if not path.exists():
        return False
    saved = read_json(path)
    for key, value in metadata.items():
        if saved[key] != value:
            raise ValueError(f"PNG metadata changed: {path} field={key}")
    writer = AblationPNGWriter(arm["name"], output / "png", tasks,
                              kind=f"ablation_{arm['family']}", metadata=metadata,
                              contract_sha256=arm["contract_sha256"], resume_generated=True)
    return writer.complete


def validate_score(output: Path, arm: dict, tasks: list[dict], metadata: dict) -> bool:
    directory = output / "measured" / arm["name"]
    eval_path = directory / "eval.json"
    receipt_path = directory / "score_receipt.json"
    if not eval_path.exists():
        return False
    if not validate_png(output, arm, tasks, metadata):
        raise ValueError(f"measured arm has incomplete PNGs: {arm['name']}")
    measured = read_json(eval_path)
    if (measured["n_total"] != len(tasks)
            or sum(row["is_cross"] for row in measured["rows"]) != sum(row["is_cross"] for row in tasks)):
        raise ValueError(f"actual evaluated row counts mismatch: {eval_path}")
    if len(tasks) == 750:
        check_eval(eval_path, tasks)
    for row, task in zip(measured["rows"], tasks):
        if (row["tgt_style_id"] != task["target_style_id"]
                or row["is_cross"] != task["is_cross"]):
            raise ValueError(f"evaluated task labels mismatch: {eval_path}")
    if not receipt_path.exists():
        return False
    receipt = read_json(receipt_path)
    expected = {"arm_contract_sha256": arm["contract_sha256"],
                "png_meta_sha256": sha256_file(output / "png" / arm["name"] / "meta.json"),
                "eval_sha256": sha256_file(eval_path)}
    if any(receipt[key] != value for key, value in expected.items()):
        raise ValueError(f"score receipt integrity mismatch: {receipt_path}")
    summary_path = directory / "summary_arm.json"
    if sha256_file(summary_path) != receipt["summary_sha256"]:
        raise ValueError(f"summary integrity mismatch: {summary_path}")
    return True


def generation(pipe, arms: list[dict], tasks: list[dict], output: Path,
               metadata: dict, batch_size: int, *, raw_sources: dict | None = None,
               resume_generated: bool = False) -> None:
    cache = {}
    paths = list(dict.fromkeys(task["source_rel_path"] for task in tasks))
    with torch.inference_mode():
        for offset in range(0, len(paths), batch_size):
            chunk = paths[offset:offset + batch_size]
            rgb = torch.stack([(raw_sources[path] if raw_sources is not None else load_rgb01_from_rel(path))
                               for path in chunk]).to(pipe.device)
            source = pipe.prepare_source(rgb, need_y16=True)
            for index, path in enumerate(chunk):
                cache[path] = {key: value[index].cpu() for key, value in source.items()}
                if raw_sources is not None:
                    cache[path]["rgb01"] = rgb[index].cpu()
    epsilon = _eval_eps_750(len(tasks))
    routes = {k: random_routes(tasks, EVAL_SEED, k) for k in (1, 2, 4, 8, 16)}
    for arm in arms:
        started = time.monotonic()
        existing = output / "png" / arm["name"] / "meta.json"
        if existing.exists() and not resume_generated:
            raise FileExistsError(f"generated arm already exists; re-run under a new attempt or explicitly resume: {existing}")
        generate_arm(pipe, arm, tasks, epsilon, cache, output / "png", routes, {},
                     batch_size=batch_size, metadata=metadata, resume_generated=resume_generated)
        print(f"GENERATED {arm['name']} tasks=750 seconds={time.monotonic() - started:.1f}", flush=True)


def generation_e_only(pipe, arms: list[dict], tasks: list[dict], output: Path,
                      metadata: dict, batch_size: int, raw_sources: dict,
                      *, resume_generated: bool = False) -> None:
    sources = {}
    paths = list(dict.fromkeys(task["source_rel_path"] for task in tasks))
    for offset in range(0, len(paths), batch_size):
        chunk = paths[offset:offset + batch_size]
        rgb = torch.stack([raw_sources[path] for path in chunk]).to(pipe.device)
        prepared = pipe.prepare_source(rgb, need_y16=False)
        for index, path in enumerate(chunk):
            sources[path] = {key: value[index].cpu() for key, value in prepared.items()}
    epsilon = _eval_eps_750(len(tasks))
    for arm in arms:
        existing = output / "png" / arm["name"] / "meta.json"
        if existing.exists() and not resume_generated:
            raise FileExistsError(f"generated arm already exists; re-run under a new attempt or explicitly resume: {existing}")
        writer = AblationPNGWriter(arm["name"], output / "png", tasks, kind="trained_E",
            contract_sha256=arm["contract_sha256"], metadata=metadata, resume_unmanifested=True,
            resume_generated=resume_generated)
        if writer.complete:
            continue
        for offset in range(writer.n, len(tasks), batch_size):
            rows = tasks[offset:offset + batch_size]
            source = torch.stack([raw_sources[row["source_rel_path"]] for row in rows]).to(pipe.device)
            cached = {key: torch.stack([sources[row["source_rel_path"]][key] for row in rows]).to(pipe.device)
                      for key in ("z_s", "c64", "q16")}
            targets = torch.tensor([row["target_style_id"] for row in rows], device=pipe.device)
            levels = (torch.full((len(rows),), float(arm["knob"]), device=pipe.device)
                      if arm["kind"] == "e" else torch.full((len(rows),), 0.75, device=pipe.device))
            if arm["kind"] == "e":
                result = pipe.run_e_only(source, targets, float(arm["knob"]),
                    epsilon[offset:offset + len(rows)].to(pipe.device), cached_src=cached,
                    use_a3=arm["analytic"] == "A3")
            else:
                result = pipe.run_e_to_p(source, targets, 1.0,
                    epsilon[offset:offset + len(rows)].to(pipe.device), cached_src=cached)
            writer.append([row["task_id"] for row in rows], result)
        writer.finish()


def hardware(device: str) -> dict:
    return {"device": device, "device_name": torch.cuda.get_device_name(device),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "csd_fp16": os.environ["WEAVE_CSD_FP16"]}


def score(arms: list[dict], tasks: list[dict], output: Path, metadata: dict,
          device: str, micro_batch: int) -> dict:
    pending = []
    for arm in arms:
        if not validate_png(output, arm, tasks, metadata):
            raise ValueError(f"score-only requires complete verified PNGs: {arm['name']}")
        if not validate_score(output, arm, tasks, metadata):
            pending.append(arm)
    if pending:
        # Recompute unreceipted evals: they may be remnants of an interrupted scorer.
        started = time.monotonic()
        items = [(output / "png" / arm["name"], output / "measured" / arm["name"], arm["name"])
                 for arm in pending]
        from src.eval.measure import measure_batch
        from src.eval.runner import summarize_measured_arm
        from src.eval.metrics import summarize_rows
        from src.utils.runtime import save_json as save_eval_json
        task_limit = len(read_json(output / "png" / pending[0]["name"] / "meta.json")["task_ids"])
        if task_limit == 750:
            run_measure_batch_subprocess(items, device=device, write_png=False,
                                         micro_batch=micro_batch, force=True)
        else:
            from src.eval.metrics import enrich_rows, summarize_rows
            pairs = [(raw, out) for raw, out, _ in items]
            raw_rows = measure_batch(pairs, device=device, write_png=False, limit=task_limit, micro_batch=micro_batch)
            for (raw, out, name), rows in zip(items, raw_rows):
                rows = enrich_rows(rows)
                summary = summarize_rows(rows, require_full=False, expected_sources=task_limit // 5)
                save_eval_json(Path(out) / "eval.json", {"n_total":len(rows),"n_cross":sum(r["is_cross"] for r in rows),
                    "n_same":sum(not r["is_cross"] for r in rows),"rows":rows,"summary":summary})
                save_eval_json(Path(out) / "summary_arm.json", summarize_measured_arm(name, Path(out), expected_total=task_limit))
        for arm in pending:
            directory = output / "measured" / arm["name"]
            if len(tasks) == 750:
                check_eval(directory / "eval.json", tasks)
            save_json(directory / "score_receipt.json", {
                "arm_contract_sha256": arm["contract_sha256"],
                "png_meta_sha256": sha256_file(output / "png" / arm["name"] / "meta.json"),
                "eval_sha256": sha256_file(directory / "eval.json"),
                "summary_sha256": sha256_file(directory / "summary_arm.json"),
                "hardware": hardware(device), "micro_batch": micro_batch,
                "group_scoring_seconds": time.monotonic() - started, "utc": utc(),
            })
    results = {}
    for arm in arms:
        if not validate_score(output, arm, tasks, metadata):
            raise ValueError(f"scorer did not produce an accepted arm: {arm['name']}")
        results[arm["name"]] = read_json(output / "measured" / arm["name"] / "summary_arm.json")
        save_json(output / "arms" / f"{arm['name']}.json",
                  {**arm, **metadata, "status": "measured", "summary": results[arm["name"]]})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--score-only", action="store_true")
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--generate-only", action="store_true")
    args = parser.parse_args()
    request_path = args.config.resolve()
    request = Request.read(request_path)
    contract, tasks = inputs_contract(ROOT, request_path, request)
    contract.update(epsilon_seed=EVAL_SEED, schedule=P8_LOCKED_CFG)
    output = resolve(ROOT, request.output_dir)
    production = resolve(ROOT, request.production_bundle)
    if (output == ROOT or output == production or output in production.parents
            or production in output.parents):
        raise ValueError("evaluation output must be separate from production bundle and repository root")
    manifest = prepare_manifest(output, contract)
    if args.validate_only:
        print(f"VALIDATED checkpoints={len(request.checkpoints)} "
              f"arms={len(request.checkpoints) * (5 if request.component == 'E' else len(request.knobs))} {output}")
        return
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("trained generation/scoring requires an explicitly selected NVIDIA CUDA device")
    os.environ["WEAVE_CSD_FP16"] = "1" if request.referee_csd_fp16 else "0"
    results = {}
    raw_sources = None
    if request.evaluation_input == "cached":
        source_cache = torch.load(ROOT / "runs/v6_r2/cache/tasks750_source_features.pt",
                                  map_location="cpu", weights_only=False, mmap=True)
        by_stem = {Path(key).stem: key for key in source_cache["raw_rgb"]}
        task_stems = {task["source_stem"] for task in tasks}
        if task_stems - set(by_stem):
            raise ValueError("cached source feature cache is missing Test750 task source identities")
        raw_sources = {task["source_rel_path"]: source_cache["raw_rgb"][by_stem[task["source_stem"]]]
                       for task in tasks}
    for item in request.checkpoints:
        bundle = output / "bundles" / item.name
        identity = prepare_bundle(ROOT, production, bundle, request.component, item,
                                  contract["production_bundle"])
        arms = checkpoint_arms(request.component, item, request.knobs, request.e_knobs, request.include_ep)
        for arm in arms:
            arm["contract_sha256"] = contract_hash({"run": manifest["contract_sha256"], "arm": arm})
        metadata = {"run_manifest_sha256": sha256_file(output / "run_manifest.json"),
                    "bundle_manifest_sha256": identity["manifest_sha256"],
                    "checkpoint_sha256": identity["assets"], "training_checkpoint": asdict(item),
                    "request_sha256": contract["request_sha256"], "epsilon_seed": EVAL_SEED}
        pending = [arm for arm in arms if not validate_png(output, arm, tasks, metadata)]
        if pending and not args.score_only:
            started = time.monotonic()
            generated_arms = [arm for arm in pending if arm["kind"] != "e"]
            if generated_arms and request.pipeline_mode == "full_E_to_P":
                pipe = make_optimized_pipeline(bundle_dir=bundle, device=args.device, load_pcore=True,
                                           compile_mode="" if request.compile_mode == "none" else request.compile_mode,
                                               compile_batches=(request.batch_size,))
                generation(pipe, generated_arms, tasks, output, metadata, request.batch_size,
                           raw_sources=raw_sources, resume_generated=request.resume_generated)
                del pipe
                gc.collect()
                torch.cuda.empty_cache()
            if request.pipeline_mode == "full_E_to_P" and request.component == "E":
                e_arms = [arm for arm in pending if arm["kind"] == "e"]
                if e_arms:
                    e_pipe = make_optimized_pipeline(bundle_dir=bundle, device=args.device,
                        load_pcore=False, compile_mode="" if request.compile_mode == "none" else request.compile_mode,
                        compile_batches=(request.batch_size,))
                    generation_e_only(e_pipe, e_arms, tasks, output, metadata,
                                      request.batch_size, raw_sources,
                                      resume_generated=request.resume_generated)
                    del e_pipe; gc.collect(); torch.cuda.empty_cache()
            save_json(output / "receipts" / f"{item.name}_generation.json", {
                "checkpoint": asdict(item), "hardware": hardware(args.device),
                "batch_size": request.batch_size, "compile_mode": request.compile_mode,
                "seconds_this_invocation": time.monotonic() - started,
                "arms_generated_this_invocation": [arm["name"] for arm in pending], "utc": utc(),
            })
        if args.generate_only:
            print(f"CHECKPOINT GENERATED {item.name} {item.weight_type}", flush=True)
            continue
        results[item.name] = {"checkpoint": asdict(item),
                              "arms": score(arms, tasks, output, metadata, args.device, request.referee_batch)}
        save_json(output / "trained_summary.json", {"run_contract_sha256": manifest["contract_sha256"],
                  "status": "partial", "checkpoints": results, "utc": utc()})
    if not args.generate_only:
        save_json(output / "trained_summary.json", {"run_contract_sha256": manifest["contract_sha256"],
                  "status": "measured", "checkpoints": results, "utc": utc()})
    print(f"TRAINED {'GENERATION' if args.generate_only else 'EVALUATION'} DONE: {output}", flush=True)


if __name__ == "__main__":
    main()
