"""Serial, resumable Test750 simplifications using immutable V35 inference sources."""
from __future__ import annotations

import argparse
import fcntl
import gc
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from deploy.runtime import FROZEN, ROOT, make_pipeline
from exp.deploy_v35.eval_gate import _eval_eps_750, paired_cluster_bootstrap
from exp.deploy_v35.parity import load_rgb01_from_rel, select_stratified_tasks
from src.utils.raw_io import RawWriter

from .common import digest, read, sha, utc, validate_eval, write


def resolve(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def source_contract(bundle, config):
    manifest = read(FROZEN / "freeze_manifest.json")
    changed = [row["path"] for row in manifest["files"] if sha(FROZEN / row["path"]) != row["sha256"]]
    if changed:
        raise ValueError(f"Frozen source files changed: {changed[:5]}")
    bm = read(bundle / "manifest.json")
    for name, row in bm["assets"].items():
        if sha(bundle / name) != row["sha256"]:
            raise ValueError(f"Bundle asset hash mismatch: {name}")
    return {"frozen_manifest_sha256": sha(FROZEN / "freeze_manifest.json"),
            "bundle_manifest_sha256": sha(bundle / "manifest.json"),
            "base_config_sha256": sha(config),
            "runtime_sha256": sha(Path(__file__).parents[1] / "runtime.py"),
            "experiment_source_sha256": {p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
            "tasks_sha256": sha(ROOT / "eval_protocol/tasks_750.json")}


def pipeline(bundle, config, variant, output):
    pipe = make_pipeline(bundle, read(config), load_pcore=True)
    steps = variant["steps"]
    if steps not in (4, 6):
        raise ValueError("Only the predeclared midpoint 4/6-step comparison is allowed")
    # The frozen pipeline supports this override; the accepted factory and package stay unchanged.
    pipe.pcore_steps = steps
    if variant["bank"] != "original":
        candidate = torch.load(output / "banks" / f"{variant['bank']}.pt", map_location="cpu", weights_only=False)
        pipe.sub_scene = candidate["sub_scene"].to("cuda", dtype=torch.float32)
        pipe.sub_raw417 = candidate["sub_raw417"].to("cuda", dtype=torch.float32)
        pipe.cnx_bank = {"sub_scene": pipe.sub_scene, "sub_raw417": pipe.sub_raw417}
    return pipe


def smoke(bundle, config, output):
    pipe = make_pipeline(bundle, read(config), load_pcore=True)
    chosen = select_stratified_tasks(10)
    rgb = torch.stack([load_rgb01_from_rel(t["source_rel_path"]) for t in chosen[:4]]).cuda()
    tids = torch.tensor([t["target_style_id"] for t in chosen[:4]], device="cuda")
    eps = _eval_eps_750()[:4].cuda()
    report = {}
    with torch.inference_mode():
        for steps in (6, 4):
            pipe.stats.reset()
            out = pipe.run_e_to_p(rgb, tids, .72, eps, steps=steps)
            torch.cuda.synchronize()
            counts = pipe.stats.as_dict()
            expected = steps + 1
            if counts["pcore_batch_calls"] != expected or counts["total_flow_cond_evals"] != 4 * expected + 1:
                raise ValueError(f"Actual solver invocation counts differ: {counts}")
            if not bool(torch.isfinite(out).all()) or out.shape != rgb.shape:
                raise ValueError("Nonfinite or unexpected RGB output")
            report[str(steps)] = {"stats": counts, "rgb_min": float(out.min()), "rgb_max": float(out.max())}
        pipe.stats.reset()
        no_a = pipe.run_e_only(rgb, tids, .75, eps)
        pipe.pcore_steps = 4
        no_b = pipe.run_e_only(rgb, tids, .75, eps)
        report["e_control_max_abs"] = float((no_a - no_b).abs().max())
        if report["e_control_max_abs"] > .002:
            raise ValueError("E-only changed when P step count changed")
    write(output / "smoke.json", report)
    print("SMOKE_PASSED", report, flush=True)


def generation_contract(variant, bundle, config, matrix, output):
    value = {"schema": "cleave_simplification_generation_v1", "variant": variant,
             "matrix_sha256": sha(matrix), "source": source_contract(bundle, config),
             "mode": "e_to_p", "strength": .72, "startup": "midpoint", "cfg_branches": 4,
             "decoder": "S10B", "precision": "same accepted compile_ps mixed precision",
             "noise": "canonical _eval_eps_750 seed20261185, full750 order", "same_bypass": False}
    if variant["bank"] != "original":
        value["bank_sha256"] = sha(output / "banks" / f"{variant['bank']}.pt")
    return value


def generate(variant, bundle, config, matrix, output):
    tasks = read(ROOT / "eval_protocol/tasks_750.json")["tasks"]
    contract = generation_contract(variant, bundle, config, matrix, output)
    name = variant["name"]
    arm = f"{name}_p_s072"
    raw = output / "raw" / arm
    receipt = output / f"{name}_generation.json"
    if receipt.exists():
        saved = read(receipt)
        if saved["contract"] != contract or saved["meta_sha256"] != sha(raw / "meta.json"):
            raise ValueError(f"Cached generation belongs to a different contract: {name}")
        print("GENERATION_VERIFIED_REUSED", name, flush=True)
        return
    manifest = output / f"{name}_generation_progress.json"
    saved = read(manifest) if manifest.exists() else {"contract": contract, "batches": []}
    if saved["contract"] != contract:
        raise ValueError("Partial generation contract changed; retain old artifacts and use a new directory")
    writer = RawWriter(arm, output / "raw", kind="deploy_simplification", expected_tasks=750)
    for batch in saved["batches"]:
        if sha(raw / batch["file"]) != batch["sha256"]:
            raise ValueError("Partial raw batch changed")
        writer.batches.append({k: batch[k] for k in ("offset", "file", "ids")})
        writer.n += len(batch["ids"])
    if [x for b in writer.batches for x in b["ids"]] != [t["task_id"] for t in tasks[:writer.n]]:
        raise ValueError("Partial raw batch order is not canonical")
    resumed_tasks = writer.n
    pipe = pipeline(bundle, config, variant, output)
    timing_path = output / f"{name}_timing.json"
    if not timing_path.exists():
        from deploy.optimize import _bench
        timing = {f"b{batch}": _bench(pipe, batch, "e_to_p", .72, warmup=5, repeats=12)
                  for batch in (1, 4)}
        write(timing_path, {"contract": contract, "timing": timing, "utc": utc()})
    elif read(timing_path)["contract"] != contract:
        raise ValueError("Timing belongs to a different candidate/source contract")
    noise = _eval_eps_750()
    started = time.monotonic()
    pipe.stats.reset()
    with torch.inference_mode():
        for offset in range(writer.n, 750, 4):
            chunk = tasks[offset:offset + 4]
            rgb = torch.stack([load_rgb01_from_rel(t["source_rel_path"]) for t in chunk]).cuda()
            target = torch.tensor([t["target_style_id"] for t in chunk], device="cuda")
            eps = noise[offset:offset + 4].cuda()
            count = len(chunk)
            if count != 4:
                rgb = torch.cat([rgb, rgb[:1].expand(4 - count, -1, -1, -1)])
                target = torch.cat([target, target[:1].expand(4 - count)])
                eps = torch.cat([eps, eps[:1].expand(4 - count, -1, -1, -1)])
            out = pipe.run_e_to_p(rgb, target, .72, eps)[:count]
            if not bool(torch.isfinite(out).all()):
                raise ValueError(f"Nonfinite output at task {offset}")
            writer.append([t["task_id"] for t in chunk], out)
            batch = {**writer.batches[-1], "sha256": sha(raw / writer.batches[-1]["file"])}
            saved["batches"].append(batch)
            saved.update(completed=writer.n, utc=utc(), elapsed_seconds=time.monotonic() - started)
            write(manifest, saved)
            if writer.n % 100 == 0 or writer.n == 750:
                print("GENERATED", name, writer.n, round(time.monotonic() - started, 1), flush=True)
    writer.finish(mode="e_to_p", knob=.72, steps=variant["steps"], startup="midpoint", wrong_target=False,
                  same_bypass=False, generation_contract=contract, utc=utc())
    write(receipt, {"contract": contract, "meta_sha256": sha(raw / "meta.json"),
                    "batch_sha256": saved["batches"], "actual_forward_counts": pipe.stats.as_dict(),
                    "resumed_tasks": resumed_tasks, "new_batches": (750 - resumed_tasks + 3) // 4,
                    "elapsed_seconds": time.monotonic() - started})
    print("GENERATION_DONE", name, flush=True)


def measure(variant, output):
    name = variant["name"]
    raw = output / "raw" / f"{name}_p_s072"
    target = output / "measured" / f"{name}_p_s072"
    # Bootstrap the immutable source tree in the child before importing the referee.
    script = ("import sys; import deploy.runtime; from src.eval.measure import measure; "
              "from pathlib import Path; measure(Path(sys.argv[1]),Path(sys.argv[2]),"
              "device='cuda',write_png=False,micro_batch=4)")
    if not (target / "eval.json").exists():
        subprocess.run([sys.executable, "-u", "-c", script, str(raw), str(target)], cwd=ROOT, check=True)
    validate_eval(target / "eval.json", read(ROOT / "eval_protocol/tasks_750.json")["tasks"])
    print("MEASURE_DONE", name, flush=True)


def summarize(spec, output):
    tasks = read(ROOT / "eval_protocol/tasks_750.json")["tasks"]
    results = {"schema": "cleave_simplification_results_v1", "utc": utc(), "variants": {}}
    for variant in spec["inference_variants"]:
        name = variant["name"]
        path = output / "measured" / f"{name}_p_s072" / "eval.json"
        if not path.exists():
            continue
        saved = validate_eval(path, tasks)
        results["variants"][name] = {"eval_sha256": sha(path), "summary": saved["summary"],
                                      "generation": read(output / f"{name}_generation.json"),
                                      "timing": read(output / f"{name}_timing.json")}
        if name != "original6":
            results["variants"][name]["gate_vs_original6"] = paired_cluster_bootstrap(
                path, output / "measured/original6_p_s072/eval.json", n_boot=2000)
    for candidate, reference in (("unfiltered8", "rebuild_core8"), ("unfiltered4", "unfiltered8")):
        if candidate in results["variants"] and reference in results["variants"]:
            results["variants"][candidate][f"gate_vs_{reference}"] = paired_cluster_bootstrap(
                output / f"measured/{candidate}_p_s072/eval.json",
                output / f"measured/{reference}_p_s072/eval.json", n_boot=2000)
    results["status"] = "complete" if len(results["variants"]) == len(spec["inference_variants"]) else "partial"
    write(output / "results.json", results)
    print("RESULTS", results["status"], flush=True)


def queue(args, spec, bundle, config, output):
    commands = [("smoke", None)]
    commands += [(phase, v["name"]) for v in spec["inference_variants"][:2] for phase in ("generate", "measure")]
    commands += [("banks", None)]
    commands += [(phase, v["name"]) for v in spec["inference_variants"][2:] for phase in ("generate", "measure")]
    for stage, name in commands:
        command = [sys.executable, "-u", "-m", "deploy.trials.run", "--stage", stage,
                   "--bundle", str(bundle), "--config", str(args.config), "--out", str(output)]
        if name:
            command += ["--variant", name]
        write(output / "status.json", {"state": "running", "stage": stage, "variant": name, "utc": utc()})
        print("STAGE", stage, name, flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    summarize(spec, output)
    write(output / "status.json", {"state": "complete", "utc": utc()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("queue", "smoke", "banks", "generate", "measure", "report"), required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("matrix.json"))
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/deploy_3060/simplifications_v1")
    parser.add_argument("--variant")
    args = parser.parse_args()
    spec, output, bundle = read(args.config), args.out.resolve(), args.bundle.resolve()
    config = resolve(spec["base_config"])
    output.mkdir(parents=True, exist_ok=True)
    initial = source_contract(bundle, config)
    manifest = {"matrix_sha256": sha(args.config), "source_contract": initial}
    path = output / "protocol.json"
    if path.exists() and read(path) != manifest:
        raise ValueError("Experiment source/config contract changed; use a new output directory")
    write(path, manifest)
    by_name = {v["name"]: v for v in spec["inference_variants"]}
    if args.stage in ("queue", "report"):
        if args.stage == "queue":
            lock_path = ROOT / "runs/paper_evidence_r3/f1/queue.lock"
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            with lock_path.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
                if busy:
                    raise RuntimeError(f"GPU already busy: {busy}")
                try:
                    queue(args, spec, bundle, config, output)
                except Exception as error:
                    write(output / "status.json", {"state": "failed", "error": str(error), "utc": utc()})
                    raise
        else:
            summarize(spec, output)
    elif args.stage == "smoke":
        smoke(bundle, config, output)
    elif args.stage == "banks":
        from .banks import build
        build(ROOT, bundle, output / "banks", spec["bank_build"])
    elif args.stage == "generate":
        generate(by_name[args.variant], bundle, config, args.config, output)
    elif args.stage == "measure":
        measure(by_name[args.variant], output)
    if source_contract(bundle, config) != initial:
        raise RuntimeError("Experiment source or weights changed during run")


if __name__ == "__main__":
    main()
