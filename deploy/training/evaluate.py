"""Evaluate matched E-SWD checkpoints through the accepted RGB inference closure."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .snapshot import ROOT, sha, write


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def check_files(root, manifest, collection):
    for name, row in collection:
        if sha(root / name) != row["sha256"]:
            raise ValueError(f"Immutable asset/source changed: {root / name}")
    return sha(manifest)


def contract(args):
    # Import the accepted closure in this fresh process, never the training closure.
    from deploy.runtime import FROZEN
    frozen = read(FROZEN / "freeze_manifest.json")
    bundle = read(args.bundle / "manifest.json")
    files = [(row["path"], row) for row in frozen["files"]]
    checkpoint = args.out / "training" / args.arm / "final.pt"
    report = read(checkpoint.with_name("report.json"))
    if report["status"] != "trained" or report["arm"] != args.arm:
        raise ValueError("A completed matched training arm is required")
    protocol = read(args.out / "protocol.json")
    if report["provenance"] != protocol:
        raise ValueError("Checkpoint training report and protocol disagree")
    value = {"schema": "cleave_e_swd_rgb_evaluation_v1", "arm": args.arm,
             "mode": "e_only", "level": args.level, "same_bypass": False, "use_a3": False,
             "checkpoint_sha256": sha(checkpoint), "training_protocol_sha256": sha(args.out / "protocol.json"),
             "training_report_sha256": sha(checkpoint.with_name("report.json")),
             "frozen_manifest_sha256": check_files(FROZEN, FROZEN / "freeze_manifest.json", files),
             "bundle_manifest_sha256": check_files(args.bundle, args.bundle / "manifest.json", bundle["assets"].items()),
             "inference_config_sha256": sha(args.config),
             "evaluator_sha256": sha(Path(__file__)),
             "tasks_sha256": sha(ROOT / "eval_protocol/tasks_750.json"),
             "input": "Canonical Test750 source RGB, bicubic512, accepted A0/CNX/Q32/S10 pipeline",
             "noise": "Canonical full750 order and frozen _eval_eps_750",
             "precision": "Accepted compile_ps A0/CNX/E/S10 precision; new checkpoint only"}
    return value


def validate_eval(path, tasks):
    value = read(path)
    rows = value.get("rows", [])
    if (value.get("n_total"), value.get("n_cross"), value.get("n_same")) != (750, 600, 150):
        raise ValueError("Full Test750 measurement is incomplete")
    if [r["task_id"] for r in rows] != [t["task_id"] for t in tasks]:
        raise ValueError("Evaluation task order differs from canonical Test750")
    for row, task in zip(rows, tasks):
        if (bool(row["is_cross"]), row["src_style_id"], row["tgt_style_id"]) != (
                bool(task["is_cross"]), task["source_style_id"], task["target_style_id"]):
            raise ValueError("Evaluation labels differ from canonical tasks")
        if not all(math.isfinite(float(row[k])) for k in ("dino_c", "dino_s", "lpips", "target_top1")):
            raise ValueError("Nonfinite evaluation metric")
    return value


def generate(args, expected, tasks):
    import torch
    from deploy.runtime import make_pipeline
    from exp.deploy_v35.bundle import load_ecore_from_file
    from exp.deploy_v35.torch_opt import FastECore
    from exp.deploy_v35.eval_gate import _eval_eps_750
    from exp.deploy_v35.parity import load_rgb01_from_rel
    from src.utils.raw_io import RawWriter

    name = f"{args.arm}_l{round(args.level * 100):03d}"
    raw = args.out / "raw" / name
    receipt_path = args.out / f"{name}_generation.json"
    progress_path = args.out / f"{name}_generation_progress.json"
    if receipt_path.exists():
        saved = read(receipt_path)
        if saved["contract"] != expected or saved["meta_sha256"] != sha(raw / "meta.json"):
            raise ValueError("Stored generation belongs to a different contract")
        for batch in saved["batches"]:
            if sha(raw / batch["file"]) != batch["sha256"]:
                raise ValueError("Stored raw RGB batch changed")
        print("GENERATION_VERIFIED_REUSED", name, flush=True)
        return
    progress = read(progress_path) if progress_path.exists() else {"contract": expected, "batches": []}
    if progress["contract"] != expected:
        raise ValueError("Partial generation contract changed; preserve it and select a new output")
    writer = RawWriter(name, args.out / "raw", kind="deploy_e_swd_rgb", expected_tasks=750)
    for batch in progress["batches"]:
        if sha(raw / batch["file"]) != batch["sha256"]:
            raise ValueError("Partial RGB generation changed")
        writer.batches.append({key: batch[key] for key in ("offset", "file", "ids")})
        writer.n += len(batch["ids"])
    if [tid for b in writer.batches for tid in b["ids"]] != [t["task_id"] for t in tasks[:writer.n]]:
        raise ValueError("Partial RGB tasks are not a canonical prefix")
    pipe = make_pipeline(args.bundle, read(args.config), load_pcore=False)
    model, stats, priors = load_ecore_from_file(args.out / "training" / args.arm / "final.pt", device="cuda")
    if pipe.fast_ecore is None:
        raise ValueError("The accepted optimized E pipeline was not constructed")
    # Strict loading in the frozen factory proves state compatibility. Rebuild the
    # wrapper so every registered prior/statistic comes from this trained arm.
    pipe.raw_stats, pipe.priors_ec = stats, priors
    pipe.fast_ecore = FastECore(model, stats, priors, dtype=pipe.ecore_dtype).cuda().eval().requires_grad_(False)
    pipe._compiled.clear()
    noise = _eval_eps_750()
    start = writer.n
    pipe.stats.reset()
    with torch.inference_mode():
        for offset in range(start, 750, 4):
            chunk = tasks[offset:offset + 4]
            rgb = torch.stack([load_rgb01_from_rel(t["source_rel_path"]) for t in chunk]).cuda()
            target = torch.tensor([t["target_style_id"] for t in chunk], device="cuda")
            eps = noise[offset:offset + len(chunk)].cuda()
            count = len(chunk)
            if count < 4:
                rgb = torch.cat([rgb, rgb[:1].expand(4 - count, -1, -1, -1)])
                target = torch.cat([target, target[:1].expand(4 - count)])
                eps = torch.cat([eps, eps[:1].expand(4 - count, -1, -1, -1)])
            output = pipe.run_e_only(rgb, target, args.level, eps, use_a3=False)[:count]
            if not bool(torch.isfinite(output).all()):
                raise ValueError(f"Nonfinite RGB at task {offset}")
            writer.append([t["task_id"] for t in chunk], output)
            progress["batches"].append({**writer.batches[-1], "sha256": sha(raw / writer.batches[-1]["file"])})
            write(progress_path, progress)
            if writer.n % 100 == 0 or writer.n == 750:
                print("GENERATED", name, writer.n, flush=True)
    writer.finish(mode="e_only", knob=args.level, use_a3=False, same_bypass=False, generation_contract=expected)
    counts = pipe.stats.as_dict()
    batches = (750 - start + 3) // 4
    if counts["ecore_calls"] != batches or counts["pcore_batch_calls"] != 0:
        raise ValueError("E-only evaluation call counts differ")
    write(receipt_path, {"contract": expected, "meta_sha256": sha(raw / "meta.json"),
                         "batches": progress["batches"], "new_forward_counts": counts, "resumed_tasks": start})


def measure(args, expected, tasks):
    from src.eval.measure import measure as run_measure
    name = f"{args.arm}_l{round(args.level * 100):03d}"
    raw, output = args.out / "raw" / name, args.out / "measured" / name
    receipt = read(args.out / f"{name}_generation.json")
    if receipt["contract"] != expected or receipt["meta_sha256"] != sha(raw / "meta.json"):
        raise ValueError("Referee input has a different generation contract")
    if not (output / "eval.json").exists():
        run_measure(raw, output, device="cuda", write_png=False, micro_batch=4)
    validate_eval(output / "eval.json", tasks)
    write(output / "evaluation_receipt.json", {"contract": expected, "eval_sha256": sha(output / "eval.json"),
                                              "generation_receipt_sha256": sha(args.out / f"{name}_generation.json")})
    print("MEASURE_DONE", name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("generate", "measure"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--arm", choices=("rgb_no_swd", "no_gan", "no_gss", "no_moments", "latent_only"), required=True)
    parser.add_argument("--level", type=float, default=.75)
    parser.add_argument("--config", type=Path, default=ROOT / "deploy/configs/compile_ps.json")
    args = parser.parse_args()
    if args.level != .75:
        raise ValueError("Only the declared E=.75 work point is currently enabled")
    args.out, args.bundle, args.config = args.out.resolve(), args.bundle.resolve(), args.config.resolve()
    expected = contract(args)
    tasks = read(ROOT / "eval_protocol/tasks_750.json")["tasks"]
    if len(tasks) != 750 or len({t["task_id"] for t in tasks}) != 750:
        raise ValueError("Canonical Test750 manifest invalid")
    (generate if args.stage == "generate" else measure)(args, expected, tasks)
    if contract(args) != expected:
        raise ValueError("Evaluation source/weights changed while running")


if __name__ == "__main__":
    main()
