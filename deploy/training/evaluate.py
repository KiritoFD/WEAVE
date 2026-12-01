"""Evaluate matched E-SWD checkpoints through the accepted RGB inference closure."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


ROOT = Path(os.environ.get("WEAVE_ROOT", Path(__file__).resolve().parents[2])).resolve()
os.environ.setdefault("WEAVE_ROOT", str(ROOT))
os.environ.setdefault(
    "CLEAVE_FROZEN_ROOT",
    str(ROOT / "runs/deploy_3060/isolated_release_test/cleave_3060_compile_ps/frozen"),
)


TASKS_PATH = ROOT / "eval_protocol/tasks_750.json"
CONFIG_PATH = ROOT / "deploy/configs/compile_ps.json"
BATCH_SIZE = 4


def generate(args, name, make_pipeline):
    import torch
    from exp.deploy_v35.bundle import load_ecore_from_file
    from exp.deploy_v35.eval_gate import _eval_eps_750
    from exp.deploy_v35.parity import load_rgb01_from_rel
    from exp.deploy_v35.torch_opt import FastECore
    from src.utils.raw_io import RawWriter
    from src.utils.runtime import save_json

    tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8-sig"))["tasks"]
    writer = RawWriter(name, args.out / "raw", kind="deploy_e_swd_rgb")
    pipe = make_pipeline(args.bundle, CONFIG_PATH, load_pcore=False)
    model, stats, priors = load_ecore_from_file(args.out / "training" / args.arm / "final.pt", device="cuda")
    # Install this arm's E weights and conditioning statistics in the frozen RGB path.
    pipe.raw_stats, pipe.priors_ec = stats, priors
    pipe.fast_ecore = FastECore(model, stats, priors, dtype=pipe.ecore_dtype).cuda().eval().requires_grad_(False)
    noise = _eval_eps_750()
    with torch.inference_mode():
        for offset in range(0, len(tasks), BATCH_SIZE):
            chunk = tasks[offset:offset + BATCH_SIZE]
            rgb = torch.stack([load_rgb01_from_rel(t["source_rel_path"]) for t in chunk]).cuda()
            target = torch.tensor([t["target_style_id"] for t in chunk], device="cuda")
            count = len(chunk)
            eps = noise[offset:offset + count].cuda()
            if count < BATCH_SIZE:
                pad = BATCH_SIZE - count
                rgb = torch.cat([rgb, rgb[:1].expand(pad, -1, -1, -1)])
                target = torch.cat([target, target[:1].expand(pad)])
                eps = torch.cat([eps, eps[:1].expand(pad, -1, -1, -1)])
            output = pipe.run_e_only(rgb, target, args.level, eps, use_a3=False)[:count]
            writer.append([t["task_id"] for t in chunk], output)
            if writer.n % 100 == 0 or writer.n == len(tasks):
                print("GENERATED", name, writer.n, flush=True)
    save_json(writer.path / "meta.json", {
        "kind": writer.kind,
        "arm": writer.arm_name,
        "n_tasks": writer.n,
        "decoder": "S10",
        "batches": writer.batches,
        "mode": "e_only",
        "knob": args.level,
        "use_a3": False,
        "same_bypass": False,
    })


def measure(out, name):
    from src.eval.measure import measure as run_measure

    run_measure(out / "raw" / name, out / "measured" / name, device="cuda", write_png=False, micro_batch=BATCH_SIZE)
    print("MEASURE_DONE", name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("generate", "measure"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--arm", choices=("rgb_no_swd", "no_gan", "no_gss", "no_moments", "latent_only"), required=True)
    parser.add_argument("--level", type=float, choices=(.75,), default=.75)
    args = parser.parse_args()

    # Activate accepted imports before either the generator or the scorer loads.
    from deploy import runtime
    from deploy.training.snapshot import activate

    activate(ROOT / "runs/deploy_3060/e_swd/pixel_ablation_source")

    name = f"{args.arm}_l{round(args.level * 100):03d}"
    if args.stage == "generate":
        generate(args, name, runtime.make_pipeline)
    else:
        measure(args.out, name)


if __name__ == "__main__":
    main()
