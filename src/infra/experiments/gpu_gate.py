"""Run the real E/P trainers continuously and across a durable interruption."""
from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import time

import torch

from src.train.config import TrainingRequest
from src.train.core.checkpoint import atomic_json, sha256_file
from src.train.train import trainer_call
from src.train.trajectory import load_resume
from src.train.trajectory.posthoc import reconstruct
from src.train.trajectory.storage import verify_file


def maximum_error(left: dict, right: dict) -> dict:
    if left.keys() != right.keys():
        raise ValueError("checkpoint state keys differ")
    errors = {}
    for name, value in left.items():
        other = right[name]
        if value.shape != other.shape or value.dtype != other.dtype:
            raise ValueError(f"checkpoint shape/dtype differ: {name}")
        if value.is_floating_point():
            if not torch.isfinite(value).all() or not torch.isfinite(other).all():
                raise FloatingPointError(f"nonfinite checkpoint tensor: {name}")
            errors[name] = float((value.double() - other.double()).abs().max())
        elif not torch.equal(value, other):
            raise ValueError(f"checkpoint integer/bool buffer differs: {name}")
    return {"max_abs": max(errors.values(), default=0.0), "per_tensor": errors}


def trajectory_lineage(folder: Path) -> dict:
    manifest = json.loads((folder / "online/manifest.json").read_text())
    rows = manifest["snapshots"]
    steps = [row["step"] for row in rows]
    if not steps or steps[0] != 0 or steps != sorted(set(steps)):
        raise ValueError("trajectory requires step0 and strictly increasing steps")
    for row in rows:
        verify_file(folder, row)
    return {"steps": steps, "contract_sha256": manifest["contract_sha256"],
            "snapshots": rows, "parameters": manifest["contract"]["parameter_names"]}


class ReferenceEMA:
    """Observe the first AdamW only; verify its tensors against saved G/P step0."""

    def __init__(self, betas):
        self.betas, self.optimizer, self.updates = betas, None, 0
        self.initial, self.shadows, self.parameters = [], {}, []

    def __enter__(self):
        self.original_init = torch.optim.AdamW.__init__
        self.original_step = torch.optim.AdamW.step
        observer = self

        def initialize(optimizer, *args, **kwargs):
            observer.original_init(optimizer, *args, **kwargs)
            if observer.optimizer is None:
                observer.optimizer = optimizer
                observer.parameters = [p for group in optimizer.param_groups for p in group["params"]]
                observer.initial = [p.detach().to("cpu", copy=True) for p in observer.parameters]
                observer.shadows = {beta: [p.clone() for p in observer.initial] for beta in observer.betas}

        def step(optimizer, *args, **kwargs):
            result = observer.original_step(optimizer, *args, **kwargs)
            if optimizer is observer.optimizer:
                current = [p.detach().to("cpu", copy=True) for p in observer.parameters]
                for beta, shadow in observer.shadows.items():
                    torch._foreach_lerp_(shadow, current, 1.0 - beta)
                observer.updates += 1
            return result

        torch.optim.AdamW.__init__, torch.optim.AdamW.step = initialize, step
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        torch.optim.AdamW.__init__ = self.original_init
        torch.optim.AdamW.step = self.original_step

    def detach(self):
        self.final = [p.detach().to("cpu", copy=True) for p in self.parameters]
        self.optimizer, self.parameters = None, []


def invoke(request, core, root, run_root, report, label, *, should_stop=None):
    function, args, kwargs = trainer_call(request, core, root, run_root, should_stop=should_stop)
    started = time.monotonic()
    torch.cuda.synchronize(request.device)
    try:
        return function(*args, **kwargs)
    finally:
        torch.cuda.synchronize(request.device)
        report["timings_seconds"][label] = time.monotonic() - started


def run_gate(args, report):
    root = Path(__file__).resolve().parents[3]
    output = args.output.resolve()
    if root not in output.parents:
        raise ValueError("GPU gate output must be a fresh directory inside the repository")
    if output.exists():
        raise FileExistsError(f"GPU gate refuses to overwrite prior evidence: {output}")
    request = TrainingRequest.from_dict(json.loads(args.config.read_text()))
    if len(request.cores) != 1 or not request.scratch or request.smoke_steps:
        raise ValueError("GPU gate requires one scratch core, full declared horizon, and smoke_steps=0")
    core = request.cores[0]
    config = request.p if core == "P" else request.e
    if (not config.online_only or config.trajectory_interval <= 0 or config.optimizer != "adamw"
            or not 0 < args.stop_step < config.updates or not request.device.startswith("cuda")):
        raise ValueError("GPU gate requires CUDA online-only AdamW, snapshots and an interior stop-step")
    torch.cuda.set_device(request.device)
    output.mkdir(parents=True)
    report["output_created"] = True
    request = replace(request, evaluate=False,
                      shared_init_dir=(output / "shared_init").relative_to(root).as_posix())
    report.update(core=core, seed=request.seed, updates=config.updates, stop_step=args.stop_step,
                  config_sha256=sha256_file(args.config),
                  atol=args.atol, request=request.to_dict(), device=torch.cuda.get_device_name(request.device))
    atomic_json(output / "request.json", request.to_dict())
    continuous, interrupted = output / "continuous", output / "interrupted"

    def arm_folder(run_root):
        return (run_root / "p" / request.run_name if core == "P"
                else run_root / "e" / "ecore" / request.run_name)

    betas = (.996, .994) if core == "P" else (.994, .990)
    with ReferenceEMA(betas) as reference:
        report["continuous_result"] = invoke(request, core, root, continuous, report, "continuous")
    reference.detach()
    gc.collect()
    torch.cuda.empty_cache()
    folder = arm_folder(interrupted)

    def should_stop():
        manifest = folder / "online/manifest.json"
        return (manifest.is_file() and
                json.loads(manifest.read_text())["snapshots"][-1]["step"] >= args.stop_step)

    stopped = False
    try:
        invoke(request, core, root, interrupted, report, "interrupted_prefix", should_stop=should_stop)
    except InterruptedError as error:
        report["interruption"] = str(error)
        stopped = True
    if not stopped:
        raise RuntimeError("trainer ignored the declared interruption")
    prefix, _ = load_resume(folder)
    report["durable_stop_step"] = prefix["step"]
    if not args.stop_step <= prefix["step"] < config.updates:
        raise ValueError("interruption did not publish an interior full resume")
    del prefix
    gc.collect()
    torch.cuda.empty_cache()
    report["resumed_result"] = invoke(request, core, root, interrupted, report, "resumed_suffix")
    left_folder, right_folder = arm_folder(continuous), arm_folder(interrupted)
    left = torch.load(left_folder / "online.pt", map_location="cpu", weights_only=False)
    right = torch.load(right_folder / "online.pt", map_location="cpu", weights_only=False)
    if left["step"] != config.updates or right["step"] != config.updates:
        raise ValueError("trainer did not finish the original full horizon")
    report["continuous_vs_resumed"] = maximum_error(left["ema"], right["ema"])
    final_resume, _ = load_resume(right_folder)
    report["resume_vs_online"] = maximum_error(final_resume["model"], right["ema"])
    if final_resume["step"] != config.updates:
        raise ValueError("latest full resume is not the final update")
    lineages = [trajectory_lineage(path) for path in (left_folder, right_folder)]
    if (lineages[0]["steps"] != lineages[1]["steps"]
            or lineages[0]["contract_sha256"] != lineages[1]["contract_sha256"]):
        raise ValueError("continuous/resumed trajectory lineage differs")
    report["trajectory_lineages"] = lineages
    names = lineages[0]["parameters"]
    initial = torch.load(left_folder / "online/step_000000.pt", map_location="cpu", weights_only=False)
    if (reference.updates != config.updates or len(names) != len(reference.initial)
            or any(not torch.equal(initial["ema"][name], value)
                   for name, value in zip(names, reference.initial))
            or any(not torch.equal(left["ema"][name], value) for name, value in zip(names, reference.final))):
        raise ValueError("first AdamW cannot be identified as the full ordered G/P parameter set")
    report["ema"] = {"identity_verified": True, "reference_updates": reference.updates,
                     "latent_rgb_acceptance": "NOT_VERIFIED", "weights": {}}
    for beta in betas:
        derived = output / f"snapshot_ema_b{int(beta * 1000)}.pt"
        reconstruct(left_folder, derived, beta=beta, step=config.updates)
        sparse = torch.load(derived, map_location="cpu", weights_only=False)
        expected = dict(zip(names, reference.shadows[beta]))
        differences = maximum_error(expected, {name: sparse["ema"][name] for name in names})
        differences["relative_l2_per_parameter"] = {
            name: float((sparse["ema"][name].double() - value.double()).norm() /
                        value.double().norm().clamp_min(1e-12)) for name, value in expected.items()}
        report["ema"]["weights"][str(beta)] = differences
    if (report["continuous_vs_resumed"]["max_abs"] > args.atol
            or report["resume_vs_online"]["max_abs"] > args.atol):
        raise AssertionError("continuous/resumed checkpoint mismatch exceeds the declared tolerance")
    report["status"] = "RESUME_PASSED_EMA_PARAMETER_ERROR_MEASURED"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-step", type=int, required=True)
    parser.add_argument("--atol", type=float, default=1e-6)
    args = parser.parse_args()
    if args.atol < 0:
        raise ValueError("atol must be nonnegative")
    report = {"status": "FAILED", "timings_seconds": {}}
    started = time.monotonic()
    try:
        run_gate(args, report)
    except Exception as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        report["total_seconds"] = time.monotonic() - started
        if report.get("output_created", False):
            atomic_json(args.output / "gpu_gate_report.json", report)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
