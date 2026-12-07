"""Serial P B3/B4 across actual seeds, immutable shared step0, and checked completion."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch

from src.train.config import TrainingRequest
from src.train.core.support.r5_state import state_sha256


ARMS = (
    ("B3_full", {}),
    ("B3_swd_off", {"disable_s10_swd": True}),
    ("B3_uniform6", {"swd_policy": "uniform6"}),
    ("B4_pool_c_zero", {"pool_c_fraction": 0.0}),
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def p_requests(base: dict, shared_provenance: dict):
    for seed in (42, 43, 44):
        for arm, changes in ARMS:
            yield {**base, "seed": seed, "run_name": f"{arm}_seed{seed}",
                   "shared_init_dir": f"{base['output_dir']}/init_seed{seed}",
                   "shared_init_provenance": {**shared_provenance, "seed": str(seed)},
                   "p": {**base["p"], **changes}}


def verify_trained(root: Path, request: TrainingRequest, status: dict) -> None:
    name = request.run_name
    expected, actual = request.to_dict(), dict(status["request"])
    del expected["provenance"], actual["provenance"]
    assert actual == expected, f"Changed completed request: {name}"
    result = status["cores"]["P"]
    assert result["status"] == "TRAINED" and result["updates"] == request.p.updates
    directory = root / request.output_dir / name / "p" / name
    initial_path = root / request.shared_init_dir / "P_step0.pt"
    initial = torch.load(initial_path, map_location="cpu", weights_only=False, mmap=True)
    assert initial["seed"] == request.seed and initial["step"] == 0
    assert initial["config"]["paired_rng"] is True
    assert initial["config"]["rng_contract"] == "sha256_stream_step_pool_prefix_v2"
    assert initial["provenance"] == request.shared_init_provenance
    initial_hash = state_sha256(initial["model"])
    assert initial_hash == initial["state_sha256"] == result["initialization_sha256"]
    resume_path = directory / f"{name}_final_resume.pt"
    resume = torch.load(resume_path, map_location="cpu", weights_only=False, mmap=True)
    assert resume["step"] == request.p.updates and resume["init_sha256"] == initial_hash
    assert resume["r5_recipe"]["seed"] == request.seed and resume["r5_recipe"]["paired_rng"] is True
    assert resume["r5_recipe"]["rng_contract"] == "sha256_stream_step_pool_prefix_v2"
    assert resume["r5_recipe"]["pool_fraction"] == request.p.pool_c_fraction
    assert resume["r5_recipe"]["swd_policy"] == request.p.swd_policy
    assert resume["r5_recipe"]["disable_s10_swd"] == request.p.disable_s10_swd
    checkpoint_paths = [directory / f"{weight}.pt" for weight in (*request.p.ema_weights, "online")]
    for path in checkpoint_paths:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        assert checkpoint["step"] == request.p.updates
        assert checkpoint["cfg"]["seed"] == request.seed and checkpoint["cfg"]["paired_rng"] is True
        assert checkpoint["initialization_sha256"] == initial_hash
    trace_path = directory / "rng_trace.jsonl"
    records = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    final_trace = next(record for record in reversed(records)
                       if record["seed"] == request.seed and record["step"] == request.p.updates)
    assert final_trace["rng_contract"] == "sha256_stream_step_pool_prefix_v2"
    assert final_trace["noise_scope"] == "full_effective_batch"
    assert {"noise", "tau", "target_style", "common_self_indices", "style_417", "y16_aug",
            "drop_style", "drop_content"}.issubset(final_trace["tensors"])
    receipt = {"seed": request.seed, "updates": request.p.updates, "initial_state_sha256": initial_hash,
               "file_sha256": {str(path.relative_to(root)): file_sha256(path)
                               for path in (initial_path, resume_path, trace_path, *checkpoint_paths)},
               "status": "TRAINED_NEEDS_TEST750"}
    (directory / "training_verified.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    base = json.loads(args.config.read_text(encoding="utf-8"))
    assert base["cores"] == ["P"] and base["scratch"] and not base["evaluate"]
    assert base["p"]["paired_rng"] and base["p"]["updates"] == 3500
    assert base["p"]["batch_size"] == 128 and base["p"]["micro"] == 32
    assert base["p"]["pool_c_fraction"] == .15 and base["p"]["swd_policy"] == "first6"
    assert base["p"]["disable_s10_swd"] is False
    fixed_assets = ("runs/v18/cache/ccf_pool_cache.pt", "runs/v32_nodino/cache/cnx_stiefel_cache.pt",
                    "runs/v32_nodino/cache/k8_cnx417_bank.pt")
    shared = {"architecture": "V35_base208_cond384_K8_A0",
              "rng_contract": "sha256_stream_step_pool_prefix_v2",
              "fixed_assets_sha256": json.dumps({path: file_sha256(root / path) for path in fixed_assets}, sort_keys=True)}
    for raw in p_requests(base, shared):
        request = TrainingRequest.from_dict(raw)
        directory = root / request.output_dir / request.run_name
        status_path = directory / "status.json"
        if status_path.is_file():
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if status["status"] == "TRAINED":
                verify_trained(root, request, status)
                print(f"REUSE_TRAINED {request.run_name}", flush=True)
                continue
        config = root / request.output_dir / f"{request.run_name}.json"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        subprocess.run([sys.executable, "-u", "train.py", "--config", str(config)], cwd=root, check=True)
        verify_trained(root, request, json.loads(status_path.read_text(encoding="utf-8")))
    print("PAIRED_P_B3_B4_TRAINED_NEEDS_TEST750", flush=True)


if __name__ == "__main__":
    main()
