"""Stream a right-endpoint snapshot EMA; it is not exact per-update EMA."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.train.core.checkpoint import atomic_torch_save
from .storage import verify_file


def reconstruct(run_dir: Path, destination: Path, *, beta: float, step: int | None = None) -> dict:
    if not 0 <= beta < 1:
        raise ValueError("snapshot EMA beta must be in [0,1)")
    manifest = json.loads((run_dir / "online" / "manifest.json").read_text())
    rows = [row for row in manifest["snapshots"] if step is None or row["step"] <= step]
    if not rows or rows[0]["step"] != 0:
        raise ValueError("snapshot EMA requires online step0")
    if step is not None and rows[-1]["step"] != step:
        raise ValueError("requested final online step is missing")
    state, last, first_payload = None, -1, None
    parameters = set(manifest["contract"]["parameter_names"])
    buffers = set(manifest["contract"].get("buffer_names", ()))
    for row in rows:
        if row["step"] <= last:
            raise ValueError("snapshot steps must be strictly increasing")
        payload = torch.load(verify_file(run_dir, row), map_location="cpu", weights_only=False)
        if (payload["step"] != row["step"] or payload["weight_type"] != "online"
                or payload["contract_sha256"] != manifest["contract_sha256"]
                or set(payload["parameter_names"]) != parameters
                or set(payload.get("buffer_names", ())) != buffers):
            raise ValueError("snapshot architecture/contract/step mismatch")
        current = payload["ema"]
        if state is None:
            first_payload = {key: value for key, value in payload.items() if key != "ema"}
            state = {name: value.float().clone() if name in parameters else value.clone()
                     for name, value in current.items()}
        else:
            if state.keys() != current.keys():
                raise ValueError("snapshot architecture keys mismatch")
            alpha = 1.0 - beta ** (row["step"] - last)
            for name, value in current.items():
                if state[name].shape != value.shape:
                    raise ValueError("snapshot architecture shapes mismatch")
                if name in parameters:
                    state[name].lerp_(value.float(), alpha)
                else:
                    state[name].copy_(value)
        last = row["step"]
    result = {**first_payload, "ema": state, "step": last,
              "weight_type": "posthoc_snapshot_ema", "beta": beta,
              "algorithm": "right_endpoint_step_gap_v1", "exact_per_update_ema": False,
              "initialization": "online_step0", "source_snapshots": rows,
              "snapshot_steps": [row["step"] for row in rows]}
    atomic_torch_save(destination, result)
    return {key: value for key, value in result.items() if key != "ema"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--beta", type=float, required=True)
    parser.add_argument("--step", type=int)
    args = parser.parse_args()
    reconstruct(args.run_dir, args.output, beta=args.beta, step=args.step)


if __name__ == "__main__":
    main()
