"""Stable independent random streams for paired training interventions."""
from __future__ import annotations

import hashlib
import json
import torch


def derive_seed(seed: int, stream: str, step: int = 0) -> int:
    payload = f"{seed}:{stream}:{step}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & ((1 << 63) - 1)


def generator(seed: int, stream: str, step: int = 0, *, device="cpu") -> torch.Generator:
    return torch.Generator(device=device).manual_seed(derive_seed(seed, stream, step))


def record_e_rng_trace(run_dir, seed: int, step: int, indices: torch.Tensor,
                       levels: torch.Tensor, codes: torch.Tensor, noise: torch.Tensor) -> dict:
    """Hash actual inputs only at logging intervals; noise covers the last microbatch."""
    tensors = {}
    for name, value in (("all_idx", indices), ("all_l", levels), ("all_tc", codes),
                        ("last_micro_noise", noise)):
        cpu = value.detach().cpu().contiguous()
        tensors[name] = {"shape": list(cpu.shape), "dtype": str(cpu.dtype),
                         "sha256": hashlib.sha256(cpu.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}
    record = {"seed": seed, "step": step, "noise_scope": "last_micro_only", "tensors": tensors,
              "derived_seeds": {stream: derive_seed(seed, stream, stream_step) for stream, stream_step in
                                (("e_init_g", 0), ("e_init_d", 0), ("e_sample", step),
                                 ("e_noise", step), ("e_projection", step), ("e_cnx_projection", 0))}}
    with (run_dir / "rng_trace.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
    return record
