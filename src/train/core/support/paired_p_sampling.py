"""Per-update P streams: loss execution cannot advance the next update's inputs."""
from __future__ import annotations

import torch
import torch.nn.functional as F
import hashlib
import json

from src.train.core.support.paired_rng import derive_seed, generator


def p_step_generators(seed: int, step: int, *, device: str, data_device: str):
    return (
        generator(seed, "p_data", step, device=data_device),
        generator(seed, "p_style", step, device=device),
        generator(seed, "p_augmentation", step, device=device),
        generator(seed, "p_condition_drop", step, device=device),
        generator(seed, "p_noise", step, device=device),
        generator(seed, "p_tau", step, device=device),
        generator(seed, "p_pixel_selection", step, device=data_device),
    )


def paired_p_indices(pools, batch_size: int, pool_count: int, seed: int, step: int, *, device,
                     full_counts: list[int], common_counts: list[int], self_counts: list[int]):
    """Share per-style self prefixes, then fill each arm's remaining self slots."""
    if not 0 <= pool_count <= max(round(batch_size * .15), round(batch_size * .25)):
        raise ValueError("paired Pool C count must be inside the registered 0/.15/.25 range")
    if not (len(pools) == len(full_counts) == len(common_counts) == len(self_counts)):
        raise ValueError("Pool C paired sampling requires matching per-style inputs")
    if (sum(full_counts) != batch_size or sum(self_counts) != batch_size - pool_count
            or any(common > target or target > full for common, target, full
                   in zip(common_counts, self_counts, full_counts))):
        raise ValueError("Pool C paired sampling style counts violate batch or common-prefix contract")
    draws = [pool[torch.randint(len(pool), (count,), device=device,
                              generator=generator(seed, f"p_data_style{style}", step, device=device))]
             for style, (pool, count) in enumerate(zip(pools, full_counts))]
    common = torch.cat([draw[:count] for draw, count in zip(draws, common_counts)])
    extra = torch.cat([draw[common:target]
                       for draw, common, target in zip(draws, common_counts, self_counts)])
    return torch.cat((common, extra))


def record_p_rng_trace(run_dir, seed: int, step: int, tensors: dict, swd: dict, *, batch_size: int):
    """Actual full-batch inputs are hashed only at logging intervals."""
    values = {}
    for name, value in tensors.items():
        cpu = value.detach().cpu().contiguous()
        values[name] = {"shape": list(cpu.shape), "dtype": str(cpu.dtype),
                        "sha256": hashlib.sha256(cpu.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}
    record = {"seed": seed, "step": step, "noise_scope": "full_effective_batch",
              "rng_contract": "sha256_stream_step_pool_prefix_v3",
              "pool_scope": "configured_pool_fraction_replaces_tail_slots", "batch_size": batch_size,
              "tensors": values, "swd": swd,
              "projection_seed": derive_seed(seed, "p_loss_projection") + 9000 + step,
              "derived_seeds": {stream: derive_seed(seed, stream, step) for stream in
                                ("p_style", "p_augmentation", "p_condition_drop", "p_noise", "p_tau",
                                 "p_pixel_selection", "p_pool_c", *[f"p_data_style{style}" for style in range(5)])}}
    with (run_dir / "rng_trace.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
    return record


def paired_y16_augmentation(y16: torch.Tensor, rng: torch.Generator):
    count = len(y16)
    draw = torch.rand(count, device=y16.device, generator=rng)
    drop = draw < .20
    blur = (draw >= .20) & (draw < .40)
    result = torch.where(drop[:, None, None, None], torch.zeros_like(y16), y16)
    result = torch.where(blur[:, None, None, None], F.avg_pool2d(y16, 3, 1, 1), result)
    scale = .85 + .30 * torch.rand(count, 1, 1, 1, device=y16.device, generator=rng)
    noise = torch.randn(result.shape, device=result.device, dtype=result.dtype, generator=rng)
    result = (result * scale + .03 * noise).clamp(-1.1, 1.1)
    return torch.where(drop[:, None, None, None], torch.zeros_like(result), result), ~drop & ~blur
