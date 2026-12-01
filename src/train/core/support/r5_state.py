"""Small scratch-state contracts shared by the E/P training loops."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch


def state_sha256(*states: dict) -> str:
    digest = hashlib.sha256()
    for index, state in enumerate(states):
        digest.update(str(index).encode())
        for name, value in sorted(state.items()):
            tensor = value.detach().cpu().contiguous()
            digest.update(name.encode())
            digest.update(str(tensor.dtype).encode())
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def validate_ema_specs(specs, *, base_name: str, base_beta: float) -> tuple[dict, ...]:
    if not specs:
        raise ValueError("R5 requires at least the original fixed EMA")
    names = set()
    validated = []
    for spec in specs:
        if set(spec) != {"name", "kind", "beta"}:
            raise ValueError("EMA spec must contain exactly name, kind and beta")
        name, kind, beta = spec["name"], spec["kind"], spec["beta"]
        if (not isinstance(name, str) or not name or name in names or name in {".", ".."}
                or any(char in name for char in "/\\")):
            raise ValueError("EMA names must be unique safe filenames")
        if kind not in {"fixed", "ramp"} or not math.isfinite(float(beta)) or not 0 <= float(beta) < 1:
            raise ValueError("EMA kind/beta is invalid")
        names.add(name)
        validated.append({"name": name, "kind": kind, "beta": float(beta)})
    base = next((spec for spec in validated if spec["name"] == base_name), None)
    if base != {"name": base_name, "kind": "fixed", "beta": float(base_beta)}:
        raise ValueError(f"R5 requires original EMA {base_name} with beta={base_beta}")
    return tuple(validated)


def validate_resume_step(step, updates: int) -> int:
    if isinstance(step, bool) or not isinstance(step, int) or not 0 <= step <= updates:
        raise ValueError("resume optimizer step is outside the declared complete schedule")
    return step


def validate_explicit_resume(path: Path | None, *, smoke_steps: int) -> None:
    if path is not None:
        if smoke_steps:
            raise ValueError("cannot resume a formal arm into a smoke run")
        if not Path(path).is_file():
            raise FileNotFoundError(f"explicit R5 resume does not exist: {path}")


@torch.no_grad()
def update_shadow(state: dict, model: torch.nn.Module, beta: float) -> None:
    """Keep EMA on the training device and batch ordinary floating parameters."""
    groups = {}
    for name, param in model.named_parameters():
        shadow = state[name]
        if shadow.device != param.device or shadow.dtype != param.dtype:
            raise ValueError("EMA and model must share dtype/device")
        groups.setdefault((param.device, param.dtype), ([], []))
        left, right = groups[(param.device, param.dtype)]
        left.append(shadow)
        right.append(param.detach())
    for left, right in groups.values():
        torch._foreach_lerp_(left, right, 1.0 - beta)
    for name, buffer in model.named_buffers():
        state[name].copy_(buffer.detach())


def move_shadows(shadows: list[dict], device) -> list[dict]:
    return [{"spec": dict(item["spec"]),
             "state": {name: value.to(device) for name, value in item["state"].items()}}
            for item in shadows]


def restore_fixed_ema(model: torch.nn.Module, resume: dict, *, name: str) -> None:
    """Restore the base EMA whether stored in the legacy root slot or shadow list."""
    state = resume.get("ema")
    if state is None:
        item = next((row for row in resume.get("ema_shadows", [])
                     if row.get("spec", {}).get("name") == name), None)
        state = item.get("state") if item is not None else None
    if not isinstance(state, dict):
        raise ValueError(f"resume is missing required fixed EMA state: {name}")
    model.load_state_dict(state, strict=True)
