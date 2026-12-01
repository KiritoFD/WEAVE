"""Warm-start optimization, Relative-RMS Muon, EMA, and tail averaging."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn


def clone_model_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def restore_model_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    model.load_state_dict(state, strict=True)


def zero_lr_moments_burn_in(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batches: Iterable,
    backward_step,
    *,
    steps: int = 25,
) -> dict[str, float | int]:
    """Fill optimizer moments with true gradient updates and zero parameter displacement."""
    if steps < 0:
        raise ValueError("burn-in steps must be nonnegative")
    from src.train.core.checkpoint import capture_rng_state, restore_rng_state

    rng_state = capture_rng_state()
    params = [p for p in model.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in params]
    buffers_before = {name: value.detach().clone() for name, value in model.named_buffers()}
    saved_groups = []
    try:
        for group in optimizer.param_groups:
            old_values = {key: group[key] for key in ("lr", "lr_relative", "weight_decay") if key in group}
            saved_groups.append(old_values)
            if "lr" in group:
                group["lr"] = 0.0
            if "lr_relative" in group:
                group["lr_relative"] = 0.0
            if "weight_decay" in group:
                group["weight_decay"] = 0.0
        iterator = iter(batches)
        for _ in range(steps):
            batch = next(iterator)
            optimizer.zero_grad(set_to_none=True)
            loss = backward_step(batch)
            if not torch.isfinite(torch.as_tensor(loss)).all():
                raise FloatingPointError("non-finite burn-in objective")
            optimizer.step()
    finally:
        for group, values in zip(optimizer.param_groups, saved_groups):
            group.update(values)
        with torch.no_grad():
            for name, value in model.named_buffers():
                value.copy_(buffers_before[name])
        restore_rng_state(rng_state)
    max_delta = 0.0
    with torch.no_grad():
        for param, initial in zip(params, before):
            max_delta = max(max_delta, float((param - initial).abs().max().cpu()))
    if max_delta != 0.0:
        raise AssertionError(f"zero-LR burn-in changed parameters (max abs {max_delta})")
    optimizer.zero_grad(set_to_none=True)
    return {"steps": steps, "max_parameter_delta": max_delta,
            "optimizer_state_entries": sum(bool(optimizer.state.get(p)) for p in params)}


def linear_warmup_lr(base_lr: float, formal_step: int, warmup_steps: int) -> float:
    if base_lr < 0 or formal_step < 1 or warmup_steps < 0:
        raise ValueError("invalid warmup arguments")
    if warmup_steps == 0:
        return float(base_lr)
    return float(base_lr) * min(1.0, formal_step / float(warmup_steps))


def matched_cosine_peak(base_lr: float, updates: int, warmup_steps: int, end_ratio: float = 0.1) -> float:
    """Scale cosine peak so discrete nominal LR sum equals warmup+constant schedule."""
    if updates <= 0 or warmup_steps < 0 or not 0 <= end_ratio <= 1:
        raise ValueError("invalid schedule arguments")
    warm = min(warmup_steps, updates)
    baseline_sum = sum(min(1.0, step / max(1, warmup_steps)) for step in range(1, updates + 1)) * base_lr
    denom = max(0, updates - warm)
    tail_shape = [end_ratio + (1 - end_ratio) * 0.5 * (1 + math.cos(math.pi * (t + 1) / max(1, denom)))
                  for t in range(denom)]
    candidate_unit_sum = sum(step / max(1, warmup_steps) for step in range(1, warm + 1)) + sum(tail_shape)
    peak = baseline_sum / max(candidate_unit_sum, 1e-12)
    return float(peak)


def dose_matched_cosine_multiplier(base_lr: float, updates: int, warmup_steps: int,
                                  formal_step: int, end_ratio: float = 0.1) -> float:
    """Dose-matched cosine schedule's multiplier at a formal update index."""
    if base_lr <= 0 or updates <= 0 or not 1 <= formal_step <= updates:
        raise ValueError("invalid dose-matched cosine arguments")
    peak = matched_cosine_peak(base_lr, updates, warmup_steps, end_ratio)
    return schedule_multiplier(formal_step, warmup_steps=warmup_steps, schedule="cosine",
                               schedule_steps=updates, end_ratio=end_ratio) * peak / base_lr


def schedule_multiplier(formal_step: int, *, warmup_steps: int = 50, schedule: str = "constant",
                        schedule_steps: int = 600, end_ratio: float = 0.1) -> float:
    """Formal-update schedule with a fixed horizon across exact continuation."""
    if formal_step < 1 or warmup_steps < 0 or schedule_steps < 1 or not 0 <= end_ratio <= 1:
        raise ValueError("invalid formal schedule arguments")
    if schedule not in {"constant", "cosine"}:
        raise ValueError(f"unknown schedule: {schedule}")
    warm = min(1.0, formal_step / max(1, warmup_steps))
    if schedule == "constant" or formal_step <= warmup_steps:
        return warm
    progress = min(1.0, (formal_step - warmup_steps) / max(1, schedule_steps - warmup_steps))
    return end_ratio + (1.0 - end_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def relative_rms_direction(weight: torch.Tensor, direction: torch.Tensor, relative_lr: float,
                           *, initial_rms: float | None = None, eps: float = 1e-8,
                           floor: float = 1e-3) -> torch.Tensor:
    """Scale an already computed Muon direction to a fixed initial-weight relative RMS."""
    if weight.shape != direction.shape:
        raise ValueError("Muon direction and parameter shapes differ")
    if relative_lr < 0:
        raise ValueError("relative_lr must be nonnegative")
    w0 = float(initial_rms) if initial_rms is not None else float(weight.detach().float().square().mean().sqrt())
    direction_rms = direction.detach().float().square().mean().sqrt()
    if not torch.isfinite(direction_rms):
        raise FloatingPointError("non-finite Muon direction")
    if float(direction_rms) <= eps or relative_lr == 0:
        return torch.zeros_like(direction)
    target = float(relative_lr) * max(w0, floor)
    return direction * (target / direction_rms).to(device=direction.device, dtype=direction.dtype)


def orthogonalize_newton_schulz(momentum: torch.Tensor, iterations: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Muon Newton-Schulz orthogonalization without a second aspect-ratio multiplier."""
    if momentum.ndim < 2 or iterations < 1:
        raise ValueError("Muon direction must be a matrix-or-higher tensor and iterations positive")
    x = momentum.float().reshape(momentum.shape[0], -1)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / x.norm().clamp_min(eps)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(iterations):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    if transposed:
        x = x.T
    return x.reshape_as(momentum).to(dtype=momentum.dtype)


class RelativeRMSMuon(torch.optim.Optimizer):
    """Muon momentum/NS optimizer for selected matrices with fixed per-parameter RMS targets."""

    def __init__(self, params, *, lr_relative: float, momentum: float = 0.95,
                 ns_steps: int = 5, weight_decay: float = 0.0, rms_floor: float = 1e-3,
                 mode: str = "relative_rms", reference_lr: float = 0.0):
        if (lr_relative <= 0 or not math.isfinite(lr_relative) or not 0 < momentum < 1
                or ns_steps < 1 or weight_decay < 0 or not math.isfinite(weight_decay)):
            raise ValueError("invalid RelativeRMSMuon hyperparameters")
        if mode != "relative_rms" or reference_lr < 0:
            raise ValueError("invalid Muon scale mode or AdamW reference LR")
        super().__init__(params, dict(lr_relative=lr_relative, momentum=momentum,
                                     ns_steps=ns_steps, weight_decay=weight_decay,
                                     rms_floor=rms_floor, mode=mode, reference_lr=reference_lr))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            updates = []
            rates = group.get("lr_relative_by_param")
            for index, param in enumerate(group["params"]):
                if param.grad is None:
                    continue
                grad = param.grad
                if grad.ndim < 2 or grad.is_sparse:
                    raise ValueError("RelativeRMSMuon only accepts dense matrix-like parameters")
                state = self.state[param]
                if "initial_rms" not in state:
                    state["initial_rms"] = param.detach().float().square().mean().sqrt().cpu()
                    state["momentum_buffer"] = torch.zeros_like(param, memory_format=torch.preserve_format)
                    state["step"] = 0
                state["step"] += 1
                buffer = state["momentum_buffer"]
                buffer.mul_(group["momentum"]).add_(grad)
                nesterov = grad.add(buffer, alpha=group["momentum"])
                if not torch.isfinite(nesterov).all():
                    raise FloatingPointError("non-finite Muon momentum direction")
                direction = orthogonalize_newton_schulz(nesterov, group["ns_steps"])
                rate = float(rates[index]) if rates is not None else float(group["lr_relative"])
                update = relative_rms_direction(param, direction, rate,
                                                initial_rms=float(state["initial_rms"]),
                                                floor=group["rms_floor"])
                if not torch.isfinite(update).all():
                    raise FloatingPointError("non-finite Muon parameter update")
                updates.append((param, update))
            # Decoupled decay follows AdamW skip semantics for params with no gradient.
            if updates and group["weight_decay"] and group["reference_lr"]:
                decay_rate = float(group["weight_decay"]) * float(group["reference_lr"])
                for param, _ in updates:
                    param.mul_(1.0 - decay_rate)
            for param, update in updates:
                param.add_(update.to(dtype=param.dtype), alpha=-1.0)
        return loss


@dataclass
class OptimizerBundle:
    """Composite optimizer facade for AdamW and an optional disjoint Muon subset."""

    adamw: torch.optim.Optimizer
    muon: RelativeRMSMuon | None = None

    @property
    def param_groups(self):
        return self.adamw.param_groups + ([] if self.muon is None else self.muon.param_groups)

    @property
    def state(self):
        merged = dict(self.adamw.state)
        if self.muon is not None:
            merged.update(self.muon.state)
        return merged

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adamw.zero_grad(set_to_none=set_to_none)
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        loss = self.adamw.step(closure)
        if self.muon is not None:
            self.muon.step()
        return loss

    def state_dict(self) -> dict:
        return {"kind": "muon_adamw" if self.muon is not None else "adamw",
                "adamw": self.adamw.state_dict(),
                "muon": None if self.muon is None else self.muon.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        expected = "muon_adamw" if self.muon is not None else "adamw"
        if state.get("kind") != expected:
            raise ValueError(f"optimizer kind mismatch on resume: {state.get('kind')} != {expected}")
        self.adamw.load_state_dict(state["adamw"])
        if self.muon is None:
            if state.get("muon") is not None:
                raise ValueError("resume contains Muon state but current recipe is AdamW only")
        elif state.get("muon") is None:
            raise ValueError("resume is missing Muon optimizer state")
        else:
            self.muon.load_state_dict(state["muon"])

    @torch.no_grad()
    def switch_adamw_control_to_muon(self, control_state: dict, model: nn.Module) -> dict:
        """Load AdamW state for untouched tensors; reset newly Muon tensors explicitly."""
        if self.muon is None or control_state.get("kind") != "adamw":
            raise ValueError("Muon continuation requires a uniform AdamW control state")
        named = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
        source = control_state["adamw"]
        ids = [item for group in source["param_groups"] for item in group["params"]]
        if len(ids) != len(named) or len(source["param_groups"]) != 1:
            raise ValueError("AdamW control state differs from the frozen parameter ordering")
        state_by_name = {name: source["state"][identifier] for (name, _), identifier in zip(named, ids)
                         if identifier in source["state"]}
        muon_params = {id(parameter) for group in self.muon.param_groups for parameter in group["params"]}
        reset = []
        for name, parameter in named:
            if id(parameter) in muon_params:
                self.adamw.state.pop(parameter, None)
                reset.append(name)
            elif name in state_by_name:
                self.adamw.state[parameter] = state_by_name[name]
        for group in self.adamw.param_groups:
            group["lr"] = float(group.get("base_lr", group["lr"]))
        for group in self.muon.param_groups:
            group["lr_relative"] = float(group.get("base_lr_relative", group["lr_relative"]))
            group["reference_lr"] = float(group.get("base_reference_lr", group["reference_lr"]))
        return {"reset_muon_parameters": reset, "retained_adamw_state_count": len(self.adamw.state)}


def build_optimizer(
    model: nn.Module,
    *,
    kind: str = "adamw",
    lr: float,
    betas: tuple[float, float] = (0.9, 0.99),
    weight_decay: float = 1e-4,
    muon_relative_lr: float | None = None,
    muon_layer_relative_lrs: dict[str, float] | None = None,
    muon_momentum: float = 0.95,
    muon_ns_steps: int = 5,
    muon_weight_decay: float = 0.0,
    parameter_group_multipliers: dict[str, float] | None = None,
    muon_mode: str = "relative_rms",
    zero_decay_tokens: tuple[str, ...] = (),
    muon_weight_decay_mode: str = "none",
    muon_control_lr: float | None = None,
) -> OptimizerBundle:
    """Shared E/P optimizer API; AdamW remains the default and Muon is explicit opt-in."""
    if lr <= 0 or weight_decay < 0 or not math.isfinite(lr) or not math.isfinite(weight_decay):
        raise ValueError("AdamW lr must be positive and weight decay nonnegative")
    if muon_weight_decay_mode not in {"none", "adamw_matched"}:
        raise ValueError("Muon decay mode must be none or adamw_matched")
    if muon_weight_decay_mode == "adamw_matched" and muon_weight_decay not in {0, weight_decay}:
        raise ValueError("Muon AdamW-matched decay must equal AdamW weight_decay")
    named = list(model.named_parameters())
    def decayed(param_name: str) -> bool:
        return not any(token in param_name.lower() for token in zero_decay_tokens)
    if kind == "adamw":
        parameters = model.parameters()
        group_by_id = {id(param): name for name, param in named}
        if parameter_group_multipliers is not None:
            if set(parameter_group_multipliers) != {"condition", "body", "io_norm"}:
                raise ValueError("parameter-group multipliers must declare condition/body/io_norm")
            if any(not math.isfinite(float(value)) or float(value) <= 0 for value in parameter_group_multipliers.values()):
                raise ValueError("parameter-group multipliers must be positive and finite")
            parameters = [{"params": params, "lr": lr * parameter_group_multipliers[name],
                           "base_lr": lr * parameter_group_multipliers[name], "name": name}
                          for name, params in named_trainable_parameter_groups(model).items() if params]
        if zero_decay_tokens:
            parameters = []
            group_members = (named_trainable_parameter_groups(model) if parameter_group_multipliers is not None
                             else {"all": [param for param in model.parameters() if param.requires_grad]})
            for group_name, group_params in group_members.items():
                multiplier = (1.0 if parameter_group_multipliers is None
                              else float(parameter_group_multipliers[group_name]))
                for use_decay in (True, False):
                    selected = [param for param in group_params
                                if decayed(group_by_id[id(param)]) == use_decay]
                    if selected:
                        parameters.append({"params": selected, "lr": lr * multiplier,
                                           "base_lr": lr * multiplier,
                                           "weight_decay": weight_decay if use_decay else 0.0,
                                           "name": group_name, "decay_enabled": use_decay})
        optimizer = torch.optim.AdamW(parameters, lr=lr, betas=betas, weight_decay=weight_decay)
        for group in optimizer.param_groups:
            group.setdefault("base_lr", lr)
        return OptimizerBundle(optimizer)
    if kind != "muon_adamw":
        raise ValueError(f"unknown optimizer kind: {kind}")
    if muon_relative_lr is None:
        raise ValueError("muon_adamw requires calibrated muon_relative_lr")
    if muon_relative_lr <= 0 or not math.isfinite(muon_relative_lr):
        raise ValueError("muon_relative_lr must be finite and positive")
    muon_params, adam_params, muon_names = split_muon_and_adamw(model)
    if not muon_params or not adam_params:
        raise ValueError("Muon/AdamW split must contain at least one parameter in each optimizer")
    if parameter_group_multipliers is not None:
        if set(parameter_group_multipliers) != {"condition", "body", "io_norm"}:
            raise ValueError("parameter-group multipliers must declare condition/body/io_norm")
        if any(not math.isfinite(float(value)) or float(value) <= 0 for value in parameter_group_multipliers.values()):
            raise ValueError("parameter-group multipliers must be positive and finite")
        group_by_param = {id(param): name for name, params in named_trainable_parameter_groups(model).items()
                          for param in params}
        adam_groups = [{"params": [param for param in adam_params if group_by_param[id(param)] == name],
                        "lr": lr * parameter_group_multipliers[name],
                        "base_lr": lr * parameter_group_multipliers[name], "name": name}
                       for name in ("condition", "body", "io_norm")]
        adam_groups = [group for group in adam_groups if group["params"]]
    else:
        adam_groups = [param for param in adam_params if param.requires_grad]
    if zero_decay_tokens:
        # Split regularized and unregularized parameters explicitly while
        # preserving the selected group LR multipliers.
        multiplier_by_id = {}
        group_name_by_id = {}
        for group_name, params in named_trainable_parameter_groups(model).items():
            multiplier = 1.0 if parameter_group_multipliers is None else parameter_group_multipliers[group_name]
            for param in params:
                multiplier_by_id[id(param)] = multiplier
                group_name_by_id[id(param)] = group_name
        adam_groups = []
        adam_ids = {id(param) for param in adam_params}
        for use_decay in (True, False):
            for group_name in ("condition", "body", "io_norm"):
                params = [param for name, param in named
                          if id(param) in adam_ids
                          and group_name_by_id[id(param)] == group_name
                          and decayed(name) == use_decay]
                if params:
                    adam_groups.append({"params": params,
                                        "lr": lr * (1.0 if parameter_group_multipliers is None else parameter_group_multipliers[group_name]),
                                        "base_lr": lr * (1.0 if parameter_group_multipliers is None else parameter_group_multipliers[group_name]),
                                        "name": group_name, "weight_decay": weight_decay if use_decay else 0.0})
    adam = torch.optim.AdamW(adam_groups, lr=lr, betas=betas, weight_decay=weight_decay)
    if muon_layer_relative_lrs is not None:
        if set(muon_layer_relative_lrs) != set(muon_names):
            missing = sorted(set(muon_names) - set(muon_layer_relative_lrs))
            extra = sorted(set(muon_layer_relative_lrs) - set(muon_names))
            raise ValueError(f"Muon per-layer rates do not match whitelist (missing={missing}, extra={extra})")
        if any(not math.isfinite(float(value)) or float(value) <= 0
               for value in muon_layer_relative_lrs.values()):
            raise ValueError("Muon per-layer relative RMS rates must be finite and positive")
        if muon_mode != "relative_rms":
            raise ValueError("per-layer Muon calibration only supports relative_rms mode")
        muon_params = [{"params": muon_params,
                        "lr_relative_by_param": [float(muon_layer_relative_lrs[name]) for name in muon_names]}]
    if muon_control_lr is None:
        muon_control_lr = lr
    if muon_control_lr <= 0 or not math.isfinite(muon_control_lr):
        raise ValueError("Muon control LR must be finite and positive")
    muon = RelativeRMSMuon(muon_params, lr_relative=muon_relative_lr,
                           momentum=muon_momentum, ns_steps=muon_ns_steps,
                           weight_decay=(muon_weight_decay if muon_weight_decay_mode == "none" else weight_decay),
                           mode=muon_mode, reference_lr=muon_control_lr)
    for group in adam.param_groups:
        group["base_lr"] = lr
    for group in muon.param_groups:
        group.setdefault("base_lr_relative", group["lr_relative"])
        group["base_reference_lr"] = muon_control_lr
        if "lr_relative_by_param" in group:
            group["base_lr_relative_by_param"] = list(group["lr_relative_by_param"])
    return OptimizerBundle(adam, muon)


def calibrate_muon_relative_lr(
    model: nn.Module,
    *,
    batch_factory,
    backward_step,
    lr: float,
    betas: tuple[float, float] = (0.9, 0.99),
    weight_decay: float = 1e-4,
    burn_steps: int = 25,
    steps: int = 20,
    grad_clip_norm: float | None = 1.0,
    parameter_group_multipliers: dict[str, float] | None = None,
    reference_optimizer_state: dict | None = None,
) -> dict:
    """Run an isolated AdamW shadow trajectory and calibrate Muon eta from layer RMS motion.

    `batch_factory(stream_name)` must return a fresh iterator. `backward_step(shadow,
    optimizer, batch)` builds the recipe loss, calls backward, and applies the exact
    candidate global grad clipping, but leaves optimizer.step() to this helper.
    Model weights and caller RNG state are restored/left untouched.
    """
    import copy
    from src.train.core.checkpoint import capture_rng_state, restore_rng_state

    if steps <= 0 or burn_steps < 0:
        raise ValueError("calibration steps must be positive and burn_steps nonnegative")
    rng_state = capture_rng_state()
    shadow = copy.deepcopy(model)
    shadow.train()
    optimizer = build_optimizer(shadow, kind="adamw", lr=lr, betas=betas, weight_decay=weight_decay,
                                parameter_group_multipliers=parameter_group_multipliers)
    if reference_optimizer_state is not None:
        if isinstance(reference_optimizer_state, dict) and "state" in reference_optimizer_state:
            optimizer.adamw.load_state_dict(reference_optimizer_state)
        else:
            optimizer.load_state_dict(reference_optimizer_state)
    _, _, matrix_names = split_muon_and_adamw(shadow)
    names = set(matrix_names)
    initial = {name: param.detach().float().square().mean().sqrt().clamp_min(1e-3)
               for name, param in shadow.named_parameters() if name in names}
    if not initial:
        raise ValueError("Muon calibration requires a non-empty shared matrix subset")

    def _backward(model_copy, opt, batch):
        opt.zero_grad(set_to_none=True)
        loss = backward_step(model_copy, opt, batch)
        if not torch.isfinite(torch.as_tensor(loss)).all():
            raise FloatingPointError("non-finite Muon shadow objective")
        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model_copy.parameters(), grad_clip_norm, error_if_nonfinite=True)
        return loss

    try:
        if burn_steps:
            zero_lr_moments_burn_in(shadow, optimizer, batch_factory("burn"),
                                    lambda batch: _backward(shadow, optimizer, batch), steps=burn_steps)
        updates: dict[str, list[float]] = {name: [] for name in initial}
        iterator = iter(batch_factory("calibration"))
        for _ in range(steps):
            batch = next(iterator)
            _backward(shadow, optimizer, batch)
            before = {name: param.detach().float().clone() for name, param in shadow.named_parameters()
                      if name in updates}
            decay_factors = {id(param): float(group["lr"]) * float(group["weight_decay"])
                             for group in optimizer.param_groups for param in group["params"]
                             if param.grad is not None}
            optimizer.step()
            for name, param in shadow.named_parameters():
                if name not in updates:
                    continue
                # AdamW first shrinks W by (1-lr*wd); remove that contribution
                # so eta_ref describes gradient motion on exactly the Muon subset.
                delta_grad = param.detach().float() - before[name]
                delta_grad.add_(before[name], alpha=decay_factors.get(id(param), 0.0))
                relative = float(delta_grad.square().mean().sqrt()
                                 / initial[name].to(param.device))
                if not math.isfinite(relative):
                    raise FloatingPointError(f"non-finite Muon shadow update: {name}")
                updates[name].append(relative)
        layer_medians = {name: float(torch.tensor(values).median()) for name, values in updates.items() if values}
        # Subtracting decoupled decay at FP32 precision leaves tiny cancellation
        # residuals when a layer's true gradient motion is zero. Do not turn those
        # residuals into a positive calibrated learning rate.
        layer_medians = {name: value for name, value in layer_medians.items() if value > 1e-7}
        if not layer_medians:
            raise RuntimeError("Muon calibration produced no nonzero matrix gradient updates")
        eta_ref = float(torch.tensor(list(layer_medians.values())).median())
        if eta_ref <= 1e-7 or not math.isfinite(eta_ref):
            raise RuntimeError(f"invalid calibrated Muon eta_ref={eta_ref}")
        eta_by_step = []
        for relative_by_name in zip(*(updates[name] for name in updates)):
            numerator = sum(value * value * initial[name].item() ** 2 * shadow.get_parameter(name).numel()
                            for name, value in zip(updates, relative_by_name))
            denominator = sum(initial[name].item() ** 2 * shadow.get_parameter(name).numel() for name in updates)
            if denominator > 0:
                eta_by_step.append(math.sqrt(numerator / denominator))
        eta_global = float(torch.tensor(eta_by_step).median()) if eta_by_step else None
        if eta_global is None or eta_global <= 1e-7 or not math.isfinite(eta_global):
            raise RuntimeError("Muon calibration produced no positive global-RMS scale")
        return {"eta_ref": eta_ref, "eta_global": eta_global, "steps": steps, "burn_steps": burn_steps,
                "adamw_lr": lr, "adamw_betas": list(betas), "weight_decay": weight_decay,
                "decay_excluded": True, "matrix_parameter_names": sorted(names),
                "layer_update_rms_medians": layer_medians,
                "layer_count": len(layer_medians), "gradient_clip_norm": grad_clip_norm}
    finally:
        del shadow, optimizer
        restore_rng_state(rng_state)


class TailSWA:
    """Synchronized CPU FP32 mean of online parameters sampled over a declared tail window."""

    def __init__(self, start_after: int, stride: int = 10):
        if start_after < 0 or stride <= 0:
            raise ValueError("invalid TailSWA window")
        self.start_after = int(start_after)
        self.stride = int(stride)
        self.count = 0
        self.last_step = 0
        self.sums: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module, formal_step: int) -> bool:
        step = int(formal_step)
        if step <= self.start_after or step % self.stride or step <= self.last_step:
            return False
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            snapshot = param.detach().float().cpu()
            if name not in self.sums:
                self.sums[name] = snapshot.clone()
            else:
                self.sums[name].add_(snapshot)
        self.count += 1
        self.last_step = step
        return True

    def averaged_state(self, model: nn.Module) -> dict[str, torch.Tensor]:
        if not self.count:
            raise ValueError("TailSWA has no snapshots")
        result = clone_model_state(model)
        for name, summed in self.sums.items():
            result[name] = (summed / self.count).to(dtype=result[name].dtype)
        return result

    def state_dict(self) -> dict:
        return {"start_after": self.start_after, "stride": self.stride, "count": self.count,
                "last_step": self.last_step, "sums": {k: v.clone() for k, v in self.sums.items()}}

    def load_state_dict(self, state: dict) -> None:
        if int(state["start_after"]) != self.start_after or int(state["stride"]) != self.stride:
            raise ValueError("TailSWA contract changed across resume")
        self.count = int(state["count"])
        self.last_step = int(state["last_step"])
        self.sums = {k: v.float().cpu().clone() for k, v in state["sums"].items()}


@torch.no_grad()
def update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    if not 0 <= decay < 1:
        raise ValueError("EMA decay must be in [0,1)")
    ema_params = list(ema.parameters())
    model_params = list(model.parameters())
    if len(ema_params) != len(model_params):
        raise ValueError("EMA/model parameter structures differ")
    torch._foreach_lerp_(ema_params, [p.detach() for p in model_params], 1.0 - decay)


def set_lr_multiplier(optimizer, multiplier: float) -> None:
    """Apply a common warmup multiplier to AdamW lr and Muon relative lr."""
    if multiplier < 0 or not math.isfinite(multiplier):
        raise ValueError("LR multiplier must be finite and nonnegative")
    for group in optimizer.param_groups:
        if "lr" in group:
            group["lr"] = group.get("base_lr", group["lr"]) * multiplier
        if "lr_relative" in group:
            group["lr_relative"] = group.get("base_lr_relative", group["lr_relative"]) * multiplier
            group["reference_lr"] = group.get("base_reference_lr", group.get("reference_lr", 0.0)) * multiplier
        if "lr_relative_by_param" in group:
            group["lr_relative_by_param"] = [value * multiplier for value in
                                              group.get("base_lr_relative_by_param", group["lr_relative_by_param"])]


def named_trainable_parameter_groups(model: nn.Module) -> dict[str, list[nn.Parameter]]:
    """Partition every trainable parameter exactly once into condition/body/io_norm."""
    groups: dict[str, list[nn.Parameter]] = {"condition": [], "body": [], "io_norm": []}
    seen: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if any(token in lname for token in ("norm", "bias", "embed", "stem", "output", "out_conv", "in_conv")):
            target = "io_norm"
        elif any(token in lname for token in ("cond", "spade", "film", "style", "dino_proj", "q_proj", "q32")):
            target = "condition"
        else:
            target = "body"
        if id(param) in seen:
            raise AssertionError(f"duplicate trainable parameter: {name}")
        seen.add(id(param))
        groups[target].append(param)
    if len(seen) != sum(len(v) for v in groups.values()):
        raise AssertionError("parameter groups overlap")
    return groups


def split_muon_and_adamw(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter], list[str]]:
    """Whitelist hidden dense convolutions/linears; leave interfaces and modulation to AdamW."""
    muon, adam, muon_names = [], [], []
    modules = dict(model.named_modules())
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        parent_name = name.rsplit(".", 1)[0] if "." in name else ""
        parent = modules.get(parent_name)
        lname = name.lower()
        sensitive = ("in_conv", "out_conv", "stem", "embed", "cond", "dino_proj", "q_proj",
                     "spade", "film", "smod", "mod", "attn", "attention", "norm", "bias",
                     "route", "gate", "head", "output", ".out.")
        dense_conv = (isinstance(parent, nn.Conv2d) and param.ndim == 4 and parent.groups == 1
                      and parent.stride == (1, 1))
        dense_linear = isinstance(parent, nn.Linear) and param.ndim == 2
        safe_matrix = ((dense_conv or dense_linear) and not param.is_sparse
                       and not any(token in lname for token in sensitive))
        if safe_matrix:
            muon.append(param)
            muon_names.append(name)
        else:
            adam.append(param)
    if len({id(p) for p in muon + adam}) != len(muon) + len(adam):
        raise AssertionError("Muon/AdamW parameter groups overlap")
    if len(muon) + len(adam) != sum(p.requires_grad for p in model.parameters()):
        raise AssertionError("Muon/AdamW parameter split omits trainable parameters")
    return muon, adam, muon_names


def muon_parameter_manifest(model: nn.Module) -> dict:
    """Describe the explicit convolution whitelist and its AdamW complement."""
    muon_params, adam_params, muon_names = split_muon_and_adamw(model)
    name_by_id = {id(param): name for name, param in model.named_parameters()}
    parameters = dict(model.named_parameters())
    muon_rows = [{"name": name, "shape": list(parameters[name].shape),
                  "numel": parameters[name].numel(),
                  "reason": "hidden dense Conv2d/Linear weight; excludes input/output, conditioning, modulation and attention"}
                 for name in muon_names]
    adam_names = [name_by_id[id(param)] for param in adam_params]
    if len(muon_names) + len(adam_names) != sum(param.requires_grad for param in model.parameters()):
        raise AssertionError("Muon manifest does not cover every trainable parameter exactly once")
    return {
        "selection": "hidden ungrouped stride-1 Conv2d and dense Linear weights only",
        "muon": muon_rows,
        "adamw_parameter_names": adam_names,
        "muon_parameter_count": sum(row["numel"] for row in muon_rows),
        "adamw_parameter_count": sum(parameters[name].numel() for name in adam_names),
    }


def calibrate_muon_from_adamw_state(
    model: nn.Module,
    optimizer_state: dict,
    initial_state: dict[str, torch.Tensor],
    *,
    core: str,
    checkpoint_sha256: str,
    source_step: int,
    reference_lr: float,
    control_arm: str,
    init_sha256: str,
    reference_recipe: dict | None = None,
    reference_run_sha256: str | None = None,
    floor: float = 1e-3,
) -> dict:
    """Estimate Muon relative RMS LR from a completed AdamW checkpoint's moments.

    This is a deterministic endpoint calibration from the selected control's
    final moments. It does not replay training batches or alter the checkpoint.
    This calibrated helper is retained for explicit offline studies; R5's
    default comparison uses a documented, scale-normalized cold-start rate.
    """
    if (core not in {"P", "E"} or source_step <= 0 or floor <= 0 or reference_lr <= 0
            or control_arm != f"{core}00" or len(init_sha256) != 64):
        raise ValueError("Muon calibration requires core P/E, a positive source step, and RMS floor")
    state = optimizer_state.get("adamw", optimizer_state) if isinstance(optimizer_state, dict) else None
    if not isinstance(state, dict) or not isinstance(state.get("param_groups"), list):
        raise ValueError("reference checkpoint does not contain an AdamW state_dict")
    params_by_name = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    flattened_ids = [identifier for group in state["param_groups"] for identifier in group["params"]]
    if len(flattened_ids) != len(params_by_name):
        raise ValueError("AdamW state parameter order does not match the reference model")
    muon_params, _, muon_names = split_muon_and_adamw(model)
    del muon_params
    name_by_id = {id(param): name for name, param in params_by_name}
    id_by_name = {name: identifier for (name, _), identifier in zip(params_by_name, flattened_ids)}
    groups_by_id = {identifier: group for group in state["param_groups"] for identifier in group["params"]}
    moments = state["state"]
    eta_by_layer = {}
    layer_steps = {}
    for name in muon_names:
        identifier = id_by_name[name]
        moment = moments.get(identifier)
        if not moment or "exp_avg" not in moment or "exp_avg_sq" not in moment:
            continue
        group = groups_by_id[identifier]
        step = int(moment["step"].item() if torch.is_tensor(moment["step"]) else moment["step"])
        if step <= 0:
            continue
        beta1, beta2 = group["betas"]
        weight0 = initial_state[name].detach().float()
        weight_rms = float(weight0.square().mean().sqrt())
        direction = moment["exp_avg"].float() / (1.0 - float(beta1) ** step)
        variance = moment["exp_avg_sq"].float() / (1.0 - float(beta2) ** step)
        direction = direction / (variance.sqrt() + float(group.get("eps", 1e-8)))
        endpoint_lr = float(group.get("lr", reference_lr))
        if not math.isfinite(endpoint_lr) or endpoint_lr <= 0:
            raise ValueError(f"AdamW reference has an invalid endpoint LR for {name}")
        update_rms = float(direction.square().mean().sqrt()) * endpoint_lr
        eta = update_rms / max(weight_rms, floor)
        if math.isfinite(eta) and eta > 0:
            eta_by_layer[name] = eta
            layer_steps[name] = step
    if not eta_by_layer:
        raise ValueError("AdamW reference has no calibrated Muon matrix moments")
    missing_layers = sorted(set(muon_names) - set(eta_by_layer))
    if missing_layers:
        raise ValueError(f"AdamW reference lacks moments for Muon matrix parameters: {missing_layers}")
    ordered = sorted(eta_by_layer)
    eta_ref = float(torch.tensor([eta_by_layer[name] for name in ordered]).median())
    numerator = 0.0
    denominator = 0.0
    for name in ordered:
        weight_rms = max(float(initial_state[name].detach().float().square().mean().sqrt()), floor)
        count = dict(model.named_parameters())[name].numel()
        numerator += (eta_by_layer[name] * weight_rms) ** 2 * count
        denominator += weight_rms ** 2 * count
    eta_global = math.sqrt(numerator / max(denominator, 1.0))
    artifact = {
        "kind": "adamw_endpoint_moment_rms",
        "core": core,
        "control_arm": control_arm,
        "reference_step": int(source_step),
        "reference_checkpoint_sha256": checkpoint_sha256,
        "reference_run_sha256": reference_run_sha256,
        "init_sha256": init_sha256,
        "reference_lr": float(reference_lr),
        "reference_endpoint_lrs": sorted({float(groups_by_id[id_by_name[name]].get("lr", reference_lr))
                                           for name in eta_by_layer}),
        "reference_recipe": reference_recipe,
        "relative_rms_floor": floor,
        "eta_ref": eta_ref,
        "eta_global": eta_global,
        "layer_update_relative_rms": eta_by_layer,
        "layer_adamw_steps": layer_steps,
        "layer_count": len(eta_by_layer),
        "parameter_names": sorted(name_by_id[id(param)] for param in model.parameters()
                                   if param.requires_grad),
        "parameter_shapes": {name: list(param.shape) for name, param in params_by_name},
        "selection": "hidden ungrouped stride-1 Conv2d and dense Linear weights only",
    }
    return artifact


def resolve_muon_layer_rates(calibration: dict, model: nn.Module, *, core: str,
                             control_arm: str, init_sha256: str, reference_lr: float,
                             candidate_recipe: dict | None = None,
                             scale: float = 1.0) -> dict[str, float]:
    """Validate an AdamW control artifact and scale its per-layer RMS targets."""
    if calibration.get("kind") not in {"adamw_endpoint_moment_rms", "cold_start_rms_v1"} or calibration.get("core") != core:
        raise ValueError("Muon calibration schema/core mismatch")
    if calibration.get("control_arm") != control_arm:
        raise ValueError("Muon calibration must use the fixed same-core AdamW control")
    if calibration.get("init_sha256") != init_sha256:
        raise ValueError("Muon calibration and candidate do not share the same random step0")
    if calibration.get("kind") == "cold_start_rms_v1":
        return _resolve_cold_start_muon_rates(
            calibration, model, core=core, control_arm=control_arm,
            init_sha256=init_sha256, candidate_recipe=candidate_recipe, scale=scale)
    if not math.isclose(float(calibration.get("reference_lr", -1)), reference_lr, rel_tol=1e-10):
        raise ValueError("Muon calibration reference LR does not match the control recipe")
    reference_recipe = calibration.get("reference_recipe")
    if candidate_recipe is not None:
        if not isinstance(reference_recipe, dict):
            raise ValueError("Muon calibration is missing its AdamW control recipe")
        def comparable(recipe):
            return {key: value for key, value in recipe.items()
                    if key != "provenance" and key != "optimizer" and not key.startswith("muon_")}
        if comparable(reference_recipe) != comparable(candidate_recipe):
            raise ValueError("Muon candidate recipe differs from its AdamW control outside optimizer fields")
    if int(calibration.get("reference_step", 0)) <= 0 or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Muon calibration requires positive reference step and scale")
    expected_names = set(split_muon_and_adamw(model)[2])
    rates = calibration.get("layer_update_relative_rms")
    shapes = calibration.get("parameter_shapes")
    if not isinstance(rates, dict) or set(rates) != expected_names:
        missing = sorted(expected_names - set(rates or {}))
        extra = sorted(set(rates or {}) - expected_names)
        raise ValueError(f"Muon layer calibration coverage mismatch (missing={missing}, extra={extra})")
    actual_shapes = {name: list(param.shape) for name, param in model.named_parameters() if param.requires_grad}
    recorded_shapes = calibration.get("parameter_shapes")
    if not isinstance(recorded_shapes, dict) or any(recorded_shapes.get(name) != actual_shapes.get(name)
                                                      for name in expected_names):
        raise ValueError("Muon layer calibration shape manifest mismatch")
    values = {name: float(value) * scale for name, value in rates.items()}
    if any(not math.isfinite(value) or value <= 0 for value in values.values()):
        raise ValueError("Muon layer calibration contains invalid update rates")
    return values


def validate_calibration_artifact(calibration: dict, *, artifact_sha256: str,
                                  reference_recipe: dict, reference_run_sha256: str) -> None:
    """Bind a calibration artifact to the exact completed AdamW control run."""
    if not isinstance(calibration, dict) or calibration.get("kind") != "adamw_endpoint_moment_rms":
        raise ValueError("unsupported Muon calibration artifact")
    if calibration.get("artifact_sha256") != artifact_sha256:
        raise ValueError("Muon calibration byte hash does not match its declaration")
    if calibration.get("reference_run_sha256") != reference_run_sha256:
        raise ValueError("Muon calibration belongs to a different control run")
    if calibration.get("reference_recipe") != reference_recipe:
        raise ValueError("Muon calibration control recipe does not match the completed arm")
    checkpoint_sha = calibration.get("reference_checkpoint_sha256")
    if not isinstance(checkpoint_sha, str) or len(checkpoint_sha) != 64:
        raise ValueError("Muon calibration lacks the AdamW checkpoint SHA256")


def make_cold_start_muon_calibration(model: nn.Module, *, core: str, control_arm: str,
                                     init_sha256: str, control_recipe: dict) -> dict:
    """Build the explicit RMS-scaled cold-start rate contract from the scratch weights."""
    allowed_controls = {"P": {"P00", "P01"}, "E": {"E00"}}
    if core not in allowed_controls or control_arm not in allowed_controls[core] or len(init_sha256) != 64:
        raise ValueError("cold-start Muon requires its same-core control and shared step0 hash")
    parameters = dict(model.named_parameters())
    selected = split_muon_and_adamw(model)[2]
    if not selected:
        raise ValueError("cold-start Muon whitelist is empty")
    per_layer = {}
    for name in selected:
        rows = int(parameters[name].shape[0])
        cols = parameters[name].numel() // max(1, rows)
        # The NS partial-isometry RMS is O(1/sqrt(max(rows, cols)); this
        # normalizes scale before the one scalar, pre-registered rate sweep.
        per_layer[name] = 1.0 / math.sqrt(max(rows, cols))
    return {"kind": "cold_start_rms_v1", "core": core, "control_arm": control_arm,
            "init_sha256": init_sha256, "reference_recipe": dict(control_recipe),
            "parameter_shapes": {name: list(parameters[name].shape) for name in parameters
                                 if parameters[name].requires_grad},
            "layer_update_relative_rms": per_layer, "layer_count": len(per_layer),
            "selection": "hidden ungrouped stride-1 Conv2d and dense Linear weights only",
            "scale_rule": "eta_l=1/sqrt(max(out_features, flattened_in_features))",
            "lr_sweep": [0.5, 1.0, 2.0]}


def _resolve_cold_start_muon_rates(calibration: dict, model: nn.Module, *, core: str,
                                   control_arm: str, init_sha256: str,
                                   candidate_recipe: dict | None, scale: float) -> dict[str, float]:
    if calibration.get("control_arm") != control_arm or calibration.get("init_sha256") != init_sha256:
        raise ValueError("Muon candidate and declared control must share the same random step0")
    if candidate_recipe is None or _muon_control_recipe(calibration.get("reference_recipe", {})) != _muon_control_recipe(candidate_recipe):
        raise ValueError("cold-start Muon requires the exact same-core AdamW control recipe")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Muon scale must be finite and positive")
    parameters = {name: param for name, param in model.named_parameters() if param.requires_grad}
    expected = set(split_muon_and_adamw(model)[2])
    rates = calibration.get("layer_update_relative_rms")
    shapes = calibration.get("parameter_shapes")
    if not isinstance(rates, dict) or set(rates) != expected:
        raise ValueError("cold-start Muon parameter whitelist differs from its manifest")
    if not isinstance(shapes, dict) or any(shapes.get(name) != list(parameters[name].shape)
                                            for name in expected):
        raise ValueError("cold-start Muon shape manifest does not match the candidate")
    result = {name: float(value) for name, value in rates.items()}
    if any(not math.isfinite(value) or value <= 0 for value in result.values()):
        raise ValueError("cold-start Muon rates must be finite and positive")
    return result


def _muon_control_recipe(recipe: dict) -> dict:
    return {key: value for key, value in recipe.items()
            if key not in {"optimizer", "muon_control_lr", "muon_control_arm", "muon_scale",
                           "muon_weight_decay_mode", "muon_momentum", "muon_ns_steps",
                           "muon_mode", "muon_weight_decay", "muon_calibration_path"}}


def build_r5_muon_optimizer(model: nn.Module, *, core: str, control_arm: str,
                            init_sha256: str, control_lr: float,
                            candidate_recipe: dict, scale: float,
                            betas: tuple[float, float], weight_decay: float,
                            momentum: float = 0.95, ns_steps: int = 5,
                            weight_decay_mode: str = "adamw_matched") -> tuple[OptimizerBundle, dict]:
    """Build a hash-bound, RMS-normalized cold-start Muon + AdamW optimizer pair."""
    if candidate_recipe.get("optimizer") != "muon_adamw":
        raise ValueError("R5 Muon candidate recipe must declare optimizer=muon_adamw")
    control_recipe = {**_muon_control_recipe(candidate_recipe), "optimizer": "adamw"}
    calibration = make_cold_start_muon_calibration(
        model, core=core, control_arm=control_arm, init_sha256=init_sha256,
        control_recipe=control_recipe)
    calibration["control_lr"] = float(control_lr)
    calibration["scale"] = float(scale)
    calibration["momentum"] = float(momentum)
    calibration["ns_steps"] = int(ns_steps)
    calibration["weight_decay_mode"] = weight_decay_mode
    rates = {name: float(value) * scale for name, value in calibration["layer_update_relative_rms"].items()}
    calibration["candidate_layer_update_relative_rms"] = rates
    optimizer = build_optimizer(
        model, kind="muon_adamw", lr=control_lr, betas=betas, weight_decay=weight_decay,
        muon_relative_lr=min(rates.values()), muon_layer_relative_lrs=rates,
        muon_momentum=momentum, muon_ns_steps=ns_steps,
        muon_weight_decay_mode=weight_decay_mode, muon_control_lr=control_lr)
    calibration["parameter_groups"] = muon_parameter_manifest(model)
    return optimizer, calibration


def optimizer_group_manifest(model: nn.Module) -> list[dict]:
    """Return deterministic names/shapes/counts for resolved update groups."""
    groups = named_trainable_parameter_groups(model)
    result = []
    for name, params in groups.items():
        names = {id(param): param_name for param_name, param in model.named_parameters()}
        members = [param_name for param in names.values()
                   if any(id(param) == id(item) for item in params)]
        result.append({"name": name, "parameter_names": members,
                       "shapes": {parameter_name: list(dict(model.named_parameters())[parameter_name].shape)
                                  for parameter_name in members},
                       "parameter_count": sum(param.numel() for param in params),
                       "tensor_count": len(params)})
    return result
