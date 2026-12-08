"""Fixed-step, single-process runtime-option microbenchmarks on CUDA."""
from __future__ import annotations

import argparse
import copy
import json

import torch
import torch.nn as nn

from src.train.core.inference.p_model import build_pcore_v34
from src.train.core.training.p_step import run_pcore_train_step


def benchmark(steps: int, dtype: str, channels_last: bool, fused: bool, compile_mode: str,
              cuda_graph: bool, batch: int = 128, micro: int = 64) -> dict:
    device = "cuda:0"
    torch.manual_seed(20261202)
    model, cfg = build_pcore_v34(base_dim=208, u_dim=417, cond_dim=384, use_adapter=False, device=device)
    if channels_last:
        model.to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    if compile_mode == "model":
        model.forward = torch.compile(model.forward, dynamic=False)
    elif compile_mode == "regional":
        for group_name in ("enc64", "enc32", "dec32", "dec64"):
            group = getattr(model, group_name)
            for block in group:
                block.forward = torch.compile(block.forward, dynamic=False)
        model.mid1.forward = torch.compile(model.mid1.forward, dynamic=False)
        model.mid2.forward = torch.compile(model.mid2.forward, dynamic=False)
    elif compile_mode != "none":
        raise ValueError(f"unsupported benchmark compile mode: {compile_mode}")
    if cuda_graph and compile_mode != "none":
        raise ValueError("benchmark CUDA Graph and torch.compile as separate conditions")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=fused, capturable=cuda_graph)
    if micro <= 0 or batch % micro:
        raise ValueError("micro must divide effective batch")
    accumulation = batch // micro
    z = torch.randn(batch, 4, 64, 64, device=device)
    y = torch.randn(batch, 1, 16, 16, device=device)
    q = torch.randn(batch, 32, 16, 16, device=device)
    tid = torch.randint(5, (batch,), device=device)
    u = torch.randn(batch, 417, device=device)
    tau = torch.rand(batch, device=device)
    drop = torch.zeros(batch, dtype=torch.bool, device=device)
    scale = torch.ones(batch, device=device)
    if channels_last:
        z = z.contiguous(memory_format=torch.channels_last)
        y = y.contiguous(memory_format=torch.channels_last)
        q = q.contiguous(memory_format=torch.channels_last)
    target = torch.randn_like(z)
    y_clean = torch.ones(batch, dtype=torch.bool, device=device)
    luma = torch.full((4,), .25, device=device)
    luma_bias = torch.zeros((), device=device)
    seed_generator = torch.Generator(device=device).manual_seed(42)

    def update(step: int):
        return run_pcore_train_step(
            model=model, opt=optimizer, ema=ema, params_list=list(model.parameters()), swd_critic=None,
            w_luma=luma, b_luma=luma_bias,
            z1=z, zt=z, target_v=target, y16=y, y16_aug=y, y16_clean_m=y_clean, q16_aug=q,
            tid=tid, u_in=u, tau=tau, ds=drop, dc=drop, lscale=scale, gamma_b=scale,
            micro=micro, accum=accumulation, swd_micro=2, step=step, seed_base=42,
            r4_y16_full_batch=True, r4_active=True, disable_s10_swd=True, defer_metric_sync=True,
            compute_dtype=dtype, device=device,
        )

    if cuda_graph:
        warmup = torch.cuda.Stream(device=device)
        warmup.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(warmup):
            for step in range(1, 5):
                warm_metrics = update(step)
        torch.cuda.current_stream(device).wait_stream(warmup)
        torch.cuda.synchronize(device)
        warm_loss = float(warm_metrics[0] + warm_metrics[1])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            update(5)
    else:
        for step in range(1, 5):
            update(step)
        captured = None
    torch.cuda.synchronize(device)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    if cuda_graph:
        first_loss = warm_loss
        for _ in range(steps):
            graph.replay()
    else:
        first_loss = None
        for step in range(5, 5 + steps):
            metrics = update(step)
            if first_loss is None:
                first_loss = (metrics[0] + metrics[1]).detach().clone()
    end.record()
    end.synchronize()
    parameter_dtype = str(next(model.parameters()).dtype)
    first_loss = float(first_loss)
    state_dtypes = sorted({str(value.dtype) for state in optimizer.state.values()
                           for value in state.values() if torch.is_tensor(value)})
    return {"dtype": dtype, "channels_last": channels_last, "fused_adamw": fused,
            "compile_mode": compile_mode, "cuda_graph": cuda_graph,
            "steps": steps, "ms_per_update": start.elapsed_time(end) / steps,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
            "parameter_dtype": parameter_dtype, "optimizer_state_dtypes": state_dtypes,
            "first_loss": first_loss,
            "model_params": cfg["total_params"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--dtype", choices=("bf16", "fp32"))
    parser.add_argument("--channels-last", choices=("on", "off"))
    parser.add_argument("--fused-adamw", choices=("on", "off"))
    parser.add_argument("--compile-mode", choices=("none", "model", "regional"), default="none")
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--micro", type=int, default=64)
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()
    if args.steps <= 0:
        raise ValueError("steps must be positive")
    dtypes = (args.dtype,) if args.dtype else ("bf16", "fp32")
    channels_options = (args.channels_last == "on",) if args.channels_last else (False, True)
    fused_options = (args.fused_adamw == "on",) if args.fused_adamw else (False, True)
    for dtype in dtypes:
        for channels_last in channels_options:
            for fused in fused_options:
                torch.cuda.reset_peak_memory_stats()
                print(json.dumps(benchmark(args.steps, dtype, channels_last, fused, args.compile_mode,
                                           args.cuda_graph, args.batch, args.micro)), flush=True)


if __name__ == "__main__":
    main()
