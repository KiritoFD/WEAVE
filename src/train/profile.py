"""Optional fixed-step CUDA profiler for R6 training evidence."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch


class R6ProfileWindow:
    def __init__(self, device: str):
        self.directory = Path(os.environ["R6_PROFILE_DIR"]) if os.environ.get("R6_PROFILE_DIR") else None
        self.start = int(os.environ.get("R6_PROFILE_START", "3"))
        self.count = int(os.environ.get("R6_PROFILE_STEPS", "10"))
        if self.directory is not None and not str(device).startswith("cuda"):
            raise ValueError("R6 profiling requires a CUDA device")
        if self.directory is not None and self.start <= 0:
            raise ValueError("R6_PROFILE_START must be a positive optimizer step")
        if self.directory is not None and self.count <= 0:
            raise ValueError("R6_PROFILE_STEPS must be positive")
        self.profiler = None
        self.active = False
        self.steps = 0
        self.step_events = []
        self.step_start = None
        self.window_start_us = None
        self.window_end_us = None

    def maybe_start(self, step: int) -> None:
        if self.directory is None or self.active or step != self.start:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        self.profiler = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False, profile_memory=False, with_stack=False,
        )
        self.profiler.__enter__()
        self.window_start_us = time.perf_counter_ns() / 1000
        self.step_start = torch.cuda.Event(enable_timing=True)
        self.step_start.record()
        self.active = True

    def step(self) -> None:
        if not self.active:
            return
        step_end = torch.cuda.Event(enable_timing=True)
        step_end.record()
        self.step_events.append((self.step_start, step_end))
        self.profiler.step()
        self.steps += 1
        if self.steps >= self.count:
            self.finish()
        else:
            self.step_start = torch.cuda.Event(enable_timing=True)
            self.step_start.record()

    def finish(self) -> None:
        if not self.active:
            return
        self.window_end_us = time.perf_counter_ns() / 1000
        profiler = self.profiler
        profiler.__exit__(None, None, None)
        trace_path = self.directory / "trace.json"
        profiler.export_chrome_trace(str(trace_path))
        events = json.loads(trace_path.read_text(encoding="utf-8"))["traceEvents"]
        in_window = lambda event: self.window_start_us <= event.get("ts", -1) <= self.window_end_us
        h2d = sum(int(event.get("args", {}).get("bytes", 0)) for event in events
                  if event.get("cat") == "gpu_memcpy" and "HtoD" in event.get("name", "") and in_window(event))
        d2h = sum(int(event.get("args", {}).get("bytes", 0)) for event in events
                  if event.get("cat") == "gpu_memcpy" and "DtoH" in event.get("name", "") and in_window(event))
        sync_names = ("cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaEventSynchronize")
        syncs = [event for event in events if event.get("cat") == "cuda_runtime"
                 and any(name in event.get("name", "") for name in sync_names)]
        in_window_syncs = sum(in_window(event) for event in syncs)
        step_ms = [start.elapsed_time(end) for start, end in self.step_events]
        summary = {"profile_steps": self.steps, "h2d_bytes": h2d, "d2h_bytes": d2h,
                   "cuda_sync_events_in_window": in_window_syncs,
                   "cuda_sync_events_total_in_trace": len(syncs),
                   "mean_cuda_event_ms": sum(step_ms) / len(step_ms),
                   "trace": str(trace_path)}
        (self.directory / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        self.profiler = None
        self.active = False
