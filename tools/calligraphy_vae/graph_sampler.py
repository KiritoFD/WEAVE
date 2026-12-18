"""CUDA-Graph Heun sampler for the deployed S4 calligraphy service.

Captures the entire fixed-step Heun sampling loop (including CFG's two
UNet forwards per step) into one CUDA graph. Eliminates ~40 Python/kernel
launch boundaries per character.  Numerically identical to FlowMatching's
ddim_sample_loop (same schedule, same TIME_SCALE, same Heun update).

Usage in pred50k.render_char:
    from tools.calligraphy_vae.graph_sampler import graph_sample
    z = graph_sample(model.forward_with_cfg, z, g, y_script, y_callig,
                     cfg_scale, steps, sampler)
Only used for sampler='heun', sde_gamma=0, batch=1. Other cases fall back.
"""
from __future__ import annotations

import torch

TIME_SCALE = 1000.0  # must match src.loss.flow_matching.TIME_SCALE


class GraphSampler:
    def __init__(self, steps: int, cfg_scale: float, device: str = "cuda"):
        self.steps = int(steps)
        self.cfg_scale = float(cfg_scale)
        self.device = device
        self.graph = None
        self.static = None
        self.ts = None

    def _schedule(self) -> torch.Tensor:
        s = torch.linspace(1.0, 0.0, self.steps + 1, device=self.device, dtype=torch.float32)
        return s  # shift=1 in the deployed service

    def capture(self, forward, x_T, g, y_script, y_callig):
        B = x_T.shape[0]
        if B != 1:
            raise ValueError("GraphSampler only supports batch=1")
        self.ts = self._schedule()
        static = {
            "x": x_T.clone(),
            "g": g.clone(),
            "y_script": y_script.clone(),
            "y_callig": y_callig.clone(),
        }
        self.static = static

        def run():
            x = static["x"]
            gs = static["g"]
            ys = static["y_script"]
            yc = static["y_callig"]
            for i in range(self.steps):
                dt = self.ts[i + 1] - self.ts[i]
                t0 = self.ts[i].expand(B) * TIME_SCALE
                t1 = self.ts[i + 1].expand(B) * TIME_SCALE
                v1 = forward(x, t0, y_callig=yc, g=gs, y_script=ys,
                             cfg_scale=self.cfg_scale)
                x_euler = x + dt * v1
                v2 = forward(x_euler, t1, y_callig=yc, g=gs, y_script=ys,
                             cfg_scale=self.cfg_scale)
                x.copy_(x + 0.5 * dt * (v1 + v2))
            return x

        # warmup on a side stream, then capture
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(2):
                    run()
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = run()
        self.graph = graph
        self.out = out
        return self

    @torch.inference_mode()
    def sample(self, x_T, g, y_script, y_callig):
        self.static["x"].copy_(x_T)
        self.static["g"].copy_(g)
        self.static["y_script"].copy_(y_script)
        self.static["y_callig"].copy_(y_callig)
        self.graph.replay()
        return self.out


_CACHE: dict[tuple, GraphSampler] = {}


def graph_sample(forward, x_T, g, y_script, y_callig, cfg_scale: float,
                 steps: int, sampler: str) -> torch.Tensor | None:
    """Return graph-sampled latent, or None when the case is unsupported."""
    if sampler != "heun" or x_T.shape[0] != 1 or x_T.device.type != "cuda":
        return None
    # Bound methods are ephemeral: id(model.forward_with_cfg) changes on every
    # attribute access, which would force a fresh capture (and OOM) each call.
    # Key on the underlying module so one graph is reused for all requests.
    owner = getattr(forward, "__self__", None)
    key = (id(owner) if owner is not None else id(forward), int(steps), float(cfg_scale))
    gs = _CACHE.get(key)
    if gs is None:
        try:
            gs = GraphSampler(steps, cfg_scale, x_T.device).capture(
                forward, x_T, g, y_script, y_callig)
        except torch.cuda.OutOfMemoryError:
            return None  # fall back to eager sampling under memory pressure
        _CACHE[key] = gs
    return gs.sample(x_T, g, y_script, y_callig)
