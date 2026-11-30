"""Selectively compiled CLEAVE runtime with an immutable research-code snapshot."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import importlib.util

ROOT = Path(os.environ.get("WEAVE_ROOT", Path(__file__).resolve().parents[1])).resolve()
_FROZEN_DEFAULT = ROOT / "frozen" if (ROOT / "frozen/exp/deploy_v35/pipeline.py").is_file() else ROOT / "runs/deploy_3060/frozen"
FROZEN = Path(os.environ.get("CLEAVE_FROZEN_ROOT", _FROZEN_DEFAULT)).resolve()
if not (FROZEN / "exp/deploy_v35/pipeline.py").is_file():
    raise RuntimeError(f"Missing frozen inference sources: {FROZEN}; run deploy.package --freeze")
os.environ.setdefault("WEAVE_ROOT", str(ROOT))
os.environ["PYTHONPATH"] = str(FROZEN) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "runs/deploy_3060/inductor"))
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
sys.path.insert(0, str(FROZEN))

# Place the frozen WEAVE snapshot before the mutable main checkout on all imports.
# This is needed for both model imports and RawPayload pickles in isolated referees.
for module_path in ("exp", "src", "tools"):
    if (FROZEN / module_path / "__init__.py").is_file():
        spec = importlib.util.spec_from_file_location(
            module_path, FROZEN / module_path / "__init__.py",
            submodule_search_locations=[str(FROZEN / module_path)],
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_path] = module
        spec.loader.exec_module(module)
    elif (FROZEN / module_path).is_dir():
        module = SimpleNamespace(__path__=[str(FROZEN / module_path)])
        module.__spec__ = importlib.machinery.ModuleSpec(module_path, loader=None, is_package=True)
        module.__spec__.submodule_search_locations = module.__path__
        sys.modules[module_path] = module

for package in ("exp", "src", "tools"):
    module = sys.modules.get(package)
    if module is not None and getattr(module, "__file__", None) is None:
        module.__path__ = [str(FROZEN / package)]
        module.__spec__ = importlib.machinery.ModuleSpec(package, loader=None, is_package=True)
        module.__spec__.submodule_search_locations = module.__path__

import torch
from exp.deploy_v35.pipeline import CleaveDeployPipeline


CONFIGS = {
    "baseline": {"name": "baseline", "compile_components": [], "channels_last_s10": True},
    "nchw": {"name": "nchw", "compile_components": [], "channels_last_s10": False},
    "compile_s10": {"name": "compile_s10", "compile_components": ["s10"], "channels_last_s10": True},
    "compile_ps": {"name": "compile_ps", "compile_components": ["pcore", "s10"], "channels_last_s10": True},
    "compile_all": {"name": "compile_all", "compile_components": ["a0", "cond", "ecore", "pcore", "s10"],
                    "channels_last_s10": True},
    "graphs": {"name": "graphs", "compile_components": [], "cuda_graph_components": ["a0", "ecore", "pcore", "s10"],
               "channels_last_s10": False},
}


class GraphCall:
    """One fixed-shape CUDA graph. Copy every input; return owned output storage."""

    def __init__(self, module):
        self.module = module
        self.graph = None

    def __call__(self, *args):
        if self.graph is None:
            self.inputs = tuple(x.clone() for x in args)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.module(*self.inputs)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.outputs = self.module(*self.inputs)
        for dst, value in zip(self.inputs, args):
            dst.copy_(value)
        self.graph.replay()
        if isinstance(self.outputs, tuple):
            return tuple(x.clone() for x in self.outputs)
        return self.outputs.clone()


class DeployPipeline(CleaveDeployPipeline):
    def _get_callable(self, name, bs, mod):
        if bs not in self.compile_batches:
            return mod
        key = (name, bs)
        if key in self._compiled:
            return self._compiled[key]
        if name in self.deploy_config.get("cuda_graph_components", []):
            fn = GraphCall(mod)
        elif name in self.deploy_config.get("compile_components", []):
            compiled = torch.compile(mod, mode="reduce-overhead", dynamic=False)
            def fn(*args):
                torch.compiler.cudagraph_mark_step_begin()
                out = compiled(*args)
                return tuple(x.clone() for x in out) if isinstance(out, tuple) else out.clone()
        else:
            return mod
        self._compiled[key] = fn
        return fn


def load_config(config):
    if isinstance(config, dict):
        return dict(config)
    if config in CONFIGS:
        return dict(CONFIGS[config])
    return json.loads(Path(config).read_text(encoding="utf-8"))


def make_pipeline(bundle, config="baseline", batch=4, load_pcore=True):
    config = load_config(config)
    if config.get("solver_startup", "midpoint") != "midpoint" or int(config.get("pcore_steps", 6)) != 6:
        raise ValueError("Deployment-only acceptance requires the fixed midpoint six-step solver")
    if int(config.get("pcore_cfg_branches", 4)) != 4:
        raise ValueError("Four-branch CFG is frozen for this quality-preserving optimization sweep")
    # Keep the accepted S3 mathematical path, precisions, four CFG branches and
    # midpoint + 6-step solver. Only implementation scheduling/layout changes.
    pipe = DeployPipeline(bundle_dir=Path(bundle), load_pcore=load_pcore, profile="optimized",
                          a0_dtype=torch.float16, pcore_dtype=torch.float16, ecore_dtype=torch.float16,
                          s10_dtype=torch.float16, use_host_grid=True, use_torch_opt=True,
                          use_newton_schulz_stiefel=True, ns_steps=10, cnx_fp16=True,
                          channels_last_s10=config["channels_last_s10"], compile_batches=(1, 4),
                          compile_mode="", pcore_steps=6, solver_startup="midpoint")
    pipe.deploy_config = config
    # This field also makes the canonical generator pad only the last batch.
    pipe.compile_mode = "selective" if (config.get("compile_components") or config.get("cuda_graph_components")) else ""
    return pipe
