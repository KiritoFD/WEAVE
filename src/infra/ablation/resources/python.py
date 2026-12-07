"""Run frozen ablation commands with a CUDA allocation budget for each worker."""
import json
import os
from pathlib import Path
import runpy
import sys


arguments = sys.argv[1:]
if arguments[0] == "-u":
    arguments = arguments[1:]
target = arguments[1] if arguments[0] == "-m" else arguments[0]
sys.path.insert(0, str(Path.cwd()))
sys.executable = os.environ["WEAVE_GPU_PYTHON"]
if target == "train.py" and "--check" not in arguments:
    import torch

    reserve = int(os.environ["WEAVE_GPU_RESERVE_MIB"]) * 2**20
    assert reserve >= 4096 * 2**20
    free, total = torch.cuda.mem_get_info(0)
    budget = free - reserve - 512 * 2**20
    assert budget > 0, (free, reserve)
    torch.cuda.set_per_process_memory_fraction(budget / total, 0)
    print(json.dumps({"event": "CUDA_RESERVE_BUDGET", "reserve_mib": reserve // 2**20,
                      "free_before_mib": free // 2**20, "allocator_cap_mib": budget // 2**20,
                      "context_margin_mib": 512, "target": target}), flush=True)
if arguments[0] == "-m":
    sys.argv = arguments[1:]
    runpy.run_module(target, run_name="__main__", alter_sys=True)
else:
    assert Path(target).is_file(), target
    sys.argv = arguments
    runpy.run_path(target, run_name="__main__")
