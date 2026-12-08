import torch

from src.train.core.e_core import MODE_PATTERN_2TIER, _sample_r6_duel_batch

device = "cuda"
same_ids = torch.arange(800, device=device)
cross_ids = torch.arange(800, 4000, device=device)
generator = torch.Generator(device=device).manual_seed(42)
mode_pattern = MODE_PATTERN_2TIER.to(device)

with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                        torch.profiler.ProfilerActivity.CUDA]) as profiler:
    for step in range(8, 18):
        _sample_r6_duel_batch({}, same_ids, cross_ids, step, 96, 4, generator,
                              mode_pattern)
        profiler.step()
torch.cuda.synchronize()
profiler.export_chrome_trace("/tmp/r6_sampler_trace.json")
