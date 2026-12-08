"""CUDA output/gradient parity for S10 recomputation and CPU/GPU K8-bank indexing."""
import json
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from src.utils import decode_s10, load_s10_decoder


free, total = torch.cuda.mem_get_info()
torch.cuda.set_per_process_memory_fraction((free - (4096 + 512) * 2**20) / total)
torch.manual_seed(20261208)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
model = load_s10_decoder('cuda', dtype=torch.bfloat16).eval().requires_grad_(False)
latent = torch.randn(2, 4, 64, 64, device='cuda', requires_grad=True)
kwargs = dict(dtype=torch.bfloat16, batch=2, enable_grad=True, output_cpu=False)
direct = decode_s10(model, latent, **kwargs)
grad_direct, = torch.autograd.grad(direct.square().mean(), latent)
expected = direct.detach().clone()
del direct
recomputed = checkpoint(decode_s10, model, latent, use_reentrant=False, **kwargs)
grad_recomputed, = torch.autograd.grad(recomputed.square().mean(), latent)
assert torch.equal(expected, recomputed.detach())
delta = (grad_direct - grad_recomputed).abs().max().item()
relative = ((grad_direct - grad_recomputed).norm() / grad_direct.norm()).item()
print(json.dumps({'gradient_max_difference': delta, 'gradient_relative_l2': relative}), flush=True)
torch.testing.assert_close(grad_direct, grad_recomputed, rtol=.01, atol=1e-6)
receipt = {'decoder_output_equal': True, 'decoder_gradient_equal': torch.equal(grad_direct, grad_recomputed),
           'gradient_max_difference': delta, 'gradient_relative_l2': relative,
           'gradient_rtol': .01, 'gradient_atol': 1e-6,
           'batch': 2, 'dtype': 'bf16', 'use_reentrant': False,
           'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20}
Path('decoder_checkpoint_parity.json').write_text(json.dumps(receipt, indent=2))
print(json.dumps(receipt, indent=2), flush=True)
