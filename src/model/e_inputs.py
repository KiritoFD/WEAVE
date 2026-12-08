"""Shared E input contract for the matched flat and U-Net training arms."""
import torch
from exp.v19.fiber_duality import apply_latent_chroma_shift


def prepare_e_inputs(source, c64, tid, strength, priors, noise, *,
                     source_gate_mode, chroma_scale, noise_scale, dz_in=None):
    amount = strength[:, None, None, None]
    aligned = apply_latent_chroma_shift(source, tid, priors, alpha=1.0)
    z0 = source + chroma_scale * amount * (aligned - source)
    luma = torch.einsum("ij,bjhw->bihw", priors["P_Y"], source)
    gate = (1.0 - .80 * amount).clamp(0.0, 1.0)
    if source_gate_mode == "locked":
        gate = torch.ones_like(amount)
    elif source_gate_mode == "off":
        gate = torch.zeros_like(amount)
    elif source_gate_mode != "release":
        raise ValueError(f"unknown E source gate: {source_gate_mode}")
    eps = torch.zeros_like(source) if noise is None else noise
    inp = torch.cat((z0 if dz_in is None else z0 + dz_in, luma * gate,
                     c64 * gate, noise_scale * amount * eps), 1)
    return z0, inp.contiguous(memory_format=torch.channels_last)
