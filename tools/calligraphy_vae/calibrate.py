"""Encoder-parameter gradient calibration utilities for CalliVAE.

Gradients are measured on encoder+quant_conv parameters (what the encoder
actually receives), using the mu-chain trick from the corrected WEAVE V2R
run: first obtain dL/dmu through the full graph, free it, then backpropagate
the mu-gradient through a fresh encoder-only forward.
"""
from __future__ import annotations

import math

import torch


def grad_norm(grads) -> float:
    return math.sqrt(sum(float((g.detach() ** 2).sum().item()) for g in grads))


def cosine_between(grads_a, grads_b) -> float:
    dot = sum(float((a.detach() * b.detach()).sum().item())
              for a, b in zip(grads_a, grads_b))
    na = grad_norm(grads_a)
    nb = grad_norm(grads_b)
    return dot / max(na * nb, 1e-12)


def median(values: list[float]) -> float:
    values = sorted(values)
    n = len(values)
    return values[n // 2] if n % 2 else 0.5 * (values[n // 2 - 1] + values[n // 2])


def clamp_lambda(raw: float, lo: float, hi: float) -> float:
    return float(min(max(raw, lo), hi))
