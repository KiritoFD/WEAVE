"""Explicit inference interventions; production weights remain immutable."""
from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn
import torch.nn.functional as F

from src.train.core.support.analytic import reconstruct_analytic_draft


def analytic_draft(z: torch.Tensor, tid: torch.Tensor, priors: dict, mode: str) -> torch.Tensor:
    if mode != "full_luma":
        return reconstruct_analytic_draft(z, tid, priors, mode=mode)
    z_chroma = reconstruct_analytic_draft(z, tid, priors, mode="A2")
    py, uy = priors["P_Y"], priors["u_y"]
    luma = torch.einsum("ij,bjhw->bihw", py, z.float())
    scalar = torch.einsum("c,bchw->bhw", uy, luma).unsqueeze(1)
    mean = scalar.mean((2, 3), keepdim=True)
    std = scalar.std((2, 3), keepdim=True, unbiased=False).clamp_min(1e-4)
    aligned = ((scalar - mean) / std * priors["std_low_1d"][tid] + priors["mu_low_1d"][tid])
    # Keep the A3 target moments, but apply the gain to all luminance frequencies.
    return z_chroma - luma + aligned * uy.view(1, 4, 1, 1)


def choose_prototype(g16: torch.Tensor, tid: torch.Tensor, bank: dict, random_k: torch.Tensor,
                     routing: str, mask: str) -> tuple[torch.Tensor, torch.Tensor]:
    scene = F.normalize(F.avg_pool2d(g16.float(), 4).flatten(1), dim=-1)
    similarities = torch.einsum("bd,bkd->bk", scene, bank["sub_scene"][tid])
    indices = similarities.argmax(1)
    if routing == "anti":
        indices = similarities.argmin(1)
    elif routing == "random":
        indices = random_k
    elif routing not in {"matched", "mean"}:
        raise ValueError(f"unknown routing: {routing}")
    values = (bank["sub_raw417"][tid].mean(1) if routing == "mean"
              else bank["sub_raw417"][tid, indices]).clone()
    if mask.startswith("k"):
        if int(mask[1:]) != bank["k_sub"]:
            raise ValueError(f"routing arm expected K={mask[1:]}, bank contains K={bank['k_sub']}")
    elif mask == "no_oklab":
        values[:, :27] = 0
    elif mask == "no_haar":
        values[:, 27:33] = 0
    elif mask == "no_cnx":
        values[:, 33:] = 0
    elif mask == "only_cnx":
        values[:, :33] = 0
    elif mask != "none":
        raise ValueError(f"unknown style mask: {mask}")
    return values, indices


def mean_prototype(g16: torch.Tensor, tid: torch.Tensor, bank: dict, mask: str) -> torch.Tensor:
    del g16
    values = bank["sub_raw417"][tid].mean(1)
    if mask == "no_oklab":
        values[:, :27] = 0
    elif mask == "no_haar":
        values[:, 27:33] = 0
    elif mask == "no_cnx":
        values[:, 33:] = 0
    elif mask == "only_cnx":
        values[:, :33] = 0
    return values


def build_k_banks(norm_417: torch.Tensor, cnx_gray_train: torch.Tensor,
                  core_indices: list[torch.Tensor], k_values: tuple[int, ...],
                  *, seed: int, iters: int = 35) -> dict[int, dict]:
    """Fit K variants in the deployed 417D style space on the frozen K8 style core."""
    from exp.v20.submode_patchswd import _kmeans_unit

    if norm_417.ndim != 2 or cnx_gray_train.ndim != 4 or len(norm_417) != len(cnx_gray_train):
        raise ValueError("K-bank assets must be aligned training descriptors and CNX layouts")
    scene = F.normalize(F.avg_pool2d(cnx_gray_train.float(), 4).flatten(1), dim=-1)
    banks = {}
    for k in k_values:
        raw_centers = torch.zeros(5, k, norm_417.shape[1])
        scene_centers = torch.zeros(5, k, scene.shape[1])
        for style, core in enumerate(core_indices):
            indices = core.long().cpu()
            features = norm_417[indices].float()
            _, labels = _kmeans_unit(F.normalize(features, dim=-1), k=k, iters=iters,
                                     seed=seed + style)
            for cluster in range(k):
                members = (labels == cluster).nonzero(as_tuple=True)[0]
                if not len(members):
                    members = torch.arange(len(indices))
                selected = indices[members]
                raw_centers[style, cluster] = norm_417[selected].float().mean(0)
                scene_centers[style, cluster] = F.normalize(scene[selected].mean(0), dim=-1)
        banks[k] = {"sub_raw417": raw_centers, "sub_scene": scene_centers, "k_sub": k}
    return banks


@contextmanager
def e_intervention(pipe, variant: str):
    model = pipe.fast_ecore.ecore
    saved = model.source_gate_mode, model.chroma_scale, model.noise_scale, model.spatial_route
    compiled_call = pipe._get_callable
    if variant == "gate_locked":
        model.source_gate_mode = "locked"
    elif variant == "gate_off":
        model.source_gate_mode = "off"
    elif variant == "no_chroma":
        model.chroma_scale = 0.0
    elif variant == "no_noise":
        model.noise_scale = 0.0
    elif variant == "no_route":
        model.spatial_route = False
    elif variant != "full":
        raise ValueError(f"unknown E intervention: {variant}")
    pipe._get_callable = lambda name, batch, module: (
        module if name == "ecore" else compiled_call(name, batch, module))
    try:
        yield
    finally:
        (model.source_gate_mode, model.chroma_scale, model.noise_scale,
         model.spatial_route) = saved
        pipe._get_callable = compiled_call
