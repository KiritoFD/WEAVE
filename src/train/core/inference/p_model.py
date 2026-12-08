"""P-Core checkpoint loading and continuous style conditioning."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from exp.v29_biglittle.pcore_model import PCoreSLFUNet
from exp.v33_semantic_control.models import PCoreWithSemanticControl, SemanticControlAdapter


def retrieve_continuous_style_u(
    cnx_gray_src: torch.Tensor,
    tid: torch.Tensor,
    inst_cache: dict[str, Any],
    *,
    cond_key: str = "inst_417",
    top_m: int = 6,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Combine the nearest training style vectors for each source and target style."""
    device = cnx_gray_src.device
    scene = F.normalize(F.avg_pool2d(cnx_gray_src.float(), 4).flatten(1), dim=-1)
    bank = inst_cache[cond_key].to(device).float()
    scene_bank = inst_cache["inst_scene"].to(device).float()
    output = torch.empty(len(tid), bank.shape[1], device=device, dtype=torch.float32)
    for style in range(5):
        mask = tid == style
        if mask.any():
            indices = inst_cache["style_indices"][style].to(device)
            similarity = scene[mask] @ scene_bank[indices].T
            values, positions = similarity.topk(min(top_m, similarity.shape[1]), dim=1)
            weights = F.softmax(values / max(temperature, 1e-4), dim=1)
            output[mask] = (weights.unsqueeze(-1) * bank[indices[positions]]).sum(dim=1)
    return output


def load_pcore_from_v34_ckpt(ckpt_path: Path, device: str = "cuda") -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild a V34 checkpoint's model and load its EMA state."""
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = saved["cfg"]
    model = PCoreSLFUNet(base_dim=int(cfg["base_dim"]), u_dim=int(cfg["u_dim"]),
                         cond_dim=int(cfg["cond_dim"]), use_gamma=True, normalize_u=True,
                         y16_input=cfg.get("y16_input", True), q32_input=cfg.get("q32_input", True),
                         source32_adapter=cfg.get("source32_adapter", False),
                         source32_input=cfg.get("source32_input", True)).to(device)
    if cfg.get("use_adapter", False):
        width = int(cfg["base_dim"])
        adapter = SemanticControlAdapter(
            d_q16=int(cfg.get("d_q16", 32)), d_q32=int(cfg.get("d_q32", 32)),
            w32=int(cfg.get("ctrl_w32", 144)), w16=int(cfg.get("ctrl_w16", 256)),
            pcore_w32=width * 2, pcore_w16=width * 3, cond_dim=int(cfg["cond_dim"]),
        ).to(device)
        model = PCoreWithSemanticControl(model, adapter).to(device)
    model.load_state_dict(saved["ema"], strict=True)
    return model.eval().requires_grad_(False), cfg


def build_pcore_v34(*, base_dim: int, u_dim: int, cond_dim: int, use_adapter: bool,
                    d_q16: int = 32, d_q32: int = 32, ctrl_w32: int = 144,
                    ctrl_w16: int = 256, device: str = "cuda", y16_input: bool = True,
                    q32_input: bool = True, source32_adapter: bool = False,
                    source32_input: bool = True) -> tuple[nn.Module, dict[str, Any]]:
    if use_adapter and (not y16_input or not q32_input or source32_adapter):
        raise ValueError("C3 input arms cannot use the historical16+32 adapter")
    model = PCoreSLFUNet(base_dim=base_dim, u_dim=u_dim, cond_dim=cond_dim,
                         use_gamma=True, normalize_u=True, y16_input=y16_input, q32_input=q32_input,
                         source32_adapter=source32_adapter, source32_input=source32_input).to(device)
    core_params = model.n_params()
    control_params = (model.source32_adapter.weight.numel() + model.source32_adapter.bias.numel()
                      if source32_adapter else 0)
    core_params -= control_params
    if use_adapter:
        adapter = SemanticControlAdapter(d_q16=d_q16, d_q32=d_q32, w32=ctrl_w32, w16=ctrl_w16,
                                         pcore_w32=base_dim * 2, pcore_w16=base_dim * 3,
                                         cond_dim=cond_dim).to(device)
        control_params = adapter.n_params()
        model = PCoreWithSemanticControl(model, adapter).to(device)
    cfg = {"base_dim": base_dim, "u_dim": u_dim, "cond_dim": cond_dim,
                   "use_adapter": use_adapter, "d_q16": d_q16, "d_q32": d_q32,
                   "ctrl_w32": ctrl_w32, "ctrl_w16": ctrl_w16, "pcore_params": core_params,
                   "ctrl_params": control_params, "total_params": sum(p.numel() for p in model.parameters())}
    if not y16_input or not q32_input or source32_adapter:
        cfg.update(y16_input=y16_input, q32_input=q32_input,
                   source32_adapter=source32_adapter, source32_input=source32_input,
                   architecture_contract="p_projected_q32_y16_mask_pure32_v1")
    return model, cfg
