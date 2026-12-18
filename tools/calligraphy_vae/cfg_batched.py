"""CFG-batched denoiser wrapper: cond+uncond in one B2 forward.

Numerically identical to model.forward_with_cfg for the common case
(no brush / reference features), but halves the number of forward calls
when cfg_scale != 1.  cfg_scale == 1 is passed through unchanged.

Usage:
    denoise = CFGBatchedDenoiser(model)
    v = denoise(z, t, y_callig, g=g, y_script=y_script, cfg_scale=2.0)
"""
from __future__ import annotations

import torch


class CFGBatchedDenoiser(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, t, y_callig, *, g=None, y_script=None,
                cfg_scale=1.0, y_char=None, **kwargs):
        model = self.model
        if cfg_scale == 1 or getattr(model, "writer_mode", "") == "none":
            return model.forward_with_cfg(x, t, y_callig, y_char=y_char,
                                          g=g, y_script=y_script,
                                          cfg_scale=1.0, **kwargs)
        # Reject optional features whose batch semantics are not covered here.
        if getattr(model, "brush_dim", 0) or getattr(model, "reference_dim", 0):
            return model.forward_with_cfg(x, t, y_callig, y_char=y_char,
                                          g=g, y_script=y_script,
                                          cfg_scale=cfg_scale, **kwargs)
        B = x.shape[0]
        null_writer = torch.full_like(y_callig, model.num_writers)
        x2 = torch.cat([x, x], dim=0)
        t2 = torch.cat([t, t], dim=0)
        w2 = torch.cat([y_callig, null_writer], dim=0)
        s2 = torch.cat([y_script, y_script], dim=0) if y_script is not None else None
        g2 = torch.cat([g, g], dim=0) if g is not None else None
        out2 = model(x2, t2, w2, g=g2, y_script=s2, **kwargs)
        if isinstance(out2, (tuple, list)):
            out2 = out2[0]
        cond, uncond = out2[:B], out2[B:]
        return uncond + float(cfg_scale) * (cond - uncond)
