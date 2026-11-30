"""Offline single-image RGB -> RGB inference from the self-contained package."""
from __future__ import annotations

import argparse
from pathlib import Path

from deploy.runtime import make_pipeline
import numpy as np
from PIL import Image
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, default=Path("bundle"))
    p.add_argument("--config", default="config.json")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("e", "p"), default="p")
    p.add_argument("--strength", type=float, default=None,
                   help="Defaults to the accepted fixed setting: E=.75, P=.72")
    p.add_argument("--target", type=int, choices=range(5), required=True,
                   help="0 Early Renaissance, 1 Impressionism, 2 Minimalism, 3 Rococo, 4 Ukiyo-e")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.strength is None:
        a.strength = .75 if a.mode == "e" else .72
    pipe = make_pipeline(a.bundle, a.config, batch=1, load_pcore=a.mode == "p")
    with Image.open(a.input) as im:
        rgb = torch.from_numpy(np.array(im.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC), copy=True))
    rgb = rgb.permute(2, 0, 1)[None].cuda().float() / 255
    tid = torch.tensor([a.target], device="cuda")
    eps = torch.randn((1, 4, 64, 64), generator=torch.Generator().manual_seed(a.seed)).cuda()
    with torch.inference_mode():
        out = (pipe.run_e_only(rgb, tid, a.strength, eps) if a.mode == "e"
               else pipe.run_e_to_p(rgb, tid, a.strength, eps))
    u8 = out[0].mul(255).round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(u8).save(a.output)
    print(f"Saved {a.output}; actual model calls: {pipe.stats.as_dict()}")


if __name__ == "__main__":
    main()
