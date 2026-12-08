"""Render CLEAVE and reference baselines on one frozen ten-photo panel."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from exp.paper_evidence.common import ROOT


def write_png(path: Path, rgb: torch.Tensor) -> None:
    assert tuple(rgb.shape) == (3, 512, 512) and torch.isfinite(rgb).all(), path
    temporary = path.with_suffix(".tmp")
    pixels = rgb.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(pixels).save(temporary, format="PNG")
    temporary.replace(path)


@torch.inference_mode()
def cleave(root: Path, rows: list[dict], out: Path) -> None:
    from exp.v28_unified.student_models import build_student_model
    from exp.v32_nodino.cnx_layout import match_cnx_k8_submode
    from exp.v33_semantic_control.models import integrate_v33_trajectory
    from exp.v35_final import build_pcore_startpoint
    from exp.v35_final.common import load_pcore_v35, make_v35_schedule
    from src.utils import decode_s10, load_s10_decoder

    cache = torch.load(root / "panel_cache.pt", map_location="cpu", weights_only=False)
    assert cache["source_indices"] == [row["photo_index"] for row in rows]
    state = torch.load(root / "ecore.pt", map_location="cpu", weights_only=False)
    stats = state["raw_stats"].cuda().float()
    priors = {k: v.cuda().float() for k, v in state["priors"].items()}
    e = build_student_model("unet", stats.shape[-1], device="cuda").eval().requires_grad_(False)
    e.load_state_dict(state["ema"], strict=True)
    p, _ = load_pcore_v35(root / "pcore.pt", device="cuda")
    decoder = load_s10_decoder("cuda")
    a3 = {k: v.cuda().float() for k, v in cache["a3_priors"].items()}
    bank = {k: v.cuda() for k, v in cache["shanshui_bank"].items()}
    schedule = make_v35_schedule(1.00, ws_mul=1.0, wc_mul=1.2, dtau0=-.05)
    lam = float(schedule.pop("draft_lambda", .75))
    noise = torch.randn((150, 4, 64, 64), generator=torch.Generator().manual_seed(42))
    for index, row in enumerate(rows):
        path = out / row["output"]
        if path.is_file():
            continue
        features = {k: v[index:index + 1].cuda().float() for k, v in cache["test_photo"].items()}
        label = torch.tensor([row["tid"]], dtype=torch.long, device="cuda")
        eps = noise[row["photo_index"]:row["photo_index"] + 1].cuda()
        draft = e(features["z"], features["c64"], features["q32"], label,
                  torch.full((1,), lam, device="cuda"), stats, priors, noise=eps)
        start = build_pcore_startpoint(draft, label, a3, alpha_y=1., alpha_c=1.)
        proto = match_cnx_k8_submode(features["cg"], label, bank)
        z = integrate_v33_trajectory(p, start, eps, features["y16"], features["q32"],
                                     label, proto, steps=6, solver="dpm2m", **schedule)
        write_png(path, decode_s10(decoder, z, batch=1, output_cpu=True)[0])
        print(out.name, index + 1, len(rows), flush=True)


def stylegallery(root: Path, rows: list[dict], out: Path, repo: Path) -> None:
    manifest = out / "stylegallery.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("task_id", "source_path", "style_paths",
                                                   "source_style", "target_style", "is_cross"))
        writer.writeheader()
        for row in rows:
            writer.writerow({"task_id": row["task_id"], "source_path": root / row["source_path"],
                             "style_paths": root / row["style_paths"], "source_style": "photo",
                             "target_style": row["target_style"], "is_cross": 1})
    subprocess.run([sys.executable, str(ROOT / "docs/baseline/StyleGallery/batch_stylegallery_fast.py"),
                    "--repo", str(repo.resolve()), "--manifest", str(manifest), "--out", str(out)],
                   check=True)


@torch.inference_mode()
def feedforward(root: Path, rows: list[dict], out: Path, method: str) -> None:
    from exp.paper_evidence import f1_aespa

    if method == "StyTr2":
        spec = importlib.util.spec_from_file_location("exp.paper_evidence.f1_light_baselines", root / "f1_light_baselines.py")
        wrapper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wrapper)
        wrapper.assets()
        model = wrapper.load_model()
    else:
        f1_aespa.assets()
        model, helper = f1_aespa.load_model()
    for index, row in enumerate(rows):
        path = out / row["output"]
        if path.is_file():
            continue
        images = []
        for name in ("source_path", "style_paths"):
            with Image.open(root / row[name]) as image:
                images.append(torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0).cuda().float().div_(255))
        if method == "StyTr2":
            rgb = model(*images)
        else:
            random.seed(42 + row["reference_index"])
            rgb, _ = f1_aespa.infer(model, helper, *images)
        write_png(path, rgb[0])
        print(out.name, index + 1, len(rows), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--method", choices=("CLEAVE", "StyTr2", "AesPA", "StyleGallery"), required=True)
    parser.add_argument("--stylegallery-repo", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    rows = json.loads((root / "showcase.json").read_text(encoding="utf-8"))
    assert len(rows) == len({row["task_id"] for row in rows}) == 10
    assert torch.cuda.is_available()
    out = root / "outputs" / args.method
    out.mkdir(parents=True, exist_ok=True)
    if args.method == "CLEAVE":
        cleave(root, rows, out)
    elif args.method == "StyleGallery":
        stylegallery(root, rows, out, args.stylegallery_repo)
    else:
        feedforward(root, rows, out, args.method)
    expected = {row["output"] for row in rows}
    assert {path.name for path in out.glob("*.png")} == expected, (args.method, "missing output")
    for name in expected:
        with Image.open(out / name) as image:
            assert image.size == (512, 512), name
            image.verify()


if __name__ == "__main__":
    main()
