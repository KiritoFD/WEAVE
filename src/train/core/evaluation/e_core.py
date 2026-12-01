"""E-Core checkpoint evaluation on the fixed test750 protocol."""
from __future__ import annotations

import gc
from pathlib import Path

import torch

from exp.v18 import tasks_and_sources
from exp.v29_biglittle import RawWriterV29
from src.eval.runner import run_measure_subprocess
from src.train.core.assets import load_cache
from src.model.student import build_student_model
from exp.v32_nodino.build_cnx_assets import build_or_load_cnx_assets
from src.utils import load_s10_decoder
from src.utils.protocol import EVAL_SEED, pick_wrong_cross_tid
from src.utils.runtime import read_json, save_json
from exp.v32_nodino import OUT


@torch.no_grad()
def evaluate_ecore_nodino(model, raw_stats, priors, ts, q32_750, *, tag="ECore_NoDINO",
                          levels=(0.40, 0.60, 0.75, 1.00), device="cuda", output_root=OUT,
                          s10_path=None, vgg16_path=None):
    model.eval()
    tasks, z_src, _ = tasks_and_sources()
    decoder = load_s10_decoder(device, checkpoint_path=s10_path)
    c64 = ts["c_64"].float()
    sid = torch.tensor([task["source_style_id"] for task in tasks], dtype=torch.long)
    tid = torch.tensor([task["target_style_id"] for task in tasks], dtype=torch.long)
    noise = torch.randn(z_src.shape, generator=torch.Generator().manual_seed(EVAL_SEED))
    specs = [(f"l{round(level * 100):03d}", level, False) for level in levels] + [("l100_wrong", 1.0, True)]
    output = {}
    for level_tag, level, wrong in specs:
        name = f"{tag}_{level_tag}"
        measured = output_root / "measured" / name
        summary_path = measured / "summary_v32.json"
        if not summary_path.exists():
            writer = RawWriterV29(name, dec=decoder, device=device, raw_root=output_root / "raw")
            for start in range(0, len(tasks), 32):
                sl = slice(start, min(start + 32, len(tasks)))
                target_id = (pick_wrong_cross_tid(sid[sl], tid[sl]).to(device) if wrong
                             else tid[sl].to(device))
                pred = model(z_src[sl].to(device).float(), c64[sl].to(device).float(),
                             q32_750[sl].to(device).float(), target_id,
                             torch.full((sl.stop - sl.start,), float(level), device=device),
                             raw_stats, priors, noise=noise[sl].to(device).float())
                writer.write_batch(pred, tasks[sl])
            writer.finalize(arm=name, lambda_val=level, wrong=wrong)
            save_json(summary_path, run_measure_subprocess(output_root / "raw" / name, measured,
                                                            arm_name=name, device=device))
        summary = read_json(summary_path)
        cross, same = summary["cross600"], summary["same150"]
        output[level_tag] = {"csd_top1": round(cross["csd_top1"], 4),
                             "dino_s": round(cross["dino_s"], 4), "dino_c": round(cross["dino_c"], 4),
                             "clip_s": round(cross["clip_s"], 4), "lpips": round(cross["lpips"], 4),
                             "same150_top1": round(same["csd_top1"], 4),
                             "same150_dino_c": round(same["dino_c"], 4)}
        print(f"[V32 ECore] {name:26s} | C={cross['dino_c']:.4f} S={cross['dino_s']:.4f} "
              f"Top1={cross['csd_top1']*100:5.2f}% LP={cross['lpips']:.4f} "
              f"Same={same['csd_top1']*100:5.1f}%", flush=True)
    del decoder
    gc.collect()
    torch.cuda.empty_cache()
    return output


def evaluate_ecore_checkpoint(checkpoint_path: Path, *, tag: str, levels=(0.50, 0.60, 0.75),
                              device="cuda", output_root=OUT, s10_path=None, vgg16_path=None):
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not {"ema", "raw_stats", "priors"}.issubset(saved):
        raise ValueError("E evaluation checkpoint must contain ema/raw_stats/priors")
    model = build_student_model(saved.get("arch", "unet"), saved["raw_stats"].shape[-1],
                                device=device).eval().requires_grad_(False)
    model.load_state_dict(saved["ema"], strict=True)
    assets = build_or_load_cnx_assets(device=device)
    test_struct = load_cache("runs/v18/cache/test750_struct_cache.pt")
    result = evaluate_ecore_nodino(
        model, saved["raw_stats"].to(device).float(),
        {key: value.to(device).float() for key, value in saved["priors"].items()},
        test_struct, assets["stiefel"]["test750"]["q32"], tag=tag, levels=levels, device=device,
        output_root=output_root, s10_path=s10_path)
    del model, assets, test_struct
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result
