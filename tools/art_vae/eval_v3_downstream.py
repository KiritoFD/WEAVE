"""Evaluate downstream E/P on frozen Test750 with the adopted I09/K1+2B path.

Builds eval-only weight files (post-hoc EMA merged with training metadata),
generates raw outputs through deploy.helios.pipeline at the frozen discrete
strengths, measures them with the isolated referee (src.eval.measure), and
writes All750 aggregates plus BSS. Defaults describe the V3 run; pass
--exp-dir/--encoder/--decoder/--e-dir/--p-dir/--arm-prefix for V2.

Usage (remote deployment root):
    WEAVE_ASSET_ROOT=<root>/_asset_root python -m tools.art_vae.eval_v3_downstream \
        --a0-orig <original A0 encoder checkpoint> --stage all
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "runs/vae_helios/v3_dual_ce_8k"
DECODER = EXP / "exports/step08000_s10b_decoder.pt"
ENCODER = EXP / "exports/step08000_vae_encoder.pt"
E_DIR = EXP / "downstream/v3_8k_e00_seed42/e/ecore/v3_8k_e00_seed42"
P_DIR = EXP / "downstream/v3_8k_p11_seed42_b224/p/v3_8k_p11_seed42_b224"
E_STRENGTHS = (0.30, 0.40, 0.50, 0.75, 0.90, 1.00)
P_STRENGTHS = (0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.10, 1.25)


def _resolve(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def build_bss(dino_c: float, dino_s: float, top1_ratio: float) -> float:
    t_norm = (top1_ratio - 0.20) / 0.80
    terms = (
        math.exp(-5.0 * dino_c),
        math.exp(-20.0 * (dino_s - 0.411641)),
        math.exp(-5.0 * t_norm),
    )
    return -0.2 * math.log(sum(terms) / 3.0)


def build_eval_assets(a0_orig: Path, cfg: dict) -> dict[str, Path]:
    exp: Path = cfg["exp_dir"]
    asset_dir = exp / "eval_assets"
    asset_dir.mkdir(parents=True, exist_ok=True)

    ecore_path = asset_dir / "ecore_posthoc994.pt"
    if not ecore_path.is_file():
        online = torch.load(cfg["e_dir"] / "online.pt", map_location="cpu", weights_only=False)
        post = torch.load(cfg["e_dir"] / "posthoc_994.pt", map_location="cpu", weights_only=False)
        merged = dict(online)
        merged["ema"] = post["ema"]
        merged["weight_type"] = "posthoc_snapshot_ema_eval"
        merged["posthoc_beta"] = 0.994
        _atomic_torch_save(merged, ecore_path)

    pcore_path = asset_dir / "pcore_posthoc996.pt"
    if not pcore_path.is_file():
        post = torch.load(cfg["p_dir"] / "posthoc_996.pt", map_location="cpu", weights_only=False)
        recipe = post["recipe"]
        cfg = dict(post["cfg"])
        cfg["style_bank_mode"] = recipe["style_bank_mode"]
        cfg["drop_content_prob"] = float(recipe["drop_content_prob"])
        cfg["y16_input"] = True
        cfg["q32_input"] = True
        cfg["source32_adapter"] = False
        cfg["source32_input"] = True
        payload = dict(post)
        payload["cfg"] = cfg
        _atomic_torch_save(payload, pcore_path)

    a0_path = asset_dir / "a0_encoder_eval.pt"
    if not a0_path.is_file():
        orig = torch.load(a0_orig, map_location="cpu", weights_only=False)
        enc = torch.load(cfg["encoder"], map_location="cpu", weights_only=False)
        sd = dict(orig["state_dict"])
        for key, value in enc["encoder"].items():
            sd[f"encoder.{key}"] = value
        for key, value in enc["quant_conv"].items():
            sd[f"quant_conv.{key}"] = value
        _atomic_torch_save({"state_dict": sd, "config": enc["config"]}, a0_path)

    tiny_path = asset_dir / "tiny_tensors.pt"
    if not tiny_path.is_file():
        stiefel = torch.load(ROOT / "runs/v32_nodino/cache/cnx_stiefel_cache.pt",
                             map_location="cpu", weights_only=False)
        v18 = torch.load(ROOT / "runs/v18/cache/ccf_pool_cache.pt",
                         map_location="cpu", weights_only=False)
        _atomic_torch_save({
            "W_stiefel_cnx": stiefel["W_stiefel_cnx"].float(),
            "luma_proj": v18["luma_proj"],
        }, tiny_path)

    convnext = Path(torch.hub.get_dir()) / "checkpoints" / "convnext_tiny-983f1562.pth"
    if not convnext.is_file():
        raise FileNotFoundError(f"ConvNeXt weights missing: {convnext}")
    return {
        "ecore": ecore_path,
        "pcore": pcore_path,
        "a0_encoder": a0_path,
        "s10_decoder": cfg["decoder"],
        "convnext_tiny": convnext,
        "tiny_tensors": tiny_path,
        "k8_bank": ROOT / "runs/v32_nodino/cache/k8_cnx417_bank.pt",
        "a3_priors": ROOT / "runs/deploy_bundle_v35/a3_priors.pt",
    }


def load_source_images(tasks: list[dict], cfg: dict) -> list[torch.Tensor]:
    index = json.loads((cfg["exp_dir"] / "source_image_index.json").read_text(encoding="utf-8"))
    sha_by_source = {r["source_path"]: r["sha256"] for r in index["test750_mapping"]}
    images = []
    for task in tasks:
        sha = sha_by_source[task["source_rel_path"]]
        path = ROOT / "assets/source_images/sha256" / f"{sha}.jpg"
        with Image.open(path) as im:
            rgb = im.convert("RGB").resize((512, 512), Image.BICUBIC)
            arr = np.array(rgb, dtype=np.uint8, copy=True)
        images.append(torch.from_numpy(arr).permute(2, 0, 1).contiguous())
    return images


def generate(eval_root: Path, assets: dict[str, Path], cfg: dict, *, modes: str,
             e_strengths: tuple[float, ...], p_strengths: tuple[float, ...],
             limit: int, batch: int) -> list[str]:
    from deploy.helios.pipeline import HeliosPipeline, inference_roles
    from exp.v35_final import RawWriterV35
    from src.utils.protocol import EVAL_SEED

    tasks = json.loads((ROOT / "eval_protocol/tasks_750.json").read_text(encoding="utf-8"))["tasks"]
    if limit:
        tasks = tasks[:limit]
    images = load_source_images(tasks, cfg)
    eps_all = torch.randn((len(tasks), 4, 64, 64),
                          generator=torch.Generator().manual_seed(EVAL_SEED))
    arms: list[str] = []
    plan = []
    if "e" in modes:
        plan.append(("e", e_strengths))
    if "p" in modes:
        plan.append(("p", p_strengths))
    for mode, strengths in plan:
        weights = {role: assets[role] for role in sorted(inference_roles(mode))}
        pipe = HeliosPipeline(weights, device="cuda", mode=mode, check_hashes=False)
        for strength in strengths:
            if mode == "e":
                arm = f"{cfg['prefix']}E_l{int(round(strength * 100)):03d}"
            else:
                arm = f"{cfg['prefix']}P_s{int(round(strength * 100)):03d}"
            arms.append(arm)
            meta_path = eval_root / "raw" / arm / "meta.json"
            if meta_path.is_file() and not limit:
                print(f"[skip] {arm} already generated", flush=True)
                continue
            writer = RawWriterV35(arm, dec=None, device="cuda",
                                  raw_root=eval_root / "raw", expected_tasks=len(tasks))
            t0 = time.time()
            for start in range(0, len(tasks), batch):
                sl = slice(start, min(start + batch, len(tasks)))
                group = tasks[sl]
                rgb01 = torch.stack(images[sl]).float().div_(255.0).to("cuda")
                tid = torch.tensor([t["target_style_id"] for t in group], dtype=torch.long)
                out = pipe.infer(rgb01, tid, strength=float(strength),
                                 noise=eps_all[sl].to("cuda"))
                if not bool(torch.isfinite(out).all()):
                    raise RuntimeError(f"non-finite output for {arm} at {start}")
                writer.write_batch(torch.zeros((len(group), 4, 64, 64), dtype=torch.float16),
                                   group, rgb_override=out)
                if (start // batch) % 10 == 0:
                    print(f"  [{arm}] {min(start + batch, len(tasks))}/{len(tasks)} "
                          f"{time.time() - t0:.1f}s", flush=True)
            writer.finalize(arm=arm, mode=mode, strength=float(strength), v3_eval=True)
            print(f"[gen] {arm} done {time.time() - t0:.1f}s", flush=True)
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    return arms


def summarize(eval_root: Path, arms: list[str], cfg: dict) -> Path:
    rows_out = []
    for arm in arms:
        measured = json.loads((eval_root / "measured" / arm / "eval.json").read_text(encoding="utf-8"))
        rows = measured["rows"]
        if len(rows) != 750:
            raise ValueError(f"{arm}: expected 750 measured rows, got {len(rows)}")

        def block(group: list[dict]) -> dict:
            return {
                "n": len(group),
                "dino_c": float(np.mean([r["dino_c"] for r in group])),
                "dino_s": float(np.mean([r["dino_s"] for r in group])),
                "csd_top1_pct": 100.0 * float(np.mean([r["target_top1"] for r in group])),
                "clip_s": float(np.mean([r["clip_s"] for r in group])),
                "lpips": float(np.mean([r["lpips"] for r in group])),
            }

        cross = [r for r in rows if r["is_cross"]]
        same = [r for r in rows if not r["is_cross"]]
        all750 = block(rows)
        all750["bss"] = build_bss(all750["dino_c"], all750["dino_s"], all750["csd_top1_pct"] / 100.0)
        mode = "E" if arm.startswith(f"{cfg['prefix']}E") else "P"
        token = arm.rsplit("_", 1)[-1]
        strength = int(token[1:]) / 100.0
        rows_out.append({
            "arm": arm, "mode": mode, "strength": strength,
            "all750": all750, "cross600": block(cross), "same150": block(same),
        })
        a = all750
        print(f"[result] {arm:12s} C={a['dino_c']:.4f} S={a['dino_s']:.4f} "
              f"Top1={a['csd_top1_pct']:.2f}% CLIP={a['clip_s']:.4f} "
              f"LPIPS={a['lpips']:.4f} BSS={a['bss']:.4f}", flush=True)

    tag = cfg["prefix"].lower()
    out_json = eval_root / f"results_{tag}_test750.json"
    out_json.write_text(json.dumps({"points": rows_out}, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    out_csv = eval_root / f"results_{tag}_test750.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", "mode", "strength", "all750_dino_c", "all750_dino_s",
                    "all750_csd_top1_pct", "all750_clip_s", "all750_lpips", "all750_bss",
                    "cross600_dino_c", "cross600_dino_s", "cross600_csd_top1_pct",
                    "same150_dino_c", "same150_dino_s", "same150_csd_top1_pct"])
        for r in rows_out:
            a, c, s = r["all750"], r["cross600"], r["same150"]
            w.writerow([r["arm"], r["mode"], r["strength"], a["dino_c"], a["dino_s"],
                        a["csd_top1_pct"], a["clip_s"], a["lpips"], a["bss"],
                        c["dino_c"], c["dino_s"], c["csd_top1_pct"],
                        s["dino_c"], s["dino_s"], s["csd_top1_pct"]])
    return out_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a0-orig", type=Path, required=True)
    ap.add_argument("--eval-root", type=Path, default=EXP / "eval_test750")
    ap.add_argument("--stage", choices=("assets", "generate", "measure", "all"), default="all")
    ap.add_argument("--modes", default="ep")
    ap.add_argument("--e-strengths", default="0.30,0.40,0.50,0.75,0.90,1.00")
    ap.add_argument("--p-strengths", default="0.75,0.80,0.85,0.90,0.95,1.00,1.10,1.25")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--exp-dir", type=Path, default=EXP)
    ap.add_argument("--encoder", type=Path, default=None)
    ap.add_argument("--decoder", type=Path, default=None)
    ap.add_argument("--e-dir", type=Path, default=E_DIR)
    ap.add_argument("--p-dir", type=Path, default=P_DIR)
    ap.add_argument("--arm-prefix", default="V3")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for downstream evaluation")
    eval_root = _resolve(str(args.eval_root))
    cfg = {
        "prefix": args.arm_prefix,
        "exp_dir": _resolve(str(args.exp_dir)),
        "encoder": _resolve(str(args.encoder)) if args.encoder else _resolve(str(args.exp_dir)) / "exports/step08000_vae_encoder.pt",
        "decoder": _resolve(str(args.decoder)) if args.decoder else _resolve(str(args.exp_dir)) / "exports/step08000_s10b_decoder.pt",
        "e_dir": _resolve(str(args.e_dir)),
        "p_dir": _resolve(str(args.p_dir)),
    }
    assets = build_eval_assets(args.a0_orig, cfg)
    print(f"[assets] {json.dumps({k: str(v) for k, v in assets.items()}, indent=2)}", flush=True)
    if args.stage == "assets":
        return

    e_strengths = tuple(float(v) for v in args.e_strengths.split(",") if v)
    p_strengths = tuple(float(v) for v in args.p_strengths.split(",") if v)
    arms: list[str] = []
    if args.stage in ("generate", "all"):
        arms = generate(eval_root, assets, cfg, modes=args.modes, e_strengths=e_strengths,
                        p_strengths=p_strengths, limit=args.limit, batch=args.batch)
    if args.limit:
        print("[smoke] limit set; skipping measure/summarize", flush=True)
        return
    if not arms:
        if "e" in args.modes:
            arms += [f"{cfg['prefix']}E_l{int(round(s * 100)):03d}" for s in e_strengths]
        if "p" in args.modes:
            arms += [f"{cfg['prefix']}P_s{int(round(s * 100)):03d}" for s in p_strengths]
    if args.stage in ("measure", "all"):
        from exp.v35_final import measure_and_summarize_batch_v35
        measure_and_summarize_batch_v35(arms, device="cuda", output_root=eval_root)
    out = summarize(eval_root, arms, cfg)
    print(f"[DONE] {out}", flush=True)


if __name__ == "__main__":
    main()
