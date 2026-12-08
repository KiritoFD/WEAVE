"""Generate and score the 750-task protocol for an adapted five-style release.

Each dataset follows the baseline contract: 150 test sources x 5 target styles, scored with
the same three numbers the baseline CSV reports -- ``clip_style`` (generated vs the target
style's reference set), ``clip_content`` (generated vs its own source) and ``content_lpips``.

Arms mirror the production paper: E-only at four strengths and E->A3->P at five knobs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMG = {".jpg", ".jpeg", ".png", ".webp"}
E_LEVELS = (0.50, 0.75, 0.90, 1.00)
P_KNOBS = (0.60, 0.85, 1.00, 1.25, 1.50)


def _load_rgb(path: Path, size: int = 512) -> torch.Tensor:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if rgb.size != (size, size):
            rgb = rgb.resize((size, size), Image.BILINEAR)
        arr = np.asarray(rgb, dtype=np.uint8).copy()
    return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0


def _to_pil(rgb: torch.Tensor) -> Image.Image:
    u8 = (rgb.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(u8)


@torch.no_grad()
def generate(release: Path, tasks_path: Path, data_root: Path, styles: list[str], ecore: Path,
             pcore: Path, out: Path, device: str, batch: int = 8, arms: tuple[str, ...] = ("E", "P")) -> dict:
    from exp.v20.slf_flow import coarse_y16_lcn
    from exp.v25.r14_e2e_benchmark import load_a0_encoder
    from exp.v32_nodino.cnx_layout import ConvNeXtTinyStage3Extractor, extract_cnx_q32, match_cnx_k8_submode
    from exp.v33_semantic_control.models import integrate_v33_trajectory
    from exp.v35_final import build_pcore_startpoint
    from exp.v35_final.common import load_pcore_v35, make_v35_schedule
    from src.model.e_core import build_e_architecture
    from src.utils import decode_s10, load_s10_decoder

    tasks = json.loads(tasks_path.read_text())["tasks"]
    cnx_dir = release / "runs/v32_nodino/cache"
    stiefel = torch.load(cnx_dir / "cnx_stiefel_cache.pt", map_location="cpu", weights_only=False)
    bank = {k: v.to(device) if torch.is_tensor(v) else v
            for k, v in torch.load(cnx_dir / "k8_cnx417_bank.pt", map_location="cpu", weights_only=False).items()}
    priors = {k: v.float().to(device) for k, v in
              torch.load(release / "runs/deploy_bundle_v35/a3_priors.pt", map_location="cpu",
                         weights_only=False).items()}
    w_stiefel = stiefel["W_stiefel_cnx"].to(device)

    e_ck = torch.load(ecore, map_location="cpu", weights_only=False)
    emodel = build_e_architecture("unet", e_ck["raw_stats"].shape[-1], device=device,
                                  source_gate_mode="release", spatial_route=True)
    emodel.load_state_dict(e_ck["ema"], strict=True)
    emodel.eval().requires_grad_(False)
    raw_stats = e_ck["raw_stats"].float().to(device)
    pcore_model, _ = load_pcore_v35(pcore, device=device)

    a0 = load_a0_encoder(device)
    cnx = ConvNeXtTinyStage3Extractor(device=device)
    dec = load_s10_decoder(device).to(torch.bfloat16).eval().requires_grad_(False)

    arm_names = []
    if "E" in arms:
        arm_names += [f"E_l{round(l * 100):03d}" for l in E_LEVELS]
    if "P" in arms:
        arm_names += [f"P_s{round(k * 100):03d}" for k in P_KNOBS]
    for name in arm_names:
        (out / name).mkdir(parents=True, exist_ok=True)

    gen = torch.Generator().manual_seed(20261208)
    eps_all = torch.randn((len(tasks), 4, 64, 64), generator=gen)
    t0 = time.monotonic()
    for st in range(0, len(tasks), batch):
        chunk = tasks[st:st + batch]
        rgb = torch.stack([_load_rgb(data_root / t["source"]) for t in chunk]).to(device)
        z_src = (a0.encode(rgb.half() * 2.0 - 1.0).latent_dist.mean * 0.18215).float()
        from exp.v18.structure import rgb_to_structure_64
        c64 = rgb_to_structure_64(rgb)
        gray = cnx.extract_gray_layout(rgb)
        q32 = extract_cnx_q32(gray, w_stiefel).float()
        from exp.v18.structure import rgb_to_gray
        y64 = F.avg_pool2d(rgb_to_gray(rgb), kernel_size=8, stride=8)
        y16 = coarse_y16_lcn(y64).to(device).float()
        tid = torch.tensor([styles.index(t["target_style"]) for t in chunk], device=device, dtype=torch.long)
        eps = eps_all[st:st + len(chunk)].to(device).float()
        u_style = match_cnx_k8_submode(gray, tid, bank)

        for level in E_LEVELS:
            lam = torch.full((len(chunk),), level, device=device)
            draft = emodel(z_src, c64, q32, tid, lam, raw_stats, priors, noise=eps)
            img = decode_s10(dec, draft, dtype=torch.bfloat16, batch=len(chunk), output_cpu=False).clamp(0, 1)
            for i, t in enumerate(chunk):
                _to_pil(img[i]).save(out / f"E_l{round(level * 100):03d}" / f"{Path(t['source']).stem}__{t['target_style']}.png")

        if "P" in arms:
            draft = emodel(z_src, c64, q32, tid, torch.full((len(chunk),), 0.90, device=device),
                           raw_stats, priors, noise=eps)
            z_start = build_pcore_startpoint(draft, tid, priors, alpha_y=1.0, alpha_c=1.0)
            for knob in P_KNOBS:
                sched = make_v35_schedule(knob)
                z = integrate_v33_trajectory(
                    pcore_model, z_start, eps, y16, q32, tid, u_style,
                    tau0=float(sched["tau0"]), steps=6, ws=float(sched["ws"]), wc=float(sched["wc"]),
                    wsp=float(sched["wsp"]), rescale_phi=float(sched["rescale_phi"]),
                    gamma=float(sched["gamma"]), lscale=float(sched["lscale"]), solver="dpm2m")
                img = decode_s10(dec, z, dtype=torch.bfloat16, batch=len(chunk), output_cpu=False).clamp(0, 1)
                for i, t in enumerate(chunk):
                    _to_pil(img[i]).save(out / f"P_s{round(knob * 100):03d}" / f"{Path(t['source']).stem}__{t['target_style']}.png")
        if (st // batch) % 10 == 0:
            print(f"  gen {min(st + batch, len(tasks))}/{len(tasks)} ({time.monotonic() - t0:.0f}s)", flush=True)
    return {"arms": arm_names, "seconds": round(time.monotonic() - t0, 1)}


@torch.no_grad()
def score(out: Path, data_root: Path, tasks_path: Path, styles: list[str], device: str,
          batch: int = 16) -> dict:
    """clip_style / clip_content / content_lpips, the three numbers the baseline CSV reports."""
    from src.utils.features import FeatureStack

    tasks = json.loads(tasks_path.read_text())["tasks"]
    stack = FeatureStack(device)
    refs = {s: sorted(p for p in (data_root / s).iterdir() if p.suffix.lower() in IMG) for s in styles}
    ref_feat = {}
    for s, paths in refs.items():
        imgs = [Image.open(p).convert("RGB") for p in paths]
        ref_feat[s] = stack.extract(imgs, batch=batch)["clip"]
    src_cache: dict[str, torch.Tensor] = {}
    results = {}
    for arm_dir in sorted(p for p in out.iterdir() if p.is_dir()):
        vals = {"clip_style": [], "clip_content": [], "lpips": []}
        for st in range(0, len(tasks), batch):
            chunk = tasks[st:st + batch]
            gens, srcs, tids = [], [], []
            for t in chunk:
                p = arm_dir / f"{Path(t['source']).stem}__{t['target_style']}.png"
                if not p.is_file():
                    continue
                gens.append(Image.open(p).convert("RGB"))
                srcs.append(Image.open(data_root / t["source"]).convert("RGB"))
                tids.append(styles.index(t["target_style"]))
            if not gens:
                continue
            g = stack.extract(gens, batch=batch)
            s = stack.extract(srcs, batch=batch)
            for i in range(len(gens)):
                vals["clip_style"].append(float(g["clip"][i] @ ref_feat[styles[tids[i]]].mean(0)))
                vals["clip_content"].append(float(g["clip"][i] @ s["clip"][i]))
            gs = torch.stack([torch.from_numpy(np.asarray(x, dtype=np.float32)).permute(2, 0, 1) / 255.0 for x in gens])
            ss = torch.stack([torch.from_numpy(np.asarray(x, dtype=np.float32)).permute(2, 0, 1) / 255.0 for x in srcs])
            vals["lpips"].extend(float(v) for v in stack.lpips(gs.to(device) * 2 - 1, ss.to(device) * 2 - 1))
        results[arm_dir.name] = {k: round(float(np.mean(v)), 4) for k, v in vals.items()} | {"n": len(vals["clip_style"])}
        print(f"[score] {arm_dir.name}: {results[arm_dir.name]}", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--styles", required=True)
    ap.add_argument("--ecore", required=True)
    ap.add_argument("--pcore", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--stage", choices=("generate", "score", "all"), default="all")
    args = ap.parse_args()
    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    info = {}
    if args.stage in {"generate", "all"}:
        info["generate"] = generate(Path(args.release), Path(args.tasks), Path(args.data_root),
                                    styles, Path(args.ecore), Path(args.pcore), out, args.device,
                                    batch=args.batch)
    if args.stage in {"score", "all"}:
        info["score"] = score(out, Path(args.data_root), Path(args.tasks), styles, args.device)
    (out / "summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
