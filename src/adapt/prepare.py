"""Build the closed-set 5-style training assets for a new dataset (main-flow replica).

The production trainer reads two fixed asset bundles:

* ``runs/v18/cache/ccf_pool_cache.pt``      (latents + structure maps + luma projection)
* ``runs/v32_nodino/cache/{cnx_stiefel_cache,k8_cnx417_bank,ecore_raw_stats_cnx417}.pt``

``exp/v18/style_bank.py`` and ``exp/v32_nodino/build_cnx_assets.py`` build them for
WikiArt only (hard-coded style list, Test750 ban list, v20 core indices).  This module
builds the same contracts from an arbitrary ``<root>/train/<style>/*.jpg`` tree so a new
five-style set can be trained by the unmodified trainer inside its own release directory.

One deliberate deviation: the K=8 sub-style cores are selected by k-NN-30 density in the
zero-DINO 417-D space instead of the legacy v20 DINO-fiber encoder, which was never fitted
on these styles.  Everything else (cache fields, Stiefel basis, 417 normalisation, E stats)
matches the production contract.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

IMG = {".jpg", ".jpeg", ".png", ".webp"}


def _collect(root: Path, styles: list[str]) -> dict[str, list[Path]]:
    out = {}
    for style in styles:
        files = sorted(p for p in (root / style).iterdir() if p.suffix.lower() in IMG)
        if not files:
            raise SystemExit(f"style {style}: no images")
        out[style] = files
    return out


def _split(files: list[Path], train_per_style: int, hold_per_style: int) -> tuple[list[Path], list[Path]]:
    """Hash-split identities; ``train_per_style <= 0`` takes every remaining image."""
    train, hold = [], []
    for path in files:
        h = int(hashlib.md5(path.stem.encode()).hexdigest()[:8], 16) % 10
        (train if h < 9 else hold).append(path)
    if len(hold) < hold_per_style:
        need = hold_per_style - len(hold)
        if len(train) - need < 100:
            raise SystemExit(f"style too small for a {hold_per_style}-image holdout: {len(files)} images")
        hold = hold + train[-need:]
        train = train[:-need]
    if train_per_style > 0:
        train = train[:train_per_style]
    return train, hold[:hold_per_style]


@torch.no_grad()
def _encode(paths: list[Path], device: str) -> torch.Tensor:
    """A0-encode 512px RGB to the repo's scaled latent contract (0.18215 * mean)."""
    from exp.v25.r14_e2e_benchmark import load_a0_encoder
    from exp.v28_unified.data_map import load_rgb_512_tensor

    a0 = load_a0_encoder(device)
    z = []
    for st in range(0, len(paths), 16):
        chunk = paths[st:st + 16]
        xb = load_rgb_512_tensor(chunk).to(device)
        z.append((a0.encode(xb.half() * 2.0 - 1.0).latent_dist.mean * 0.18215).float().half().cpu())
        if (st // 16) % 20 == 0:
            print(f"    encoded {min(st + 16, len(paths))}/{len(paths)}", flush=True)
    del a0
    torch.cuda.empty_cache()
    return torch.cat(z, 0)


@torch.no_grad()
def _structure(z: torch.Tensor, device: str) -> dict[str, torch.Tensor]:
    from exp.v18.structure import rgb_to_gray, rgb_to_structure_64
    from src.utils import decode_s10, load_s10_decoder

    dec = load_s10_decoder(device).to(torch.bfloat16).eval().requires_grad_(False)
    c64, y64 = [], []
    for st in range(0, len(z), 32):
        sl = slice(st, min(st + 32, len(z)))
        rgb = decode_s10(dec, z[sl].to(device).float(), dtype=torch.bfloat16,
                         batch=sl.stop - sl.start, output_cpu=False).clamp(0.0, 1.0)
        c64.append(rgb_to_structure_64(rgb).cpu().half())
        y64.append(F.avg_pool2d(rgb_to_gray(rgb), kernel_size=8, stride=8).cpu().half())
    del dec
    torch.cuda.empty_cache()
    return {"c_64": torch.cat(c64, 0), "y_64": torch.cat(y64, 0)}


def build_cache(root: Path, styles: list[str], out: Path, *, train_per_style: int, hold_per_style: int,
                device: str) -> Path:
    from exp.v18.structure import fit_latent_luma_proj

    files = _collect(root, styles)
    payload = {"train": {"z": [], "sid": [], "ids": [], "c_64": [], "y_64": []},
               "holdout": {"z": [], "sid": [], "ids": [], "c_64": [], "y_64": []},
               "counts": {}}
    for sid, style in enumerate(styles):
        style_train = (len(files[style]) - hold_per_style if train_per_style <= 0
                       else min(train_per_style, len(files[style]) - hold_per_style))
        style_hold = hold_per_style
        if style_train < 120:
            raise SystemExit(f"style {style}: {len(files[style])} images cannot provide 120 train + {hold_per_style} holdout")
        tr, ho = _split(files[style], style_train, style_hold)
        payload["counts"][style] = {"train": len(tr), "holdout": len(ho), "total": len(files[style])}
        print(f"[cache] {style}: train={len(tr)} holdout={len(ho)} total={len(files[style])}", flush=True)
        for split, paths in (("train", tr), ("holdout", ho)):
            z = _encode(paths, device)
            struct = _structure(z, device)
            payload[split]["z"].append(z)
            payload[split]["sid"].append(torch.full((len(paths),), sid, dtype=torch.long))
            payload[split]["ids"].extend(p.stem for p in paths)
            payload[split]["c_64"].append(struct["c_64"])
            payload[split]["y_64"].append(struct["y_64"])
    for split in ("train", "holdout"):
        payload[split] = {k: (torch.cat(v, 0) if isinstance(v, list) and v and torch.is_tensor(v[0]) else v)
                          for k, v in payload[split].items()}
    styles_counts = [len(files[style]) for style in styles]
    splits = {}
    cursor = 0
    for sid, style in enumerate(styles):
        n = payload["counts"][style]["train"]
        splits[style] = {"sid": sid, "train_offset": cursor, "train_count": n}
        cursor += n
    payload["train"]["style_slices"] = splits
    w, b = fit_latent_luma_proj(payload["train"]["z"], payload["train"]["y_64"].float())
    cache = {"train": payload["train"], "holdout": payload["holdout"],
             "luma_proj": {"w": w, "b": b}, "styles": list(styles), "counts": payload["counts"],
             "wall_sec": 0.0}
    path = out / "runs/v18/cache/ccf_pool_cache.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, path)
    print(f"[cache] wrote {path}", flush=True)
    return path


@torch.no_grad()
def build_cnx(cache_path: Path, out: Path, device: str, *, core_per_style: int = 180, k_sub: int = 8) -> Path:
    from exp.v18.structure import _train_linear_mlp_probe
    from exp.v20.submode_patchswd import _kmeans_unit
    from exp.v32_nodino import SEED_V32
    from exp.v32_nodino.build_cnx_assets import _extract_split, _gram_feat
    from exp.v32_nodino.cnx_layout import ConvNeXtTinyStage3Extractor, extract_cnx_q32
    from src.utils import load_s10_decoder

    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    tr, ho = cache["train"], cache["holdout"]
    styles = cache["styles"]
    dec = load_s10_decoder(device).to(torch.bfloat16).eval().requires_grad_(False)
    cnx = ConvNeXtTinyStage3Extractor(device=device)
    tr_f = _extract_split(cnx, dec, tr["z"], need_style=True, device=device)
    ho_f = _extract_split(cnx, dec, ho["z"], need_style=True, device=device)
    del dec, cnx
    torch.cuda.empty_cache()

    X = tr_f["cnx_gray"].float().permute(0, 2, 3, 1).reshape(-1, 384)[::12]
    X = X - X.mean(0, keepdim=True)
    _, _, Vh = torch.linalg.svd(X.to(device), full_matrices=False)
    W = Vh[:32].T.cpu()
    q32_tr = extract_cnx_q32(tr_f["cnx_gray"], W).half()
    q32_ho = extract_cnx_q32(ho_f["cnx_gray"], W).half()
    with torch.enable_grad():
        acc_old = _train_linear_mlp_probe(_gram_feat(tr_f["cnx_gray"]), tr["sid"],
                                          _gram_feat(ho_f["cnx_gray"]), ho["sid"])
        acc_new = _train_linear_mlp_probe(_gram_feat(q32_tr), tr["sid"], _gram_feat(q32_ho), ho["sid"])
    gram_err = float((torch.bmm(q32_ho.float().flatten(2), q32_ho.float().flatten(2).transpose(1, 2)) / 256.0
                      - torch.eye(32)).abs().max().item())

    raw_417 = torch.cat([tr_f["col_27"], tr_f["haar_6"], tr_f["cnx_rgb_mean"]], dim=1)
    raw_mean = raw_417.mean(0, keepdim=True)
    raw_std = raw_417.std(0, unbiased=False, keepdim=True).clamp_min(1e-2)
    norm_417 = (raw_417 - raw_mean) / raw_std
    scene = F.normalize(F.avg_pool2d(tr_f["cnx_gray"].float(), 4).flatten(1), dim=-1)

    sid = tr["sid"].long()
    unit = F.normalize(norm_417, dim=-1)
    core_idx, sub_raw, sub_scene, sub_ex = [], [], [], []
    for s in range(len(styles)):
        idx = (sid == s).nonzero().flatten()
        x = unit[idx]
        sim = x @ x.T
        k = min(30, len(idx) - 1)
        density = sim.topk(k + 1, dim=1).values[:, 1:].mean(1)
        order = density.argsort(descending=True)[:core_per_style]
        core = idx[order]
        core_idx.append(core.cpu().long())
        _, labels = _kmeans_unit(F.normalize(norm_417[core], dim=-1), k=k_sub, iters=35, seed=SEED_V32 + s)
        groups = [core[labels == c] for c in range(k_sub)]
        groups = [g if len(g) else core[:1] for g in groups]
        sub_raw.append(torch.stack([norm_417[g].mean(0) for g in groups]))
        sub_scene.append(torch.stack([F.normalize(scene[g].mean(0), dim=-1) for g in groups]).half())
        sub_ex.append(torch.stack([tr["z"][g[0]] for g in groups]).half())
        print(f"[cnx] {styles[s]}: core={len(core)} density>={float(density[order[-1]]):.3f}", flush=True)

    cache_dir = out / "runs/v32_nodino/cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"W_stiefel_cnx": W, "train": {"q32": q32_tr, "cnx_gray": tr_f["cnx_gray"]},
                "holdout": {"q32": q32_ho, "cnx_gray": ho_f["cnx_gray"]},
                "gram_leak_audit": {"old_cnx_gram_leak": round(acc_old, 4),
                                    "stiefel_q32_gram_leak": round(acc_new, 4),
                                    "max_gram_identity_err": gram_err}}, cache_dir / "cnx_stiefel_cache.pt")
    torch.save({"k_sub": k_sub, "feat_dim": 417,
                "feat_spec": "Oklab(27) + Haar(6) + ConvNeXtTiny_Stage3_RGB_Mean(384)",
                "raw_mean": raw_mean.squeeze(0), "raw_std": raw_std.squeeze(0),
                "norm_417_all": norm_417.half(),
                "sub_raw417": torch.stack(sub_raw), "sub_scene": torch.stack(sub_scene),
                "sub_exemplar_z": torch.stack(sub_ex), "core_idx_per_style": core_idx},
               cache_dir / "k8_cnx417_bank.pt")

    g = torch.Generator().manual_seed(SEED_V32 + 100)
    per_style = []
    for s in range(len(styles)):
        idx = (sid == s).nonzero().flatten()
        idx = idx[torch.randperm(len(idx), generator=g)[:64]]
        per_style.append(raw_417[idx])
    stacked = torch.stack(per_style)
    flat = stacked.flatten(0, 1)
    torch.save({"raw_stats": ((stacked - flat.mean(0)) / flat.std(0, unbiased=False).clamp_min(0.01)).mean(1)},
               cache_dir / "ecore_raw_stats_cnx417.pt")
    print(f"[cnx] wrote {cache_dir}", flush=True)
    return cache_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--styles", required=True)
    ap.add_argument("--train-per-style", type=int, default=880)
    ap.add_argument("--hold-per-style", type=int, default=60)
    ap.add_argument("--core-bank", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--stage", choices=("cache", "cnx", "a3", "all"), default="all")
    args = ap.parse_args()
    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    if len(styles) != 5:
        raise SystemExit("this replica expects five closed styles")
    out = Path(args.out)
    t0 = time.time()
    cache_path = out / "runs/v18/cache/ccf_pool_cache.pt"
    if args.stage in {"cache", "all"}:
        cache_path = build_cache(Path(args.data_root), styles, out,
                                 train_per_style=args.train_per_style,
                                 hold_per_style=args.hold_per_style, device=args.device)
    if args.stage in {"cnx", "all"}:
        build_cnx(cache_path, out, args.device)
    if args.stage in {"a3", "all"}:
        build_a3_priors(cache_path, out, args.device, args.core_bank)
    print(f"[adapt] done in {time.time() - t0:.0f}s")


@torch.no_grad()
def build_a3_priors(cache_path: Path, out: Path, device: str, core_bank_path: str) -> Path:
    """Write per-style A3 priors on the selected train-only CNX cores."""
    from exp.v34_frontier.stage_a_startpoint import _py_unit_vec, decompose_py_luma

    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    tr = cache["train"]
    w_luma = cache["luma_proj"]["w"].float()
    w_hat = (w_luma / w_luma.norm().clamp_min(1e-8)).view(4, 1)
    p_y = w_hat @ w_hat.T
    p_c = torch.eye(4) - p_y
    u_y = _py_unit_vec(p_y)
    core_bank = torch.load(Path(core_bank_path), map_location="cpu", weights_only=False)
    z = tr["z"].float()
    n = len(core_bank["core_idx_per_style"])
    mu_low, std_low, mu_c, std_c = [], [], [], []
    for s in range(n):
        zs = z[core_bank["core_idx_per_style"][s].long()].to(device)
        l_low, _, _ = decompose_py_luma(zs, p_y.to(device))
        s_low = torch.einsum("c,bchw->bhw", u_y.to(device), l_low).unsqueeze(1)
        mu_low.append(s_low.mean().view(1, 1, 1))
        std_low.append(s_low.std(dim=(2, 3), unbiased=False).mean().view(1, 1, 1))
        zc = torch.einsum("ij,bjhw->bihw", p_c.to(device), zs)
        mu_c.append(zc.mean(dim=(0, 2, 3)).view(4, 1, 1))
        std_c.append(zc.std(dim=(2, 3), unbiased=False).mean(dim=0).view(4, 1, 1))
    priors = {"P_Y": p_y, "P_C": p_c, "u_y": u_y,
              "mu_low_1d": torch.stack(mu_low), "std_low_1d": torch.stack(std_low),
              "mu_c": torch.stack(mu_c), "std_c": torch.stack(std_c)}
    path = out / "runs/deploy_bundle_v35/a3_priors.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(priors, path)
    print(f"[a3] wrote {path}", flush=True)
    return path


if __name__ == "__main__":
    main()
