"""Prepare per-substyle (tid=0,1,2) zero-leakage cache and A3/K8 conditioning assets."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from exp.v20.submode_patchswd import _kmeans_unit
from exp.v25.r14_e2e_benchmark import load_a0_encoder
from exp.v32_nodino.cnx_layout import ConvNeXtTinyStage3Extractor
from exp.v34_frontier.stage_a_startpoint import _py_unit_vec, decompose_py_luma
from src.shanshui.prepare import _encode_image_batch, _load_tiny_conditioning_basis
from src.shanshui_styles import STYLES, STYLE_TIDS, collect_images, resolve_repo_path, validate_substyle_config
from src.utils.runtime import sanitize_cuda_env, seed_all


def _md5_file(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _discover_curated_splits(curated_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load curated/{train,val,test}/{ink_wash,light_crimson,blue_green} & photo/{train,test} with leak audit."""
    train_paint_paths: list[Path] = []
    train_paint_tids: list[int] = []
    val_paint_by_style: dict[str, list[Path]] = {}
    test_paint_by_style: dict[str, list[Path]] = {}
    counts: dict[str, Any] = {"paintings": {}, "photos": {}}

    seen_hashes: dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        for style in STYLES:
            d = curated_root / split_name / style
            imgs = collect_images(d) if d.is_dir() else []
            for p in imgs:
                h = _md5_file(p)
                prev = seen_hashes.get(h)
                if prev is not None and prev != split_name:
                    raise RuntimeError(f"MD5 split leakage for {p}: already present in {prev} and {split_name}")
                seen_hashes.setdefault(h, split_name)
            counts["paintings"].setdefault(style, {})[split_name] = len(imgs)
            if split_name == "train":
                tid = STYLE_TIDS[style]
                train_paint_paths.extend(imgs)
                train_paint_tids.extend([tid] * len(imgs))
            elif split_name == "val":
                val_paint_by_style[style] = imgs
            else:
                test_paint_by_style[style] = imgs

    for style in STYLES:
        if counts["paintings"][style]["train"] == 0:
            raise FileNotFoundError(f"Missing curated training paintings for style={style} under {curated_root / 'train' / style}")
        if counts["paintings"][style]["test"] == 0:
            raise FileNotFoundError(f"Missing curated test paintings for style={style} under {curated_root / 'test' / style}")

    train_photos = collect_images(curated_root / "photo" / "train")
    test_photos = collect_images(curated_root / "photo" / "test")
    if not train_photos or not test_photos:
        raise FileNotFoundError(f"Missing curated photo/{{train,test}} under {curated_root / 'photo'}")

    photo_hashes = {_md5_file(p) for p in test_photos}
    overlap_photos = [p for p in train_photos if _md5_file(p) in photo_hashes]
    if overlap_photos:
        raise RuntimeError(f"Detected {len(overlap_photos)} MD5 duplicate photos across train and test")

    counts["photos"] = {"train": len(train_photos), "test": len(test_photos)}
    splits = {
        "train_paintings": train_paint_paths,
        "train_paint_tids": train_paint_tids,
        "val_paintings_by_style": val_paint_by_style,
        "test_paintings_by_style": test_paint_by_style,
        "train_photos": train_photos,
        "test_photos": test_photos,
    }
    return splits, counts


def prepare_substyle_cache(cfg: dict[str, Any], *, force: bool = False) -> Path:
    """Encode curated 3-substyle paintings & photos and fit per-tid A3/K8 conditioning assets."""
    validate_substyle_config(cfg)
    out_dir = resolve_repo_path(cfg["output_dir"])
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "substyles_cache.pt"
    manifest_path = cache_dir / "manifest.json"
    if cache_path.is_file() and not force:
        print(f"[Prepare] Reusing {cache_path}", flush=True)
        return cache_path

    sanitize_cuda_env()
    seed_all(int(cfg["seed"]))
    device = str(cfg.get("device", "cuda:0"))
    curated_root = resolve_repo_path(cfg["data_root"])
    splits, counts = _discover_curated_splits(curated_root)
    print(f"[Prepare] Curated counts: {json.dumps(counts, ensure_ascii=False)}", flush=True)

    w_stiefel, w_luma, b_luma = _load_tiny_conditioning_basis(cfg)
    w_stiefel_d, w_luma_d, b_luma_d = w_stiefel.to(device), w_luma.to(device), b_luma.to(device)
    bank = torch.load(resolve_repo_path(cfg["assets"]["k8_bank"]), map_location="cpu", weights_only=False)
    b_mean = bank["raw_mean"].float()
    b_std = bank["raw_std"].float().clamp_min(0.01)

    basis_p = cfg["e"].get("basis_ckpt") or cfg["assets"]["basis_ckpt"]
    ec_ck = torch.load(resolve_repo_path(basis_p), map_location="cpu", weights_only=False)
    p_y_basis = ec_ck["priors"]["P_Y"].float()
    p_c_basis = ec_ck["priors"]["P_C"].float()
    u_y_vec = _py_unit_vec(p_y_basis)
    orig_raw_stats = ec_ck["raw_stats"].float()
    del ec_ck

    a0 = load_a0_encoder(device)
    cnx_ext = ConvNeXtTinyStage3Extractor(device=device).eval()
    crop_ar = bool(cfg.get("crop_extreme_ar", True))

    print("[Prepare] Encoding curated train paintings (all 3 sub-styles)...", flush=True)
    tr_paint = _encode_image_batch(
        splits["train_paintings"], a0=a0, cnx_ext=cnx_ext,
        w_stiefel=w_stiefel_d, w_luma=w_luma_d, b_luma=b_luma_d,
        with_proxy_y16=True, with_style_417=True, with_c64=True, device=device, crop_extreme_ar=crop_ar,
    )
    print("[Prepare] Encoding curated train photos...", flush=True)
    tr_photo = _encode_image_batch(
        splits["train_photos"], a0=a0, cnx_ext=cnx_ext,
        w_stiefel=w_stiefel_d, w_luma=w_luma_d, b_luma=b_luma_d,
        with_proxy_y16=False, with_style_417=False, with_c64=True, device=device, crop_extreme_ar=crop_ar,
    )
    print("[Prepare] Encoding curated test photos...", flush=True)
    te_photo = _encode_image_batch(
        splits["test_photos"], a0=a0, cnx_ext=cnx_ext,
        w_stiefel=w_stiefel_d, w_luma=w_luma_d, b_luma=b_luma_d,
        with_proxy_y16=False, with_style_417=False, with_c64=True, device=device, crop_extreme_ar=crop_ar,
    )
    del a0, cnx_ext
    gc.collect()
    torch.cuda.empty_cache()

    paint_tid = torch.tensor(splits["train_paint_tids"], dtype=torch.long)
    norm_417 = (tr_paint["raw_417"] - b_mean) / b_std
    sc_all = F.normalize(F.avg_pool2d(tr_paint["cg"].float(), 4).flatten(1), dim=-1)

    # Fit per-tid K=8 submode bank, raw_stats, ec_priors, and a3_priors (slots 0, 1, 2 ONLY)
    sub_raw = torch.zeros_like(bank["sub_raw417"].float())
    sub_sc = torch.zeros_like(bank["sub_scene"].float())
    raw_stats = torch.zeros_like(orig_raw_stats)
    mu_c = torch.zeros(5, 4, 1, 1)
    std_c = torch.ones(5, 4, 1, 1)
    mu_low_1d = torch.zeros(5, 1, 1, 1)
    std_low_1d = torch.ones(5, 1, 1, 1)

    z_tr_f = tr_paint["z"].float()
    l_low, _, _ = decompose_py_luma(z_tr_f, p_y_basis)
    sl_s = torch.einsum("c,bchw->bhw", u_y_vec, l_low).unsqueeze(1)
    zc_s = torch.einsum("ij,bjhw->bihw", p_c_basis, z_tr_f)

    per_style_stats = {}
    for tid_idx, style in enumerate(STYLES):
        m_tid = paint_tid == tid_idx
        n_sub = int(m_tid.sum())
        n417_t = norm_417[m_tid]
        sc_t = sc_all[m_tid]
        raw_stats[tid_idx] = n417_t.mean(0)

        _, assign = _kmeans_unit(F.normalize(n417_t, dim=-1), k=8, iters=35, seed=int(cfg["seed"]) + tid_idx)
        for k in range(8):
            mk = assign == k
            if mk.sum() == 0:
                sub_raw[tid_idx, k] = n417_t.mean(0)
                sub_sc[tid_idx, k] = F.normalize(sc_t.mean(0), dim=0)
            else:
                sub_raw[tid_idx, k] = n417_t[mk].mean(0)
                sub_sc[tid_idx, k] = F.normalize(sc_t[mk].mean(0), dim=0)

        sl_t = sl_s[m_tid]
        zc_t = zc_s[m_tid]
        mu_c[tid_idx] = zc_t.mean(dim=(2, 3), keepdim=True).mean(dim=0, keepdim=True)[0]
        std_c[tid_idx] = zc_t.std(dim=(2, 3), keepdim=True, unbiased=False).mean(dim=0, keepdim=True)[0].clamp_min(1e-4)
        mu_low_1d[tid_idx] = sl_t.mean(dim=(2, 3), keepdim=True).mean(dim=0, keepdim=True)[0]
        std_low_1d[tid_idx] = sl_t.std(dim=(2, 3), keepdim=True, unbiased=False).mean(dim=0, keepdim=True)[0].clamp_min(1e-4)

        per_style_stats[style] = {
            "tid": tid_idx,
            "n_train": n_sub,
            "mu_low_1d": round(float(mu_low_1d[tid_idx].item()), 4),
            "std_low_1d": round(float(std_low_1d[tid_idx].item()), 4),
            "k8_sizes": [int((assign == k).sum()) for k in range(8)],
        }

    ec_priors = {"P_Y": p_y_basis, "P_C": p_c_basis, "mu_c": mu_c, "std_c": std_c}
    a3_priors = {**ec_priors, "u_y": u_y_vec, "mu_low_1d": mu_low_1d, "std_low_1d": std_low_1d}

    payload = {
        "styles": list(STYLES),
        "style_tids": dict(STYLE_TIDS),
        "train_paint": {**tr_paint, "norm_417": norm_417.half(), "tid": paint_tid},
        "train_photo": tr_photo,
        "test_photo": te_photo,
        "paths": {
            "train_paintings": [str(p) for p in splits["train_paintings"]],
            "train_paint_tids": splits["train_paint_tids"],
            "val_paintings_by_style": {k: [str(p) for p in v] for k, v in splits["val_paintings_by_style"].items()},
            "test_paintings_by_style": {k: [str(p) for p in v] for k, v in splits["test_paintings_by_style"].items()},
            "train_photos": [str(p) for p in splits["train_photos"]],
            "test_photos": [str(p) for p in splits["test_photos"]],
        },
        "luma_proj": {"w": w_luma, "b": b_luma},
        "shanshui_bank": {"sub_raw417": sub_raw, "sub_scene": sub_sc.half()},
        "raw_stats": raw_stats,
        "ec_priors": ec_priors,
        "a3_priors": a3_priors,
    }
    tmp = cache_path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(cache_path)

    manifest = {"counts": counts, "per_style_stats": per_style_stats}
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Prepare] Saved {cache_path} | per_style={json.dumps(per_style_stats, ensure_ascii=False)}", flush=True)
    return cache_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    prepare_substyle_cache(cfg, force=args.force)
