"""Prepare zero-leakage Shan-shui training/eval cache and conditioning assets."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

from exp.v20.slf_flow import project_latent_y16_lcn
from exp.v20.submode_patchswd import _kmeans_unit
from exp.v21.stiefel_ref_cache import stiefel_polar_quotient
from exp.v25.r14_e2e_benchmark import load_a0_encoder
from exp.v27_single.train_prism1plus import haar_signature
from exp.v32_nodino.cnx_layout import ConvNeXtTinyStage3Extractor
from exp.v34_frontier.stage_a_startpoint import _py_unit_vec, decompose_py_luma
from src.shanshui import (
    HELD_OUT_ART_REFS,
    SHOWCASE_PHOTOS,
    collect_images,
    load_rgb512,
    resolve_repo_path,
)
from src.utils.runtime import sanitize_cuda_env, seed_all
from src.utils.structure import extract_color_fiber_27d, rgb_to_oklab, rgb_to_structure_64


def _oklab_to_srgb(L: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    l_ = L + 0.3963377774 * ab[:, 0:1] + 0.2158037573 * ab[:, 1:2]
    m_ = L - 0.1055613458 * ab[:, 0:1] - 0.0638541728 * ab[:, 1:2]
    s_ = L - 0.0894841775 * ab[:, 0:1] - 1.2914855480 * ab[:, 1:2]
    l3, m3, s3 = l_ ** 3, m_ ** 3, s_ ** 3
    r = +4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3
    g = -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3
    b = -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3
    lin = torch.cat([r, g, b], dim=1).clamp(0.0, 1.0)
    return torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * torch.pow(lin.clamp_min(1e-6), 1.0 / 2.4) - 0.055).clamp(0.0, 1.0)


@torch.no_grad()
def destylize_proxy_rgb(rgb01: torch.Tensor, *, gen: torch.Generator | None = None) -> torch.Tensor:
    """Create a photo-like structure-preserving, style-perturbed proxy in [0, 1]."""
    x = rgb01.float().clamp(0.0, 1.0)
    B, _, H, W = x.shape
    dev = x.device
    lab = rgb_to_oklab(x)
    L, ab = lab[:, 0:1], lab[:, 1:3]

    ab_mu = ab.mean(dim=(2, 3), keepdim=True)
    ab_sd = ab.std(dim=(2, 3), keepdim=True, unbiased=False).clamp_min(1e-3)
    ab_norm = ((ab - ab_mu) / ab_sd).clamp(-4.0, 4.0)
    tgt_mu = torch.empty(B, 2, 1, 1, device=dev).uniform_(-0.04, 0.04, generator=gen)
    tgt_sd = torch.empty(B, 2, 1, 1, device=dev).uniform_(0.008, 0.045, generator=gen)
    ab_out = ab_norm * tgt_sd + tgt_mu

    L_s = F.interpolate(F.avg_pool2d(L, 4, 4), size=(H, W), mode="bilinear", align_corners=False)
    L_mid = F.interpolate(F.avg_pool2d(L, 2, 2), size=(H, W), mode="bilinear", align_corners=False)
    detail = L - L_mid
    edge_gate = (detail.abs() * 8.0).clamp(0.0, 1.0)
    L_ep = 0.60 * L_mid + 0.40 * L_s + 0.25 * edge_gate * detail

    L_bg = F.interpolate(F.avg_pool2d(L_ep, 16, 16), size=(H, W), mode="bilinear", align_corners=False)
    L_local = L_ep - L_bg
    mu_t = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.42, 0.58, generator=gen)
    bg_scale = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.45, 0.90, generator=gen)
    lc_scale = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.72, 1.22, generator=gen)
    L_out = (mu_t + bg_scale * (L_bg - L_bg.mean(dim=(2, 3), keepdim=True)) + lc_scale * L_local)

    raw_noise = torch.randn(B, 1, H, W, device=dev, generator=gen)
    hf_noise = raw_noise - F.interpolate(F.avg_pool2d(raw_noise, 4, 4), size=(H, W), mode="bilinear", align_corners=False)
    hf_amp = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.015, 0.040, generator=gen)
    return _oklab_to_srgb((L_out + hf_amp * hf_noise).clamp(0.02, 0.98), ab_out)


def unpack_nested_archives(data_root: Path) -> None:
    """Extract top-level and nested museum .zip archives under data_root."""
    for _ in range(3):
        extracted_any = False
        for zp in sorted(data_root.rglob("*.zip")):
            target_dir = zp.with_suffix("")
            if target_dir.is_dir() and any(
                f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} for f in target_dir.rglob("*") if f.is_file()
            ):
                continue
            target_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zp) as zf:
                zf.extractall(target_dir)
            extracted_any = True
        if not extracted_any:
            break


def _dedup_by_md5(paths: list[Path], seen: set[str] | None = None) -> list[Path]:
    if seen is None:
        seen = set()
    kept: list[Path] = []
    for p in paths:
        digest = hashlib.md5(p.read_bytes()).hexdigest()
        if digest not in seen:
            seen.add(digest)
            kept.append(p)
    return kept


def _find_wash_ink_scenery_dir(data_root: Path) -> Path | None:
    wash_root = data_root / "wash_ink_dataset_fin"
    if not wash_root.is_dir():
        return None
    if (wash_root / "scenery").is_dir():
        return wash_root / "scenery"
    return next((d for d in sorted(wash_root.rglob("scenery")) if d.is_dir()), None)


_BAD_PHOTO_KEYWORDS = ("plantb", "alley", "street", "city", "house", "bridge", "temple")


def _filter_photos(paths: list[Path], fc: dict[str, Any]) -> list[Path]:
    if not fc.get("enabled", False):
        return paths
    min_edge = int(fc.get("photo_min_edge", 300))
    min_gm = float(fc.get("photo_min_geomean", 384.0))
    max_ar = float(fc.get("photo_max_ar", 2.6))
    max_sat = float(fc.get("photo_max_sat", 0.28))
    kept: list[Path] = []
    for p in paths:
        if any(k in p.name.lower() for k in _BAD_PHOTO_KEYWORDS):
            continue
        with Image.open(p) as im:
            w, h = im.size
            if min(w, h) < min_edge or (w * h) ** 0.5 < min_gm:
                continue
            if max(w / max(1, h), h / max(1, w)) > max_ar:
                continue
            arr = np.asarray(im.convert("RGB").resize((64, 64)), dtype=np.float32) / 255.0
        if float((arr.max(axis=2) - arr.min(axis=2)).mean()) > max_sat:
            continue
        kept.append(p)
    return kept


def _filter_paintings(paths: list[Path], fc: dict[str, Any]) -> list[Path]:
    if not fc.get("enabled", False):
        return paths
    min_edge = int(fc.get("paint_min_edge", 360))
    min_y = float(fc.get("paint_min_y", 0.28))
    max_sat = float(fc.get("paint_max_sat", 0.22))
    kept: list[Path] = []
    for p in paths:
        with Image.open(p) as im:
            w, h = im.size
            if min(w, h) < min_edge:
                continue
            arr = np.asarray(im.convert("RGB").resize((64, 64)), dtype=np.float32) / 255.0
        if float(arr.mean()) < min_y:
            continue
        if float((arr.max(axis=2) - arr.min(axis=2)).mean()) > max_sat:
            continue
        kept.append(p)
    return kept


def _discover_splits(data_root: Path, cfg: dict[str, Any]) -> tuple[dict[str, list[Path]], dict[str, dict[str, int]]]:
    split_cfg = cfg["split"]
    fc = cfg.get("clean_filter", {})
    n_test_photos = int(split_cfg["n_test_photos"])
    n_test_art = int(split_cfg["n_test_art_style"])
    n_test_clp = int(split_cfg["n_test_clp"])
    n_test_wash_b = int(split_cfg.get("n_test_wash_b", 0))

    # 1. Photos: Chinese_art_dataset (main + others) + optional wash_ink/trainA,testA
    art_root = data_root / "Chinese_art_dataset"
    main_photos = _filter_photos(collect_images(art_root / "content_images" / "main"), fc)
    other_photos = _filter_photos(collect_images(art_root / "content_images" / "others"), fc)
    name_to_main = {p.name: p for p in main_photos}
    test_art_photos = [name_to_main[nm] for nm in SHOWCASE_PHOTOS if nm in name_to_main]
    for p in main_photos:
        if p not in test_art_photos and len(test_art_photos) < n_test_photos:
            test_art_photos.append(p)
    test_art_photo_set = set(test_art_photos)
    train_art_photos = [p for p in main_photos if p not in test_art_photo_set] + other_photos

    scenery_dir = _find_wash_ink_scenery_dir(data_root)
    wash_train_photos: list[Path] = []
    wash_test_photos: list[Path] = []
    wash_train_paintings: list[Path] = []
    wash_test_paintings: list[Path] = []
    if scenery_dir is not None:
        if not fc.get("exclude_wash_a", False):
            wash_train_photos = _filter_photos([p for p in collect_images(scenery_dir / "trainA") if not p.name.startswith("f_")], fc)
            wash_test_photos = _filter_photos([p for p in collect_images(scenery_dir / "testA") if not p.name.startswith("f_")], fc)
        wash_b_all = _filter_paintings([p for p in collect_images(scenery_dir / "trainB") if not p.name.startswith("f_")], fc)
        if not fc.get("exclude_wash_test_b", False):
            wash_test_paintings = _filter_paintings([p for p in collect_images(scenery_dir / "testB") if not p.name.startswith("f_")], fc)
            wash_train_paintings = wash_b_all
        elif n_test_wash_b > 0 and len(wash_b_all) > n_test_wash_b:
            stride_wb = max(1, len(wash_b_all) // n_test_wash_b)
            wash_test_paintings = wash_b_all[::stride_wb][:n_test_wash_b]
            wb_test_set = set(wash_test_paintings)
            wash_train_paintings = [p for p in wash_b_all if p not in wb_test_set]
        else:
            wash_train_paintings = wash_b_all

    seen_photo_md5: set[str] = set()
    nature_train_photos: list[Path] = []
    nature_test_photos: list[Path] = []
    nature_dir_rel = str(fc.get("nature_clean_dir", "")).strip()
    n_test_nature = int(split_cfg.get("n_test_nature", 0))
    if nature_dir_rel:
        nature_dir = resolve_repo_path(nature_dir_rel)
        if nature_dir.is_dir():
            nat_all = collect_images(nature_dir)
            if n_test_nature > 0 and len(nat_all) > n_test_nature:
                st_nat = max(1, len(nat_all) // n_test_nature)
                nature_test_photos = nat_all[::st_nat][:n_test_nature]
                nat_te_set = set(nature_test_photos)
                nature_train_photos = [p for p in nat_all if p not in nat_te_set]
            else:
                nature_train_photos = nat_all

    test_art_photos = _dedup_by_md5(test_art_photos, seen_photo_md5)
    nature_test_photos = _dedup_by_md5(nature_test_photos, seen_photo_md5)
    wash_test_photos = _dedup_by_md5(wash_test_photos, seen_photo_md5)
    train_art_photos = _dedup_by_md5(train_art_photos, seen_photo_md5)
    nature_train_photos = _dedup_by_md5(nature_train_photos, seen_photo_md5)
    wash_train_photos = _dedup_by_md5(wash_train_photos, seen_photo_md5)

    # 2. Paintings: Chinese_art_dataset/style_images + Chinese-Landscape-Painting-Dataset-main
    #    + wash_ink_dataset_fin/scenery/trainB (+ optional extra painting dirs)
    art_styles = _dedup_by_md5(_filter_paintings(collect_images(art_root / "style_images"), fc))
    test_art = [p for p in art_styles if p.name in HELD_OUT_ART_REFS]
    for p in art_styles:
        if p not in test_art and len(test_art) < n_test_art:
            test_art.append(p)
    train_art = [p for p in art_styles if p not in set(test_art)]

    clp_paintings_dir = data_root / "Chinese-Landscape-Painting-Dataset-main"
    clp_raw = [p for p in collect_images(clp_paintings_dir) if p.name not in {"dataset-samples.jpg", "paper-figure.jpg"}]
    clp_all = _dedup_by_md5(_filter_paintings(clp_raw, fc))
    stride = max(1, len(clp_all) // max(1, n_test_clp))
    test_clp = clp_all[::stride][:n_test_clp]
    test_clp_set = set(test_clp)
    train_clp = [p for p in clp_all if p not in test_clp_set]

    skip_dirs = {"Chinese_art_dataset", "Chinese-Landscape-Painting-Dataset-main", "wash_ink_dataset_fin"}
    extra_paintings: list[Path] = []
    if not fc.get("exclude_extra_paintings", False):
        for sub in sorted(data_root.iterdir()):
            if not sub.is_dir() or sub.name in skip_dirs:
                continue
            extra_paintings.extend(collect_images(sub))
        extra_paintings = _dedup_by_md5(_filter_paintings(extra_paintings, fc))

    n_test_extra = min(int(split_cfg.get("n_test_extra", 100)), len(extra_paintings) // 5)
    if n_test_extra > 0:
        stride_ex = max(1, len(extra_paintings) // n_test_extra)
        test_extra = extra_paintings[::stride_ex][:n_test_extra]
        test_ex_set = set(test_extra)
        train_extra = [p for p in extra_paintings if p not in test_ex_set]
    else:
        test_extra, train_extra = [], extra_paintings

    seen_paint_md5: set[str] = set()
    test_art = _dedup_by_md5(test_art, seen_paint_md5)
    test_clp = _dedup_by_md5(test_clp, seen_paint_md5)
    test_extra = _dedup_by_md5(test_extra, seen_paint_md5)
    wash_test_paintings = _dedup_by_md5(wash_test_paintings, seen_paint_md5)

    train_art = _dedup_by_md5(train_art, seen_paint_md5)
    train_clp = _dedup_by_md5(train_clp, seen_paint_md5)
    train_extra = _dedup_by_md5(train_extra, seen_paint_md5)
    wash_train_paintings = _dedup_by_md5(wash_train_paintings, seen_paint_md5)

    splits = {
        "train_paintings": train_art + train_clp + train_extra + wash_train_paintings,
        "test_paintings": test_art + test_clp + test_extra + wash_test_paintings,
        "train_photos": train_art_photos + nature_train_photos + wash_train_photos,
        "test_photos": test_art_photos + nature_test_photos + wash_test_photos,
    }
    breakdown = {
        "photos_train": {
            "Chinese_art_dataset": len(train_art_photos),
            "nature_clean": len(nature_train_photos),
            "wash_ink_scenery_trainA": len(wash_train_photos),
        },
        "photos_test": {
            "Chinese_art_dataset_main": len(test_art_photos),
            "nature_clean_test": len(nature_test_photos),
            "wash_ink_scenery_testA": len(wash_test_photos),
        },
        "paintings_train": {
            "Chinese_art_dataset_style": len(train_art),
            "Chinese_Landscape_Painting_Dataset": len(train_clp),
            "chinese_landscape_paintings_extra": len(train_extra),
            "wash_ink_scenery_trainB": len(wash_train_paintings),
        },
        "paintings_test": {
            "Chinese_art_dataset_style": len(test_art),
            "Chinese_Landscape_Painting_Dataset": len(test_clp),
            "chinese_landscape_paintings_extra": len(test_extra),
            "wash_ink_scenery_testB": len(wash_test_paintings),
        },
    }
    return splits, breakdown


def _load_tiny_conditioning_basis(cfg: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tiny_p = resolve_repo_path(cfg["assets"]["tiny_tensors"])
    if tiny_p.is_file():
        tiny = torch.load(tiny_p, map_location="cpu", weights_only=False)
        return (
            tiny["W_stiefel_cnx"].float(),
            tiny["luma_proj"]["w"].float(),
            torch.as_tensor(tiny["luma_proj"]["b"], dtype=torch.float32),
        )
    st = torch.load(resolve_repo_path("runs/v32_nodino/cache/cnx_stiefel_cache.pt"), map_location="cpu", weights_only=False)
    v18 = torch.load(resolve_repo_path("runs/v18/cache/ccf_pool_cache.pt"), map_location="cpu", weights_only=False)
    return (
        st["W_stiefel_cnx"].float(),
        v18["luma_proj"]["w"].float(),
        torch.as_tensor(v18["luma_proj"]["b"], dtype=torch.float32),
    )


@torch.no_grad()
def _encode_image_batch(
    paths: list[Path],
    *,
    a0,
    cnx_ext: ConvNeXtTinyStage3Extractor,
    w_stiefel: torch.Tensor,
    w_luma: torch.Tensor,
    b_luma: torch.Tensor,
    with_proxy_y16: bool,
    with_style_417: bool,
    with_c64: bool,
    device: str,
    crop_extreme_ar: bool = False,
    batch_size: int = 32,
    seed: int = 20261202,
) -> dict[str, torch.Tensor]:
    z_l, y16_l, y16_px_l, q32_l, cg_l, v417_l, c64_l = [], [], [], [], [], [], []
    px_gen = torch.Generator(device=device).manual_seed(seed)
    for s in range(0, len(paths), batch_size):
        grp = paths[s:s + batch_size]
        xb = torch.stack([load_rgb512(p, crop_extreme_ar=crop_extreme_ar) for p in grp], 0).to(device)
        z = (a0.encode(xb.half() * 2.0 - 1.0).latent_dist.mean * 0.18215).float()
        y16 = project_latent_y16_lcn(z, w_luma, b_luma)
        p16 = cnx_ext.extract_gray_layout(xb)
        q32 = stiefel_polar_quotient(p16, w_stiefel)
        z_l.append(z.half().cpu())
        y16_l.append(y16.half().cpu())
        q32_l.append(q32.half().cpu())
        cg_l.append(p16.half().cpu())
        if with_c64:
            c64_l.append(rgb_to_structure_64(xb).half().cpu())
        if with_proxy_y16:
            px = destylize_proxy_rgb(xb, gen=px_gen)
            z_px = (a0.encode(px.half() * 2.0 - 1.0).latent_dist.mean * 0.18215).float()
            y16_px_l.append(project_latent_y16_lcn(z_px, w_luma, b_luma).half().cpu())
        if with_style_417:
            v417 = torch.cat([
                extract_color_fiber_27d(xb),
                haar_signature(xb),
                cnx_ext.extract_rgb_style_mean(xb),
            ], dim=1)
            v417_l.append(v417.float().cpu())
        if (s // batch_size) % 25 == 0:
            print(f"    encoded {min(s + batch_size, len(paths))}/{len(paths)}", flush=True)

    out: dict[str, torch.Tensor] = {
        "z": torch.cat(z_l, 0),
        "y16": torch.cat(y16_l, 0),
        "q32": torch.cat(q32_l, 0),
        "cg": torch.cat(cg_l, 0),
    }
    if with_c64:
        out["c64"] = torch.cat(c64_l, 0)
    if with_proxy_y16:
        out["y16_proxy"] = torch.cat(y16_px_l, 0)
    if with_style_417:
        out["raw_417"] = torch.cat(v417_l, 0)
    return out


def prepare_shanshui_cache(cfg: dict[str, Any], *, force: bool = False) -> Path:
    """Build or reuse the complete Shan-shui training/eval cache."""
    out_dir = resolve_repo_path(cfg["output_dir"])
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "shanshui_cache.pt"
    manifest_path = cache_dir / "manifest.json"
    if cache_path.is_file() and not force:
        print(f"[Prepare] Reusing {cache_path}", flush=True)
        return cache_path

    sanitize_cuda_env()
    seed_all(int(cfg["seed"]))
    device = str(cfg.get("device", "cuda:0"))
    data_root = resolve_repo_path(cfg["data_root"])
    unpack_nested_archives(data_root)
    splits, breakdown = _discover_splits(data_root, cfg)
    print(
        f"[Prepare] train_paintings={len(splits['train_paintings'])}, "
        f"test_paintings={len(splits['test_paintings'])}, "
        f"train_photos={len(splits['train_photos'])}, "
        f"test_photos={len(splits['test_photos'])}\n"
        f"[Prepare] breakdown={json.dumps(breakdown, ensure_ascii=False)}",
        flush=True,
    )

    w_stiefel, w_luma, b_luma = _load_tiny_conditioning_basis(cfg)
    w_stiefel_d, w_luma_d, b_luma_d = w_stiefel.to(device), w_luma.to(device), b_luma.to(device)
    bank = torch.load(resolve_repo_path(cfg["assets"]["k8_bank"]), map_location="cpu", weights_only=False)
    b_mean = bank["raw_mean"].float()
    b_std = bank["raw_std"].float().clamp_min(0.01)

    basis_p = cfg["e"].get("basis_ckpt") or cfg["e"]["warmstart_ckpt"]
    ec_ck = torch.load(resolve_repo_path(basis_p), map_location="cpu", weights_only=False)
    p_y_basis = ec_ck["priors"]["P_Y"].float()
    p_c_basis = ec_ck["priors"]["P_C"].float()
    u_y_vec = _py_unit_vec(p_y_basis)
    orig_raw_stats = ec_ck["raw_stats"].float()
    del ec_ck

    a0 = load_a0_encoder(device)
    cnx_ext = ConvNeXtTinyStage3Extractor(device=device).eval()

    crop_ar = bool(cfg.get("clean_filter", {}).get("crop_extreme_ar", False))
    print("[Prepare] Encoding train_paintings...", flush=True)
    tr_paint = _encode_image_batch(
        splits["train_paintings"], a0=a0, cnx_ext=cnx_ext,
        w_stiefel=w_stiefel_d, w_luma=w_luma_d, b_luma=b_luma_d,
        with_proxy_y16=True, with_style_417=True, with_c64=True, device=device, crop_extreme_ar=crop_ar,
    )
    print("[Prepare] Encoding train_photos...", flush=True)
    tr_photo = _encode_image_batch(
        splits["train_photos"], a0=a0, cnx_ext=cnx_ext,
        w_stiefel=w_stiefel_d, w_luma=w_luma_d, b_luma=b_luma_d,
        with_proxy_y16=False, with_style_417=False, with_c64=True, device=device, crop_extreme_ar=crop_ar,
    )
    print("[Prepare] Encoding test_photos...", flush=True)
    te_photo = _encode_image_batch(
        splits["test_photos"], a0=a0, cnx_ext=cnx_ext,
        w_stiefel=w_stiefel_d, w_luma=w_luma_d, b_luma=b_luma_d,
        with_proxy_y16=False, with_style_417=False, with_c64=True, device=device, crop_extreme_ar=crop_ar,
    )
    del a0, cnx_ext
    gc.collect()
    torch.cuda.empty_cache()

    # Fit Shan-shui K=8 bank & A3 priors strictly on train_paintings
    tid_slot = int(cfg["tid_slot"])
    norm_417 = (tr_paint["raw_417"] - b_mean) / b_std
    _, assign = _kmeans_unit(F.normalize(norm_417, dim=-1), k=8, iters=35, seed=int(cfg["seed"]))
    sc_all = F.normalize(F.avg_pool2d(tr_paint["cg"].float(), 4).flatten(1), dim=-1)
    sub_raw = bank["sub_raw417"].float().clone()
    sub_sc = bank["sub_scene"].float().clone()
    for k in range(8):
        m = assign == k
        if m.sum() == 0:
            sub_raw[tid_slot, k] = norm_417.mean(0)
            sub_sc[tid_slot, k] = F.normalize(sc_all.mean(0), dim=0)
        else:
            sub_raw[tid_slot, k] = norm_417[m].mean(0)
            sub_sc[tid_slot, k] = F.normalize(sc_all[m].mean(0), dim=0)

    # E-Core raw_stats: replicate class-normalized Shan-shui mean into tid_slot
    raw_stats = orig_raw_stats.clone()
    raw_stats[tid_slot] = norm_417.mean(0)

    z_tr_f = tr_paint["z"].float()
    l_low, _, _ = decompose_py_luma(z_tr_f, p_y_basis)
    sl_s = torch.einsum("c,bchw->bhw", u_y_vec, l_low).unsqueeze(1)
    zc_s = torch.einsum("ij,bjhw->bihw", p_c_basis, z_tr_f)

    # Build 5-slot priors so existing build_pcore_startpoint & UnifiedHybridUNet work natively
    ec_priors = {
        "P_Y": p_y_basis,
        "P_C": p_c_basis,
        "mu_c": zc_s.mean(dim=(2, 3), keepdim=True).mean(dim=0, keepdim=True).repeat(5, 1, 1, 1),
        "std_c": zc_s.std(dim=(2, 3), keepdim=True, unbiased=False).mean(dim=0, keepdim=True).repeat(5, 1, 1, 1),
    }
    a3_priors = {
        **ec_priors,
        "u_y": u_y_vec,
        "mu_low_1d": sl_s.mean(dim=(2, 3), keepdim=True).mean(dim=0, keepdim=True).repeat(5, 1, 1, 1),
        "std_low_1d": sl_s.std(dim=(2, 3), keepdim=True, unbiased=False).mean(dim=0, keepdim=True).repeat(5, 1, 1, 1),
    }

    payload = {
        "train_paint": {**tr_paint, "norm_417": norm_417.half()},
        "train_photo": tr_photo,
        "test_photo": te_photo,
        "paths": {k: [str(p) for p in v] for k, v in splits.items()},
        "luma_proj": {"w": w_luma, "b": b_luma},
        "shanshui_bank": {"sub_raw417": sub_raw, "sub_scene": sub_sc.half()},
        "raw_stats": raw_stats,
        "ec_priors": ec_priors,
        "a3_priors": a3_priors,
        "tid_slot": tid_slot,
    }
    tmp = cache_path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(cache_path)

    manifest = {
        "counts": {k: len(v) for k, v in splits.items()},
        "breakdown": breakdown,
        "tid_slot": tid_slot,
        "a3_stats": {
            "mu_low_1d": round(float(a3_priors["mu_low_1d"][tid_slot].item()), 4),
            "std_low_1d": round(float(a3_priors["std_low_1d"][tid_slot].item()), 4),
        },
        "k8_cluster_sizes": [int((assign == k).sum()) for k in range(8)],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Prepare] Saved {cache_path} ({manifest['counts']})", flush=True)
    return cache_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    prepare_shanshui_cache(cfg, force=args.force)
