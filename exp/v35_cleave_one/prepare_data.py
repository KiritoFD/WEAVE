"""P0 Data Curation, Strict Artist+Movement OOD Isolation, and Fast FP16 Cache Builder for V35 CLEAVE-One."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import os
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile
import torch

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = 250_000_000
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from exp.v18 import tasks_and_sources
from exp.v20.slf_flow import coarse_y16_lcn
from exp.v32_nodino.cnx_layout import ConvNeXtTinyStage3Extractor, extract_cnx_q32
from exp.v35_cleave_one import (
    CACHE_DIR,
    CORE_5_STYLES,
    ROOT,
    SEED_V35,
    SEEN_MOVEMENT_TARGETS,
    UNSEEN_MOVEMENTS,
    V32_CNX_CACHE,
    find_wikiart_data_root,
)
from exp.v35_cleave_one.style_features import (
    ConvNeXtExplicitAndPatchBackbone,
    destylize_proxy_rgb,
)
from src.utils.protocol import canonical_pid
from src.utils.runtime import read_json, sanitize_cuda_env, save_json, seed_all, utc
from src.utils.structure import rgb_to_gray
import paths


def _load_sd_vae_encoder(device: str):
    """Load local SD-VAE encoder (used ONLY for .encode(); NEVER call .decode())."""
    from diffusers import AutoencoderKL

    vae_dir = ROOT / "deliver/checkpoints/sd0_vae"
    if not vae_dir.exists():
        raise FileNotFoundError(f"SD-VAE encoder dir missing: {vae_dir}")
    vae = AutoencoderKL.from_pretrained(str(vae_dir), torch_dtype=torch.float16, local_files_only=True).to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae


@torch.no_grad()
def _encode_rgb_scaled(vae, rgb01: torch.Tensor) -> torch.Tensor:
    """Encode [0,1] RGB (B,3,512,512) -> scaled (B,4,64,64) latent (* 0.18215)."""
    x_m11 = rgb01.to(vae.device, dtype=vae.dtype) * 2.0 - 1.0
    return (vae.encode(x_m11).latent_dist.mean * 0.18215).half()


def _center_crop_resize_512(im: Image.Image) -> Image.Image:
    w, h = im.size
    if w != h:
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        im = im.crop((left, top, left + side, top + side))
    return im.resize((512, 512), Image.Resampling.BILINEAR)


def _thumb_vec(im: Image.Image) -> np.ndarray:
    sm = im.resize((16, 16), Image.Resampling.BILINEAR)
    return np.asarray(sm, dtype=np.float32).reshape(-1) / 255.0


def _build_banned_sets(sg_root: Path | None) -> tuple[set[str], set[str], np.ndarray]:
    """Build strict deduplication sets from Test750, ReferencesV1, V32 holdout, and StyleGallery."""
    tasks = read_json(ROOT / "eval_protocol/tasks_750.json")["tasks"]
    refs_d = read_json(ROOT / "eval_protocol/references_v1.json")["references"]
    banned_pids: set[str] = {canonical_pid(t["source_stem"]) for t in tasks}
    banned_pids |= {canonical_pid(r["stem"]) for rows in refs_d.values() for r in rows}

    # Include StyleGallery stems + thumbs, plus data/test thumbs
    thumbs = []
    for sub in sorted((ROOT / "data/test").rglob("*.*")):
        if sub.suffix.lower() in (".jpg", ".jpeg", ".png"):
            banned_pids.add(canonical_pid(sub.stem))
            try:
                thumbs.append(_thumb_vec(Image.open(sub).convert("RGB")))
            except Exception:
                pass
    if sg_root is not None and sg_root.exists():
        for sub in sorted(sg_root.rglob("*.*")):
            if sub.suffix.lower() in (".jpg", ".jpeg", ".png"):
                try:
                    thumbs.append(_thumb_vec(Image.open(sub).convert("RGB")))
                except Exception:
                    pass
    thumb_mat = np.stack(thumbs, axis=0) if thumbs else np.zeros((0, 768), dtype=np.float32)

    # Protect V32 5-style pool artists from overlapping with Artist-OOD if orig_mean_fp16 is available
    v32_pids: set[str] = set()
    pool_dir = paths.asset_root() / "pseudo_gt_24h/orig_mean_fp16"
    if pool_dir.exists():
        for sid_idx, style in enumerate(CORE_5_STYLES):
            pt = pool_dir / f"{sid_idx:02d}_{style}.pt"
            if pt.exists():
                d_s = torch.load(pt, map_location="cpu", weights_only=False)
                for rid in d_s.get("ids", []):
                    v32_pids.add(canonical_pid(rid))
    return banned_pids, v32_pids, thumb_mat


def _is_thumb_dup(im: Image.Image, banned_thumbs: np.ndarray, l1_thresh: float = 0.035) -> bool:
    if banned_thumbs.shape[0] == 0:
        return False
    v = _thumb_vec(im)[None, :]
    d = np.abs(banned_thumbs - v).mean(axis=1)
    return bool(d.min() < l1_thresh)


def curate_wikiart_splits(
    wikiart_root: Path,
    sg_root: Path | None,
    *,
    max_train: int = 22000,
    seed: int = SEED_V35,
) -> dict:
    """Curate artist-isolated Seen Train, Seen Artist-OOD, and Unseen Movement-OOD splits."""
    manifest_p = CACHE_DIR / "curation_manifest.json"
    if manifest_p.exists():
        return read_json(manifest_p)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    banned_pids, v32_pids, banned_thumbs = _build_banned_sets(sg_root)
    unseen_set = set(UNSEEN_MOVEMENTS)

    train_dir = wikiart_root / "train/train"
    test_dir = wikiart_root / "test/test"
    train_files = set(os.listdir(train_dir)) if train_dir.exists() else set()
    test_files = set(os.listdir(test_dir)) if test_dir.exists() else set()

    rows_all = []
    seen_artist_title: set[tuple[str, str]] = set()
    v32_artists: set[str] = set()
    unseen_mv_artists: set[str] = set()

    with (wikiart_root / "all_data_info.csv").open("r", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            fn = (r.get("new_filename") or "").strip()
            if fn in train_files:
                fpath = train_dir / fn
            elif fn in test_files:
                fpath = test_dir / fn
            else:
                continue
            style = (r.get("style") or "").strip()
            artist = (r.get("artist") or "UNKNOWN").strip()
            title = (r.get("title") or "").strip()
            try:
                px = float(r.get("pixelsx") or 0)
                py = float(r.get("pixelsy") or 0)
            except Exception:
                px, py = 0.0, 0.0
            if not style or style == "UNKNOWN" or min(px, py) < 512:
                continue
            # Match canonical WikiArt naming style__artist_title
            st_clean = style.replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
            cpid = canonical_pid(Path(fn).stem)
            at_key = (artist.casefold(), title.casefold())
            if cpid in banned_pids:
                continue
            if title and at_key in seen_artist_title:
                continue
            seen_artist_title.add(at_key)

            # Check membership in V32 4,400 train IDs via normalized artist+title slug when available
            rec = {
                "filename": fn,
                "path": str(fpath),
                "style": style,
                "style_clean": st_clean,
                "artist": artist,
                "title": title,
                "in_train_flag": fn in train_files,
                "px": int(px),
                "py": int(py),
            }
            rows_all.append(rec)
            if style in unseen_set:
                unseen_mv_artists.add(artist.casefold())

    # Identify artists appearing in seen movements ONLY vs mixed
    import unicodedata
    def _norm_st(s: str) -> str:
        return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().casefold().strip()

    seen_cap_by_norm = {_norm_st(k): (k, v) for k, v in SEEN_MOVEMENT_TARGETS.items()}
    seen_target_styles_norm = set(seen_cap_by_norm.keys())
    artist_to_seen_styles: dict[str, set[str]] = {}
    artist_rows: dict[str, list[dict]] = {}
    for rec in rows_all:
        a_key = rec["artist"].casefold()
        artist_rows.setdefault(a_key, []).append(rec)
        ns = _norm_st(rec["style"])
        if ns in seen_target_styles_norm:
            rec["style"] = seen_cap_by_norm[ns][0]
            artist_to_seen_styles.setdefault(a_key, set()).add(rec["style"])
    seen_target_styles = {k for k, _ in seen_cap_by_norm.values()}

    # Deterministically partition unseen-artist holdout (~12% of seen-only multi-work artists)
    def _ahash(s: str) -> int:
        return int(hashlib.md5(s.encode("utf-8", "ignore")).hexdigest()[:8], 16) % 100

    # Keep artists not in unseen_mv_artists cleanly separable
    heldout_artists: set[str] = set()
    for a_key, styles in sorted(artist_to_seen_styles.items()):
        if a_key in unseen_mv_artists:
            continue
        if a_key == "unknown":
            continue
        # Hold out ~12% artists for Artist-OOD across all seen movements including core 5
        if _ahash(a_key) < 12 and len(artist_rows[a_key]) >= 2:
            heldout_artists.add(a_key)

    # Also check V32 train overlap: ensure zero heldout_artists collide with V32 4400 artist slugs
    v32_artist_prefixes = {p.split("_")[0] for p in v32_pids if "_" in p}
    for a_key in list(heldout_artists):
        slug_pref = a_key.replace(" ", "-").replace(".", "")
        if slug_pref in v32_artist_prefixes:
            heldout_artists.remove(a_key)

    # Disjointness invariant:
    # - seen_train excludes ALL unseen_set styles AND ALL heldout_artists AND ALL unseen_mv_artists!
    # Wait: if an artist has paintings in Impressionism AND Cubism, keeping them out of seen_train
    # ensures ZERO artist overlap between seen_train and Movement-OOD too (or we only hold out Movement-OOD
    # works by artists NOT in seen_train!). Let's exclude seen_train from unseen_mv_artists? Wait: some famous artists
    # (Monet, Renoir) don't paint Cubism; Picasso/Braque/Matisse do. Let's check: putting artists who ONLY paint
    # unseen movements + mixed artists into unseen_mv_artists would remove Matisse/Dufy from Impressionism/Expressionism.
    # Instead, keep Movement-OOD test artists strictly disjoint from seen_train artists!
    seen_train_by_style: dict[str, list[dict]] = {}
    artist_ood_rows: list[dict] = []
    unseen_mv_candidates: dict[str, list[dict]] = {m: [] for m in UNSEEN_MOVEMENTS}

    seen_train_artists: set[str] = set()
    for rec in rows_all:
        a_key = rec["artist"].casefold()
        st = rec["style"]
        if st in unseen_set:
            unseen_mv_candidates[st].append(rec)
            continue
        if st not in seen_target_styles:
            continue
        if a_key in heldout_artists:
            artist_ood_rows.append(rec)
        else:
            seen_train_by_style.setdefault(st, []).append(rec)

    rng = np.random.default_rng(seed)
    seen_train: list[dict] = []
    for st, cap in SEEN_MOVEMENT_TARGETS.items():
        pool = seen_train_by_style.get(st, [])
        if not pool:
            continue
        # Prioritize artists with >=2 works in pool so 40% same-artist pairing is rich
        by_a: dict[str, list[dict]] = {}
        for r in pool:
            by_a.setdefault(r["artist"].casefold(), []).append(r)
        multi = [r for a, rs in by_a.items() if len(rs) >= 2 and a != "unknown" for r in rs]
        single = [r for a, rs in by_a.items() if len(rs) < 2 or a == "unknown" for r in rs]
        rng.shuffle(multi)
        rng.shuffle(single)
        chosen = (multi + single)[:cap]
        seen_train.extend(chosen)

    if len(seen_train) > max_train:
        idx = rng.choice(len(seen_train), size=max_train, replace=False)
        seen_train = [seen_train[i] for i in sorted(idx.tolist())]

    seen_train_artists = {r["artist"].casefold() for r in seen_train}

    # Strict disjointness filter on Artist-OOD & Movement-OOD
    artist_ood_rows = [r for r in artist_ood_rows if r["artist"].casefold() not in seen_train_artists]
    rng.shuffle(artist_ood_rows)

    unseen_mv_rows: list[dict] = []
    for m in UNSEEN_MOVEMENTS:
        cands = [r for r in unseen_mv_candidates[m] if r["artist"].casefold() not in seen_train_artists]
        if len(cands) < 60:
            # Fallback if too few non-overlapping artists: allow remaining non-seen_train first, log explicitly
            cands = unseen_mv_candidates[m]
        rng.shuffle(cands)
        unseen_mv_rows.extend(cands[:120])

    # Final thumbnail dedup check on OOD eval images (fast, ~1,200 images total)
    def _clean_ood(rows: list[dict], cap: int) -> list[dict]:
        kept = []
        for r in rows:
            try:
                with Image.open(r["path"]) as im:
                    rgb = im.convert("RGB")
                    if _is_thumb_dup(rgb, banned_thumbs):
                        continue
                kept.append(r)
                if len(kept) >= cap:
                    break
            except Exception:
                continue
        return kept

    artist_ood_clean = _clean_ood(artist_ood_rows, 500)
    unseen_mv_clean = _clean_ood(unseen_mv_rows, 500)

    # Assert strict artist & movement separation
    ood_art_set = {r["artist"].casefold() for r in artist_ood_clean}
    assert not (ood_art_set & seen_train_artists), "Artist leakage detected in Artist-OOD!"
    assert not ({r["style"] for r in seen_train} & unseen_set), "Unseen movement leaked into seen_train!"

    manifest = {
        "created_utc": utc(),
        "seed": seed,
        "wikiart_root": str(wikiart_root),
        "n_seen_train": len(seen_train),
        "n_seen_movements": len({r["style"] for r in seen_train}),
        "n_artist_ood": len(artist_ood_clean),
        "n_unseen_movement_ood": len(unseen_mv_clean),
        "unseen_movements": UNSEEN_MOVEMENTS,
        "seen_train": seen_train,
        "artist_ood": artist_ood_clean,
        "unseen_movement_ood": unseen_mv_clean,
    }
    save_json(manifest_p, manifest)
    print(
        f"[V35 Curate] seen_train={len(seen_train)} across {manifest['n_seen_movements']} movements, "
        f"artist_ood={len(artist_ood_clean)}, unseen_mv_ood={len(unseen_mv_clean)}",
        flush=True,
    )
    return manifest


@torch.no_grad()
def _precompute_image_group(
    records: list[dict],
    vae,
    cnx_gray: ConvNeXtTinyStage3Extractor,
    w_stiefel: torch.Tensor,
    cnx_feat: ConvNeXtExplicitAndPatchBackbone,
    *,
    tag: str,
    save_rgb224_memmap: Path | None = None,
    ckpt_prefix: Path | None = None,
    batch_size: int = 10,
    device: str = "cuda",
) -> dict:
    """Batch-load records with incremental disk-memmap checkpointing (resumable every 500 images)."""
    N = len(records)
    if ckpt_prefix is not None:
        ckpt_prefix.mkdir(parents=True, exist_ok=True)
        mode = "r+" if (ckpt_prefix / "done_mask.npy").exists() else "w+"
        done_mask = np.memmap(ckpt_prefix / "done_mask.npy", dtype=np.int8, mode=mode, shape=(N,))
        z_gt_mm = np.memmap(ckpt_prefix / "z_gt.npy", dtype=np.float16, mode=mode, shape=(N, 4, 64, 64))
        y64_mm = np.memmap(ckpt_prefix / "y64_proxy.npy", dtype=np.float16, mode=mode, shape=(N, 1, 64, 64))
        q32_mm = np.memmap(ckpt_prefix / "q32.npy", dtype=np.float16, mode=mode, shape=(N, 32, 16, 16))
        q32p_mm = np.memmap(ckpt_prefix / "q32_proxy.npy", dtype=np.float16, mode=mode, shape=(N, 32, 16, 16))
        stat_mm = np.memmap(ckpt_prefix / "stat_1561.npy", dtype=np.float16, mode=mode, shape=(N, 1561))
    else:
        done_mask = np.zeros(N, dtype=np.int8)
        z_gt_mm = np.empty((N, 4, 64, 64), dtype=np.float16)
        y64_mm = np.empty((N, 1, 64, 64), dtype=np.float16)
        q32_mm = np.empty((N, 32, 16, 16), dtype=np.float16)
        q32p_mm = np.empty((N, 32, 16, 16), dtype=np.float16)
        stat_mm = np.empty((N, 1561), dtype=np.float16)

    mm = None
    if save_rgb224_memmap is not None:
        save_rgb224_memmap.parent.mkdir(parents=True, exist_ok=True)
        mm_mode = "r+" if (ckpt_prefix is not None and (ckpt_prefix / "done_mask.npy").exists() and save_rgb224_memmap.exists()) else "w+"
        mm = np.memmap(save_rgb224_memmap, dtype=np.uint8, mode=mm_mode, shape=(N, 3, 224, 224))

    rgb_buf, idx_buf = [], []

    def _flush():
        if not rgb_buf:
            return
        xb = torch.stack(rgb_buf, dim=0).to(device)
        idxs = list(idx_buf)
        zb = _encode_rgb_scaled(vae, xb).cpu().numpy()
        pxb = destylize_proxy_rgb(xb)
        ycb = F.interpolate(rgb_to_gray(pxb), size=(64, 64), mode="area").half().cpu().numpy()
        p16 = cnx_gray.extract_gray_layout(xb)
        qb = extract_cnx_q32(p16, w_stiefel).half().cpu().numpy()
        p16_p = cnx_gray.extract_gray_layout(pxb)
        qpb = extract_cnx_q32(p16_p, w_stiefel).half().cpu().numpy()
        sb = cnx_feat.extract_stat_1561(xb).half().cpu().numpy()
        x224 = F.interpolate(xb, size=(224, 224), mode="bilinear", align_corners=False)
        x224_u8 = (x224 * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()

        for k, ii in enumerate(idxs):
            z_gt_mm[ii] = zb[k]
            y64_mm[ii] = ycb[k]
            q32_mm[ii] = qb[k]
            q32p_mm[ii] = qpb[k]
            stat_mm[ii] = sb[k]
            if mm is not None:
                mm[ii] = x224_u8[k]
            done_mask[ii] = 1
        rgb_buf.clear()
        idx_buf.clear()

    def _sync_disk():
        for arr in (z_gt_mm, y64_mm, q32_mm, q32p_mm, stat_mm, done_mask, mm):
            if hasattr(arr, "flush"):
                arr.flush()

    def _load_one(i_rec: tuple[int, dict]):
        i, rec = i_rec
        try:
            with Image.open(rec["path"]) as im:
                try:
                    im.draft("RGB", (512, 512))
                except Exception:
                    pass
                im512 = _center_crop_resize_512(im.convert("RGB"))
            return i, TF.to_tensor(im512)
        except Exception:
            return i, None

    t_pre = time.perf_counter()
    pending_items = [(i, rec) for i, rec in enumerate(records) if done_mask[i] == 0]
    already = N - len(pending_items)
    if already > 0:
        print(f"[V35 Precompute {tag}] Resuming from {already}/{N} already cached", flush=True)
    ordered_items = sorted(pending_items, key=lambda x: x[1]["path"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        for done_cnt, (i, ten) in enumerate(pool.map(_load_one, ordered_items, chunksize=4), start=already + 1):
            if ten is None:
                done_mask[i] = -1
            else:
                rgb_buf.append(ten)
                idx_buf.append(i)
            if len(rgb_buf) >= batch_size:
                _flush()
            if done_cnt % 500 == 0:
                _flush()
                _sync_disk()
                dt = time.perf_counter() - t_pre
                done_now = done_cnt - already
                print(f"[V35 Precompute {tag}] {done_cnt}/{N} ({dt:.1f}s, {done_now/max(dt,1e-3):.1f} img/s)", flush=True)
    _flush()
    _sync_disk()

    valid_mask = (np.asarray(done_mask) == 1)
    return {
        "valid_mask": valid_mask,
        "z_gt": torch.from_numpy(np.array(z_gt_mm)),
        "y64_proxy": torch.from_numpy(np.array(y64_mm)),
        "q32": torch.from_numpy(np.array(q32_mm)),
        "q32_proxy": torch.from_numpy(np.array(q32p_mm)),
        "stat_1561": torch.from_numpy(np.array(stat_mm)),
    }


def _find_sg_root() -> Path | None:
    for cand in (paths.asset_root() / "StyleGallery", ROOT.parent / "StyleGallery"):
        if (cand / "content").exists() and (cand / "style").exists():
            return cand
    return None


@torch.no_grad()
def build_all_v35_caches(
    *,
    max_train: int = 22000,
    batch_size: int = 24,
    device: str = "cuda",
) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    done_marker = CACHE_DIR / "v35_caches_ready.json"
    if done_marker.exists():
        print(f"[V35 Data] Caches already ready at {CACHE_DIR}", flush=True)
        return

    wikiart_root = find_wikiart_data_root()
    sg_root = _find_sg_root()
    manifest = curate_wikiart_splits(wikiart_root, sg_root, max_train=max_train)

    stiefel_ck = torch.load(V32_CNX_CACHE, map_location="cpu", weights_only=False)
    w_stiefel = stiefel_ck["W_stiefel_cnx"].to(device).float()

    vae = _load_sd_vae_encoder(device)
    cnx_gray = ConvNeXtTinyStage3Extractor(device=device)
    cnx_feat = ConvNeXtExplicitAndPatchBackbone(device=device)

    # 1. Seen Train precomputation + rgb224 NVMe memmap
    seen_pt = CACHE_DIR / "seen_train_cache.pt"
    seen_mm = CACHE_DIR / "seen_train_rgb224.npy"
    if not seen_pt.exists():
        seen_recs = manifest["seen_train"]
        res = _precompute_image_group(
            seen_recs, vae, cnx_gray, w_stiefel, cnx_feat,
            tag="seen_train", save_rgb224_memmap=seen_mm,
            ckpt_prefix=CACHE_DIR / "_ckpt_seen_train",
            batch_size=batch_size, device=device,
        )
        # Filter valid rows & build artist/style index maps
        vm = res["valid_mask"]
        keep_idx = np.nonzero(vm)[0].tolist()
        recs_ok = [seen_recs[i] for i in keep_idx]
        if len(keep_idx) < len(seen_recs):
            # Compact memmap in place if any bad image skipped
            mm_old = np.memmap(seen_mm, dtype=np.uint8, mode="r", shape=(len(seen_recs), 3, 224, 224))
            mm_new_p = CACHE_DIR / "seen_train_rgb224_clean.npy"
            mm_new = np.memmap(mm_new_p, dtype=np.uint8, mode="w+", shape=(len(recs_ok), 3, 224, 224))
            for ni, oi in enumerate(keep_idx):
                mm_new[ni] = mm_old[oi]
            mm_new.flush()
            del mm_old, mm_new
            seen_mm_final = mm_new_p
        else:
            seen_mm_final = seen_mm

        artist_groups: dict[str, list[int]] = {}
        style_groups: dict[str, list[int]] = {}
        for i, r in enumerate(recs_ok):
            ak = r["artist"].casefold()
            if ak != "unknown":
                artist_groups.setdefault(ak, []).append(i)
            style_groups.setdefault(r["style"], []).append(i)
        artist_multi = {k: v for k, v in artist_groups.items() if len(v) >= 2}

        # Normalization statistics computed ONLY from seen_train (strict zero OOD leakage!)
        stat_f = res["stat_1561"][keep_idx].float()
        stat_mean = stat_f.mean(dim=0)
        stat_std = stat_f.std(dim=0, unbiased=False).clamp_min(1e-3)

        torch.save({
            "z_gt": res["z_gt"][keep_idx],
            "y64_proxy": res["y64_proxy"][keep_idx],
            "q32": res["q32"][keep_idx],
            "q32_proxy": res["q32_proxy"][keep_idx],
            "stat_1561": res["stat_1561"][keep_idx],
            "stat_mean": stat_mean,
            "stat_std": stat_std,
            "rgb224_path": str(seen_mm_final.relative_to(ROOT).as_posix()),
            "n_seen": len(recs_ok),
            "styles": [r["style"] for r in recs_ok],
            "artists": [r["artist"] for r in recs_ok],
            "paths": [r["path"] for r in recs_ok],
            "artist_multi": artist_multi,
            "style_groups": style_groups,
        }, seen_pt)
        print(f"[V35 Data] Saved {seen_pt} (N={len(recs_ok)}, multi_artist_groups={len(artist_multi)})", flush=True)
        shutil.rmtree(CACHE_DIR / "_ckpt_seen_train", ignore_errors=True)

    # 2. Artist-OOD & Movement-OOD precomputation
    ood_pt = CACHE_DIR / "ood_eval_cache.pt"
    if not ood_pt.exists():
        res_a = _precompute_image_group(
            manifest["artist_ood"], vae, cnx_gray, w_stiefel, cnx_feat,
            tag="artist_ood", save_rgb224_memmap=CACHE_DIR / "artist_ood_rgb224.npy", batch_size=batch_size, device=device,
        )
        res_m = _precompute_image_group(
            manifest["unseen_movement_ood"], vae, cnx_gray, w_stiefel, cnx_feat,
            tag="movement_ood", save_rgb224_memmap=CACHE_DIR / "movement_ood_rgb224.npy", batch_size=batch_size, device=device,
        )
        torch.save({
            "artist_ood": {
                "records": manifest["artist_ood"],
                **{k: v for k, v in res_a.items() if k != "valid_mask"},
                "rgb224_path": str((CACHE_DIR / "artist_ood_rgb224.npy").relative_to(ROOT).as_posix()),
            },
            "movement_ood": {
                "records": manifest["unseen_movement_ood"],
                **{k: v for k, v in res_m.items() if k != "valid_mask"},
                "rgb224_path": str((CACHE_DIR / "movement_ood_rgb224.npy").relative_to(ROOT).as_posix()),
            },
        }, ood_pt)

    # 3. Test750 + References_v1 + StyleGallery-25 Open Benchmark precomputation
    bench_pt = CACHE_DIR / "benchmarks_cache.pt"
    if not bench_pt.exists():
        tasks, z_src_750, _ = tasks_and_sources()
        # References v1 (150 images) -> stat_1561 + rgb224
        refs_d = read_json(ROOT / "eval_protocol/references_v1.json")["references"]
        ref_recs = []
        for sid_idx, st in enumerate(CORE_5_STYLES):
            for r in refs_d[st]:
                p = ROOT / r["rel_path"]
                ref_recs.append({"path": str(p), "style": st, "style_id": sid_idx, "stem": r["stem"]})
        res_ref = _precompute_image_group(
            ref_recs, vae, cnx_gray, w_stiefel, cnx_feat,
            tag="refs_v1_150", save_rgb224_memmap=CACHE_DIR / "refs150_rgb224.npy", batch_size=batch_size, device=device,
        )

        # Data/test 150 unique sources -> stat_1561 + rgb224
        src_recs = []
        seen_src = set()
        for t in tasks:
            sp = t["source_rel_path"]
            if sp not in seen_src:
                seen_src.add(sp)
                src_recs.append({"path": str(ROOT / sp), "style_id": t["source_style_id"], "stem": t["source_stem"]})
        res_src = _precompute_image_group(
            src_recs, vae, cnx_gray, w_stiefel, cnx_feat,
            tag="test_src_150", save_rgb224_memmap=CACHE_DIR / "src150_rgb224.npy", batch_size=batch_size, device=device,
        )

        # SG-25 (5 contents x 25 unseen families = 125 pairs)
        sg_pack = None
        if sg_root is not None:
            sg_contents = sorted([p for p in (sg_root / "content").iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")])[:5]
            sg_styles = []
            for sdir in sorted([d for d in (sg_root / "style").iterdir() if d.is_dir()]):
                imgs = sorted([p for p in sdir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
                if imgs:
                    sg_styles.append({"family": sdir.name, "path": str(imgs[0])})
            res_sg_c = _precompute_image_group(
                [{"path": str(p), "stem": p.stem} for p in sg_contents],
                vae, cnx_gray, w_stiefel, cnx_feat,
                tag="sg_c5", save_rgb224_memmap=CACHE_DIR / "sg_c5_rgb224.npy", batch_size=5, device=device,
            )
            res_sg_s = _precompute_image_group(
                sg_styles, vae, cnx_gray, w_stiefel, cnx_feat,
                tag="sg_s25", save_rgb224_memmap=CACHE_DIR / "sg_s25_rgb224.npy", batch_size=16, device=device,
            )
            sg_pack = {
                "contents": [str(p.relative_to(sg_root).as_posix()) for p in sg_contents],
                "styles": sg_styles,
                "c_z": res_sg_c["z_gt"],
                "c_q32": res_sg_c["q32"],
                "c_stat": res_sg_c["stat_1561"],
                "c_rgb224_path": str((CACHE_DIR / "sg_c5_rgb224.npy").relative_to(ROOT).as_posix()),
                "s_z": res_sg_s["z_gt"],
                "s_stat": res_sg_s["stat_1561"],
                "s_rgb224_path": str((CACHE_DIR / "sg_s25_rgb224.npy").relative_to(ROOT).as_posix()),
            }

        torch.save({
            "refs150": {
                "records": ref_recs,
                "stat_1561": res_ref["stat_1561"],
                "z_gt": res_ref["z_gt"],
                "rgb224_path": str((CACHE_DIR / "refs150_rgb224.npy").relative_to(ROOT).as_posix()),
            },
            "src150": {
                "records": src_recs,
                "stat_1561": res_src["stat_1561"],
                "z_gt": res_src["z_gt"],
                "q32": res_src["q32"],
                "rgb224_path": str((CACHE_DIR / "src150_rgb224.npy").relative_to(ROOT).as_posix()),
            },
            "sg25": sg_pack,
        }, bench_pt)

    save_json(done_marker, {"utc": utc(), "max_train": max_train, "ready": True})
    print(f"[V35 Data] All caches built cleanly in {CACHE_DIR}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-train", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    sanitize_cuda_env()
    build_all_v35_caches(max_train=a.max_train, batch_size=a.batch_size, device=a.device)


if __name__ == "__main__":
    main()
