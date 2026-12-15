"""Migrate HELIOS training/eval assets into a new VAE latent space.

Builds an isolated asset set for the V2 (style-CE) VAE:
  * new V18 train/holdout latent + structure/luma cache (4,400 / 300)
  * new Test750 source structure cache + Q32 (750 task rows)
  * fixed ConvNeXt/Stiefel Q32, K8 bank, E raw stats, A3 priors
  * E-Core V22 teacher pool bridged through old S10B decode -> new VAE encode
  * P-Core Pool C with z_real replaced by new train latents
  * asset manifest with SHA-256 identities and latent health statistics

The source row identity/order is verified against the frozen source index and
the old V18 cache before any tensor is written. Existing submitted assets are
never overwritten: outputs are written below the requested isolated root.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True

SCALING = 0.18215


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _resolve(root: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else root / p


def _rgb_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as im:
        rgb = im.convert("RGB").resize((512, 512), Image.BICUBIC)
        arr = np.array(rgb, dtype=np.uint8, copy=True)
    return torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float().div_(127.5).sub_(1.0)


class _PathDataset(Dataset):
    def __init__(self, paths: list[Path]):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return _rgb_tensor(self.paths[i])


class _NewEncoder:
    def __init__(self, path: Path, device: str):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        for key in ("encoder", "quant_conv", "config"):
            if key not in ck:
                raise ValueError(f"new encoder checkpoint missing {key}")
        a0 = AutoencoderKL.from_config(ck["config"])
        a0.encoder.load_state_dict(ck["encoder"], strict=True)
        a0.quant_conv.load_state_dict(ck["quant_conv"], strict=True)
        self.encoder = a0.encoder.to(device).eval()
        self.quant_conv = a0.quant_conv.to(device).eval()
        for p in list(self.encoder.parameters()) + list(self.quant_conv.parameters()):
            p.requires_grad_(False)
        self.device = device

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.encoder(x)
            post = DiagonalGaussianDistribution(self.quant_conv(h))
            z = post.mean.float() * SCALING
        return z.half()


def encode_paths(paths: list[Path], encoder: _NewEncoder, *, batch: int = 32,
                 workers: int = 8) -> torch.Tensor:
    loader = DataLoader(_PathDataset(paths), batch_size=batch, shuffle=False,
                        num_workers=workers, pin_memory=True, prefetch_factor=2 if workers else None)
    out = []
    t0 = time.time()
    for i, x in enumerate(loader):
        z = encoder.encode(x.to(encoder.device, non_blocking=True)).cpu()
        out.append(z)
        if (i + 1) % 20 == 0:
            print(f"  [encode] {min((i+1)*batch, len(paths))}/{len(paths)} "
                  f"{time.time()-t0:.0f}s", flush=True)
    return torch.cat(out, 0)


@torch.no_grad()
def bridge_latents(z_old_scaled: torch.Tensor, old_dec, encoder: _NewEncoder, *,
                   device: str, batch: int = 8) -> torch.Tensor:
    from src.utils import decode_s10
    out = []
    t0 = time.time()
    for st in range(0, len(z_old_scaled), batch):
        zb = z_old_scaled[st:st + batch].to(device).float()
        rgb = decode_s10(old_dec, zb, dtype=torch.bfloat16, batch=len(zb),
                         output_cpu=False).clamp(0.0, 1.0)
        x = rgb.float() * 2.0 - 1.0
        z_new = encoder.encode(x).cpu()
        out.append(z_new)
        if (st // batch + 1) % 20 == 0:
            print(f"  [bridge] {min(st+batch, len(z_old_scaled))}/{len(z_old_scaled)} "
                  f"{time.time()-t0:.0f}s", flush=True)
    return torch.cat(out, 0)


@torch.no_grad()
def extract_features(z_scaled: torch.Tensor, dec, cnx_ext, device: str, *, batch: int = 16):
    from src.utils import decode_s10
    from src.utils.structure import extract_color_fiber_27d, rgb_to_gray, rgb_to_structure_64
    from exp.v27_single.train_prism1plus import haar_signature
    c64_l, y64_l, gray_l, rgbm_l, haar_l, col_l = [], [], [], [], [], []
    t0 = time.time()
    for st in range(0, len(z_scaled), batch):
        zb = z_scaled[st:st + batch].to(device).float()
        rgb = decode_s10(dec, zb, dtype=torch.bfloat16, batch=len(zb),
                         output_cpu=False).clamp(0.0, 1.0)
        c64_l.append(rgb_to_structure_64(rgb).cpu().half())
        y64_l.append(F.avg_pool2d(rgb_to_gray(rgb), kernel_size=8, stride=8).cpu().half())
        gray_l.append(cnx_ext.extract_gray_layout(rgb).cpu().half())
        rgbm_l.append(cnx_ext.extract_rgb_style_mean(rgb).cpu().float())
        haar_l.append(haar_signature(rgb).cpu().float())
        col_l.append(extract_color_fiber_27d(rgb).cpu().float())
        if (st // batch + 1) % 40 == 0:
            print(f"  [features] {min(st+batch, len(z_scaled))}/{len(z_scaled)} "
                  f"{time.time()-t0:.0f}s", flush=True)
    return {
        "c_64": torch.cat(c64_l, 0),
        "y_64": torch.cat(y64_l, 0),
        "cnx_gray": torch.cat(gray_l, 0),
        "cnx_rgb_mean": torch.cat(rgbm_l, 0),
        "haar_6": torch.cat(haar_l, 0),
        "col_27": torch.cat(col_l, 0),
    }


def latent_stats(z: torch.Tensor) -> dict:
    zf = z.float()
    flat = zf.flatten(1)
    step = max(1, flat.numel() // 200_000)
    qflat = flat.reshape(-1)[::step]
    ch = zf.permute(1, 0, 2, 3).reshape(4, -1)
    cov = (ch @ ch.T) / ch.shape[1]
    return {
        "mean": round(float(zf.mean()), 6),
        "std": round(float(zf.std()), 6),
        "rms": round(float(zf.pow(2).mean().sqrt()), 6),
        "ch_mean": [round(float(v), 6) for v in zf.mean(dim=(0, 2, 3))],
        "ch_std": [round(float(v), 6) for v in zf.std(dim=(0, 2, 3), unbiased=False)],
        "ch_cov": [[round(float(v), 6) for v in row] for row in cov],
        "q01": round(float(qflat.quantile(0.01)), 5),
        "q99": round(float(qflat.quantile(0.99)), 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--experiment-dir", default="runs/vae_helios/v2_style_ce_7k")
    ap.add_argument("--source-index", default="runs/vae_helios/v2_style_ce_7k/source_image_index.json")
    ap.add_argument("--numeric-image-root", default="/root/Workspace/data/wikiart")
    ap.add_argument("--d5-image-root", default="assets/source_images/sha256")
    ap.add_argument("--old-v18", default="/root/Workspace/WEAVE/runs/v18/cache/ccf_pool_cache.pt")
    ap.add_argument("--old-teacher", default="/root/Workspace/WEAVE/runs/v28_unified/pools/pool_V22_clean.pt")
    ap.add_argument("--old-pool-c", default="runs/vae_helios/v2_style_ce_7k/old_assets/pool_c_p11_min.pt")
    ap.add_argument("--old-cnx", default="runs/vae_helios/v2_style_ce_7k/old_assets/final_cnx_assets.pt")
    ap.add_argument("--old-s10", default="deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt")
    ap.add_argument("--new-encoder", default="runs/vae_helios/v2_style_ce_7k/exports/step7000_vae_encoder.pt")
    ap.add_argument("--new-decoder", default="runs/vae_helios/v2_style_ce_7k/exports/step7000_s10b_decoder.pt")
    ap.add_argument("--tasks", default="eval_protocol/tasks_750.json")
    ap.add_argument("--old-n2c", default="/root/Workspace/WEAVE/runs/v9_local_4070/cache/n2c_z.pt")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-test750", action="store_true")
    ap.add_argument("--skip-teacher", action="store_true")
    ap.add_argument("--verify-sha", action="store_true")
    args = ap.parse_args()

    from src.utils import load_s10_decoder, decode_s10
    from src.model.conditioning import ConvNeXtTinyStage3Extractor, extract_cnx_q32
    from exp.v18.structure import fit_latent_luma_proj
    from exp.v20.submode_patchswd import _kmeans_unit
    from exp.v32_nodino import SEED_V32
    from exp.v34_frontier.stage_a_startpoint import _py_unit_vec, decompose_py_luma

    root = Path(args.root).resolve()
    exp_dir = _resolve(root, args.experiment_dir)
    out_v18 = root / "runs/v18/cache/ccf_pool_cache.pt"
    out_test_struct = root / "runs/v18/cache/test750_struct_cache.pt"
    out_cnx_dir = root / "runs/v32_nodino/cache"
    out_a3 = root / "runs/deploy_bundle_v35/a3_priors.pt"
    out_teacher = exp_dir / "pool_V22_clean_v2.pt"
    out_pool_c = exp_dir / "pool_c_v2.pt"
    out_manifest = exp_dir / "asset_manifest.json"
    device = args.device
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for VAE migration")

    t0 = time.time()
    print("[1/8] loading new VAE encoder/decoder and old assets", flush=True)
    new_encoder = _NewEncoder(_resolve(root, args.new_encoder), device)
    new_dec = load_s10_decoder(device, dtype=torch.bfloat16, checkpoint_path=_resolve(root, args.new_decoder))
    old_dec = load_s10_decoder(device, dtype=torch.bfloat16, checkpoint_path=_resolve(root, args.old_s10))
    old_v18 = torch.load(_resolve(root, args.old_v18), map_location="cpu", weights_only=False)
    old_cnx = torch.load(_resolve(root, args.old_cnx), map_location="cpu", weights_only=False)
    source_index = json.loads(_resolve(root, args.source_index).read_text(encoding="utf-8"))
    rows = {(r["split"], r["row"]): r for r in source_index["training_mapping"]}
    if len(rows) != 4700:
        raise ValueError("source index training_mapping must have 4,700 rows")

    def row_path(r: dict) -> Path:
        if r["origin"] == "wikiart_numeric_source":
            return _resolve(Path(args.numeric_image_root), r["source_rel"])
        return _resolve(root, args.d5_image_root) / f"{r['sha256']}.jpg"

    split_paths: dict[str, list[Path]] = {}
    for split, expected in (("train", 4400), ("holdout", 300)):
        ids = old_v18[split]["ids"]
        sid = old_v18[split]["sid"].tolist()
        if len(ids) != expected:
            raise ValueError(f"old V18 {split} rows {len(ids)} != {expected}")
        paths = []
        for i, (cid, s) in enumerate(zip(ids, sid)):
            r = rows[(split, i)]
            if r["cache_id"] != cid or int(r["style_id"]) != int(s):
                raise ValueError(f"source identity mismatch at {split}[{i}]: {cid} / {r['cache_id']}")
            p = row_path(r)
            if not p.is_file():
                raise FileNotFoundError(f"missing source image {split}[{i}]: {p}")
            if args.verify_sha and sha256_file(p) != r["sha256"]:
                raise ValueError(f"source SHA mismatch {split}[{i}]: {p}")
            paths.append(p)
        split_paths[split] = paths
        print(f"  [source] {split}: {len(paths)} rows verified", flush=True)

    print("[2/8] encoding 4,700 HELIOS train/holdout RGB with new VAE", flush=True)
    z_train = encode_paths(split_paths["train"], new_encoder, workers=args.workers)
    z_hold = encode_paths(split_paths["holdout"], new_encoder, workers=args.workers)
    if z_train.shape != (4400, 4, 64, 64) or z_hold.shape != (300, 4, 64, 64):
        raise ValueError(f"unexpected latent shapes {z_train.shape} {z_hold.shape}")
    if not torch.isfinite(z_train.float()).all() or not torch.isfinite(z_hold.float()).all():
        raise ValueError("non-finite new train/holdout latents")

    print("[3/8] extracting structure / ConvNeXt / 417-D features from new decoded RGB", flush=True)
    cnx_ext = ConvNeXtTinyStage3Extractor(device=device)
    feats_train = extract_features(z_train, new_dec, cnx_ext, device)
    feats_hold = extract_features(z_hold, new_dec, cnx_ext, device)
    w_luma, b_luma = fit_latent_luma_proj(z_train.float(), feats_train["y_64"].float())
    train_payload = {
        "z": z_train,
        "sid": old_v18["train"]["sid"].clone(),
        "ids": list(old_v18["train"]["ids"]),
        "c_64": feats_train["c_64"],
        "y_64": feats_train["y_64"],
    }
    hold_payload = {
        "z": z_hold,
        "sid": old_v18["holdout"]["sid"].clone(),
        "ids": list(old_v18["holdout"]["ids"]),
        "c_64": feats_hold["c_64"],
        "y_64": feats_hold["y_64"],
    }
    _atomic_save({
        "train": train_payload,
        "holdout": hold_payload,
        "luma_proj": {"w": w_luma.float(), "b": b_luma.float()},
        "wall_sec": round(time.time() - t0, 2),
        "migration": {
            "source": "HELIOS 4,400 train + 300 holdout in frozen V18 order",
            "vae_encoder": args.new_encoder,
            "vae_decoder": args.new_decoder,
            "latent_convention": "scaled_posterior_mean_0.18215",
        },
    }, out_v18)
    print(f"  [V18] wrote {out_v18}", flush=True)

    print("[4/8] rebuilding fixed-Stiefel Q32 / K8 bank / E stats / A3 priors", flush=True)
    W_old = old_cnx["stiefel"]["W_stiefel_cnx"].float().cpu()
    if tuple(W_old.shape) != (384, 32):
        raise ValueError(f"unexpected old Stiefel basis shape {tuple(W_old.shape)}")
    W_dev = W_old.to(device)
    q32_train = extract_cnx_q32(feats_train["cnx_gray"].to(device), W_dev).half().cpu()
    q32_hold = extract_cnx_q32(feats_hold["cnx_gray"].to(device), W_dev).half().cpu()
    raw_417 = torch.cat([feats_train["col_27"], feats_train["haar_6"], feats_train["cnx_rgb_mean"]], dim=1)
    raw_mean = raw_417.mean(dim=0, keepdim=True)
    raw_std = raw_417.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-2)
    norm_417 = (raw_417 - raw_mean) / raw_std
    core_idx = [torch.as_tensor(ci).long().cpu() for ci in old_cnx["bank"]["core_idx_per_style"]]
    if len(core_idx) != 5 or any(len(ci) != 180 for ci in core_idx):
        raise ValueError("old core_idx_per_style must be 5 x 180")
    if any(int(ci.min()) < 0 or int(ci.max()) >= 4400 for ci in core_idx):
        raise ValueError("old core indices outside train_4400")
    scene_desc = F.normalize(F.avg_pool2d(feats_train["cnx_gray"].float(), 4).flatten(1), dim=-1)
    k_sub = 8
    sub_raw417 = torch.zeros(5, k_sub, 417, dtype=torch.float32)
    sub_scene = torch.zeros(5, k_sub, scene_desc.shape[1], dtype=torch.float16)
    sub_exemplar_z = torch.zeros(5, k_sub, 4, 64, 64, dtype=torch.float16)
    for s in range(5):
        ci = core_idx[s]
        x_s = F.normalize(norm_417[ci].to(device), dim=-1)
        _, labels = _kmeans_unit(x_s, k=k_sub, iters=35, seed=SEED_V32 + s)
        labels = labels.cpu()
        for k in range(k_sub):
            m = labels == k
            grp = ci[m] if bool(m.any()) else ci
            sub_raw417[s, k] = norm_417[grp].mean(dim=0)
            sub_scene[s, k] = F.normalize(scene_desc[grp].mean(dim=0), dim=-1).half()
            sim = F.normalize(norm_417[grp], dim=-1) @ F.normalize(sub_raw417[s, k], dim=-1)
            ex_idx = int(grp[int(sim.argmax().item())])
            sub_exemplar_z[s, k] = z_train[ex_idx].half()
    g_ec = torch.Generator().manual_seed(SEED_V32 + 100)
    sid_train = old_v18["train"]["sid"].long()
    per_style = []
    for sid in range(5):
        ids = (sid_train == sid).nonzero().flatten()
        ids = ids[torch.randperm(len(ids), generator=g_ec)[:64]]
        per_style.append(raw_417[ids])
    stacked = torch.stack(per_style)
    flat = stacked.flatten(0, 1)
    ec_raw_stats = ((stacked - flat.mean(0)) / flat.std(0, unbiased=False).clamp_min(0.01)).mean(1)

    test_q32 = None
    test_struct_payload = None
    test_src_meta = None
    if not args.skip_test750:
        print("[5/8] encoding Test750 sources and rebuilding test structure cache", flush=True)
        tasks = json.loads(_resolve(root, args.tasks).read_text(encoding="utf-8"))["tasks"]
        sha_by_source = {r["source_path"]: r["sha256"] for r in source_index["test750_mapping"]}
        task_paths = []
        for t in tasks:
            sha = sha_by_source[t["source_rel_path"]]
            p = _resolve(root, args.d5_image_root) / f"{sha}.jpg"
            if not p.is_file():
                raise FileNotFoundError(f"missing Test750 source image {p}")
            task_paths.append(p)
        uniq = []
        pos = {}
        task_idx = []
        for p in task_paths:
            if p not in pos:
                pos[p] = len(uniq)
                uniq.append(p)
            task_idx.append(pos[p])
        z_u = encode_paths(uniq, new_encoder, workers=args.workers)
        f_u = extract_features(z_u, new_dec, cnx_ext, device)
        idx_t = torch.tensor(task_idx, dtype=torch.long)
        test_c64 = f_u["c_64"][idx_t]
        test_gray = f_u["cnx_gray"][idx_t].half().cpu()
        test_z = z_u[idx_t].half().cpu()
        test_struct_payload = {
            "c_64": test_c64,
            "source_sha256": [sha_by_source[t["source_rel_path"]] for t in tasks],
        }
        test_q32 = extract_cnx_q32(f_u["cnx_gray"].to(device), W_dev).half().cpu()[idx_t]
        test_src_meta = {"rows": len(tasks), "unique_sources": len(uniq),
                         "source_order": "tasks_750.json order"}
        _atomic_save(test_struct_payload, out_test_struct)
        _atomic_save(test_z, exp_dir / "test750_z_src.pt")
        old_n2c_path = _resolve(root, args.old_n2c)
        old_n2c = torch.load(old_n2c_path, map_location="cpu", weights_only=False)
        if old_n2c.get("task_ids") is not None and list(old_n2c["task_ids"]) != [t["task_id"] for t in tasks]:
            raise ValueError("old n2c task_ids do not match tasks_750 order")
        _atomic_save({"task_ids": old_n2c.get("task_ids", [t["task_id"] for t in tasks]),
                      "z_src": test_z.float()}, root / "runs/v9_local_4070/cache/n2c_z.pt")
        print(f"  [Test750] wrote {out_test_struct} shape={tuple(test_c64.shape)} + n2c_z", flush=True)

    stiefel_payload = {
        "W_stiefel_cnx": W_old,
        "train": {"q32": q32_train},
        "holdout": {"q32": q32_hold},
        "migration": {"basis": "fixed old W_stiefel_cnx", "features": "new V2 decoded RGB"},
    }
    if test_q32 is not None:
        stiefel_payload["test750"] = {"q32": test_q32, "cnx_gray": test_gray}
    _atomic_save(stiefel_payload, out_cnx_dir / "cnx_stiefel_cache.pt")
    bank_payload = {
        "k_sub": k_sub,
        "feat_dim": 417,
        "feat_spec": "Oklab(27) + Haar(6) + ConvNeXtTiny_Stage3_RGB_Mean(384) [0% DINO]",
        "raw_mean": raw_mean.squeeze(0),
        "raw_std": raw_std.squeeze(0),
        "norm_417_all": norm_417.half(),
        "sub_raw417": sub_raw417,
        "sub_scene": sub_scene,
        "sub_exemplar_z": sub_exemplar_z,
        "core_idx_per_style": core_idx,
        "migration": {
            "core_idx": "preserved old core_idx_per_style sample identities",
            "subclusters": "rebuilt k-means on new features (old per-sample labels absent)",
            "seed": "SEED_V32 + style",
        },
    }
    _atomic_save(bank_payload, out_cnx_dir / "k8_cnx417_bank.pt")
    _atomic_save({"raw_stats": ec_raw_stats}, out_cnx_dir / "ecore_raw_stats_cnx417.pt")

    w_l = w_luma.float().to(device)
    w_hat = (w_l / w_l.norm().clamp_min(1e-8)).view(4, 1)
    p_y = w_hat @ w_hat.T
    p_c = torch.eye(4, device=device) - p_y
    u_y = _py_unit_vec(p_y)
    z_tr_dev = z_train.float().to(device)
    mu_low, std_low, mu_c, std_c = [], [], [], []
    for s in range(5):
        zs = z_tr_dev[core_idx[s].to(device)]
        l_low, _, _ = decompose_py_luma(zs, p_y.to(device))
        s_low = torch.einsum("c,bchw->bhw", u_y.to(device), l_low).unsqueeze(1)
        mu_low.append(s_low.mean().view(1, 1, 1))
        std_low.append(s_low.std(dim=(2, 3), unbiased=False).mean().view(1, 1, 1))
        zc = torch.einsum("ij,bjhw->bihw", p_c.to(device), zs)
        mu_c.append(zc.mean(dim=(0, 2, 3)).view(4, 1, 1))
        std_c.append(zc.std(dim=(2, 3), unbiased=False).mean(dim=0).view(4, 1, 1))
    priors = {
        "P_Y": p_y.cpu(), "P_C": p_c.cpu(), "u_y": u_y.cpu(),
        "mu_low_1d": torch.stack(mu_low).cpu(), "std_low_1d": torch.stack(std_low).cpu(),
        "mu_c": torch.stack(mu_c).cpu(), "std_c": torch.stack(std_c).cpu(),
    }
    _atomic_save(priors, out_a3)

    teacher_meta = None
    if not args.skip_teacher:
        del cnx_ext, feats_train, feats_hold
        torch.cuda.empty_cache()
        print("[6/8] migrating E-Core V22 teacher pool via old S10B decode -> new VAE encode", flush=True)
        old_pool = torch.load(_resolve(root, args.old_teacher), map_location="cpu", weights_only=False)
        for key in ("src", "tid", "same", "hiC", "hiS"):
            if key not in old_pool:
                raise ValueError(f"old teacher pool missing {key}")
        new_hic = bridge_latents(old_pool["hiC"], old_dec, new_encoder, device=device)
        new_his = bridge_latents(old_pool["hiS"], old_dec, new_encoder, device=device)
        if new_hic.shape != old_pool["hiC"].shape or new_his.shape != old_pool["hiS"].shape:
            raise ValueError("teacher pool bridge shape mismatch")
        # small bridge reconstruction diagnostic (old decode vs new decode of bridged latent)
        diag_z_old = old_pool["hiC"][:16].to(device).float()
        rgb_old = decode_s10(old_dec, diag_z_old, dtype=torch.bfloat16, batch=16,
                             output_cpu=False).clamp(0.0, 1.0)
        rgb_new = decode_s10(new_dec, new_hic[:16].to(device).float(), dtype=torch.bfloat16,
                             batch=16, output_cpu=False).clamp(0.0, 1.0)
        bridge_l1 = float((rgb_old - rgb_new).abs().mean().cpu())
        bridge_meta = {
            "rows": int(len(old_pool["src"])),
            "hiC_shape": list(new_hic.shape),
            "hiS_shape": list(new_his.shape),
            "diagnostic_redecode_l1_16_hiC": round(bridge_l1, 6),
            "recipe_hash": old_pool.get("recipe_hash"),
        }
        _atomic_save({
            "recipe_hash": old_pool.get("recipe_hash"),
            "src": old_pool["src"],
            "tid": old_pool["tid"],
            "same": old_pool["same"],
            "hiC": new_hic,
            "hiS": new_his,
            "vae_migration": bridge_meta,
        }, out_teacher)
        teacher_meta = bridge_meta
        print(f"  [teacher] wrote {out_teacher} bridge_l1={bridge_l1:.5f}", flush=True)
    elif out_teacher.exists():
        existing = torch.load(out_teacher, map_location="cpu", weights_only=False)
        teacher_meta = existing.get("vae_migration")

    print("[7/8] migrating P-Core Pool C z_real into new latent space", flush=True)
    old_pc = torch.load(_resolve(root, args.old_pool_c), map_location="cpu", weights_only=False)
    if old_pc.get("schema_version") != 1:
        raise ValueError("old Pool C must be schema_version 1")
    real_idx = old_pc["real_idx"].long()
    if int(real_idx.min()) < 0 or int(real_idx.max()) >= len(z_train):
        raise ValueError("Pool C real_idx outside train_4400")
    new_z_real = z_train[real_idx].half()
    _atomic_save({
        "schema_version": 1,
        "recipe_hash": old_pc.get("recipe_hash"),
        "real_idx": old_pc["real_idx"],
        "tid": old_pc["tid"],
        "y16": old_pc["y16"],
        "z_real": new_z_real,
        "vae_migration": {"z_real": "new_train_z[real_idx]", "y16": "preserved old pairing semantics"},
    }, out_pool_c)

    print("[8/8] writing asset manifest", flush=True)
    files = {
        "v18_train_cache": out_v18,
        "cnx_stiefel": out_cnx_dir / "cnx_stiefel_cache.pt",
        "k8_bank": out_cnx_dir / "k8_cnx417_bank.pt",
        "ecore_raw_stats": out_cnx_dir / "ecore_raw_stats_cnx417.pt",
        "a3_priors": out_a3,
        "pool_c": out_pool_c,
    }
    if out_test_struct.exists():
        files["test750_struct"] = out_test_struct
    if (exp_dir / "test750_z_src.pt").exists():
        files["test750_z_src"] = exp_dir / "test750_z_src.pt"
    if (root / "runs/v9_local_4070/cache/n2c_z.pt").exists():
        files["test750_n2c_z"] = root / "runs/v9_local_4070/cache/n2c_z.pt"
    if out_teacher.exists():
        files["teacher_pool"] = out_teacher
    manifest = {
        "schema_version": 1,
        "experiment": "helios_vae_v2_style_ce_step7000",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inputs": {
            "source_index": args.source_index,
            "old_v18": args.old_v18,
            "old_teacher": args.old_teacher,
            "old_pool_c": args.old_pool_c,
            "old_cnx": args.old_cnx,
            "old_s10b": args.old_s10,
            "new_encoder": args.new_encoder,
            "new_decoder": args.new_decoder,
            "tasks": args.tasks,
        },
        "identity_sha256": {
            "new_encoder": sha256_file(_resolve(root, args.new_encoder)),
            "new_decoder": sha256_file(_resolve(root, args.new_decoder)),
            "source_index": sha256_file(_resolve(root, args.source_index)),
        },
        "latent_health": {
            "train": latent_stats(z_train),
            "holdout": latent_stats(z_hold),
            "luma_proj": {"w": [round(float(v), 6) for v in w_luma], "b": round(float(b_luma), 6)},
            "teacher_bridge": teacher_meta,
            "test750": test_src_meta,
        },
        "cluster_note": "core_idx_per_style preserved; K8 subcluster labels rebuilt from new features with fixed seed because old per-sample labels were not stored",
        "files": {k: {"path": str(v), "bytes": v.stat().st_size, "sha256": sha256_file(v)}
                  for k, v in files.items() if v.is_file()},
        "wall_sec": round(time.time() - t0, 2),
    }
    out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] {out_manifest} wall={manifest['wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
