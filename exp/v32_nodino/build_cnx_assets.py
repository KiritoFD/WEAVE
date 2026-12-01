"""Build Zero-DINO ConvNeXt-Tiny Stage-3 Asset Suite (~2 min on 4090):
1. cnx_stiefel_cache.pt: W_stiefel_cnx (384x32), Q32_cnx for train_4400 / holdout_300 / test750, Gram leak audit, 4090 latency benchmark.
2. k8_cnx417_bank.pt: Uncompressed 417D (Oklab 27 + Haar 6 + RGB ConvNeXt-Stage3 mean 384) K=8 sub-school bank (0% DINO).
3. ecore_raw_stats_cnx417.pt: (5, 417) E-Core class conditioning stats (0% DINO).
"""
from __future__ import annotations

import argparse
import gc
import time

import torch
import torch.nn.functional as F

from exp.v18 import tasks_and_sources
from exp.v18.structure import _train_linear_mlp_probe
from exp.v20.submode_patchswd import _kmeans_unit
from exp.v27_single.bare_q32 import load_cache
from exp.v27_single.train_prism1plus import haar_signature
from exp.v32_nodino import OUT, SEED_V32
from exp.v32_nodino.cnx_layout import ConvNeXtTinyStage3Extractor, extract_cnx_q32
from src.utils import decode_s10, load_s10_decoder
from src.utils.runtime import sanitize_cuda_env, save_json, seed_all, utc
from src.utils.structure import extract_color_fiber_27d


@torch.no_grad()
def _extract_split(
    cnx_ext: ConvNeXtTinyStage3Extractor,
    dec,
    z_all: torch.Tensor,
    *,
    need_style: bool = True,
    device: str = "cuda",
) -> dict[str, torch.Tensor]:
    gray_l, rgb_mu_l, haar_l, col27_l = [], [], [], []
    bs = 32
    for st in range(0, len(z_all), bs):
        sl = slice(st, min(st + bs, len(z_all)))
        rgb = decode_s10(dec, z_all[sl].to(device).float(), dtype=torch.bfloat16, batch=sl.stop - sl.start, output_cpu=False).clamp(0.0, 1.0)
        gray_l.append(cnx_ext.extract_gray_layout(rgb).cpu().half())
        if need_style:
            rgb_mu_l.append(cnx_ext.extract_rgb_style_mean(rgb).cpu())
            haar_l.append(haar_signature(rgb).cpu())
            col27_l.append(extract_color_fiber_27d(rgb).cpu())
    out = {"cnx_gray": torch.cat(gray_l, 0)}
    if need_style:
        out["cnx_rgb_mean"] = torch.cat(rgb_mu_l, 0).float()
        out["haar_6"] = torch.cat(haar_l, 0).float()
        out["col_27"] = torch.cat(col27_l, 0).float()
    return out


def _gram_feat(t4d: torch.Tensor) -> torch.Tensor:
    fl = t4d.float().flatten(2)
    if fl.shape[1] > 48:
        fl = fl[:, :48, :]
    G = torch.bmm(fl, fl.transpose(1, 2)) / 256.0
    ii = torch.triu_indices(fl.shape[1], fl.shape[1])
    return G[:, ii[0], ii[1]]


@torch.no_grad()
def build_or_load_cnx_assets(device: str = "cuda") -> dict:
    cache_dir = OUT / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    stiefel_p = cache_dir / "cnx_stiefel_cache.pt"
    bank_p = cache_dir / "k8_cnx417_bank.pt"
    ec_stats_p = cache_dir / "ecore_raw_stats_cnx417.pt"

    if stiefel_p.exists() and bank_p.exists() and ec_stats_p.exists():
        return {
            "stiefel": torch.load(stiefel_p, map_location="cpu", weights_only=False),
            "bank": torch.load(bank_p, map_location="cpu", weights_only=False),
            "ec_stats": torch.load(ec_stats_p, map_location="cpu", weights_only=False),
        }

    sanitize_cuda_env()
    seed_all(SEED_V32)
    t0 = time.monotonic()

    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    old_bank = load_cache("runs/v20/cache/core_knn_bank.pt")
    tr, ho = v18["train"], v18["holdout"]
    _, z_src_750, _ = tasks_and_sources()

    dec = load_s10_decoder(device).to(torch.bfloat16).eval().requires_grad_(False)
    cnx_ext = ConvNeXtTinyStage3Extractor(device=device)
    cnx_params = cnx_ext.n_params()

    # Latency benchmark of ConvNeXt-Tiny Stage-3 extractor on 4090
    lat = {}
    for bs in (1, 16):
        dummy = torch.rand(bs, 3, 512, 512, device=device)
        for _ in range(8):
            _ = cnx_ext.extract_gray_layout(dummy)
        torch.cuda.synchronize()
        t_s = time.perf_counter()
        for _ in range(40):
            _ = cnx_ext.extract_gray_layout(dummy)
        torch.cuda.synchronize()
        lat[f"b{bs}_ms"] = round((time.perf_counter() - t_s) * 1000.0 / (40 * bs), 3)

    print("[V32 Assets] Extracting ConvNeXt-Tiny Stage-3 features (train 4400, holdout 300, test 150)...", flush=True)
    tr_f = _extract_split(cnx_ext, dec, tr["z"], need_style=True, device=device)
    ho_f = _extract_split(cnx_ext, dec, ho["z"], need_style=False, device=device)
    ts_f = _extract_split(cnx_ext, dec, z_src_750, need_style=False, device=device)

    del dec, cnx_ext
    gc.collect()
    torch.cuda.empty_cache()

    # Fit Stiefel PCA basis strictly on train_4400 grayscale ConvNeXt Stage-3 tokens
    X_gray = tr_f["cnx_gray"].float().permute(0, 2, 3, 1).reshape(-1, 384)[::12]
    X_gray = X_gray - X_gray.mean(0, keepdim=True)
    _, _, Vh = torch.linalg.svd(X_gray.to(device), full_matrices=False)
    W_stiefel = Vh[:32].T.cpu()

    q32_tr = extract_cnx_q32(tr_f["cnx_gray"], W_stiefel).half()
    q32_ho = extract_cnx_q32(ho_f["cnx_gray"], W_stiefel).half()
    q32_750 = extract_cnx_q32(ts_f["cnx_gray"], W_stiefel).half()

    with torch.enable_grad():
        acc_old = _train_linear_mlp_probe(_gram_feat(tr_f["cnx_gray"]), tr["sid"], _gram_feat(ho_f["cnx_gray"]), ho["sid"])
        acc_stiefel = _train_linear_mlp_probe(_gram_feat(q32_tr), tr["sid"], _gram_feat(q32_ho), ho["sid"])
    gram_err = float((torch.bmm(q32_ho.float().flatten(2), q32_ho.float().flatten(2).transpose(1, 2)) / 256.0 - torch.eye(32)).abs().max().item())

    stiefel_payload = {
        "updated_utc": utc(),
        "extractor": "ConvNeXtTiny_Stage3_Grayscale_256px",
        "cnx_stage3_params": cnx_params,
        "latency_4090": lat,
        "W_stiefel_cnx": W_stiefel,
        "train": {"q32": q32_tr, "cnx_gray": tr_f["cnx_gray"]},
        "holdout": {"q32": q32_ho},
        "test750": {"q32": q32_750, "cnx_gray": ts_f["cnx_gray"]},
        "gram_leak_audit": {
            "old_cnx16_gram_5way_leak": round(acc_old, 4),
            "stiefel_q32_cnx_gram_5way_leak": round(acc_stiefel, 4),
            "max_gram_identity_err": gram_err,
        },
    }
    torch.save(stiefel_payload, stiefel_p)

    # Zero-DINO K=8 417D style bank: [Oklab 27 + Haar 6 + RGB ConvNeXt-Stage3 mean 384]
    raw_417 = torch.cat([tr_f["col_27"], tr_f["haar_6"], tr_f["cnx_rgb_mean"]], dim=1)
    raw_mean = raw_417.mean(dim=0, keepdim=True)
    raw_std = raw_417.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-2)
    norm_417 = (raw_417 - raw_mean) / raw_std

    scene_desc = F.normalize(F.avg_pool2d(tr_f["cnx_gray"].float(), 4).flatten(1), dim=-1)  # (4400, 6144)
    core_idx_per_style = [ci.cpu().long() for ci in old_bank["core_idx_per_style"]]
    k_sub = 8
    sub_raw417 = torch.zeros(5, k_sub, 417, dtype=torch.float32)
    sub_scene = torch.zeros(5, k_sub, scene_desc.shape[1], dtype=torch.float16)
    sub_exemplar_z = torch.zeros(5, k_sub, 4, 64, 64, dtype=torch.float16)

    for s in range(5):
        ci = core_idx_per_style[s]
        x_s = F.normalize(norm_417[ci], dim=-1)
        _, labels = _kmeans_unit(x_s, k=k_sub, iters=35, seed=SEED_V32 + s)
        for k in range(k_sub):
            m = labels == k
            if not bool(m.any()):
                m = torch.ones(len(ci), dtype=torch.bool)
            grp = ci[m]
            sub_raw417[s, k] = norm_417[grp].mean(dim=0)
            sub_scene[s, k] = F.normalize(scene_desc[grp].mean(dim=0), dim=-1).half()
            sim = F.normalize(norm_417[grp], dim=-1) @ F.normalize(sub_raw417[s, k], dim=-1)
            ex_idx = grp[int(sim.argmax().item())]
            sub_exemplar_z[s, k] = tr["z"][ex_idx].half()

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
        "core_idx_per_style": core_idx_per_style,
    }
    torch.save(bank_payload, bank_p)

    # Zero-DINO E-Core 5 x 417 conditioning stats (mirrors train.py conditioning_stats without DINO)
    g_ec = torch.Generator().manual_seed(SEED_V32 + 100)
    styles = []
    for sid in range(5):
        ids = (tr["sid"] == sid).nonzero().flatten()
        ids = ids[torch.randperm(len(ids), generator=g_ec)[:64]]
        styles.append(raw_417[ids])
    stacked = torch.stack(styles)  # (5, 64, 417)
    flat = stacked.flatten(0, 1)
    ec_raw_stats = ((stacked - flat.mean(0)) / flat.std(0, unbiased=False).clamp_min(0.01)).mean(1)
    torch.save({"raw_stats": ec_raw_stats}, ec_stats_p)

    summary = {
        "updated_utc": utc(),
        "wall_sec": round(time.monotonic() - t0, 2),
        "cnx_stage3_params": cnx_params,
        "latency_4090": lat,
        "gram_leak_audit": stiefel_payload["gram_leak_audit"],
        "feat_spec": bank_payload["feat_spec"],
    }
    save_json(OUT / "cnx_assets_summary.json", summary)
    print(f"[V32 Assets DONE] params={cnx_params:,} lat={lat} leak={stiefel_payload['gram_leak_audit']} in {summary['wall_sec']:.1f}s", flush=True)
    return {"stiefel": stiefel_payload, "bank": bank_payload, "ec_stats": {"raw_stats": ec_raw_stats}}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Zero-DINO ConvNeXt-Tiny Stage-3 caches & banks")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    build_or_load_cnx_assets(device=args.device)


if __name__ == "__main__":
    main()
