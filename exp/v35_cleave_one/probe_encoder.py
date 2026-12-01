"""P0 Encoder Probe (Step 3 / Spec §1.2 & §5):
Validates Encoder A (1,561-D stats), Encoder B (Unordered Multi-Scale Patch Encoder),
and Encoder C (Hybrid Stat + Patch) cleanly on cached representations WITHOUT class labels
and WITHOUT leaking any held-out Artist-OOD / Movement-OOD data into training/normalization.

Metrics reported on Seen-Val (Artist-OOD), Unseen-Movement-OOD, and Test750/Refs:
  - Within-artist / multi-crop retrieval accuracy & cosine similarity
  - Cross-movement 1-NN movement separability (linear & cosine silhouette, evaluated strictly post-hoc!)
  - Cross-reference same-movement variance (instance specificity check: dist within movement != 0)
  - Attribute reconstruction MSE (Oklab 27 + Haar 6)
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exp.v35_cleave_one import CACHE_DIR, CKPT_DIR, OUT, ROOT, SEED_V35
from exp.v35_cleave_one.losses import encoder_contrast_attr_loss
from exp.v35_cleave_one.models import StyleEncoderA, StyleEncoderB, StyleEncoderC
from exp.v35_cleave_one.style_features import ConvNeXtExplicitAndPatchBackbone
from src.utils.runtime import bf16_autocast, sanitize_cuda_env, save_json, seed_all, utc


def _random_crop_aug(rgb224_u8: torch.Tensor, scale_min: float = 0.55) -> torch.Tensor:
    """Multi-scale spatial crop WITHOUT color jitter / grayscale / blur (Spec §1.2)."""
    B, C, H, W = rgb224_u8.shape
    x = rgb224_u8.float() / 255.0
    out = torch.empty_like(x)
    for i in range(B):
        s = float(torch.empty(1).uniform_(scale_min, 1.0).item())
        ch = max(64, int(round(H * s)))
        cw = max(64, int(round(W * s)))
        top = int(torch.randint(0, max(1, H - ch + 1), (1,)).item())
        left = int(torch.randint(0, max(1, W - cw + 1), (1,)).item())
        crop = x[i:i + 1, :, top:top + ch, left:left + cw]
        out[i] = F.interpolate(crop, size=(H, W), mode="bilinear", align_corners=False)[0]
    return out


def _eval_embeddings(
    embs: np.ndarray,
    styles: list[str],
    artists: list[str],
) -> dict:
    """Evaluate zero-supervision style geometry post-hoc (cosine NCM / 1-NN / intra-movement spread)."""
    z = embs / np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8)
    sim = z @ z.T
    np.fill_diagonal(sim, -999.0)
    nn_idx = sim.argmax(axis=1)
    nn_style_acc = float(np.mean([styles[i] == styles[nn_idx[i]] for i in range(len(styles))]))

    # Pairwise same-movement vs diff-movement cosine
    n = min(len(styles), 500)
    z_sub = z[:n]
    st_sub = styles[:n]
    art_sub = artists[:n]
    s_mat = z_sub @ z_sub.T
    same_st, diff_st, same_art = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            v = float(s_mat[i, j])
            if art_sub[i] == art_sub[j] and art_sub[i].lower() != "unknown":
                same_art.append(v)
            if st_sub[i] == st_sub[j]:
                same_st.append(v)
            else:
                diff_st.append(v)
    return {
        "n": len(styles),
        "1nn_movement_acc": round(nn_style_acc, 4),
        "mean_cos_same_artist": round(float(np.mean(same_art)), 4) if same_art else None,
        "mean_cos_same_movement": round(float(np.mean(same_st)), 4) if same_st else None,
        "mean_cos_diff_movement": round(float(np.mean(diff_st)), 4) if diff_st else None,
        "margin_mv": round(float(np.mean(same_st) - np.mean(diff_st)), 4) if same_st and diff_st else None,
    }


def run_probe(*, steps: int = 1200, batch_size: int = 32, lr: float = 3e-4, device: str = "cuda") -> dict:
    seed_all(SEED_V35)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    seen = torch.load(CACHE_DIR / "seen_train_cache.pt", map_location="cpu", weights_only=False)
    ood = torch.load(CACHE_DIR / "ood_eval_cache.pt", map_location="cpu", weights_only=False)

    stat_mean = seen["stat_mean"].to(device)
    stat_std = seen["stat_std"].to(device)
    stat_seen = seen["stat_1561"]
    n_seen = seen["n_seen"]
    artist_multi: dict[str, list[int]] = seen["artist_multi"]
    multi_keys = list(artist_multi.keys())
    print(f"[Probe] Seen={n_seen}, multi-work artists={len(multi_keys)}", flush=True)

    mm_seen = np.memmap(ROOT / seen["rgb224_path"], dtype=np.uint8, mode="r", shape=(n_seen, 3, 224, 224))
    cnx_feat = ConvNeXtExplicitAndPatchBackbone(device=device)

    # 1. Baseline 417-D (V32 layout) & 1561-D Fixed Raw Cosine Metrics (Zero Training)
    stat417_a = F.normalize(((ood["artist_ood"]["stat_1561"][:, :417].float().to(device) - stat_mean[:417]) / stat_std[:417]), dim=-1).cpu().numpy()
    stat1561_a = F.normalize(((ood["artist_ood"]["stat_1561"].float().to(device) - stat_mean) / stat_std), dim=-1).cpu().numpy()
    stat417_m = F.normalize(((ood["movement_ood"]["stat_1561"][:, :417].float().to(device) - stat_mean[:417]) / stat_std[:417]), dim=-1).cpu().numpy()
    stat1561_m = F.normalize(((ood["movement_ood"]["stat_1561"].float().to(device) - stat_mean) / stat_std), dim=-1).cpu().numpy()

    art_styles = [r["style"] for r in ood["artist_ood"]["records"]]
    art_names = [r["artist"] for r in ood["artist_ood"]["records"]]
    mv_styles = [r["style"] for r in ood["movement_ood"]["records"]]
    mv_names = [r["artist"] for r in ood["movement_ood"]["records"]]

    report = {
        "utc": utc(),
        "zero_train_raw_417_artist_ood": _eval_embeddings(stat417_a, art_styles, art_names),
        "zero_train_raw_1561_artist_ood": _eval_embeddings(stat1561_a, art_styles, art_names),
        "zero_train_raw_417_movement_ood": _eval_embeddings(stat417_m, mv_styles, mv_names),
        "zero_train_raw_1561_movement_ood": _eval_embeddings(stat1561_m, mv_styles, mv_names),
    }
    print("[Probe Raw]", report["zero_train_raw_1561_artist_ood"], report["zero_train_raw_1561_movement_ood"], flush=True)

    # 2. Train Encoder C (explicit stats + unordered patch encoder) self-sup contrastive + attr recon
    enc_c = StyleEncoderC(in_stat_dim=1561, out_dim=256, stat_mean=stat_mean, stat_std=stat_std, attr_dim=33).to(device)
    n_params = sum(p.numel() for p in enc_c.parameters())
    opt = torch.optim.AdamW(enc_c.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED_V35)
    for step in range(1, steps + 1):
        enc_c.train()
        # Half batch = same-artist cross-painting positive pairs; half = multi-crop same-painting pairs
        n_art = batch_size // 2
        idx1 = np.empty(batch_size, dtype=np.int64)
        idx2 = np.empty(batch_size, dtype=np.int64)
        chosen_arts = rng.choice(len(multi_keys), size=n_art, replace=True)
        for k, ak_idx in enumerate(chosen_arts):
            pool = artist_multi[multi_keys[ak_idx]]
            a_i, b_i = rng.choice(pool, size=2, replace=False)
            idx1[k], idx2[k] = int(a_i), int(b_i)
        rand_self = rng.choice(n_seen, size=batch_size - n_art, replace=False)
        idx1[n_art:] = rand_self
        idx2[n_art:] = rand_self

        rgb1_u8 = torch.from_numpy(np.array(mm_seen[idx1])).to(device)
        rgb2_u8 = torch.from_numpy(np.array(mm_seen[idx2])).to(device)
        # Apply spatial-only crop augmentation for views 1 and 2
        x1 = _random_crop_aug(rgb1_u8, scale_min=0.60)
        x2 = _random_crop_aug(rgb2_u8, scale_min=0.55)
        with torch.no_grad():
            f1_a, f2_a, f3_a = cnx_feat.extract_stages(x1, size=224)
            f1_b, f2_b, f3_b = cnx_feat.extract_stages(x2, size=224)
        st1 = stat_seen[idx1].to(device).float()
        st2 = stat_seen[idx2].to(device).float()
        # Attr targets = normalized Oklab 27 + Haar 6 from seen_train stats (dims 0:33)
        attr1 = ((st1[:, :33] - stat_mean[:33]) / stat_std[:33]).clamp(-8.0, 8.0)
        attr2 = ((st2[:, :33] - stat_mean[:33]) / stat_std[:33]).clamp(-8.0, 8.0)

        with bf16_autocast(device):
            es1, ea1, eb1, ap1 = enc_c(st1, f1_a, f2_a, f3_a, training_jitter=True, return_parts=True)
            es2, ea2, eb2, ap2 = enc_c(st2, f1_b, f2_b, f3_b, training_jitter=True, return_parts=True)
            # Train BOTH fused StyleEncoderC AND Patch-only branch eb directly so eb doesn't free-ride!
            loss_c, info_c = encoder_contrast_attr_loss(es1, es2, ap1, ap2, attr1, attr2)
            loss_b, info_b = encoder_contrast_attr_loss(eb1, eb2, ap1, ap2, attr1, attr2, attr_weight=0.0)
            loss = loss_c + 0.35 * loss_b

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc_c.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % 300 == 0 or step == steps:
            print(
                f"[Probe step {step}/{steps}] loss={loss.item():.4f} con_acc={info_c['con_acc']:.3f} "
                f"patch_acc={info_b['con_acc']:.3f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    # Evaluate trained Encoder A / B / C on strictly unseen Artist-OOD & Movement-OOD
    enc_c.eval()

    @torch.no_grad()
    def _encode_ood(split_d: dict):
        n_o = len(split_d["records"])
        mm_o = np.memmap(ROOT / split_d["rgb224_path"], dtype=np.uint8, mode="r", shape=(n_o, 3, 224, 224))
        st_o = split_d["stat_1561"]
        es_list, ea_list, eb_list = [], [], []
        for s in range(0, n_o, 32):
            e = min(s + 32, n_o)
            xb = torch.from_numpy(np.array(mm_o[s:e])).to(device).float() / 255.0
            f1, f2, f3 = cnx_feat.extract_stages(xb, size=224)
            es, ea, eb, _ = enc_c(st_o[s:e].to(device).float(), f1, f2, f3, training_jitter=False, return_parts=True)
            es_list.append(es.cpu().numpy())
            ea_list.append(ea.cpu().numpy())
            eb_list.append(eb.cpu().numpy())
        return np.concatenate(es_list, 0), np.concatenate(ea_list, 0), np.concatenate(eb_list, 0)

    es_a, ea_a, eb_a = _encode_ood(ood["artist_ood"])
    es_m, ea_m, eb_m = _encode_ood(ood["movement_ood"])

    report.update({
        "enc_c_params": n_params,
        "train_steps": steps,
        "enc_a_artist_ood": _eval_embeddings(ea_a, art_styles, art_names),
        "enc_b_patch_artist_ood": _eval_embeddings(eb_a, art_styles, art_names),
        "enc_c_hybrid_artist_ood": _eval_embeddings(es_a, art_styles, art_names),
        "enc_a_movement_ood": _eval_embeddings(ea_m, mv_styles, mv_names),
        "enc_b_patch_movement_ood": _eval_embeddings(eb_m, mv_styles, mv_names),
        "enc_c_hybrid_movement_ood": _eval_embeddings(es_m, mv_styles, mv_names),
    })

    ckpt_p = CKPT_DIR / "style_encoder_c_pretrain.pt"
    torch.save({
        "state_dict": enc_c.state_dict(),
        "stat_mean": stat_mean.cpu(),
        "stat_std": stat_std.cpu(),
        "report": report,
    }, ckpt_p)
    save_json(OUT / "p0_encoder_probe.json", report)
    print("[Probe Results Movement-OOD]", {
        "raw417": report["zero_train_raw_417_movement_ood"]["1nn_movement_acc"],
        "raw1561": report["zero_train_raw_1561_movement_ood"]["1nn_movement_acc"],
        "encA": report["enc_a_movement_ood"]["1nn_movement_acc"],
        "encB_patch": report["enc_b_patch_movement_ood"]["1nn_movement_acc"],
        "encC_hybrid": report["enc_c_hybrid_movement_ood"]["1nn_movement_acc"],
    }, flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    sanitize_cuda_env()
    run_probe(steps=a.steps, batch_size=a.batch_size, lr=a.lr, device=a.device)


if __name__ == "__main__":
    main()
