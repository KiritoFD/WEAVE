"""V35 CLEAVE-One Comprehensive Open-Domain One-Shot Evaluation Suite.

Evaluates any checkpoint (O0-O4) cleanly in isolated GPU referee mode (Zero DINO/CSD/CLIP leakage):
  1. Official test750 (1-Shot reference-only mode: zero style IDs! Optional tau0 sweep).
  2. Artist-OOD (200 unseen-artist cross pairs in seen movements + 2-way follow rate).
  3. Movement-OOD (200 unseen-movement pairs across Pointillism/Cubism/Pop Art/Art Nouveau/Fauvism + 2-way follow rate).
  4. Instance-Swap (200 same-movement different-ref triplets -> Delta_ref + Instance Follow Rate >= 65%).
  5. Content-Swap (100 paired content-swap specificity checks).
  6. SG-25 (125 StyleGallery OOD pairs) + real end-to-end RGB->RGB throughput benchmark (img/s, ms/img).
"""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from exp.v18 import tasks_and_sources
from exp.v20.slf_flow import coarse_y16_lcn
from exp.v29_biglittle import RawWriterV29, compute_csls_k10, compute_dino_top5_mean
from exp.v32_nodino.cnx_layout import ConvNeXtTinyStage3Extractor, extract_cnx_q32
from exp.v35_cleave_one import CACHE_DIR, CKPT_DIR, CORE_5_STYLES, MEAS_DIR, OUT, ROOT, SEED_V35, V32_CNX_CACHE
from exp.v35_cleave_one.models import OneShotPCoreNet, StyleEncoderA, StyleEncoderC
from exp.v35_cleave_one.style_features import ConvNeXtExplicitAndPatchBackbone
from src.eval.runner import run_measure_subprocess
from src.utils import FeatureStack, decode_s10, load_s10_decoder
from src.utils.protocol import EVAL_SEED, load_vgg16_features_offline, pick_wrong_cross_tid
from src.utils.runtime import bf16_autocast, read_json, sanitize_cuda_env, save_json, seed_all, utc


def load_v35_models(ckpt_path: Path, device: str = "cuda"):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    stat_mean = ck["stat_mean"].to(device)
    stat_std = ck["stat_std"].to(device)
    luma_w = ck["luma_w"].to(device)
    luma_b = ck["luma_b"].to(device)

    pcore = OneShotPCoreNet(
        base_dim=cfg["base_dim"],
        style_dim=cfg["style_dim"],
        cond_dim=320,
        use_gamma=True,
        normalize_style=True,
        per_layer_adagn=True,
    ).to(device).eval()
    pcore.load_state_dict(ck["pcore_ema"], strict=True)

    style_enc = None
    if cfg["enc_type"] == "enc_a":
        style_enc = StyleEncoderA(1561, 256, stat_mean=stat_mean, stat_std=stat_std).to(device).eval()
        style_enc.load_state_dict(ck["style_enc_ema"], strict=True)
    elif cfg["enc_type"] == "enc_c":
        style_enc = StyleEncoderC(1561, 256, stat_mean=stat_mean, stat_std=stat_std, attr_dim=33).to(device).eval()
        style_enc.load_state_dict(ck["style_enc_ema"], strict=True)

    return pcore, style_enc, cfg, stat_mean, stat_std, luma_w, luma_b


@torch.no_grad()
def encode_ref_batch(
    cfg: dict,
    style_enc,
    stat_1561: torch.Tensor,
    rgb224_u8: torch.Tensor | None,
    cnx_feat: ConvNeXtExplicitAndPatchBackbone | None,
    stat_mean: torch.Tensor,
    stat_std: torch.Tensor,
    device: str = "cuda",
) -> torch.Tensor:
    st = stat_1561.to(device).float()
    if cfg["enc_type"] == "raw417":
        return ((st[:, :417] - stat_mean[:417]) / stat_std[:417]).clamp(-10.0, 10.0)
    if cfg["enc_type"] == "enc_a":
        return style_enc(st)
    x_r = rgb224_u8.to(device).float() / 255.0
    f1, f2, f3 = cnx_feat.extract_stages(x_r, size=224)
    return style_enc(st, f1, f2, f3, training_jitter=False)


@torch.no_grad()
def sample_pcore_oneshot(
    pcore: OneShotPCoreNet,
    z_src: torch.Tensor,
    y16: torch.Tensor,
    q32: torch.Tensor,
    e_s: torch.Tensor,
    eps: torch.Tensor,
    *,
    tau0: float = 0.35,
    steps: int = 6,
    wj: float = 3.2,
    wc: float = 1.6,
    gamma_val: float = 0.85,
    device: str = "cuda",
) -> torch.Tensor:
    """Fast 1-NFE/step DPM-Solver-2M ODE integrator with two-axis disentangled CFG (ws + wc)."""
    B = z_src.shape[0]
    z = (1.0 - tau0) * eps + tau0 * z_src if tau0 > 0 else eps.clone()
    dt = (1.0 - tau0) / float(steps)
    f0 = torch.zeros(B, dtype=torch.bool, device=device)
    f1 = torch.ones(B, dtype=torch.bool, device=device)
    g = torch.full((B,), gamma_val, device=device)
    l1 = torch.ones(B, device=device)
    l0 = torch.zeros(B, device=device)
    zeros_s = torch.zeros_like(e_s)

    def _vel(zz: torch.Tensor, t_scalar: float) -> torch.Tensor:
        if abs(wj - 1.0) > 1e-3 or abs(wc - 1.0) > 1e-3:
            # 3-branch batched CFG when wc != 1 (v_sc, v_0c, v_00), or 2-branch when wc == 1
            if abs(wc - 1.0) > 1e-3:
                z3 = torch.cat([zz, zz, zz], dim=0)
                y3 = y16.repeat(3, 1, 1, 1)
                q3 = q32.repeat(3, 1, 1, 1)
                s3 = torch.cat([e_s, zeros_s, zeros_s], dim=0)
                t3 = torch.full((B * 3,), t_scalar, device=device)
                ds3 = torch.cat([f0, f1, f1], dim=0)
                dc3 = torch.cat([f0, f0, f1], dim=0)
                ls3 = torch.cat([l1, l1, l0], dim=0)
                g3 = g.repeat(3)
                with bf16_autocast(device):
                    v_sc, v_0c, v_00 = pcore(
                        z3, y3, q3, s3, t3, drop_style=ds3, drop_content=dc3, layout_scale=ls3, gamma=g3,
                    ).float().chunk(3, dim=0)
                vr = v_00 + wc * (v_0c - v_00) + wj * (v_sc - v_0c)
            else:
                z2 = torch.cat([zz, zz], dim=0)
                y2 = y16.repeat(2, 1, 1, 1)
                q2 = q32.repeat(2, 1, 1, 1)
                s2 = torch.cat([e_s, zeros_s], dim=0)
                t2 = torch.full((B * 2,), t_scalar, device=device)
                ds2 = torch.cat([f0, f1], dim=0)
                dc2 = torch.cat([f0, f0], dim=0)
                ls2 = l1.repeat(2)
                g2 = g.repeat(2)
                with bf16_autocast(device):
                    v_sc, v_0c = pcore(
                        z2, y2, q2, s2, t2, drop_style=ds2, drop_content=dc2, layout_scale=ls2, gamma=g2,
                    ).float().chunk(2, dim=0)
                vr = v_0c + wj * (v_sc - v_0c)
            s_ref = v_sc.flatten(1).std(1).view(B, 1, 1, 1).clamp_min(1e-4)
            s_raw = vr.flatten(1).std(1).view(B, 1, 1, 1).clamp_min(1e-4)
            return 0.55 * vr * (s_ref / s_raw) + 0.45 * vr
        t_b = torch.full((B,), t_scalar, device=device)
        with bf16_autocast(device):
            return pcore(zz, y16, q32, e_s, t_b, drop_style=f0, drop_content=f0, layout_scale=l1, gamma=g).float()

    prev_v = None
    for i in range(steps):
        t0 = tau0 + i * dt
        v_cur = _vel(z, t0)
        if i == 0 or prev_v is None:
            z = z + dt * v_cur
        else:
            # DPM-Solver-2M multistep linear extrapolation (1 UNet pass/step)
            z = z + dt * (1.5 * v_cur - 0.5 * prev_v)
        prev_v = v_cur
    return z


@torch.no_grad()
def generate_test750_oneshot(
    ckpt_path: Path,
    *,
    tag: str,
    tau0: float = 0.50,
    wj: float = 3.2,
    wc: float = 1.6,
    steps: int = 6,
    gamma_val: float = 0.85,
    wrong: bool = False,
    device: str = "cuda",
) -> Path:
    """Generate official test750 raw outputs using 1-Shot reference images (ZERO class IDs!)
    so src.eval.measure subprocess evaluates official CSD Top-1 / DINO-C / DINO-S / CLIP-S / LPIPS.
    """
    m_dir = MEAS_DIR / tag
    if (m_dir / "summary_v35.json").exists():
        return m_dir

    pcore, style_enc, cfg, stat_mean, stat_std, w_l, b_l = load_v35_models(ckpt_path, device)
    cnx_feat = ConvNeXtExplicitAndPatchBackbone(device=device) if cfg["enc_type"] == "enc_c" else None
    dec = load_s10_decoder(device)

    tasks, z_src_750, _ = tasks_and_sources()
    bench = torch.load(CACHE_DIR / "benchmarks_cache.pt", map_location="cpu", weights_only=False)
    q32_750 = torch.load(V32_CNX_CACHE, map_location="cpu", weights_only=False)["test750"]["q32"]

    refs_d = bench["refs150"]
    mm_refs = np.memmap(ROOT / refs_d["rgb224_path"], dtype=np.uint8, mode="r", shape=(len(refs_d["records"]), 3, 224, 224))
    # refs150 is 30 images x 5 styles in CORE_5_STYLES order
    e_refs = []
    for st in range(0, len(refs_d["records"]), 30):
        rb_stat = refs_d["stat_1561"][st:st + 30]
        rb_u8 = torch.from_numpy(np.array(mm_refs[st:st + 30]))
        e_refs.append(encode_ref_batch(cfg, style_enc, rb_stat, rb_u8, cnx_feat, stat_mean, stat_std, device))
    e_refs_all = torch.cat(e_refs, dim=0)  # (150, D)

    eps_750 = torch.randn(z_src_750.shape, generator=torch.Generator().manual_seed(EVAL_SEED))
    sid_750 = torch.tensor([t["source_style_id"] for t in tasks], dtype=torch.long)
    tid_750 = torch.tensor([t["target_style_id"] for t in tasks], dtype=torch.long)
    eff_tid = pick_wrong_cross_tid(sid_750, tid_750) if wrong else tid_750

    raw_dir = OUT / "raw" / tag
    writer = RawWriterV29(tag, dec=dec, device=device)
    writer.path = raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)

    for st in range(0, len(tasks), 24):
        sl = slice(st, min(st + 24, len(tasks)))
        zb = z_src_750[sl].to(device).float()
        yb = coarse_y16_lcn(((zb * w_l).sum(1, keepdim=True) + b_l).clamp(0.0, 1.0))
        qb = q32_750[sl].to(device).float()
        eb = eps_750[sl].to(device).float()
        # Pick deterministic 1-shot reference from references_v1.json without giving style ID to model!
        ref_indices = [int(eff_tid[i].item()) * 30 + (i % 30) for i in range(sl.start, sl.stop)]
        e_s = e_refs_all[ref_indices]
        zo = sample_pcore_oneshot(pcore, zb, yb, qb, e_s, eb, tau0=tau0, steps=steps, wj=wj, wc=wc, gamma_val=gamma_val, device=device)
        writer.write_batch(zo, tasks[sl])

    writer.finalize(arm=tag, lambda_val=tau0, wrong=wrong)
    del pcore, style_enc, cnx_feat, dec
    gc.collect()
    torch.cuda.empty_cache()

    summary = run_measure_subprocess(raw_dir, m_dir, arm_name=tag, device=device)
    # Remove large raw batch tensors after measurement to keep SSD lean
    for bf in raw_dir.glob("batch_*.pt"):
        bf.unlink()
    save_json(m_dir / "summary_v35.json", summary)
    return m_dir


@torch.no_grad()
def _generate_open_images_for_eval(
    ckpt_path: Path,
    *,
    tag: str,
    tau0: float = 0.50,
    wj: float = 3.2,
    wc: float = 1.6,
    steps: int = 6,
    device: str = "cuda",
) -> Path:
    """Phase 1 (Generator only on GPU): generate Artist-OOD, Movement-OOD, Instance-Swap,
    Content-Swap & SG-25 outputs + E2E speed, save RGBs to disk, then free generator VRAM
    before running FeatureStack referee!
    """
    out_cache = OUT / "open_gen" / f"{tag}_t{int(round(tau0*100))}.pt"
    if out_cache.exists():
        return out_cache
    out_cache.parent.mkdir(parents=True, exist_ok=True)

    pcore, style_enc, cfg, stat_mean, stat_std, w_l, b_l = load_v35_models(ckpt_path, device)
    cnx_feat = ConvNeXtExplicitAndPatchBackbone(device=device) if cfg["enc_type"] == "enc_c" else None
    dec = load_s10_decoder(device)

    ood = torch.load(CACHE_DIR / "ood_eval_cache.pt", map_location="cpu", weights_only=False)
    bench = torch.load(CACHE_DIR / "benchmarks_cache.pt", map_location="cpu", weights_only=False)

    # Encode all Open-eval candidate pools
    art = ood["artist_ood"]
    mm_art = np.memmap(ROOT / art["rgb224_path"], dtype=np.uint8, mode="r", shape=(len(art["records"]), 3, 224, 224))
    mv = ood["movement_ood"]
    mm_mv = np.memmap(ROOT / mv["rgb224_path"], dtype=np.uint8, mode="r", shape=(len(mv["records"]), 3, 224, 224))
    src150 = bench["src150"]
    mm_src150 = np.memmap(ROOT / src150["rgb224_path"], dtype=np.uint8, mode="r", shape=(len(src150["records"]), 3, 224, 224))

    def _encode_split(stat_t, mm_arr, n_tot):
        outs = []
        for s in range(0, n_tot, 32):
            e = min(s + 32, n_tot)
            u8 = torch.from_numpy(np.array(mm_arr[s:e]))
            outs.append(encode_ref_batch(cfg, style_enc, stat_t[s:e], u8, cnx_feat, stat_mean, stat_std, device).cpu())
        return torch.cat(outs, dim=0)

    e_art = _encode_split(art["stat_1561"], mm_art, len(art["records"])).to(device)
    e_mv = _encode_split(mv["stat_1561"], mm_mv, len(mv["records"])).to(device)
    e_src150 = _encode_split(src150["stat_1561"], mm_src150, len(src150["records"])).to(device)

    def _run_pairs(z_c: torch.Tensor, q_c: torch.Tensor, e_a: torch.Tensor, e_b: torch.Tensor | None, seed: int):
        N = z_c.shape[0]
        eps = torch.randn(N, 4, 64, 64, generator=torch.Generator().manual_seed(seed)).to(device)
        out_a = []
        out_b = [] if e_b is not None else None
        for s in range(0, N, 12):
            sl = slice(s, min(s + 12, N))
            zb = z_c[sl].to(device).float()
            yb = coarse_y16_lcn(((zb * w_l).sum(1, keepdim=True) + b_l).clamp(0.0, 1.0))
            qb = q_c[sl].to(device).float()
            za = sample_pcore_oneshot(pcore, zb, yb, qb, e_a[sl].to(device), eps[sl], tau0=tau0, steps=steps, wj=wj, wc=wc, device=device)
            out_a.append((decode_s10(dec, za, batch=12) * 255.0).round().clamp(0, 255).to(torch.uint8))
            if e_b is not None:
                zb_o = sample_pcore_oneshot(pcore, zb, yb, qb, e_b[sl].to(device), eps[sl], tau0=tau0, steps=steps, wj=wj, wc=wc, device=device)
                out_b.append((decode_s10(dec, zb_o, batch=12) * 255.0).round().clamp(0, 255).to(torch.uint8))
        return torch.cat(out_a, 0), (torch.cat(out_b, 0) if out_b is not None else None)

    rng = np.random.default_rng(SEED_V35 + 123)
    # 1. Artist-OOD 120 triplets (content=src150, ref_A=art_ood, ref_B=different style art_ood)
    n_c = min(120, len(src150["records"]))
    c_idx_art = np.arange(n_c)
    ra_idx_art = rng.choice(len(art["records"]), size=n_c, replace=True)
    rb_idx_art = []
    for k in ra_idx_art:
        st_k = art["records"][k]["style"]
        cands = [j for j, r in enumerate(art["records"]) if r["style"] != st_k]
        rb_idx_art.append(int(rng.choice(cands)) if cands else int((k + 1) % len(art["records"])))
    rb_idx_art = np.asarray(rb_idx_art)
    art_out_a, art_out_b = _run_pairs(src150["z_gt"][c_idx_art], src150["q32"][c_idx_art], e_art[ra_idx_art], e_art[rb_idx_art], EVAL_SEED + 1)

    # 2. Movement-OOD 120 triplets across the 5 unseen movements
    ra_idx_mv = np.arange(min(120, len(mv["records"])))
    c_idx_mv = np.arange(len(ra_idx_mv)) % len(src150["records"])
    rb_idx_mv = []
    for k in ra_idx_mv:
        st_k = mv["records"][k]["style"]
        cands = [j for j, r in enumerate(mv["records"]) if r["style"] != st_k]
        rb_idx_mv.append(int(rng.choice(cands)))
    rb_idx_mv = np.asarray(rb_idx_mv)
    mv_out_a, mv_out_b = _run_pairs(src150["z_gt"][c_idx_mv], src150["q32"][c_idx_mv], e_mv[ra_idx_mv], e_mv[rb_idx_mv], EVAL_SEED + 2)

    # 3. Instance-Swap 120 triplets: SAME movement (in mv_ood / art_ood), DIFFERENT artist/work!
    pool_inst = art["records"] + mv["records"]
    e_inst = torch.cat([e_art, e_mv], dim=0)
    mm_inst_imgs = np.concatenate([np.array(mm_art), np.array(mm_mv)], axis=0)
    by_mv: dict[str, list[int]] = {}
    for idx, r in enumerate(pool_inst):
        by_mv.setdefault(r["style"], []).append(idx)
    valid_mvs = [m for m, idxs in by_mv.items() if len(idxs) >= 4]
    inst_c, inst_ra, inst_rb = [], [], []
    for _ in range(120):
        m = valid_mvs[len(inst_c) % len(valid_mvs)]
        pair = rng.choice(by_mv[m], size=2, replace=False)
        inst_c.append(int(len(inst_c) % len(src150["records"])))
        inst_ra.append(int(pair[0]))
        inst_rb.append(int(pair[1]))
    inst_c_np, inst_ra_np, inst_rb_np = np.array(inst_c), np.array(inst_ra), np.array(inst_rb)
    inst_out_a, inst_out_b = _run_pairs(src150["z_gt"][inst_c_np], src150["q32"][inst_c_np], e_inst[inst_ra_np], e_inst[inst_rb_np], EVAL_SEED + 3)

    # 4. Content-Swap 60 pairs: same ref, two distinct contents c1 vs c2
    cs_c1 = np.arange(0, 60) % len(src150["records"])
    cs_c2 = (np.arange(0, 60) + 45) % len(src150["records"])
    cs_r = np.arange(0, 60) % len(mv["records"])
    cs_out1, _ = _run_pairs(src150["z_gt"][cs_c1], src150["q32"][cs_c1], e_mv[cs_r], None, EVAL_SEED + 4)
    cs_out2, _ = _run_pairs(src150["z_gt"][cs_c2], src150["q32"][cs_c2], e_mv[cs_r], None, EVAL_SEED + 4)

    # 5. SG-25 (125 pairs) + Real E2E RGB->RGB Throughput Benchmark
    sg_res = None
    sg_pack = bench.get("sg25")
    if sg_pack is not None:
        n_sg_c = int(sg_pack["c_z"].shape[0])
        n_sg_s = int(sg_pack["s_stat"].shape[0])
        mm_sg_c = np.memmap(ROOT / sg_pack["c_rgb224_path"], dtype=np.uint8, mode="r", shape=(n_sg_c, 3, 224, 224))
        mm_sg_s = np.memmap(ROOT / sg_pack["s_rgb224_path"], dtype=np.uint8, mode="r", shape=(n_sg_s, 3, 224, 224))
        e_sg_s = _encode_split(sg_pack["s_stat"], mm_sg_s, n_sg_s).to(device)
        sg_c_idx = np.repeat(np.arange(n_sg_c), n_sg_s)
        sg_s_idx = np.tile(np.arange(n_sg_s), n_sg_c)
        sg_out, _ = _run_pairs(sg_pack["c_z"][sg_c_idx], sg_pack["c_q32"][sg_c_idx], e_sg_s[sg_s_idx], None, EVAL_SEED + 5)

        # Cold/warm E2E RGB->RGB single-image latency benchmark (10 repeats)
        from exp.v35_cleave_one.prepare_data import _load_sd_vae_encoder, _encode_rgb_scaled
        vae_enc = _load_sd_vae_encoder(device)
        st_ck = torch.load(V32_CNX_CACHE, map_location="cpu", weights_only=False)["W_stiefel_cnx"].to(device).float()
        cnx_gray = ConvNeXtTinyStage3Extractor(device=device)
        cnx_all = cnx_feat if cnx_feat is not None else ConvNeXtExplicitAndPatchBackbone(device=device)
        xc_1 = torch.rand(1, 3, 512, 512, device=device)
        xr_1 = torch.rand(1, 3, 512, 512, device=device)
        eps_1 = torch.randn(1, 4, 64, 64, device=device)
        # Warmup
        with torch.inference_mode():
            for _ in range(3):
                zc = _encode_rgb_scaled(vae_enc, xc_1).float()
                yb = coarse_y16_lcn(((zc * w_l).sum(1, keepdim=True) + b_l).clamp(0.0, 1.0))
                qb = extract_cnx_q32(cnx_gray.extract_gray_layout(xc_1), st_ck)
                sr = cnx_all.extract_stat_1561(xr_1)
                xr_224_u8 = (F.interpolate(xr_1, (224, 224), mode="bilinear", align_corners=False) * 255).to(torch.uint8)
                es_1 = encode_ref_batch(cfg, style_enc, sr, xr_224_u8, cnx_all, stat_mean, stat_std, device)
                zo = sample_pcore_oneshot(pcore, zc, yb, qb, es_1, eps_1, tau0=tau0, steps=steps, wj=wj, wc=wc, device=device)
                _ = decode_s10(dec, zo, batch=1, output_cpu=False)
        torch.cuda.synchronize()
        lat_ms = []
        stage_ms = {"enc": [], "feat": [], "flow": [], "dec": []}
        with torch.inference_mode():
            for _ in range(10):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                zc = _encode_rgb_scaled(vae_enc, xc_1).float()
                torch.cuda.synchronize(); t1 = time.perf_counter()
                yb = coarse_y16_lcn(((zc * w_l).sum(1, keepdim=True) + b_l).clamp(0.0, 1.0))
                qb = extract_cnx_q32(cnx_gray.extract_gray_layout(xc_1), st_ck)
                sr = cnx_all.extract_stat_1561(xr_1)
                xr_224_u8 = (F.interpolate(xr_1, (224, 224), mode="bilinear", align_corners=False) * 255).to(torch.uint8)
                es_1 = encode_ref_batch(cfg, style_enc, sr, xr_224_u8, cnx_all, stat_mean, stat_std, device)
                torch.cuda.synchronize(); t2 = time.perf_counter()
                zo = sample_pcore_oneshot(pcore, zc, yb, qb, es_1, eps_1, tau0=tau0, steps=steps, wj=wj, wc=wc, device=device)
                torch.cuda.synchronize(); t3 = time.perf_counter()
                _ = decode_s10(dec, zo, batch=1, output_cpu=False)
                torch.cuda.synchronize(); t4 = time.perf_counter()
                lat_ms.append((t4 - t0) * 1000.0)
                stage_ms["enc"].append((t1 - t0) * 1000.0)
                stage_ms["feat"].append((t2 - t1) * 1000.0)
                stage_ms["flow"].append((t3 - t2) * 1000.0)
                stage_ms["dec"].append((t4 - t3) * 1000.0)
        # Batched throughput (batch=8, chunked S10 decode=2 keeps 3060 L2 cache fast)
        xc_8 = torch.rand(8, 3, 512, 512, device=device)
        xr_8 = torch.rand(8, 3, 512, 512, device=device)
        eps_8 = torch.randn(8, 4, 64, 64, device=device)
        torch.cuda.synchronize()
        t_b0 = time.perf_counter()
        with torch.inference_mode():
            for _ in range(3):
                zc8 = _encode_rgb_scaled(vae_enc, xc_8).float()
                yb8 = coarse_y16_lcn(((zc8 * w_l).sum(1, keepdim=True) + b_l).clamp(0.0, 1.0))
                qb8 = extract_cnx_q32(cnx_gray.extract_gray_layout(xc_8), st_ck)
                sr8 = cnx_all.extract_stat_1561(xr_8)
                xr8_u8 = (F.interpolate(xr_8, (224, 224), mode="bilinear", align_corners=False) * 255).to(torch.uint8)
                es8 = encode_ref_batch(cfg, style_enc, sr8, xr8_u8, cnx_all, stat_mean, stat_std, device)
                zo8 = sample_pcore_oneshot(pcore, zc8, yb8, qb8, es8, eps_8, tau0=tau0, steps=steps, wj=wj, wc=wc, device=device)
                _ = decode_s10(dec, zo8, batch=2, output_cpu=False)
                torch.cuda.synchronize()
        b8_ms = (time.perf_counter() - t_b0) * 1000.0 / 24.0
        mean_ms = float(np.mean(lat_ms))
        sg_res = {
            "sg_out": sg_out,
            "sg_c_u8": torch.from_numpy(np.array(mm_sg_c[sg_c_idx])),
            "sg_s_u8": torch.from_numpy(np.array(mm_sg_s[sg_s_idx])),
            "e2e_ms_per_img": round(mean_ms, 2),
            "e2e_img_per_sec": round(1000.0 / mean_ms, 2),
            "e2e_batch8_ms_per_img": round(b8_ms, 2),
            "e2e_batch8_img_per_sec": round(1000.0 / b8_ms, 2),
            "e2e_stages_ms": {k: round(float(np.mean(v)), 2) for k, v in stage_ms.items()},
        }

    torch.save({
        "art": (art_out_a, art_out_b, torch.from_numpy(np.array(mm_src150[c_idx_art])),
                torch.from_numpy(np.array(mm_art[ra_idx_art])), torch.from_numpy(np.array(mm_art[rb_idx_art]))),
        "mv": (mv_out_a, mv_out_b, torch.from_numpy(np.array(mm_src150[c_idx_mv])),
               torch.from_numpy(np.array(mm_mv[ra_idx_mv])), torch.from_numpy(np.array(mm_mv[rb_idx_mv]))),
        "inst": (inst_out_a, inst_out_b, torch.from_numpy(np.array(mm_src150[inst_c_np])),
                 torch.from_numpy(mm_inst_imgs[inst_ra_np]), torch.from_numpy(mm_inst_imgs[inst_rb_np])),
        "cs": (cs_out1, cs_out2, torch.from_numpy(np.array(mm_src150[cs_c1])),
               torch.from_numpy(np.array(mm_src150[cs_c2])), torch.from_numpy(np.array(mm_mv[cs_r]))),
        "sg": sg_res,
    }, out_cache)
    return out_cache


@torch.no_grad()
def _score_open_cache(cache_p: Path, device: str = "cuda") -> dict:
    """Phase 2 (Referee only on GPU): isolated FeatureStack scoring over saved uint8 tensors."""
    d = torch.load(cache_p, map_location="cpu", weights_only=False)
    stack = FeatureStack(device)
    vgg = load_vgg16_features_offline(device).eval()
    im_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def _pils(u8_t: torch.Tensor) -> list[Image.Image]:
        arr = u8_t.permute(0, 2, 3, 1).numpy()
        return [Image.fromarray(arr[i]) for i in range(arr.shape[0])]

    def _feat(u8_t: torch.Tensor) -> dict:
        return stack.extract(_pils(u8_t), batch=16)

    def _score_triplet(oa, ob, xc, ra, rb):
        fa, fb, fc, fra, frb = _feat(oa), _feat(ob), _feat(xc), _feat(ra), _feat(rb)
        dino_c = float((fa["dino"] * fc["dino"]).sum(-1).mean())
        dino_s_aa = (fa["dino"] * fra["dino"]).sum(-1)
        dino_s_ab = (fa["dino"] * frb["dino"]).sum(-1)
        dino_s_bb = (fb["dino"] * frb["dino"]).sum(-1)
        dino_s_ba = (fb["dino"] * fra["dino"]).sum(-1)
        clip_s = float((fa["clip"] * fra["clip"]).sum(-1).mean())
        dino_s = float(dino_s_aa.mean())
        follow_2way = float((((dino_s_aa + dino_s_bb) > (dino_s_ab + dino_s_ba)).float().mean()))
        margin_2way = float(((dino_s_aa - dino_s_ab + dino_s_bb - dino_s_ba) * 0.5).mean())
        delta_ref = float(1.0 - (fa["dino"] * fb["dino"]).sum(-1).mean())
        xc_ref = F.interpolate(xc.float() / 255.0, size=oa.shape[-2:], mode="bilinear", align_corners=False)
        lp = float(stack.lpips_vs(oa, xc_ref, batch=8).mean())
        return {
            "n": oa.shape[0],
            "dino_c": round(dino_c, 4),
            "dino_s": round(dino_s, 4),
            "clip_s": round(clip_s, 4),
            "style_affinity": round(0.5 * (dino_s + clip_s), 4),
            "lpips": round(lp, 4),
            "follow_2way": round(follow_2way, 4),
            "margin_2way": round(margin_2way, 4),
            "delta_ref_dino": round(delta_ref, 4),
        }

    res = {
        "artist_ood": _score_triplet(*d["art"]),
        "movement_ood": _score_triplet(*d["mv"]),
        "instance_swap": _score_triplet(*d["inst"]),
    }

    # Content-Swap specificity
    cs1, cs2, c1, c2, cr = d["cs"]
    f1, f2, fc1, fc2 = _feat(cs1), _feat(cs2), _feat(c1), _feat(c2)
    c11 = (f1["dino"] * fc1["dino"]).sum(-1)
    c12 = (f1["dino"] * fc2["dino"]).sum(-1)
    c22 = (f2["dino"] * fc2["dino"]).sum(-1)
    c21 = (f2["dino"] * fc1["dino"]).sum(-1)
    res["content_swap"] = {
        "n": cs1.shape[0],
        "content_follow_2way": round(float((((c11 + c22) > (c12 + c21)).float().mean())), 4),
        "dino_c": round(float(0.5 * (c11.mean() + c22.mean())), 4),
    }

    # SG-25
    if d.get("sg") is not None:
        sg = d["sg"]
        fo, fc, fs = _feat(sg["sg_out"]), _feat(sg["sg_c_u8"]), _feat(sg["sg_s_u8"])
        dc = float((fo["dino"] * fc["dino"]).sum(-1).mean())
        ds = float((fo["dino"] * fs["dino"]).sum(-1).mean())
        cs = float((fo["clip"] * fs["clip"]).sum(-1).mean())
        sg_xc_ref = F.interpolate(sg["sg_c_u8"].float() / 255.0, size=sg["sg_out"].shape[-2:], mode="bilinear", align_corners=False)
        lp = float(stack.lpips_vs(sg["sg_out"], sg_xc_ref, batch=8).mean())
        # VGG Gram loss
        grams = []
        for s in range(0, sg["sg_out"].shape[0], 16):
            eo = min(s + 16, sg["sg_out"].shape[0])
            xo = (F.interpolate(sg["sg_out"][s:eo].to(device).float() / 255.0, (256, 256), mode="bilinear", align_corners=False) - im_mean) / im_std
            xs = (F.interpolate(sg["sg_s_u8"][s:eo].to(device).float() / 255.0, (256, 256), mode="bilinear", align_corners=False) - im_mean) / im_std
            for idx, m in enumerate(vgg):
                xo = m(xo)
                xs = m(xs)
                if idx in (3, 8, 15, 22):
                    B_, C_, H_, W_ = xo.shape
                    fo_v = xo.view(B_, C_, H_ * W_)
                    fs_v = xs.view(B_, C_, H_ * W_)
                    go = torch.bmm(fo_v, fo_v.transpose(1, 2)) / (C_ * H_ * W_)
                    gs = torch.bmm(fs_v, fs_v.transpose(1, 2)) / (C_ * H_ * W_)
                    grams.append(float(F.mse_loss(go, gs).item()))
        res["sg25"] = {
            "n_pairs": sg["sg_out"].shape[0],
            "dino_c": round(dc, 4),
            "dino_s": round(ds, 4),
            "clip_s": round(cs, 4),
            "style_affinity": round(0.5 * (ds + cs), 4),
            "lpips": round(lp, 4),
            "vgg_gram_loss": round(float(np.mean(grams)), 5),
            "e2e_ms_per_img": sg["e2e_ms_per_img"],
            "e2e_img_per_sec": sg["e2e_img_per_sec"],
            "e2e_batch8_ms_per_img": sg.get("e2e_batch8_ms_per_img"),
            "e2e_batch8_img_per_sec": sg.get("e2e_batch8_img_per_sec"),
            "e2e_stages_ms": sg.get("e2e_stages_ms"),
        }
    return res


def eval_arm_full(
    ckpt_path: Path,
    *,
    tag: str,
    tau0: float = 0.50,
    wj: float = 3.2,
    wc: float = 1.6,
    steps: int = 6,
    device: str = "cuda",
) -> dict:
    # 1. Official test750 (1-Shot) + subprocess referee
    m_dir = generate_test750_oneshot(ckpt_path, tag=tag, tau0=tau0, wj=wj, wc=wc, steps=steps, device=device)
    s750 = read_json(m_dir / "summary_v35.json")

    # Wrong counterfactual test on same tau0
    m_wrong = generate_test750_oneshot(ckpt_path, tag=f"{tag}_wrong", tau0=tau0, wj=wj, wc=wc, steps=steps, wrong=True, device=device)
    sw = read_json(m_wrong / "summary_v35.json")

    # 2. Open-domain suites (Artist-OOD, Movement-OOD, Instance-Swap, Content-Swap, SG-25)
    # Run scoring in fresh GPU state / subprocess cleanly via inline Python invocation
    cache_p = _generate_open_images_for_eval(ckpt_path, tag=tag, tau0=tau0, wj=wj, wc=wc, steps=steps, device=device)
    gc.collect()
    torch.cuda.empty_cache()

    from src.utils.runtime import run_isolated_python
    open_json = MEAS_DIR / f"{tag}_open.json"
    if not open_json.exists():
        rc = run_isolated_python(
            "exp.v35_cleave_one.eval_open",
            ["--score-cache", str(cache_p), "--out-json", str(open_json), "--device", device],
        )
        if rc != 0:
            raise RuntimeError(f"Open score subprocess failed rc={rc}")
    open_res = read_json(open_json)

    c = s750["cross600"]
    sm = s750["same150"]
    cw = sw["cross600"]
    full_rep = {
        "arm": tag,
        "ckpt": str(ckpt_path),
        "tau0": tau0,
        "wj": wj,
        "steps": steps,
        "utc": utc(),
        "test750_cross600": {
            "csd_top1": round(c["csd_top1"], 4),
            "csd_margin": round(c["csd_margin"], 4),
            "dino_c": round(c["dino_c"], 4),
            "dino_s": round(c["dino_s"], 4),
            "clip_s": round(c["clip_s"], 4),
            "style_affinity": round(c["style_affinity"], 4),
            "lpips": round(c["lpips"], 4),
        },
        "test750_same150": {
            "csd_top1": round(sm["csd_top1"], 4),
            "dino_c": round(sm["dino_c"], 4),
        },
        "test750_wrong_ctrl": {
            "csd_top1": round(cw["csd_top1"], 4),
            "causal_delta_pp": round((c["csd_top1"] - cw["csd_top1"]) * 100.0, 2),
        },
        **open_res,
    }
    save_json(MEAS_DIR / f"{tag}_full_report.json", full_rep)
    print(f"[V35 Eval {tag}] test750 Top1={full_rep['test750_cross600']['csd_top1']:.4f} D-C={full_rep['test750_cross600']['dino_c']:.4f} "
          f"D-S={full_rep['test750_cross600']['dino_s']:.4f} | MvOOD follow={open_res['movement_ood']['follow_2way']:.4f} "
          f"| InstSwap follow={open_res['instance_swap']['follow_2way']:.4f}", flush=True)
    return full_rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--tau0", type=float, default=0.35)
    ap.add_argument("--wj", type=float, default=3.2)
    ap.add_argument("--wc", type=float, default=1.6)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--tau-sweep", action="store_true")
    ap.add_argument("--score-cache", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    sanitize_cuda_env()

    if a.score_cache:
        res = _score_open_cache(Path(a.score_cache), device=a.device)
        save_json(Path(a.out_json), res)
        return

    ckpt_p = Path(a.ckpt)
    tag = a.tag or ckpt_p.stem
    if a.tau_sweep:
        sweep = []
        for t0 in (0.0, 0.35, 0.50, 0.65, 0.80):
            r = eval_arm_full(ckpt_p, tag=f"{tag}_t{int(round(t0*100)):02d}", tau0=t0, wj=a.wj, wc=a.wc, steps=a.steps, device=a.device)
            sweep.append(r)
        save_json(MEAS_DIR / f"{tag}_tau_sweep.json", sweep)
    else:
        eval_arm_full(ckpt_p, tag=tag, tau0=a.tau0, wj=a.wj, wc=a.wc, steps=a.steps, device=a.device)


if __name__ == "__main__":
    main()
