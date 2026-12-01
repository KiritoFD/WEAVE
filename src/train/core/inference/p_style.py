"""Continuous V34 style cache and diversity helpers."""
from __future__ import annotations
import gc, time
from pathlib import Path
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from exp.v18 import tasks_and_sources
from exp.v20.submode_patchswd import load_convnext_tiny_offline
from exp.v27_single.bare_q32 import load_cache
from exp.v32_nodino.build_cnx_assets import build_or_load_cnx_assets
from exp.v34_frontier import OUT, SEED_V34, V32_ECORE_CKPT
from exp.v20.slf_flow import project_latent_y16_lcn
from src.model.student import build_student_model
from src.model.conditioning import integrate_v33_trajectory
from src.train.core.support.p_schedule import schedule_for_v34
from src.utils import decode_s10, load_s10_decoder
from src.utils.protocol import EVAL_SEED
from src.utils.runtime import sanitize_cuda_env, seed_all, utc
from src.utils.structure import dwt2_haar, rgb_to_gray


class MultiScaleTextureExtractor(nn.Module):
    """Frozen multi-scale ConvNeXt-Tiny channel std (96+192+384) + 2-level Haar wavelet energy (12) = 684-D."""

    def __init__(self, device: str = "cuda", *, checkpoint_path: Path | None = None):
        super().__init__()
        cnx = load_convnext_tiny_offline(device, checkpoint_path=checkpoint_path)
        self.s1 = cnx[:2].eval()
        self.s2 = cnx[2:4].eval()
        self.s3 = cnx[4:6].eval()
        for mod in (self.s1, self.s2, self.s3):
            for p in mod.parameters():
                p.requires_grad_(False)
        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, rgb01: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(rgb01.float().clamp(0.0, 1.0), size=(256, 256), mode="bilinear", align_corners=False)
        xn = (x - self.im_mean.to(x.device)) / self.im_std.to(x.device)
        f1 = self.s1(xn).float()
        f2 = self.s2(f1).float()
        f3 = self.s3(f2).float()
        std1 = f1.std(dim=(2, 3), unbiased=False)  # (B, 96)
        std2 = f2.std(dim=(2, 3), unbiased=False)  # (B, 192)
        std3 = f3.std(dim=(2, 3), unbiased=False)  # (B, 384)

        g1 = rgb_to_gray(x)
        ll1, lh1, hl1, hh1 = dwt2_haar(g1)
        ll2, lh2, hl2, hh2 = dwt2_haar(ll1)

        def _band_feats(lh: torch.Tensor, hl: torch.Tensor, hh: torch.Tensor) -> list[torch.Tensor]:
            eh = torch.log1p(lh.abs().mean(dim=(1, 2, 3)) * 10.0)
            ev = torch.log1p(hl.abs().mean(dim=(1, 2, 3)) * 10.0)
            ed = torch.log1p(hh.abs().mean(dim=(1, 2, 3)) * 10.0)
            tot = eh + ev + ed + 1e-6
            hv_ratio = (eh - ev) / tot
            hf_total = torch.log1p((lh.square().mean(dim=(1, 2, 3)) + hl.square().mean(dim=(1, 2, 3)) + hh.square().mean(dim=(1, 2, 3))).sqrt() * 10.0)
            diag_ratio = ed / tot
            return [eh, ev, ed, hv_ratio, hf_total, diag_ratio]

        haar_feats = torch.stack(_band_feats(lh1, hl1, hh1) + _band_feats(lh2, hl2, hh2), dim=-1)  # (B, 12)
        return torch.cat([std1, std2, std3, haar_feats], dim=-1)


@torch.no_grad()
def build_or_load_style_instances(
    device: str = "cuda", *, convnext_path: Path | None = None, s10_path: Path | None = None,
) -> dict[str, Any]:
    """Build or load train_4400-only instance-level style statistics & 684-D multi-scale texture cache."""
    cache_dir = OUT / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / "v34_style_instances.pt"
    if p.exists():
        return torch.load(p, map_location="cpu", weights_only=False)

    sanitize_cuda_env()
    seed_all(SEED_V34 + 10)
    t0 = time.monotonic()

    assets = build_or_load_cnx_assets(device=device)
    stiefel, cnx_bank = assets["stiefel"], assets["bank"]
    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    tr = v18["train"]
    sid_all = tr["sid"].long().cpu()
    inst_417 = F.normalize(cnx_bank["norm_417_all"].float().cpu(), dim=-1)  # (4400, 417)
    inst_scene = F.normalize(F.avg_pool2d(stiefel["train"]["cnx_gray"].float().cpu(), 4).flatten(1), dim=-1)  # (4400, 6144)

    dec = load_s10_decoder(device, checkpoint_path=s10_path).to(torch.bfloat16).eval().requires_grad_(False)
    tex_ext = MultiScaleTextureExtractor(device=device, checkpoint_path=convnext_path).eval()
    tex_chunks = []
    for st in range(0, len(tr["z"]), 32):
        sl = slice(st, min(st + 32, len(tr["z"])))
        rgb = decode_s10(dec, tr["z"][sl].to(device).float(), dtype=torch.bfloat16, batch=sl.stop - sl.start, output_cpu=False).clamp(0.0, 1.0)
        tex_chunks.append(tex_ext(rgb).cpu())
    tex_raw = torch.cat(tex_chunks, 0)  # (4400, 684)
    del dec, tex_ext
    gc.collect()
    torch.cuda.empty_cache()

    tex_mu = tex_raw.mean(dim=0, keepdim=True)
    tex_sd = tex_raw.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-4)
    inst_tex = F.normalize((tex_raw - tex_mu) / tex_sd, dim=-1)  # (4400, 684)
    inst_1101 = torch.cat([inst_417, inst_tex], dim=-1)  # 1:1 balanced energy between 417-D and 684-D

    # Per-style indices and top-8 same-style neighbor indices in scene+style space (for continuous training mixup)
    style_indices: list[torch.Tensor] = []
    knn8 = torch.zeros(len(sid_all), 8, dtype=torch.long)
    knn_sim = inst_417 @ inst_417.T
    for s in range(5):
        s_idx = (sid_all == s).nonzero(as_tuple=True)[0]
        style_indices.append(s_idx)
        sub_sim = knn_sim[s_idx][:, s_idx]
        sub_sim.fill_diagonal_(-1e9)
        top8 = sub_sim.topk(8, dim=1).indices
        knn8[s_idx] = s_idx[top8]

    # Pick two maximally separated representative exemplars per style (excluding outliers via scene-density medoid check)
    extreme_pairs = torch.zeros(5, 2, dtype=torch.long)
    for s in range(5):
        s_idx = style_indices[s]
        feats = F.normalize(inst_1101[s_idx], dim=-1)
        sim_mat = feats @ feats.T
        # Keep core 70% highest mean cosine to avoid freak corruptions, then pick farthest pair
        mean_sim = sim_mat.mean(dim=1)
        keep_mask = mean_sim >= torch.quantile(mean_sim, 0.30)
        core_sub = s_idx[keep_mask]
        core_feats = feats[keep_mask]
        pair_sim = core_feats @ core_feats.T
        flat_idx = int(pair_sim.argmin().item())
        i_a, i_b = divmod(flat_idx, len(core_sub))
        extreme_pairs[s, 0] = core_sub[i_a]
        extreme_pairs[s, 1] = core_sub[i_b]

    payload = {
        "updated_utc": utc(),
        "wall_sec": round(time.monotonic() - t0, 2),
        "sid": sid_all,
        "inst_417": inst_417.half(),
        "inst_tex": inst_tex.half(),
        "inst_1101": inst_1101.half(),
        "inst_scene": inst_scene.half(),
        "tex_mu": tex_mu,
        "tex_sd": tex_sd,
        "style_indices": style_indices,
        "knn8": knn8,
        "extreme_pairs": extreme_pairs,
    }
    torch.save(payload, p)
    print(f"[V34 InstCache] Built train_4400 continuous instance cache in {payload['wall_sec']:.1f}s -> {p}", flush=True)
    return payload


@torch.no_grad()
def measure_style_diversity(
    arm_name: str,
    ckpt_path: Path,
    *,
    n_tasks: int = 50,
    device: str = "cuda",
    r4_raw_stats_path: str | Path | None = None,
    convnext_path: Path | None = None,
    s10_path: Path | None = None,
) -> dict[str, Any]:
    """Diversity probe: keep source, noise, Q32, and E-Core draft fixed; vary only style vector u_A -> u_mid -> u_B."""
    sanitize_cuda_env()
    from src.train.core.inference.p_model import load_pcore_from_v34_ckpt

    model, cfg = load_pcore_from_v34_ckpt(ckpt_path, device=device)
    style_mode = str(cfg.get("style_mode", "k8"))
    assets = build_or_load_cnx_assets(device=device)
    stiefel, cnx_bank = assets["stiefel"], assets["bank"]
    inst_cache = build_or_load_style_instances(device=device, convnext_path=convnext_path, s10_path=s10_path)

    ec_sv = torch.load(r4_raw_stats_path or V32_ECORE_CKPT, map_location="cpu", weights_only=False)
    raw_stats = ec_sv["raw_stats"].to(device)
    priors_ec = {k: v.to(device).float() for k, v in ec_sv["priors"].items()}
    ecore = build_student_model(ec_sv.get("arch", "unet"), raw_stats.shape[-1], device=device).eval().requires_grad_(False)
    ecore.load_state_dict(ec_sv["ema"], strict=True)

    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    ts = load_cache("runs/v18/cache/test750_struct_cache.pt")
    dec = load_s10_decoder(device, checkpoint_path=s10_path)
    tex_ext = MultiScaleTextureExtractor(device=device, checkpoint_path=convnext_path).eval()

    tasks, z_src, _ = tasks_and_sources()
    cross_idx = [i for i, t in enumerate(tasks) if t["source_style_id"] != t["target_style_id"]]
    stride = max(1, len(cross_idx) // n_tasks)
    pick = torch.tensor(cross_idx[::stride][:n_tasks], dtype=torch.long)

    zb = z_src[pick].to(device).float()
    c64_b = ts["c_64"][pick].to(device).float()
    q16_b = stiefel["test750"]["q32"][pick].to(device).float()
    y16_b = project_latent_y16_lcn(zb, v18["luma_proj"]["w"].to(device).float(), v18["luma_proj"]["b"].to(device).float())
    tid_b = torch.tensor([tasks[i]["target_style_id"] for i in pick.tolist()], dtype=torch.long, device=device)
    eps_full = torch.randn(z_src.shape, generator=torch.Generator().manual_seed(EVAL_SEED))
    eps_b = eps_full[pick].to(device).float()

    kw = {k: v for k, v in schedule_for_v34(0.85).items() if k != "draft_lambda"}
    ze_b = ecore(zb, c64_b, q16_b, tid_b, torch.full((len(pick),), 0.75, device=device), raw_stats, priors_ec, noise=eps_b)

    if style_mode == "k8":
        sub_417 = cnx_bank["sub_raw417"].to(device).float()
        # Pick the two farthest K=8 sub-schools per target style
        pair_u = []
        for s in range(5):
            norms = F.normalize(sub_417[s], dim=-1)
            flat = int((norms @ norms.T).argmin().item())
            ka, kb = divmod(flat, 8)
            pair_u.append((sub_417[s, ka], sub_417[s, kb]))
        u_a = torch.stack([pair_u[int(s)][0] for s in tid_b.tolist()], dim=0)
        u_b = torch.stack([pair_u[int(s)][1] for s in tid_b.tolist()], dim=0)
    else:
        ext_idx = inst_cache["extreme_pairs"]  # (5, 2)
        u_bank = inst_cache[style_mode].to(device).float()
        u_a = u_bank[ext_idx[tid_b.cpu(), 0]]
        u_b = u_bank[ext_idx[tid_b.cpu(), 1]]

    u_mid = 0.5 * u_a + 0.5 * u_b
    rgbs, texs = [], []
    for u_cond in (u_a, u_mid, u_b):
        zo = integrate_v33_trajectory(model, ze_b, eps_b, y16_b, q16_b, tid_b, u_cond, steps=6, solver="dpm2m", **kw)
        rgb = decode_s10(dec, zo, batch=25, output_cpu=False).clamp(0.0, 1.0)
        rgbs.append(rgb)
        texs.append(tex_ext(rgb))

    rgb_a, rgb_mid, rgb_b = rgbs
    tex_a, tex_mid, tex_b = texs
    pix_l1_ab = float((rgb_a - rgb_b).abs().mean().item())
    pix_l1_amid = float((rgb_a - rgb_mid).abs().mean().item())
    pix_l1_midb = float((rgb_mid - rgb_b).abs().mean().item())
    tex_cos_ab = float(F.cosine_similarity(tex_a, tex_b, dim=-1).mean().item())
    mean_rgb_shift = float((rgb_a.mean(dim=(2, 3)) - rgb_b.mean(dim=(2, 3))).abs().mean().item())
    midpoint_ratio = pix_l1_amid / max(pix_l1_ab, 1e-6)

    del model, ecore, dec, tex_ext
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "arm": arm_name,
        "style_mode": style_mode,
        "n_tasks": int(len(pick)),
        "pix_l1_uA_vs_uB": round(pix_l1_ab, 5),
        "pix_l1_uA_vs_uMid": round(pix_l1_amid, 5),
        "pix_l1_uMid_vs_uB": round(pix_l1_midb, 5),
        "midpoint_l1_ratio": round(midpoint_ratio, 4),
        "mean_rgb_color_shift": round(mean_rgb_shift, 5),
        "cnx_tex_cos_uA_vs_uB": round(tex_cos_ab, 5),
    }
