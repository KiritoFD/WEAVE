"""Train V35 CLEAVE-One Open-Domain One-Shot P-Core (Arms O0 - O4).

Implements Spec §1-§4:
  - O0: 417-D continuous stats + V32 backbone inheritance (zero class slots, weight transfer check)
  - O1: StyleEncoderA (1,561-D stats -> 256-D) + P-Core finetune
  - O2: StyleEncoderC (1,561-D stats + Unordered Patch Encoder B) + P-Core finetune
  - O3: O2 + differentiable S10 + Frozen VGG-16 Reference Swap loss (3060-safe BF16 micro-chunk)
  - O4: O3 recipe scaled to ~44M P-Core (base_dim=204)

Triplet mixture per update:
  - 40% Same-artist cross-work real reconstruction (x_c = img_i, x_r = same-artist img_j, x_gt = img_i)
  - 40% Reverse de-styled proxy (x_c = destylized proxy_i, x_r = img_i, x_gt = img_i)
  - 20% V32 5-style cross-movement teacher replay (frozen V32 PCore_NoDINO velocity distillation)
"""
from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exp.v20.slf_flow import coarse_y16_lcn
from exp.v29_biglittle.pcore_model import PCoreSLFUNet
from exp.v35_cleave_one import CACHE_DIR, CKPT_DIR, ROOT, SEED_V35, V32_PCORE_CKPT
from exp.v35_cleave_one.losses import FrozenVGGStyleCritic, pseudo_huber_loss, reference_swap_loss
from exp.v35_cleave_one.models import OneShotPCoreNet, StyleEncoderA, StyleEncoderC
from exp.v35_cleave_one.probe_encoder import _random_crop_aug
from exp.v35_cleave_one.style_features import ConvNeXtExplicitAndPatchBackbone
from src.utils import decode_s10, load_s10_decoder
from src.utils.runtime import bf16_autocast, sanitize_cuda_env, save_json, seed_all, tier_micro_accum, utc


ARM_CONFIGS = {
    "O0": {"base_dim": 144, "style_dim": 417, "enc_type": "raw417", "use_swap": False, "steps": 1400},
    "O1": {"base_dim": 144, "style_dim": 256, "enc_type": "enc_a",  "use_swap": False, "steps": 1500},
    "O2": {"base_dim": 144, "style_dim": 256, "enc_type": "enc_c",  "use_swap": False, "steps": 1400},
    "O3": {"base_dim": 144, "style_dim": 256, "enc_type": "enc_c",  "use_swap": True,  "steps": 1400},
    "O4": {"base_dim": 204, "style_dim": 256, "enc_type": "enc_c",  "use_swap": True,  "steps": 1400},
}


@torch.no_grad()
def _ema_update(ema: nn.Module, src: nn.Module, decay: float = 0.995) -> None:
    for pe, ps in zip(ema.parameters(), src.parameters()):
        pe.data.lerp_(ps.data, 1.0 - decay)


def _compute_y16(z: torch.Tensor, w_l: torch.Tensor, b_l: torch.Tensor) -> torch.Tensor:
    y64 = ((z.float() * w_l).sum(dim=1, keepdim=True) + b_l).clamp(0.0, 1.0)
    return coarse_y16_lcn(y64)


def train_arm(
    arm: str,
    *,
    steps_override: int = 0,
    warmup_steps: int = 250,
    eff_batch: int = 48,
    lr_pcore: float = 1.5e-4,
    swap_weight: float = 0.75,
    swap_micro: int = 1,
    device: str = "cuda",
) -> Path:
    assert arm in ARM_CONFIGS, f"Unknown arm {arm}"
    cfg = dict(ARM_CONFIGS[arm])
    steps = steps_override if steps_override > 0 else cfg["steps"]
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    out_ckpt = CKPT_DIR / f"{arm}.pt"
    if out_ckpt.exists():
        print(f"[V35 {arm}] Checkpoint already exists at {out_ckpt}", flush=True)
        return out_ckpt

    seed_all(SEED_V35 + list(ARM_CONFIGS).index(arm) * 100)

    # 1. Load precomputed Seen-Train cache + V32 assets (zero OOD touched!)
    seen = torch.load(CACHE_DIR / "seen_train_cache.pt", map_location="cpu", weights_only=False)
    n_seen = int(seen["n_seen"])
    z_gt_all = seen["z_gt"]
    y64_proxy_all = seen["y64_proxy"]
    q32_all = seen["q32"]
    q32_proxy_all = seen["q32_proxy"]
    stat_all = seen["stat_1561"]
    stat_mean = seen["stat_mean"].to(device)
    stat_std = seen["stat_std"].to(device)
    artist_multi: dict[str, list[int]] = seen["artist_multi"]
    multi_keys = list(artist_multi.keys())
    mm_seen = np.memmap(ROOT / seen["rgb224_path"], dtype=np.uint8, mode="r", shape=(n_seen, 3, 224, 224))

    # V32 luma projection + 5-style train pool for 20% cross-movement teacher replay
    v32_ck = torch.load(V32_PCORE_CKPT, map_location="cpu", weights_only=False)
    v32_teacher = PCoreSLFUNet(base_dim=144, u_dim=417, cond_dim=320, use_gamma=True, normalize_u=True).to(device).eval()
    v32_teacher.load_state_dict(v32_ck["ema"], strict=True)
    for p in v32_teacher.parameters():
        p.requires_grad_(False)

    # Core 5-style subset inside seen_train for V32 teacher cross replay
    core_map = {
        "Early Renaissance": 0,
        "Impressionism": 1,
        "Minimalism": 2,
        "Rococo": 3,
        "Ukiyo-e": 4,
    }
    core_by_sid: dict[int, list[int]] = {s: [] for s in range(5)}
    for idx, st in enumerate(seen["styles"]):
        if st in core_map:
            core_by_sid[core_map[st]].append(idx)
    core_by_sid_np = {s: np.asarray(v, dtype=np.int64) for s, v in core_by_sid.items()}

    # Fit deterministic luma_proj from seen_train RGB224 luminance <-> z_gt (fit strictly on seen_train!)
    with torch.no_grad():
        sample_idx = np.linspace(0, n_seen - 1, min(1024, n_seen), dtype=np.int64)
        zs = z_gt_all[sample_idx].float().to(device)  # (M, 4, 64, 64)
        rs = torch.from_numpy(np.array(mm_seen[sample_idx])).to(device).float() / 255.0
        ys = (0.299 * rs[:, 0:1] + 0.587 * rs[:, 1:2] + 0.114 * rs[:, 2:3])
        ys64 = F.interpolate(ys, size=(64, 64), mode="area")
        X = torch.cat([zs.permute(0, 2, 3, 1).reshape(-1, 4), torch.ones((zs.shape[0] * 4096, 1), device=device)], dim=1)
        sol = torch.linalg.lstsq(X, ys64.permute(0, 2, 3, 1).reshape(-1, 1)).solution
        w_l = sol[:4, 0].view(1, 4, 1, 1).contiguous()
        b_l = sol[4, 0].view(1).contiguous()

    # 2. Build P-Core + Style Encoder
    pcore = OneShotPCoreNet(
        base_dim=cfg["base_dim"],
        style_dim=cfg["style_dim"],
        cond_dim=320,
        use_gamma=True,
        normalize_style=True,
        per_layer_adagn=True,
    ).to(device)
    if cfg["base_dim"] == 144:
        inh = pcore.load_v32_backbone(V32_PCORE_CKPT)
        print(f"[V35 {arm}] Inherited V32 P-Core backbone: {inh}", flush=True)
    else:
        print(f"[V35 {arm}] Initialized widened {cfg['base_dim']}-ch P-Core ({sum(p.numel() for p in pcore.parameters())/1e6:.2f}M)", flush=True)
    pcore_ema = copy.deepcopy(pcore).eval()
    for p in pcore_ema.parameters():
        p.requires_grad_(False)

    cnx_feat = ConvNeXtExplicitAndPatchBackbone(device=device)
    style_enc: nn.Module | None = None
    style_enc_ema: nn.Module | None = None
    if cfg["enc_type"] == "enc_a":
        style_enc = StyleEncoderA(1561, 256, stat_mean=stat_mean, stat_std=stat_std).to(device)
    elif cfg["enc_type"] == "enc_c":
        style_enc = StyleEncoderC(1561, 256, stat_mean=stat_mean, stat_std=stat_std, attr_dim=33).to(device)
        probe_ckpt = CKPT_DIR / "style_encoder_c_pretrain.pt"
        if probe_ckpt.exists():
            sd_p = torch.load(probe_ckpt, map_location="cpu", weights_only=False)["state_dict"]
            style_enc.load_state_dict(sd_p, strict=True)
            print(f"[V35 {arm}] Loaded pretrained StyleEncoderC from {probe_ckpt}", flush=True)
    if style_enc is not None:
        style_enc_ema = copy.deepcopy(style_enc).eval()
        for p in style_enc_ema.parameters():
            p.requires_grad_(False)

    # Swap losses helpers (O3/O4 only)
    s10_dec = load_s10_decoder(device) if cfg["use_swap"] else None
    vgg_critic = FrozenVGGStyleCritic(device=device) if cfg["use_swap"] else None

    # Auto-tier micro-batch for 12GB 3060 safety
    max_micro = 8 if cfg["base_dim"] > 144 else 12
    micro, accum = tier_micro_accum(eff_batch, default_micro_24gb=24, max_micro_12gb=max_micro, max_micro_8gb=6, device=device)
    print(f"[V35 {arm}] Training {steps} updates (eff={eff_batch} = {micro}x{accum}), swap={cfg['use_swap']}", flush=True)

    # Condition interface parameter identification for staged warmup
    cond_param_names = set()
    for n, _ in pcore.named_parameters():
        if n.startswith(("style_cond_mlp.", "layer_style_heads.")):
            cond_param_names.add(n)

    def _make_opt(warmup_only: bool):
        groups = []
        if warmup_only:
            for n, p in pcore.named_parameters():
                p.requires_grad_(n in cond_param_names)
            groups.append({"params": [p for p in pcore.parameters() if p.requires_grad], "lr": lr_pcore * 2.0})
        else:
            for p in pcore.parameters():
                p.requires_grad_(True)
            groups.append({"params": list(pcore.parameters()), "lr": lr_pcore})
        if style_enc is not None:
            for p in style_enc.parameters():
                p.requires_grad_(True)
            groups.append({"params": list(style_enc.parameters()), "lr": lr_pcore * (1.0 if warmup_only else 0.35)})
        return torch.optim.AdamW(groups, weight_decay=1e-4)

    do_warmup = (cfg["base_dim"] == 144 and arm != "O0" and warmup_steps > 0)
    opt = _make_opt(warmup_only=do_warmup)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps - warmup_steps if do_warmup else steps), eta_min=lr_pcore * 0.08)

    rng = np.random.default_rng(SEED_V35 + 7)
    t_start = time.perf_counter()

    def _encode_style(idx_ref: np.ndarray, *, crop_aug: bool) -> torch.Tensor:
        st_r = stat_all[idx_ref].to(device).float()
        if cfg["enc_type"] == "raw417":
            return ((st_r[:, :417] - stat_mean[:417]) / stat_std[:417]).clamp(-10.0, 10.0)
        if cfg["enc_type"] == "enc_a":
            return style_enc(st_r)
        r_u8 = torch.from_numpy(np.array(mm_seen[idx_ref])).to(device)
        if crop_aug:
            x_r = _random_crop_aug(r_u8, scale_min=0.60)
        else:
            x_r = r_u8.float() / 255.0
        with torch.no_grad():
            f1, f2, f3 = cnx_feat.extract_stages(x_r, size=224)
        return style_enc(st_r, f1, f2, f3, training_jitter=crop_aug)

    for step in range(1, steps + 1):
        if do_warmup and step == warmup_steps + 1:
            del opt, sched
            torch.cuda.empty_cache()
            opt = _make_opt(warmup_only=False)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps - warmup_steps), eta_min=lr_pcore * 0.08)
            print(f"[V35 {arm}] Warmup done @ {warmup_steps}; unfroze full P-Core backbone", flush=True)

        pcore.train()
        if style_enc is not None:
            style_enc.train()
        opt.zero_grad(set_to_none=True)

        loss_acc = 0.0
        flow_acc = 0.0
        swap_acc = 0.0

        n_same_art = max(1, int(round(micro * 0.35)))
        n_proxy = max(1, int(round(micro * 0.30)))
        n_replay = max(1, micro - n_same_art - n_proxy)

        for acc_i in range(accum):
            # Sample triplets cleanly:
            # Slice A (40%): same-artist cross-painting real pairs
            idx_c_A = np.empty(n_same_art, dtype=np.int64)
            idx_r_A = np.empty(n_same_art, dtype=np.int64)
            chosen_ak = rng.choice(len(multi_keys), size=n_same_art, replace=True)
            for k, ak_i in enumerate(chosen_ak):
                pool = artist_multi[multi_keys[ak_i]]
                ci, ri = rng.choice(pool, size=2, replace=False)
                idx_c_A[k], idx_r_A[k] = int(ci), int(ri)
            idx_gt_A = idx_c_A  # self reconstruction conditioned on artist sibling ref

            # Slice B (40%): reverse de-styled proxy content -> real image target
            idx_gt_B = rng.choice(n_seen, size=n_proxy, replace=False)
            idx_r_B = idx_gt_B.copy()

            # Slice C (35%): balanced cross-movement V32 teacher replay on Core-5 styles (1:1:1:1:1!)
            if n_replay > 0:
                c_sids = rng.integers(0, 5, size=n_replay)
                r_sids = (c_sids + rng.integers(1, 5, size=n_replay)) % 5  # guarantee cross-movement target!
                idx_c_C = np.array([int(rng.choice(core_by_sid_np[int(s)])) for s in c_sids], dtype=np.int64)
                idx_r_C = np.array([int(rng.choice(core_by_sid_np[int(s)])) for s in r_sids], dtype=np.int64)
                sid_r_C = torch.from_numpy(r_sids).to(device).long()
            else:
                idx_c_C = np.empty(0, dtype=np.int64)
                idx_r_C = np.empty(0, dtype=np.int64)
                sid_r_C = torch.empty(0, dtype=torch.long, device=device)

            idx_gt_AB = np.concatenate([idx_gt_A, idx_gt_B])
            idx_r_AB = np.concatenate([idx_r_A, idx_r_B])

            z_gt_AB = z_gt_all[idx_gt_AB].to(device).float()
            # Slice A uses z_gt content; Slice B uses destylized proxy content structure (y64_proxy, q32_proxy)
            z_src_C = z_gt_all[idx_c_C].to(device).float() if n_replay > 0 else torch.empty(0, 4, 64, 64, device=device)
            y_src_AB = torch.cat([
                _compute_y16(z_gt_AB[:n_same_art], w_l, b_l),
                coarse_y16_lcn(y64_proxy_all[idx_gt_B].to(device).float()),
            ], dim=0)
            # Blur/drop y16 randomly (prob=0.45) on self/proxy pairs so y16 cannot leak source style & weaken CFG (v_sc - v_0c)
            r_y = torch.rand(y_src_AB.shape[0], device=device)
            y_src_AB = torch.where((r_y < 0.20).view(-1, 1, 1, 1), torch.zeros_like(y_src_AB), y_src_AB)
            y_src_AB = torch.where(((r_y >= 0.20) & (r_y < 0.45)).view(-1, 1, 1, 1), F.avg_pool2d(y_src_AB, 3, 1, 1), y_src_AB)
            q_src_AB = torch.cat([
                q32_all[idx_gt_A].to(device).float(),
                q32_proxy_all[idx_gt_B].to(device).float(),
            ], dim=0)

            idx_all_c = np.concatenate([idx_gt_AB, idx_c_C])
            idx_all_r = np.concatenate([idx_r_AB, idx_r_C])
            B = len(idx_all_c)

            if n_replay > 0:
                y_src_all = torch.cat([y_src_AB, _compute_y16(z_src_C, w_l, b_l)], dim=0)
                q_src_all = torch.cat([q_src_AB, q32_all[idx_c_C].to(device).float()], dim=0)
            else:
                y_src_all, q_src_all = y_src_AB, q_src_AB

            # Sample flow time t, gamma, and synchronized CFG dropouts (drop_content=30%, drop_style=15%)
            t = torch.rand(B, device=device).clamp(0.02, 0.98)
            # Bias gamma toward [0.55, 1.0] so low-tau0 editing retains crisp Q32/Y16 content fidelity
            g_hi = torch.empty(B, device=device).uniform_(0.55, 1.0)
            g_lo = torch.empty(B, device=device).uniform_(0.15, 0.55)
            gamma = torch.where(torch.rand(B, device=device) < 0.75, g_hi, g_lo)
            drop_c = torch.rand(B, device=device) < 0.25
            drop_s = torch.rand(B, device=device) < 0.15
            eps = torch.randn(B, 4, 64, 64, device=device)

            with bf16_autocast(device):
                e_s = _encode_style(idx_all_r, crop_aug=True)

                # Construct V32 teacher targets for Slice C (CFG-sharpened cross-style vector field!)
                with torch.no_grad():
                    # For AB: z_t = (1-t)*eps + t*z_gt, target_v = z_gt - eps
                    z_t_AB = (1.0 - t[:len(idx_gt_AB)].view(-1, 1, 1, 1)) * eps[:len(idx_gt_AB)] + t[:len(idx_gt_AB)].view(-1, 1, 1, 1) * z_gt_AB
                    v_tgt_AB = z_gt_AB - eps[:len(idx_gt_AB)]

                    if n_replay > 0:
                        slC = slice(len(idx_gt_AB), B)
                        # Sample t in [0.02, 0.70] where V32 cross-style velocity is strongest
                        t_C = torch.empty(n_replay, device=device).uniform_(0.02, 0.70)
                        t = torch.cat([t[:len(idx_gt_AB)], t_C], dim=0)
                        z_t_C = (1.0 - t_C.view(-1, 1, 1, 1)) * eps[slC] + t_C.view(-1, 1, 1, 1) * z_src_C
                        u417_C = ((stat_all[idx_r_C, :417].to(device).float() - stat_mean[:417]) / stat_std[:417]).clamp(-10.0, 10.0)
                        v_t_sc = v32_teacher(
                            z_t_C, y_src_all[slC], q_src_all[slC], sid_r_C, u417_C, t_C,
                            drop_style=drop_s[slC], drop_content=drop_c[slC], gamma=gamma[slC],
                        )
                        v_t_0c = v32_teacher(
                            z_t_C, y_src_all[slC], q_src_all[slC], sid_r_C, u417_C, t_C,
                            drop_style=torch.ones_like(drop_s[slC]), drop_content=drop_c[slC], gamma=gamma[slC],
                        )
                        # Mildly sharpened cross-style target on un-dropped style items so student doesn't learn dull averages
                        use_cfg = (~drop_s[slC]).float().view(-1, 1, 1, 1)
                        v_tgt_C = v_t_sc + use_cfg * 1.2 * (v_t_sc - v_t_0c)
                        z_t = torch.cat([z_t_AB, z_t_C], dim=0)
                        v_tgt = torch.cat([v_tgt_AB, v_tgt_C], dim=0)
                    else:
                        z_t, v_tgt = z_t_AB, v_tgt_AB

                v_pred = pcore(
                    z_t, y_src_all, q_src_all, e_s, t,
                    drop_style=drop_s, drop_content=drop_c, gamma=gamma,
                )
                l_flow = pseudo_huber_loss(v_pred, v_tgt, delta=0.05)

            (l_flow / float(accum)).backward()
            flow_acc += float(l_flow.item()) / float(accum)
            loss_acc += float(l_flow.item()) / float(accum)
            del v_pred, l_flow, z_t, v_tgt, e_s

            # Separate Reference Swap backward pass (4x micro=1 pairs/step -> <=6.5GB peak on 3060)
            if cfg["use_swap"] and (not do_warmup or step > warmup_steps):
                M = min(swap_micro, n_same_art + n_proxy)
                idx_rb = rng.choice(n_seen, size=M, replace=False)
                t_sw = torch.empty(M, device=device).uniform_(0.25, 0.72)
                eps_sw = torch.randn(M, 4, 64, 64, device=device)
                zc_sw = z_gt_AB[:M]
                zt_sw = (1.0 - t_sw.view(-1, 1, 1, 1)) * eps_sw + t_sw.view(-1, 1, 1, 1) * zc_sw
                yc_sw = y_src_AB[:M]
                qc_sw = q_src_AB[:M]
                g_sw = torch.ones(M, device=device)

                with bf16_autocast(device):
                    e_ra = _encode_style(idx_all_r[:M], crop_aug=False)
                    e_rb = _encode_style(idx_rb, crop_aug=False)

                    va = pcore(zt_sw, yc_sw, qc_sw, e_ra, t_sw, gamma=g_sw)
                    vb = pcore(zt_sw, yc_sw, qc_sw, e_rb, t_sw, gamma=g_sw)
                    z1_a = zt_sw + (1.0 - t_sw.view(-1, 1, 1, 1)) * va
                    z1_b = zt_sw + (1.0 - t_sw.view(-1, 1, 1, 1)) * vb

                    rgb_c = torch.from_numpy(np.array(mm_seen[idx_gt_AB[:M]])).to(device).float() / 255.0
                    rgb_ra = torch.from_numpy(np.array(mm_seen[idx_all_r[:M]])).to(device).float() / 255.0
                    rgb_rb = torch.from_numpy(np.array(mm_seen[idx_rb])).to(device).float() / 255.0
                    l_swap, sw_info = reference_swap_loss(
                        s10_dec, vgg_critic, z1_a, z1_b, rgb_ra, rgb_rb, rgb_c,
                        margin=0.12, direct_weight=0.65, content_weight=0.25,
                    )
                swap_step_w = swap_weight / float(accum)
                (swap_step_w * l_swap).backward()
                swap_acc += float(l_swap.item()) / float(accum)
                loss_acc += float((swap_step_w * l_swap).item())
                del va, vb, z1_a, z1_b, l_swap, e_ra, e_rb

        torch.nn.utils.clip_grad_norm_(pcore.parameters(), 1.5)
        if style_enc is not None:
            torch.nn.utils.clip_grad_norm_(style_enc.parameters(), 1.5)
        opt.step()
        if not do_warmup or step > warmup_steps:
            sched.step()
        _ema_update(pcore_ema, pcore, 0.995)
        if style_enc is not None:
            _ema_update(style_enc_ema, style_enc, 0.995)

        if step % 150 == 0 or step == steps:
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            print(
                f"[V35 {arm} step {step}/{steps}] flow={flow_acc:.4f} swap={swap_acc:.4f} "
                f"peak={peak_gb:.2f}GB ({time.perf_counter()-t_start:.1f}s)",
                flush=True,
            )

    save_obj = {
        "arm": arm,
        "cfg": cfg,
        "steps": steps,
        "utc": utc(),
        "pcore_ema": pcore_ema.state_dict(),
        "style_enc_ema": style_enc_ema.state_dict() if style_enc_ema is not None else None,
        "stat_mean": stat_mean.cpu(),
        "stat_std": stat_std.cpu(),
        "luma_w": w_l.cpu(),
        "luma_b": b_l.cpu(),
    }
    torch.save(save_obj, out_ckpt)
    print(f"[V35 {arm}] Saved checkpoint -> {out_ckpt}", flush=True)
    return out_ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARM_CONFIGS.keys()))
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--warmup-steps", type=int, default=250)
    ap.add_argument("--eff-batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--swap-weight", type=float, default=0.75)
    ap.add_argument("--swap-micro", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    sanitize_cuda_env()
    train_arm(
        a.arm,
        steps_override=a.steps,
        warmup_steps=a.warmup_steps,
        eff_batch=a.eff_batch,
        lr_pcore=a.lr,
        swap_weight=a.swap_weight,
        swap_micro=a.swap_micro,
        device=a.device,
    )


if __name__ == "__main__":
    main()
