"""Build the E-Core teacher pool for a new 5-style set with the freshly trained P-Core.

The main flow distils E from the V22 teacher stack (``exp/v28_unified/teacher_routes.py``),
which is WikiArt-only.  With no external teacher available, the replica uses the new P-Core
itself at two regimes -- high content and high style -- exactly like the two-tier
``hiC``/``hiS`` fields the pool contract already carries.

Output matches ``pool_V22_clean.pt``: ``{src, tid, same, hiC, hiS, recipe_hash}`` with
``(N, 4, 64, 64)`` half drafts, consumed through ``ECoreConfig.teacher_pool_path``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

HIC = {"tau0": 0.58, "ws": 3.2, "wc": 2.4, "wsp": 1.5, "gamma": 0.92, "lscale": 0.85, "rescale_phi": 0.0}
HIS = {"tau0": 0.32, "ws": 4.2, "wc": 1.6, "wsp": 2.2, "gamma": 0.72, "lscale": 0.68, "rescale_phi": 0.35}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--cnx-dir", required=True)
    ap.add_argument("--a3", required=True)
    ap.add_argument("--pcore", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    from exp.v20.slf_flow import coarse_y16_lcn
    from exp.v32_nodino.cnx_layout import match_cnx_k8_submode
    from exp.v33_semantic_control.models import integrate_v33_trajectory
    from exp.v35_final import build_pcore_startpoint
    from exp.v35_final.common import load_pcore_v35

    cache = torch.load(Path(args.cache), map_location="cpu", weights_only=False)
    stiefel = torch.load(Path(args.cnx_dir) / "cnx_stiefel_cache.pt", map_location="cpu", weights_only=False)
    bank = {k: v.to(args.device) if torch.is_tensor(v) else v
            for k, v in torch.load(Path(args.cnx_dir) / "k8_cnx417_bank.pt", map_location="cpu",
                                   weights_only=False).items()}
    priors = {k: v.float() for k, v in torch.load(Path(args.a3), map_location="cpu", weights_only=False).items()}

    tr = cache["train"]
    styles = cache["styles"]
    n_styles = len(styles)
    sid = tr["sid"].long()
    n_src = min(args.sources, len(sid))
    # Balanced source table: take evenly spaced indices per style so every style contributes.
    pick = []
    per = max(1, n_src // n_styles)
    for s in range(n_styles):
        idx = (sid == s).nonzero().flatten()
        step = max(1, len(idx) // per)
        pick.append(idx[::step][:per])
    src_idx = torch.cat(pick)[:n_src]
    src = src_idx.repeat_interleave(n_styles)
    tid = torch.arange(n_styles).repeat(len(src_idx))
    same = sid[src] == tid

    y16_all = coarse_y16_lcn(tr["y_64"].float()).half()
    q32_all = stiefel["train"]["q32"].half()
    cg_all = stiefel["train"]["cnx_gray"].half()

    pcore, _ = load_pcore_v35(Path(args.pcore), device=args.device)
    gen = torch.Generator().manual_seed(20261208)
    eps = torch.randn((len(src), 4, 64, 64), generator=gen).half()

    hiC, hiS = [], []
    t0 = time.monotonic()
    for st in range(0, len(src), args.batch):
        sl = slice(st, min(st + args.batch, len(src)))
        zb = tr["z"][src[sl]].to(args.device).float()
        tb = tid[sl].to(args.device)
        yb = y16_all[src[sl]].to(args.device).float()
        qb = q32_all[src[sl]].to(args.device).float()
        cgb = cg_all[src[sl]].to(args.device).float()
        ep = eps[sl].to(args.device).float()
        z0 = build_pcore_startpoint(zb, tb, priors, alpha_y=1.0, alpha_c=1.0)
        u_st = match_cnx_k8_submode(cgb, tb, bank)
        for cfg, bucket in ((HIC, hiC), (HIS, hiS)):
            z = integrate_v33_trajectory(
                pcore, z0, ep, yb, qb, tb, u_st,
                tau0=float(cfg["tau0"]), steps=args.steps, ws=float(cfg["ws"]), wc=float(cfg["wc"]),
                wsp=float(cfg["wsp"]), rescale_phi=float(cfg["rescale_phi"]), gamma=float(cfg["gamma"]),
                lscale=float(cfg["lscale"]), solver="dpm2m")
            bucket.append(z.half().cpu())
        if (st // args.batch) % 10 == 0:
            print(f"  teacher {min(st + args.batch, len(src))}/{len(src)} ({time.monotonic() - t0:.0f}s)", flush=True)

    recipe = {"pool": "adapt_selfdistill_v1", "teacher_kind": "new_dataset_pcore_self_distillation",
              "hic": HIC, "his": HIS, "sources": int(len(src_idx))}
    payload = {"src": src.cpu(), "tid": tid.cpu(), "same": same.cpu(),
               "hiC": torch.cat(hiC, 0), "hiS": torch.cat(hiS, 0),
               "recipe_hash": hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16],
               "recipe": recipe, "styles": styles}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    print(f"[teacher] wrote {out} pairs={len(src)} same={int(same.sum())} in {time.monotonic() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
