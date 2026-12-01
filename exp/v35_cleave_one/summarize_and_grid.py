"""Generate visual comparison strips and summary leaderboard JSON/Markdown for V35 CLEAVE-One."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from exp.v35_cleave_one import FIG_DIR, MEAS_DIR, OUT
from src.utils.runtime import read_json, save_json, utc


def _make_grid_strip(rows: list[list[np.ndarray]], col_titles: list[str], out_path: Path, tile: int = 224) -> None:
    if not rows:
        return
    n_rows = len(rows)
    n_cols = len(rows[0])
    pad = 6
    hdr = 26
    W = n_cols * (tile + pad) + pad
    H = hdr + n_rows * (tile + pad) + pad
    canvas = Image.new("RGB", (W, H), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for c, title in enumerate(col_titles):
        draw.text((pad + c * (tile + pad) + 4, 6), title[:26], fill=(235, 235, 240))
    for r_i, row in enumerate(rows):
        y0 = hdr + pad + r_i * (tile + pad)
        for c_i, arr in enumerate(row):
            x0 = pad + c_i * (tile + pad)
            im = Image.fromarray(arr).resize((tile, tile), Image.Resampling.BILINEAR)
            canvas.paste(im, (x0, y0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _chw_u8_to_hwc(t: torch.Tensor) -> np.ndarray:
    return t.permute(1, 2, 0).numpy()


def build_visuals_and_summary(arms: list[str], tau_tag: str = "t50") -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"utc": utc(), "arms": {}, "probe": None, "tau_sweep": None}

    probe_p = OUT / "p0_encoder_probe.json"
    if probe_p.exists():
        summary["probe"] = read_json(probe_p)

    # Collect per-arm full reports
    gen_packs = {}
    for arm in arms:
        tag = f"{arm}_{tau_tag}"
        rep_p = MEAS_DIR / f"{tag}_full_report.json"
        if rep_p.exists():
            summary["arms"][arm] = read_json(rep_p)
        og_p = OUT / "open_gen" / f"{tag}_{tau_tag}.pt"
        if og_p.exists():
            gen_packs[arm] = torch.load(og_p, map_location="cpu", weights_only=False)

    # Check tau sweep JSON
    for sw_p in sorted(MEAS_DIR.glob("*_tau_sweep.json")):
        summary["tau_sweep"] = read_json(sw_p)

    # 1. Movement-OOD grid across arms
    avail_arms = [a for a in arms if a in gen_packs]
    if avail_arms:
        ref_pack = gen_packs[avail_arms[-1]]
        _, _, mv_xc, mv_ra, _ = ref_pack["mv"]
        n_show = min(6, mv_xc.shape[0])
        pick = np.linspace(0, mv_xc.shape[0] - 1, n_show, dtype=int)
        mv_rows = []
        for idx in pick:
            row = [_chw_u8_to_hwc(mv_xc[idx]), _chw_u8_to_hwc(mv_ra[idx])]
            for a in avail_arms:
                oa, _, _, _, _ = gen_packs[a]["mv"]
                row.append(_chw_u8_to_hwc(oa[idx]))
            mv_rows.append(row)
        _make_grid_strip(mv_rows, ["Content", "Unseen Mv Ref", *avail_arms], FIG_DIR / "v35_movement_ood_grid.png")

        # 2. Instance-Swap grid using best/last arm: Content | Ref A | Out A | Ref B | Out B
        best_a = avail_arms[-1]
        oa, ob, ixc, ira, irb = gen_packs[best_a]["inst"]
        pick_i = np.linspace(0, ixc.shape[0] - 1, min(6, ixc.shape[0]), dtype=int)
        inst_rows = [
            [_chw_u8_to_hwc(ixc[i]), _chw_u8_to_hwc(ira[i]), _chw_u8_to_hwc(oa[i]),
             _chw_u8_to_hwc(irb[i]), _chw_u8_to_hwc(ob[i])]
            for i in pick_i
        ]
        _make_grid_strip(
            inst_rows,
            ["Content", "Same-Mv Ref A", f"{best_a} Out A", "Same-Mv Ref B", f"{best_a} Out B"],
            FIG_DIR / "v35_instance_swap_grid.png",
        )

        # 3. SG-25 visual strip
        sg = gen_packs[best_a].get("sg")
        if sg is not None:
            pick_s = np.linspace(0, sg["sg_out"].shape[0] - 1, min(6, sg["sg_out"].shape[0]), dtype=int)
            sg_rows = [
                [_chw_u8_to_hwc(sg["sg_c_u8"][i]), _chw_u8_to_hwc(sg["sg_s_u8"][i]), _chw_u8_to_hwc(sg["sg_out"][i])]
                for i in pick_s
            ]
            _make_grid_strip(sg_rows, ["SG Content", "SG-25 Ref", f"{best_a} Out"], FIG_DIR / "v35_sg25_grid.png")

    save_json(OUT / "v35_final_summary.json", summary)
    print(f"[V35 Summary] Saved {OUT / 'v35_final_summary.json'} & figures in {FIG_DIR}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="O0,O1,O2,O3")
    ap.add_argument("--tau-tag", default="t50")
    a = ap.parse_args()
    build_visuals_and_summary([x.strip() for x in a.arms.split(",") if x.strip()], tau_tag=a.tau_tag)


if __name__ == "__main__":
    main()
