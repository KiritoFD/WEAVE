#!/usr/bin/env python3
"""Build ICME 2027 architecture diagram updated to V35 Final Dual-Core CLEAVE:
    Standalone High-Content Path: RGB -> A0 + CNX -> E-Core (11.13M, 1-NFE) -> S10B (10.66M) -> RGB
    Redraw Path:                  E-Core Draft -> Analytic A3 (0 params) -> P-Core (44.54M, 6 nom. steps / 7x4B) -> S10B -> RGB
Uses real V35 P8_CLEAVE_Final_s100 output from fig_final_picks/0034__p_s100.png.
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.path import Path as MplPath
from matplotlib.patches import (
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
    Polygon,
    Rectangle,
)

ICME_DIR = Path(__file__).resolve().parents[1]
REPO = ICME_DIR.parent
FIG_DIR = ICME_DIR / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


def load_center_square(path: Path, size: int = 256, bias_x: float = 0.5, bias_y: float = 0.5) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = int(round((w - side) * np.clip(bias_x, 0.0, 1.0)))
    top = int(round((h - side) * np.clip(bias_y, 0.0, 1.0)))
    crop = img.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(crop, dtype=np.uint8)


def compute_luminance_rgb(rgb_u8: np.ndarray) -> np.ndarray:
    rgb = rgb_u8.astype(np.float32) / 255.0
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    p2, p98 = np.percentile(y, [2.0, 98.0])
    yn = np.clip((y - p2) / max(p98 - p2, 1e-5), 0.0, 1.0)
    u8 = (yn * 255.0).astype(np.uint8)
    return np.stack([u8, u8, u8], axis=-1)


def _box_mean(arr: np.ndarray, k: int) -> np.ndarray:
    r = k // 2
    pad = np.pad(arr, r, mode="reflect")
    h, w = arr.shape
    acc = np.zeros_like(arr, dtype=np.float32)
    for di in range(k):
        for dj in range(k):
            acc += pad[di:di + h, dj:dj + w]
    return acc / float(k * k)


def compute_lcn_map(rgb_u8: np.ndarray, out_size: int = 192) -> np.ndarray:
    rgb = rgb_u8.astype(np.float32) / 255.0
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    y96 = np.asarray(
        Image.fromarray((y * 255.0).astype(np.uint8)).resize((96, 96), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    d5 = y96 - _box_mean(y96, 5)
    s5 = np.sqrt(np.maximum(_box_mean(d5 * d5, 5), 1e-8)) + 0.020
    lcn5 = np.clip(d5 / s5, -3.0, 3.0) / 3.0

    d13 = y96 - _box_mean(y96, 13)
    s13 = np.sqrt(np.maximum(_box_mean(d13 * d13, 13), 1e-8)) + 0.030
    lcn13 = np.clip(d13 / s13, -3.0, 3.0) / 3.0

    py = np.pad(y96, 1, mode="reflect")
    gx = (py[1:-1, 2:] - py[1:-1, :-2]) * 0.5
    gy = (py[2:, 1:-1] - py[:-2, 1:-1]) * 0.5
    edge = np.sqrt(gx * gx + gy * gy)
    edge = np.clip(edge / max(float(np.percentile(edge, 95.0)), 1e-5), 0.0, 1.0)

    val = np.clip(0.28 + 0.30 * np.abs(lcn5) + 0.18 * (lcn13 * 0.5 + 0.5) + 0.52 * edge, 0.0, 1.0)
    v_hi = np.asarray(
        Image.fromarray((val * 255.0).astype(np.uint8)).resize((out_size, out_size), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    r = np.clip(0.06 + 0.84 * (v_hi ** 1.35), 0.0, 1.0)
    g = np.clip(0.12 + 0.86 * (v_hi ** 1.10), 0.0, 1.0)
    b = np.clip(0.24 + 0.76 * (v_hi ** 0.85), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def compute_polar_zca_grid(rgb_u8: np.ndarray, grid: int = 16, cell_px: int = 14) -> tuple[np.ndarray, np.ndarray]:
    rgb = rgb_u8.astype(np.float32) / 255.0
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    sz = grid * 16
    y_im = np.asarray(
        Image.fromarray((y * 255.0).astype(np.uint8)).resize((sz, sz), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    hp = y_im - _box_mean(y_im, 15)
    py = np.pad(hp, 1, mode="reflect")
    gx = py[1:-1, 2:] - py[1:-1, :-2]
    gy = py[2:, 1:-1] - py[:-2, 1:-1]
    gd1 = py[2:, 2:] - py[:-2, :-2]
    gd2 = py[2:, :-2] - py[:-2, 2:]
    lap = py[:-2, 1:-1] + py[2:, 1:-1] + py[1:-1, :-2] + py[1:-1, 2:] - 4.0 * hp

    feats = []
    for gi in range(grid):
        for gj in range(grid):
            s0, s1 = gi * 16, (gi + 1) * 16
            t0, t1 = gj * 16, (gj + 1) * 16
            p_hp = hp[s0:s1, t0:t1]
            feats.append([
                float(np.mean(p_hp[:8, :8])), float(np.mean(p_hp[:8, 8:])),
                float(np.mean(p_hp[8:, :8])), float(np.mean(p_hp[8:, 8:])),
                float(np.std(p_hp)), float(np.mean(np.abs(gx[s0:s1, t0:t1]))),
                float(np.mean(np.abs(gy[s0:s1, t0:t1]))), float(np.mean(np.abs(gd1[s0:s1, t0:t1]))),
                float(np.mean(np.abs(gd2[s0:s1, t0:t1]))), float(np.mean(np.abs(lap[s0:s1, t0:t1]))),
                float(np.mean(gx[s0:s1, t0:t1] * gy[s0:s1, t0:t1])),
                float(np.percentile(p_hp, 85.0) - np.percentile(p_hp, 15.0)),
            ])
    P = np.asarray(feats, dtype=np.float64).T
    P_hat = (P - P.mean(axis=1, keepdims=True)) / (P.std(axis=1, keepdims=True) + 1e-6)
    cov = (P_hat @ P_hat.T) / P_hat.shape[1] + 1e-4 * np.eye(P_hat.shape[0])
    eigvals, eigvecs = np.linalg.eigh(cov)
    inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, 1e-6))) @ eigvecs.T
    P_zca = inv_sqrt @ P_hat
    P_sph = math.sqrt(P_zca.shape[0]) * (P_zca / (np.linalg.norm(P_zca, axis=0, keepdims=True) + 1e-8))
    P_tilde = P_sph - P_sph.mean(axis=1, keepdims=True)
    _, s, vt = np.linalg.svd(P_tilde, full_matrices=False)
    coords = (vt[:3, :] * s[:3, None]).T
    for c in range(3):
        if np.mean(coords[:, c] * np.linspace(-1.0, 1.0, coords.shape[0])) < 0:
            coords[:, c] *= -1.0
        lo, hi = np.percentile(coords[:, c], [5.0, 95.0])
        coords[:, c] = np.clip((coords[:, c] - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    patch_rgb = np.clip(np.stack([0.14 + 0.68 * coords[:, 0] + 0.14 * coords[:, 2],
                                  0.20 + 0.62 * coords[:, 1] + 0.16 * (1.0 - coords[:, 0]),
                                  0.36 + 0.56 * (1.0 - 0.55 * coords[:, 0]) + 0.08 * coords[:, 2]], axis=-1), 0.0, 1.0).reshape(grid, grid, 3)
    mosaic = np.zeros((grid * cell_px, grid * cell_px, 3), dtype=np.uint8)
    for gi in range(grid):
        for gj in range(grid):
            mosaic[gi * cell_px:(gi + 1) * cell_px, gj * cell_px:(gj + 1) * cell_px] = (patch_rgb[gi, gj] * 255.0).astype(np.uint8)
    return mosaic, P_tilde.astype(np.float32)


def srgb_to_oklab(rgb01: np.ndarray) -> np.ndarray:
    lin = np.where(rgb01 <= 0.04045, rgb01 / 12.92, ((rgb01 + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_ = np.cbrt(np.maximum(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b, 1e-10))
    m_ = np.cbrt(np.maximum(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b, 1e-10))
    s_ = np.cbrt(np.maximum(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b, 1e-10))
    return np.stack([
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    ], axis=-1)


def extract_oklab_swatches(rgb_u8: np.ndarray, k: int = 6) -> list[tuple[float, float, float]]:
    small = np.asarray(Image.fromarray(rgb_u8).resize((48, 48), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    flat_rgb = small.reshape(-1, 3)
    flat_lab = srgb_to_oklab(flat_rgb)
    chroma = np.sqrt(flat_lab[:, 1] ** 2 + flat_lab[:, 2] ** 2)
    centers_idx = [int(np.argmax(chroma))]
    for _ in range(1, k):
        d2 = np.min([np.sum((flat_lab - flat_lab[idx]) ** 2, axis=1) for idx in centers_idx], axis=0)
        centers_idx.append(int(np.argmax(d2)))
    centers = flat_lab[centers_idx].copy()
    for _ in range(12):
        labels = np.argmin(np.sum((flat_lab[:, None, :] - centers[None, :, :]) ** 2, axis=2), axis=1)
        for ci in range(k):
            m = labels == ci
            if np.any(m):
                centers[ci] = flat_lab[m].mean(axis=0)
    labels = np.argmin(np.sum((flat_lab[:, None, :] - centers[None, :, :]) ** 2, axis=2), axis=1)
    sw = []
    for ci in range(k):
        m = labels == ci
        sw.append((float(centers[ci][0]), tuple(np.clip(flat_rgb[m].mean(axis=0) if np.any(m) else flat_rgb[centers_idx[ci]], 0.0, 1.0))))
    sw.sort(key=lambda x: x[0])
    return [x[1] for x in sw]


def _hex_to_rgb(h: str):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def _tint(hex_col: str, factor: float):
    r, g, b = _hex_to_rgb(hex_col)
    if factor >= 1.0:
        t = min(factor - 1.0, 1.0)
        return (r + (1.0 - r) * t, g + (1.0 - g) * t, b + (1.0 - b) * t)
    return (r * factor, g * factor, b * factor)


def card(ax, x, y, w, h, *, fc="#FFFFFF", ec="#334155", lw=1.25, rad=0.07, ls="-", shadow=False, zorder=2):
    if shadow:
        ax.add_patch(FancyBboxPatch((x + 0.022, y - 0.022), w, h, boxstyle=f"round,pad=0.0,rounding_size={rad}",
                                    facecolor="#0F172A", edgecolor="none", alpha=0.075, zorder=zorder - 1))
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={rad}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(p)
    return p


def stage_container(ax, x, y, w, h, title, *, body_fc, border_col, header_fc, header_h=0.26, rad=0.09, title_fs=8.8, zorder=2):
    card(ax, x, y, w, h, fc=body_fc, ec=border_col, lw=1.45, rad=rad, shadow=True, zorder=zorder)
    ax.add_patch(FancyBboxPatch((x + 0.01, y + h - header_h), w - 0.02, header_h - 0.005,
                                boxstyle=f"round,pad=0.0,rounding_size={rad * 0.85}", facecolor=header_fc, edgecolor="none", zorder=zorder + 1))
    ax.add_patch(Rectangle((x + 0.01, y + h - header_h), w - 0.02, header_h * 0.48, facecolor=header_fc, edgecolor="none", zorder=zorder + 1))
    ax.plot([x + 0.01, x + w - 0.01], [y + h - header_h, y + h - header_h], color=border_col, lw=1.0, zorder=zorder + 2)
    ax.text(x + w / 2.0, y + h - header_h / 2.0 - 0.004, title, ha="center", va="center",
            fontsize=title_fs, weight="bold", color="#FFFFFF", zorder=zorder + 3)


def framed_image(ax, img_arr, x, y, w, h, *, ec="#1E293B", lw=1.2, shadow=True, interp="bilinear", zorder=6):
    if shadow:
        ax.add_patch(Rectangle((x + 0.022, y - 0.022), w, h, facecolor="#0F172A", edgecolor="none", alpha=0.12, zorder=zorder - 1))
    ax.imshow(img_arr, extent=(x, x + w, y, y + h), aspect="auto", interpolation=interp, zorder=zorder)
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=ec, linewidth=lw, zorder=zorder + 1))


def rounded_ortho_arrow(ax, pts, *, col="#1E293B", lw=1.4, ls="-", rad=0.07, hs=8.5, halo=False, zorder=12):
    if len(pts) == 2:
        if halo:
            ax.plot([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]], color="white", lw=lw + 2.2, zorder=zorder - 1)
        ax.add_patch(FancyArrowPatch(pts[0], pts[1], arrowstyle=f"-|>,head_length={hs*0.44},head_width={hs*0.29}",
                                     color=col, linewidth=lw, linestyle=ls, zorder=zorder))
        return
    p_prev, p_end = np.array(pts[-2], float), np.array(pts[-1], float)
    seg_vec = p_end - p_prev
    seg_len = float(np.linalg.norm(seg_vec))
    trim = min(0.08, seg_len * 0.35)
    p_body_end = p_end - (seg_vec / max(seg_len, 1e-8)) * trim
    verts, codes = [pts[0]], [MplPath.MOVETO]
    work_pts = list(pts[:-1]) + [tuple(p_body_end)]
    for i in range(1, len(work_pts) - 1):
        p0, p1, p2 = np.array(work_pts[i - 1], float), np.array(work_pts[i], float), np.array(work_pts[i + 1], float)
        v1, v2 = p1 - p0, p2 - p1
        l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        r = min(rad, l1 * 0.45, l2 * 0.45)
        if r < 1e-4:
            verts.append(tuple(p1)); codes.append(MplPath.LINETO)
        else:
            verts.extend([tuple(p1 - (v1 / l1) * r), tuple(p1), tuple(p1 + (v2 / l2) * r)])
            codes.extend([MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3])
    verts.append(work_pts[-1]); codes.append(MplPath.LINETO)
    path = MplPath(verts, codes)
    if halo:
        ax.add_patch(PathPatch(path, fill=False, edgecolor="white", linewidth=lw + 2.4, capstyle="round", zorder=zorder - 1))
    ax.add_patch(PathPatch(path, fill=False, edgecolor=col, linewidth=lw, linestyle=ls, capstyle="round", zorder=zorder))
    head_start = tuple(p_end - (seg_vec / max(seg_len, 1e-8)) * max(trim * 1.35, 0.05))
    ax.add_patch(FancyArrowPatch(head_start, tuple(p_end), arrowstyle=f"-|>,head_length={hs*0.44},head_width={hs*0.29}",
                                 color=col, linewidth=lw, linestyle="-", zorder=zorder + 1))


def draw_sphere_manifold(ax, cx: float, cy: float, r: float, zorder: int = 6):
    n = 96
    yy, xx = np.mgrid[-1.0:1.0:complex(0, n), -1.0:1.0:complex(0, n)]
    rr2 = xx * xx + yy * yy
    mask = rr2 <= 1.0
    zz = np.sqrt(np.maximum(1.0 - rr2, 0.0))
    light = np.clip(-0.42 * xx + 0.48 * yy + 0.77 * zz, 0.0, 1.0)
    rgba = np.zeros((n, n, 4), dtype=np.float32)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 0.89 + 0.11 * light, 0.79 + 0.19 * light, 0.63 + 0.33 * light
    rgba[..., 3] = np.where(mask, 1.0, 0.0)
    ax.imshow(rgba, extent=(cx - r, cx + r, cy - r, cy + r), aspect="auto", interpolation="bilinear", zorder=zorder)
    ax.add_patch(Ellipse((cx, cy), 2.0 * r, 0.55 * r, fill=False, edgecolor="#B45309", lw=0.7, ls="--", alpha=0.55, zorder=zorder + 1))
    ax.add_patch(Circle((cx, cy), r, fill=False, edgecolor="#92400E", lw=1.1, zorder=zorder + 2))
    u_s = (cx - 0.45 * r, cy - 0.32 * r)
    u_t = (cx + 0.42 * r, cy + 0.38 * r)
    ax.add_patch(Circle(u_s, 0.095 * r, fc="#2563EB", ec="#FFFFFF", lw=0.8, zorder=zorder + 4))
    ax.add_patch(Circle(u_t, 0.105 * r, fc="#BE123C", ec="#FFFFFF", lw=0.8, zorder=zorder + 4))
    ax.add_patch(FancyArrowPatch(u_s, u_t, arrowstyle="-|>,head_length=4.0,head_width=2.6", color="#BE123C", lw=1.6, zorder=zorder + 5))


def build_architecture() -> None:
    src_path = REPO / "data/test/Early_Renaissance/Early_Renaissance__benozzo-gozzoli_madonna-and-child-1485.jpg"
    ref_path = REPO / "data/test/Ukiyo_e/Ukiyo_e__katsushika-hokusai_ono-shindon-in-the-suraga-province.jpg"
    out_p_path = ICME_DIR / "fig_final_picks_v2/0034__p_s100.png"
    out_e_path = ICME_DIR / "fig_final_picks_v2/0034__e_l075.png"

    src_img = load_center_square(src_path, size=256, bias_x=0.5, bias_y=0.45)
    ref_img = load_center_square(ref_path, size=256, bias_x=0.58, bias_y=0.50)
    out_p_img = load_center_square(out_p_path, size=256, bias_x=0.5, bias_y=0.45)
    out_e_img = load_center_square(out_e_path, size=256, bias_x=0.5, bias_y=0.45)

    y_map = compute_luminance_rgb(src_img)
    lcn_map = compute_lcn_map(src_img, out_size=192)
    zca_src_img, _ = compute_polar_zca_grid(src_img, grid=16, cell_px=14)
    ref_swatches = extract_oklab_swatches(ref_img, k=6)

    W, H = 14.30, 5.10
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="white")
    ax.set_xlim(0.0, W)
    ax.set_ylim(0.0, H)
    ax.axis("off")

    # Top Banner
    card(ax, 0.16, 4.74, 13.98, 0.28, fc="#F1F5F9", ec="#475569", lw=1.05, rad=0.07, zorder=3)
    ax.text(7.15, 4.88,
            r"CLEAVE Architecture (66.33M Gen+Dec · 112.84M Components):  Filter I (Gram-Normalized $Q_{32}$ + Pre-Baked Bank)  →  Filter II (Standalone E  or  E→A3→P)  →  Filter III (S10B)",
            ha="center", va="center", fontsize=8.0, weight="bold", color="#0F172A", zorder=4)

    # Left Input Column (Zero-Reference Deployment!)
    ax.text(0.73, 4.46, r"Source $x_s$ ($512^2$)", ha="center", va="bottom", fontsize=9.0, weight="bold", color="#0F172A")
    framed_image(ax, src_img, 0.17, 3.28, 1.12, 1.12, ec="#1E3A8A", lw=1.35, zorder=6)
    card(ax, 0.14, 2.86, 1.18, 0.34, fc="#EFF6FF", ec="#3B82F6", lw=0.95, rad=0.05, zorder=4)
    ax.text(0.73, 3.03, r"$A_0$ Enc ($34.2\mathrm{M}$) $\to z_s$", ha="center", va="center", fontsize=7.2, color="#1E40AF", weight="bold", zorder=5)

    ax.text(0.73, 2.40, r"Target ID $y_t$", ha="center", va="bottom", fontsize=8.8, weight="bold", color="#92400E")
    card(ax, 0.14, 1.18, 1.18, 1.16, fc="#FFFBEB", ec="#D97706", lw=1.25, rad=0.07, zorder=4)
    ax.text(0.73, 2.13, "Zero Ref Image\nat Inference", ha="center", va="center", fontsize=7.3, color="#B45309", weight="bold", zorder=5)
    ax.text(0.73, 1.73, "Pre-Baked\nStyle Manifolds", ha="center", va="center", fontsize=7.2, color="#78350F", weight="bold", zorder=5)
    ax.text(0.73, 1.35, r"($y_t \in \{1..5\}$)", ha="center", va="center", fontsize=7.0, color="#92400E", weight="bold", zorder=5)

    # Filter I Pillar: Conditioning
    stage_container(ax, 1.54, 0.76, 3.56, 3.86, r"Filter I · Conditioning (ConvNeXt-S3, 12.35M)",
                    body_fc="#F8FAFC", border_col="#1E3A5F", header_fc="#1E3A5F", header_h=0.28, title_fs=8.7)

    m_y, m_s = 3.40, 0.72
    framed_image(ax, y_map, 1.68, m_y, m_s, m_s, ec="#334155", lw=1.0, zorder=6)
    ax.text(2.04, 3.24, r"Luma $Y$", ha="center", va="center", fontsize=7.6, weight="bold", color="#0F172A", zorder=10)
    rounded_ortho_arrow(ax, [(2.42, m_y + m_s / 2), (2.74, m_y + m_s / 2)], col="#1D4ED8", lw=1.3, hs=7.5)

    framed_image(ax, lcn_map, 2.77, m_y, m_s, m_s, ec="#1D4ED8", lw=1.0, zorder=6)
    ax.text(3.13, 3.24, r"$C_{64}, Y_{16}$", ha="center", va="center", fontsize=7.6, weight="bold", color="#1E3A8A", zorder=10)
    rounded_ortho_arrow(ax, [(3.51, m_y + m_s / 2), (3.83, m_y + m_s / 2)], col="#1D4ED8", lw=1.3, hs=7.5)

    framed_image(ax, zca_src_img, 3.86, m_y, m_s, m_s, ec="#1E3A8A", lw=1.15, interp="nearest", zorder=7)
    ax.text(4.22, 3.24, r"Stiefel $Q_{32}$", ha="center", va="center", fontsize=7.6, weight="bold", color="#1E3A8A", zorder=10)

    card(ax, 1.66, 2.72, 3.32, 0.32, fc="#FEE2E2", ec="#DC2626", lw=1.0, rad=0.06, zorder=5)
    ax.text(3.32, 2.88, r"[×] Clamp 2nd-Order Gram ($91.3\%\to 20.7\%$)", ha="center", va="center", fontsize=7.5, weight="bold", color="#991B1B", zorder=10)

    card(ax, 1.66, 2.32, 3.32, 0.32, fc="#DCFCE7", ec="#16A34A", lw=1.0, rad=0.06, zorder=5)
    ax.text(3.32, 2.48, r"[+] Keep Spatial Layout ($Q_{32}=\sqrt{N}UV^\top$, $76.3\%$)", ha="center", va="center", fontsize=7.5, weight="bold", color="#166534", zorder=10)

    card(ax, 1.66, 0.88, 3.32, 1.32, fc="#FFFBEB", ec="#D97706", lw=1.15, rad=0.07, zorder=3)
    ax.text(3.32, 2.00, r"Pre-Baked $K{=}8$ Sub-School Bank ($417$-D)", ha="center", va="center", fontsize=7.9, weight="bold", color="#92400E", zorder=10)
    for idx, col_rgb in enumerate(ref_swatches):
        ax.add_patch(Rectangle((1.80 + idx * 0.23, 1.46), 0.20, 0.22, fc=col_rgb, ec="#334155", lw=0.6, zorder=6))
    ax.text(2.48, 1.18, "Oklab + Haar + CNX", ha="center", va="center", fontsize=7.3, weight="bold", color="#78350F", zorder=10)
    rounded_ortho_arrow(ax, [(3.26, 1.56), (3.56, 1.56)], col="#B45309", lw=1.3, hs=7.5)
    draw_sphere_manifold(ax, cx=3.93, cy=1.52, r=0.26, zorder=6)
    ax.text(4.56, 1.52, r"Scene" "\n" r"Routed $u_{y_t,k^\star}$", ha="center", va="center", fontsize=7.4, weight="bold", color="#9F1239", zorder=10)

    rounded_ortho_arrow(ax, [(0.73, 3.28), (0.73, 3.20)], col="#1D4ED8", lw=1.2, hs=6.5)
    rounded_ortho_arrow(ax, [(1.29, 3.78), (1.68, 3.78)], col="#1D4ED8", lw=1.5)
    rounded_ortho_arrow(ax, [(1.32, 1.56), (1.66, 1.56)], col="#B45309", lw=1.5)
    # Latent z_s bus from A0 Encoder cleanly over Filter I into E-Core
    rounded_ortho_arrow(
        ax,
        [(1.32, 3.03), (1.44, 3.03), (1.44, 4.68), (5.20, 4.68), (5.20, 4.02), (5.42, 4.02)],
        col="#2563EB", lw=1.35, ls="-", rad=0.05, hs=7.5, halo=True, zorder=13,
    )
    ax.text(1.44, 4.50, r"$z_s$", ha="center", va="center", fontsize=7.0, weight="bold", color="#1E40AF",
            bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none"), zorder=14)

    # Filter II Pillar: Dual-Core E vs E -> A3 -> P
    stage_container(ax, 5.26, 0.76, 5.50, 3.86, r"Filter II · Specialized Dual-Core Transport ($\mathcal{T}_{\mathrm{E}}$, $\mathcal{T}_{\mathrm{P}}$)",
                    body_fc="#F8FAFC", border_col="#1E293B", header_fc="#1E293B", header_h=0.28, title_fs=8.7)

    # Top: E-Core Standalone High-Content Path
    card(ax, 5.42, 3.22, 4.30, 1.04, fc="#F0FDFA", ec="#0D9488", lw=1.45, rad=0.07, zorder=4)
    ax.text(7.57, 4.06, r"E-Core (1-NFE, 11.13M) — High-Content Standalone", ha="center", va="center", fontsize=8.4, weight="bold", color="#115E59", zorder=10)
    ax.text(7.57, 3.76, r"[+] Gated $64^2$ Skips ($(1-0.8\lambda)C_{64}$, exact $\lambda{=}0$ Identity)", ha="center", va="center", fontsize=7.5, weight="bold", color="#166534", zorder=10)
    ax.text(7.57, 3.46, r"Direct Exit for $\lambda \leq 0.75$: 0 P-Core Calls (33.1 img/s @ 4090)", ha="center", va="center", fontsize=7.4, weight="bold", color="#0F766E", zorder=10)

    # E -> S10B direct bypass arrow
    rounded_ortho_arrow(ax, [(9.72, 3.74), (10.92, 3.74)], col="#0D9488", lw=2.3, halo=True, hs=9.0, zorder=12)
    ax.text(10.30, 3.92, "Standalone\nE Exit (0 P)", ha="center", va="bottom", fontsize=7.0, weight="bold", color="#0F766E", zorder=10)

    # E-Core -> Analytic A3 -> P-Core
    rounded_ortho_arrow(ax, [(6.10, 3.22), (6.10, 1.92)], col="#0D9488", lw=2.4, hs=9.5, halo=True, zorder=11)
    card(ax, 5.42, 2.22, 1.44, 0.72, fc="#CCFBF1", ec="#0F766E", lw=1.15, rad=0.06, zorder=12)
    ax.text(6.14, 2.70, r"Draft $z_{\mathrm{E}} \to \mathrm{A3}$", ha="center", va="center", fontsize=7.6, weight="bold", color="#115E59", zorder=13)
    ax.text(6.14, 2.38, r"$L_{\mathrm{low}}+P_C$ (0 Params)", ha="center", va="center", fontsize=6.9, weight="bold", color="#0F766E", zorder=13)

    # P-Core Structural Bottleneck Note
    card(ax, 7.06, 2.16, 2.66, 0.84, fc="#EEF2FF", ec="#4338CA", lw=1.2, rad=0.07, zorder=4)
    ax.text(8.39, 2.78, r"P-Core Bottleneck ($16{\times}16$ Only)", ha="center", va="center", fontsize=7.8, weight="bold", color="#312E81", zorder=10)
    ax.text(8.39, 2.52, r"[×] Drops $64^2/32^2$ Src Skips ($Q_{32}, Y_{16}$ only)", ha="center", va="center", fontsize=7.1, weight="bold", color="#991B1B", zorder=10)
    ax.text(8.39, 2.29, r"[+] Breaks Source-Lock (+49pp vs Chroma)", ha="center", va="center", fontsize=7.2, weight="bold", color="#166534", zorder=10)

    # Bottom: P-Core 44.54M Redraw
    card(ax, 5.42, 0.88, 4.30, 1.04, fc="#FFF1F2", ec="#E11D48", lw=1.45, rad=0.07, zorder=4)
    ax.text(7.57, 1.70, r"P-Core (44.54M) — Specialized Painterly Redraw", ha="center", va="center", fontsize=8.4, weight="bold", color="#9F1239", zorder=10)
    ax.text(7.57, 1.40, r"6-Step DPM-2M · 4-Branch Decoupled CFG (28 P + 1 E Evals)", ha="center", va="center", fontsize=7.4, weight="bold", color="#881337", zorder=10)
    ax.text(7.57, 1.10, r"[+] Noise-to-Data Flow + Pool C Reversed Pairs ($s{\in}[0.6,1.5]$)", ha="center", va="center", fontsize=7.3, weight="bold", color="#166534", zorder=10)

    # Connect P-Core Bottleneck card directly down into P-Core
    rounded_ortho_arrow(ax, [(8.39, 2.16), (8.39, 1.92)], col="#4338CA", lw=1.6, hs=7.5, halo=True, zorder=12)

    # Discrete Core Dispatch Badge + routing pointers
    card(ax, 9.82, 1.56, 0.84, 1.52, fc="#FEF2F2", ec="#BE123C", lw=1.05, rad=0.06, zorder=6)
    ax.text(10.24, 2.74, "Strength\nDispatch", ha="center", va="center", fontsize=7.1, weight="bold", color="#9F1239", zorder=10)
    ax.text(10.24, 2.24, "E: Fast\nContour", ha="center", va="center", fontsize=6.5, weight="bold", color="#0F766E", zorder=10)
    ax.text(10.24, 1.80, "P: Deep\nRedraw", ha="center", va="center", fontsize=6.5, weight="bold", color="#9F1239", zorder=10)
    rounded_ortho_arrow(ax, [(10.24, 3.08), (10.24, 3.68)], col="#0D9488", lw=1.15, ls="--", hs=6.5, zorder=11)
    rounded_ortho_arrow(ax, [(10.24, 1.56), (10.24, 1.43)], col="#BE123C", lw=1.15, ls="--", hs=6.5, zorder=11)

    rounded_ortho_arrow(ax, [(9.72, 1.38), (10.92, 1.38)], col="#BE123C", lw=2.3, halo=True, hs=9.0, zorder=12)

    # Filter I -> Filter II buses: Structure (C64, Y16, Q32) & Pre-Baked Style u_{y_t,k*}
    rounded_ortho_arrow(ax, [(5.10, 3.74), (5.42, 3.74)], col="#1D4ED8", lw=1.5, halo=True, hs=8.0)
    rounded_ortho_arrow(
        ax,
        [(5.10, 3.74), (5.22, 3.74), (5.22, 3.09), (8.39, 3.09), (8.39, 3.00)],
        col="#4338CA", lw=1.3, ls="-", rad=0.05, hs=7.0, halo=True, zorder=11,
    )
    rounded_ortho_arrow(ax, [(5.10, 1.40), (5.42, 1.40)], col="#B45309", lw=1.5, halo=True, hs=8.0)
    rounded_ortho_arrow(
        ax,
        [(5.10, 1.40), (5.22, 1.40), (5.22, 3.44), (5.42, 3.44)],
        col="#B45309", lw=1.25, ls="--", rad=0.04, hs=7.0, halo=True, zorder=11,
    )

    # Filter III Pillar: S10B Compact Decoder
    stage_container(ax, 10.94, 0.76, 1.68, 3.86, r"Filter III · S10B",
                    body_fc="#FFF1F2", border_col="#BE123C", header_fc="#BE123C", header_h=0.28, title_fs=8.7)

    ax.text(11.78, 4.14, r"$49.5\mathrm{M}\!\to\!10.66\mathrm{M}$", ha="center", va="center", fontsize=8.5, weight="bold", color="#881337", zorder=10)
    ax.text(11.78, 3.88, r"($-78.5\%$ Params)", ha="center", va="center", fontsize=7.3, weight="bold", color="#9F1239", zorder=10)

    stage_xs = [11.06, 11.40, 11.75, 12.10]
    full_hs = [0.86, 1.06, 1.28, 1.50]
    kept_hs = [0.38, 0.52, 0.70, 0.92]
    for sx, fh, kh, slbl in zip(stage_xs, full_hs, kept_hs, [r"$64^2$", r"$128^2$", r"$256^2$", r"$512^2$"]):
        ax.add_patch(Rectangle((sx, 2.20 + kh), 0.22, fh - kh, fc="#E2E8F0", ec="#94A3B8", lw=0.8, ls="--", zorder=4))
        ax.add_patch(Rectangle((sx, 2.20), 0.22, kh, fc="#FB7185", ec="#9F1239", lw=0.95, zorder=6))
        ax.text(sx + 0.11, 2.06, slbl, ha="center", va="center", fontsize=6.8, color="#475569", weight="bold", zorder=10)

    card(ax, 11.02, 1.44, 1.52, 0.48, fc="#FEE2E2", ec="#DC2626", lw=1.0, rad=0.06, zorder=5)
    ax.text(11.78, 1.68, "Drops Natural-Texture\nOver-Restoration", ha="center", va="center", fontsize=7.0, weight="bold", color="#991B1B", zorder=10)

    card(ax, 11.02, 0.88, 1.52, 0.48, fc="#DCFCE7", ec="#16A34A", lw=1.0, rad=0.06, zorder=5)
    ax.text(11.78, 1.12, "+7.3 to +12.2pp Top-1\n(3.43× Decode @ 4090)", ha="center", va="center", fontsize=6.9, weight="bold", color="#166534", zorder=10)

    # Right Output Column (Real P8 s=1.00 + E l=0.75 contrast from fig_final_picks_v2)
    ax.text(13.52, 4.46, r"Redraw $\hat{x}_{\mathrm{P}}$ ($s{=}1.00$)", ha="center", va="bottom", fontsize=8.6, weight="bold", color="#881337", zorder=10)
    framed_image(ax, out_p_img, 12.90, 3.18, 1.24, 1.24, ec="#BE123C", lw=1.45, zorder=6)

    ax.text(13.52, 2.78, r"Standalone $\hat{x}_{\mathrm{E}}$ ($\lambda{=}0.75$)", ha="center", va="bottom", fontsize=8.2, weight="bold", color="#0F766E", zorder=10)
    framed_image(ax, out_e_img, 12.90, 1.52, 1.24, 1.24, ec="#0D9488", lw=1.35, zorder=6)

    card(ax, 12.88, 0.76, 1.28, 0.66, fc="#F8FAFC", ec="#475569", lw=0.95, rad=0.05, zorder=5)
    ax.text(13.52, 1.22, "Warm Resident Speed:", ha="center", va="center", fontsize=6.7, weight="bold", color="#0F172A", zorder=10)
    ax.text(13.52, 1.04, "4090: E 33.1 | P 14.3/s", ha="center", va="center", fontsize=6.6, weight="bold", color="#0F766E", zorder=10)
    ax.text(13.52, 0.87, "3060 Opt: 12.3 | 5.5/s", ha="center", va="center", fontsize=6.6, weight="bold", color="#9F1239", zorder=10)

    rounded_ortho_arrow(ax, [(12.62, 3.16), (12.90, 3.80)], col="#BE123C", lw=1.5, halo=True, hs=8.0)
    rounded_ortho_arrow(ax, [(12.62, 2.36), (12.90, 2.14)], col="#0D9488", lw=1.5, halo=True, hs=8.0)

    # Bottom Offline Strip
    card(ax, 0.14, 0.14, 14.02, 0.40, fc="#FEFCE8", ec="#A16207", lw=1.05, rad=0.07, ls="--", zorder=2)
    ax.text(7.15, 0.34,
            r"Offline Pre-Baking & Training (0 ms Inference):  Zero-DINO · Flow Matching + Sparse SWD · 3,500 EMA Updates · Domain-Portable (WikiArt & Shan-shui)",
            ha="center", va="center", fontsize=7.6, weight="bold", color="#78350F", zorder=10)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(FIG_DIR / f"fig3_prism_architecture.{ext}", dpi=320 if ext == "png" else None)
    plt.close(fig)
    print("[Arch] Saved fig3_prism_architecture.{pdf,png,svg}")


if __name__ == "__main__":
    build_architecture()
