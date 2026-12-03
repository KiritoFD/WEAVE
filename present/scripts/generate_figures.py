#!/usr/bin/env python3
"""
Generate CVPR / ICME / IEEE TPAMI publication-grade English vector figures (SVG)
for CLEAVE (V35 Final Dual-Core + 167-pt Dense Sweep + R3 S1-S3 + F1 Artist-Holdout-750).

Design Principles:
  - Tight 1280px canvas width with LARGE, legible typography (>=11px labels,
    14.2-15.0px panel headers, 19px titles) so text stays crisp even at 50% scale.
  - White SVG text halos (paint-order="stroke") prevent scatter-label collisions.
  - Exact ICME figure numbering:
      Fig. 1: fig1_pareto_triptych_en.svg      (Page-1 1x3 Pareto Triptych w/ Balanced Log-Composite)
      Fig. 2: fig2_cleave_architecture_en.svg   (CLEAVE Dual-Core Architecture w/ real thumbnails)
      Fig. 3: fig3_mechanistic_evidence_en.svg  (Four-Group Controlled Mechanistic Evidence)
      Fig. 4: fig4_f1_and_deploy_en.svg         (F1 Artist-Holdout-750 & RTX 3060 Efficiency)

Pure Python stdlib — deterministic, zero external dependencies.
"""

import base64
import math
import os
from html import escape

PRESENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSET_DIR = os.path.join(PRESENT_DIR, "assets")
OUT_DIR = os.path.join(PRESENT_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Restrained Nature / IEEE / CVPR palette
C = {
    "bg": "#FFFFFF",
    "paper": "#FAFBFD",
    "tint_slate": "#F5F7FA",
    "tint_teal": "#F1FAF8",
    "tint_indigo": "#F2F6FC",
    "tint_amber": "#FEF9F0",
    "tint_rose": "#FDF3F6",
    "tint_green": "#F0FDF4",
    "ink": "#0F172A",
    "ink2": "#334155",
    "muted": "#64748B",
    "axis": "#1E293B",
    "line": "#CBD5E1",
    "grid": "#E2E8F0",
    "indigo": "#1E3A6E",
    "indigo_mid": "#3B5FA0",
    "indigo_soft": "#DBE7F8",
    "teal": "#0D6E66",
    "teal_mid": "#14968B",
    "teal_soft": "#D4EFEA",
    "amber": "#B45309",
    "amber_mid": "#D97706",
    "amber_soft": "#FDECC8",
    "crimson": "#9F1239",
    "crimson_soft": "#FCE4EC",
    "violet": "#6D28D9",
    "slate": "#475569",
    "green": "#15803D",
    "green_soft": "#DCFCE7",
}

FONT_SANS = "'Plus Jakarta Sans', 'Helvetica Neue', 'Arial', 'DejaVu Sans', sans-serif"
FONT_SERIF = "'Source Serif 4', 'Times New Roman', 'Georgia', 'DejaVu Serif', serif"
FONT_MONO = "'JetBrains Mono', 'SFMono-Regular', 'DejaVu Sans Mono', monospace"

CLASS_DEFAULT_FILL = {
    "t-title": C["ink"],
    "t-sub": C["muted"],
    "t-sec": C["ink"],
    "t-lbl": C["ink"],
    "t-body": C["ink2"],
    "t-math": C["ink"],
    "t-mono": C["ink"],
    "t-small": C["muted"],
}


def img_data_uri(filename):
    path = os.path.join(ASSET_DIR, filename)
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def svg_header(w, h, title=""):
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <title>{escape(title)}</title>
  <defs>
    <style>
      .t-title {{ font-family: {FONT_SANS}; font-weight: 700; letter-spacing: -0.25px; }}
      .t-sub {{ font-family: {FONT_SANS}; font-weight: 400; }}
      .t-sec {{ font-family: {FONT_SANS}; font-weight: 700; letter-spacing: 0.5px; }}
      .t-lbl {{ font-family: {FONT_SANS}; font-weight: 600; }}
      .t-body {{ font-family: {FONT_SANS}; font-weight: 500; }}
      .t-math {{ font-family: {FONT_SERIF}; font-style: italic; font-weight: 600; }}
      .t-mono {{ font-family: {FONT_MONO}; font-weight: 600; }}
      .t-small {{ font-family: {FONT_SANS}; font-weight: 500; }}
      .halo {{ paint-order: stroke; stroke: #FFFFFF; stroke-width: 3.4px; stroke-linejoin: round; }}
    </style>
    <marker id="arr-indigo" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0.5 1.4 L 9 5 L 0.5 8.6 z" fill="{C["indigo"]}"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0.5 1.4 L 9 5 L 0.5 8.6 z" fill="{C["teal"]}"/>
    </marker>
    <marker id="arr-amber" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0.5 1.4 L 9 5 L 0.5 8.6 z" fill="{C["amber"]}"/>
    </marker>
    <marker id="arr-crimson" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0.5 1.4 L 9 5 L 0.5 8.6 z" fill="{C["crimson"]}"/>
    </marker>
    <marker id="arr-slate" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0.5 1.4 L 9 5 L 0.5 8.6 z" fill="{C["slate"]}"/>
    </marker>
    <filter id="soft-shadow" x="-4%" y="-4%" width="108%" height="112%">
      <feDropShadow dx="0" dy="1.8" stdDeviation="2.4" flood-color="#0F172A" flood-opacity="0.08"/>
    </filter>
    <radialGradient id="sphere-grad" cx="34%" cy="30%" r="68%">
      <stop offset="0%" stop-color="#FFFDF7"/>
      <stop offset="55%" stop-color="#F6DFB7"/>
      <stop offset="100%" stop-color="#D4A362"/>
    </radialGradient>
  </defs>
  <rect x="0" y="0" width="{w}" height="{h}" fill="{C["bg"]}"/>
'''


def rect(x, y, w, h, fill="#FFFFFF", stroke="none", sw=1.0, rx=6, dash="", extra=""):
    d_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d_attr} {extra}/>\n'


def text(x, y, s, size=12, cls="t-body", anchor="start", fill=None, weight=None, halo=False, extra=""):
    col = fill if fill is not None else CLASS_DEFAULT_FILL.get(cls, C["ink"])
    w_attr = f' font-weight="{weight}"' if weight else ""
    c_str = f"{cls} halo" if halo else cls
    return f'  <text x="{x:.1f}" y="{y:.1f}" font-size="{size}" class="{c_str}" text-anchor="{anchor}" fill="{col}"{w_attr} {extra}>{escape(str(s))}</text>\n'


def line(x1, y1, x2, y2, stroke=C["slate"], sw=1.5, dash="", marker=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="url(#{marker})"' if marker else ""
    return f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}"{d}{m}/>\n'


def path(d_str, stroke=C["slate"], sw=1.8, fill="none", dash="", marker="", halo=False):
    out = ""
    if halo:
        out += f'  <path d="{d_str}" fill="none" stroke="#FFFFFF" stroke-width="{sw + 3.2:.1f}" stroke-linecap="round" stroke-linejoin="round"/>\n'
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="url(#{marker})"' if marker else ""
    out += f'  <path d="{d_str}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"{d}{m}/>\n'
    return out


def star_pts(cx, cy, r_out=8.0, r_in=3.6):
    pts = []
    for k in range(10):
        ang = -math.pi / 2 + k * math.pi / 5
        r = r_out if k % 2 == 0 else r_in
        pts.append(f"{cx + r * math.cos(ang):.1f},{cy + r * math.sin(ang):.1f}")
    return " ".join(pts)


def framed_thumb(x, y, size, uri, border_col=C["indigo"], sw=1.6, crisp=False):
    interp = ' style="image-rendering:pixelated"' if crisp else ""
    out = rect(x - 2, y - 2, size + 4, size + 4, fill="#FFFFFF", stroke="none", rx=4, extra='filter="url(#soft-shadow)"')
    out += f'  <image x="{x:.1f}" y="{y:.1f}" width="{size:.1f}" height="{size:.1f}" href="{uri}" preserveAspectRatio="xMidYMid slice"{interp}/>\n'
    out += rect(x, y, size, size, fill="none", stroke=border_col, sw=sw, rx=1.5)
    return out


def stage_shell(x, y, w, h, bg, accent, kicker, title):
    out = rect(x, y, w, h, fill=bg, stroke=C["line"], sw=1.1, rx=8)
    out += f'  <path d="M {x+8:.1f} {y:.1f} L {x+w-8:.1f} {y:.1f}" stroke="{accent}" stroke-width="3.6" stroke-linecap="round"/>\n'
    out += text(x + 14, y + 23, kicker, size=11.5, cls="t-sec", fill=accent)
    out += text(x + 14, y + 43, title, size=14.2, cls="t-lbl", fill=C["ink"])
    out += line(x + 12, y + 53, x + w - 12, y + 53, stroke=C["line"], sw=0.9)
    return out


def log_comp(dc, ds, t1_pct):
    return math.log(dc) + 0.5 * (math.log(ds) + math.log(t1_pct / 100.0))


# =============================================================================
# FIGURE 1: PAGE-1 3-PANEL PARETO TRIPTYCH (WITH PANEL (c) BALANCED LOG-COMPOSITE)
# =============================================================================
def build_fig1_pareto_triptych():
    W, H = 1280, 520
    s = [svg_header(W, H, "CLEAVE Cross600 3-Panel Pareto Frontier — Content, Style, Specificity & Balanced Log-Composite vs Speed")]

    # Crisp Title Bar
    s.append(text(24, 30, "Cross600 Content–Style–Speed Pareto Comparison vs. External Baselines (512 × 512)", size=19.0, cls="t-title"))
    s.append(text(24, 51, "Standalone E-Core (1-NFE) & E→A3→P (29 evals) span a unified dual-core frontier across DINO-S, CSD Top-1, and 167-pt Dense Sweep Composite", size=12.4, cls="t-sub"))
    s.append(line(24, 62, W - 24, 62, stroke=C["line"], sw=1.0))

    # Verified Cross600 data incl. 2026-11-30 167-pt dense sweep peaks (E .90 & P s=.73)
    cleave_e = [
        ("E .50", 0.8141, 0.4210, 31.67, 33.1),
        ("E .75", 0.7204, 0.4671, 45.33, 33.1),
        ("E .90", 0.6578, 0.4875, 55.83, 33.1),
        ("E 1.0", 0.5675, 0.5077, 66.83, 33.1),
    ]
    cleave_p = [
        ("s=.60", 0.7813, 0.4636, 38.83, 14.3),
        ("s=.75", 0.6875, 0.5101, 55.67, 14.3),
        ("s=.85", 0.6514, 0.5261, 57.83, 14.3),
        ("s=1.0", 0.5502, 0.5597, 69.67, 14.3),
        ("s=1.25", 0.4678, 0.5749, 80.83, 14.3),
        ("s=1.5", 0.3435, 0.5919, 91.17, 14.3),
    ]
    # Exact 167-pt dense-sweep peak for P (s=0.73: C=0.6997, S=0.5057, Top1=54.67% -> comp=-0.9999)
    p_dense_peak = ("s=.73", 0.6997, 0.5057, 54.67, 14.3)
    cleave_one = [
        ("τ=.65", 0.7535, 0.4541, 26.33, 14.05),
        ("τ=.50", 0.6399, 0.4836, 43.83, 14.05),
        ("τ=.35", 0.5624, 0.5047, 54.83, 14.05),
    ]
    ext = [
        # (name, dc, ds, t1, ips, kind)  kind: light | heavy | comm | star
        ("Hist2Style",  0.9083, 0.3643, 12.00, 5.00,  "light"),
        ("CUT",         0.8435, 0.3755,  5.67, 2.50,  "light"),
        ("SaMam",       0.8239, 0.3832,  2.50, 0.71,  "light"),
        ("StyTr²",      0.7023, 0.4074, 39.50, 0.33,  "light"),
        ("AesPA",       0.6075, 0.4661, 31.00, 0.54,  "light"),
        ("Seedream",    0.7343, 0.3885, 37.33, 0.05,  "comm"),
        ("Qwen-2.1T",   0.7016, 0.4660, 42.17, 0.062, "comm"),
        ("StyleGallery",0.6113, 0.5604, 52.50, 0.033, "star"),
        ("StyleID",     0.3885, 0.5143, 73.17, 0.20,  "heavy"),
        ("StyleShot",   0.3569, 0.5750, 92.62, 0.041, "heavy"),
    ]
    ext_map = {r[0]: r for r in ext}

    # Layout: 3 equal-width panels across 1280px
    pw, ph = 338, 304
    y0 = 104
    xs = [76, 494, 916]

    def draw_ext_marker(cx, cy, kind):
        if kind == "star":
            return f'  <polygon points="{star_pts(cx, cy, 8.8, 3.8)}" fill="{C["crimson"]}" stroke="#FFFFFF" stroke-width="1.2"/>\n'
        if kind == "heavy":
            return f'  <polygon points="{cx:.1f},{cy-6.8:.1f} {cx-6.2:.1f},{cy+5.2:.1f} {cx+6.2:.1f},{cy+5.2:.1f}" fill="{C["violet"]}" stroke="#FFFFFF" stroke-width="1.2"/>\n'
        if kind == "comm":
            return f'  <rect x="{cx-4.8:.1f}" y="{cy-4.8:.1f}" width="9.6" height="9.6" fill="{C["amber_mid"]}" stroke="#FFFFFF" stroke-width="1.2" transform="rotate(45 {cx:.1f} {cy:.1f})"/>\n'
        return f'  <rect x="{cx-4.5:.1f}" y="{cy-4.5:.1f}" width="9.0" height="9.0" fill="#FFFFFF" stroke="{C["slate"]}" stroke-width="1.9" rx="1"/>\n'

    def kind_color(kind):
        return {"star": C["crimson"], "heavy": C["violet"], "comm": C["amber"], "light": C["slate"]}[kind]

    # -------------------------------------------------------------------------
    # PANEL (a): DINO-C vs DINO-S  &  PANEL (b): DINO-C vs CSD Top-1
    # -------------------------------------------------------------------------
    ab_specs = [
        {
            "x0": xs[0],
            "title": "(a) Content vs. Style Similarity (DINO-S ↑)",
            "ymin": 0.34, "ymax": 0.618,
            "yticks": [0.35, 0.40, 0.45, 0.50, 0.55, 0.60],
            "ylabel": "DINO-S Style Similarity ↑",
            "id_floor": (0.3633, "Identity 0.363"),
            "mi": 2,
            "front_names": ["StyleShot", "StyleGallery", "StyTr²", "SaMam", "Hist2Style"],
            "ext_off": {
                "Hist2Style":  (-4, -14, "end"),
                "CUT":         (-8, 12, "end"),
                "SaMam":       (-10, -8, "end"),
                "StyTr²":      (-10, 4, "end"),
                "AesPA":       (-10, 4, "end"),
                "Seedream":    (-10, 6, "end"),
                "Qwen-2.1T":   (-10, 11, "end"),
                "StyleGallery":(10, -3, "start"),
                "StyleID":     (9, 4, "start"),
                "StyleShot":   (9, 14, "start"),
            },
            "p_labels": {"s=.60": (9, -9, "start"), "s=.75": (9, -8, "start"), "s=1.0": (-10, 14, "end"), "s=1.5": (9, -8, "start")},
            "e_labels": {"E .50": (9, 4, "start"), "E .75": (2, 22, "start"), "E 1.0": (-9, 13, "end")},
        },
        {
            "x0": xs[1],
            "title": "(b) Content vs. 5-Way CSD Top-1 (%) ↑",
            "ymin": -2.0, "ymax": 103.0,
            "yticks": [0, 20, 40, 60, 80, 100],
            "ylabel": "CSD Target Top-1 (%) ↑",
            "id_floor": (0.50, "Identity 0.5%"),
            "mi": 3,
            "front_names": ["StyleShot", "StyleID", "StyleGallery", "StyTr²", "Hist2Style"],
            "ext_off": {
                "Hist2Style":  (-8, -11, "end"),
                "CUT":         (-8, -11, "end"),
                "SaMam":       (-10, 4, "end"),
                "StyTr²":      (-10, 4, "end"),
                "AesPA":       (-10, 4, "end"),
                "Seedream":    (-9, 14, "end"),
                "Qwen-2.1T":   (-9, -9, "end"),
                "StyleGallery":(-10, 13, "end"),
                "StyleID":     (9, 4, "start"),
                "StyleShot":   (9, -6, "start"),
            },
            "p_labels": {"s=.60": (9, -7, "start"), "s=.85": (9, -9, "start"), "s=1.0": (9, -9, "start"), "s=1.5": (9, 14, "start")},
            "e_labels": {"E .50": (9, 4, "start"), "E .75": (9, -10, "start"), "E 1.0": (-10, 13, "end")},
        },
    ]

    for sp in ab_specs:
        x0 = sp["x0"]
        xmin, xmax = 0.30, 0.94
        ymin, ymax = sp["ymin"], sp["ymax"]
        def sx(v): return x0 + (v - xmin) / (xmax - xmin) * pw
        def sy(v): return y0 + ph - (v - ymin) / (ymax - ymin) * ph

        s.append(text(x0, y0 - 15, sp["title"], size=14.2, cls="t-lbl", fill=C["ink"]))
        s.append(rect(x0, y0, pw, ph, fill="#FFFFFF", stroke="none", rx=0))

        # Grid + Ticks
        for xt in [0.35, 0.50, 0.65, 0.80, 0.90]:
            gx = sx(xt)
            s.append(line(gx, y0, gx, y0 + ph, stroke=C["grid"], sw=0.8))
            s.append(line(gx, y0 + ph, gx, y0 + ph + 5, stroke=C["axis"], sw=1.3))
            s.append(text(gx, y0 + ph + 21, f"{xt:.2f}", size=11.5, cls="t-mono", anchor="middle", fill=C["ink2"]))
        for yt in sp["yticks"]:
            gy = sy(yt)
            s.append(line(x0, gy, x0 + pw, gy, stroke=C["grid"], sw=0.8))
            s.append(line(x0 - 5, gy, x0, gy, stroke=C["axis"], sw=1.3))
            lbl = f"{yt:.2f}" if sp["mi"] == 2 else f"{int(yt)}%"
            s.append(text(x0 - 9, gy + 4, lbl, size=11.5, cls="t-mono", anchor="end", fill=C["ink2"]))

        # Frame
        s.append(line(x0, y0, x0, y0 + ph, stroke=C["axis"], sw=1.5))
        s.append(line(x0, y0 + ph, x0 + pw, y0 + ph, stroke=C["axis"], sw=1.5))
        s.append(line(x0, y0, x0 + pw, y0, stroke=C["line"], sw=0.8))
        s.append(line(x0 + pw, y0, x0 + pw, y0 + ph, stroke=C["line"], sw=0.8))

        s.append(text(x0 + pw / 2, y0 + ph + 42, "Content Preservation (DINO-C) ↑", size=12.8, cls="t-lbl", anchor="middle", fill=C["ink"]))
        s.append(f'  <text x="{x0 - 54}" y="{y0 + ph/2}" font-size="12.8" class="t-lbl" fill="{C["ink"]}" text-anchor="middle" transform="rotate(-90 {x0-54} {y0+ph/2})">{escape(sp["ylabel"])}</text>\n')

        # Identity dashed red floor
        idv, idlbl = sp["id_floor"]
        iy = sy(idv)
        s.append(line(x0, iy, x0 + pw, iy, stroke=C["crimson"], sw=1.2, dash="5,3.5"))
        s.append(text(x0 + 6, iy - 5, idlbl, size=10.8, cls="t-mono", fill=C["crimson"], halo=True))

        # External literature Pareto frontier
        mi = sp["mi"]
        f_pts = " ".join(f"{sx(ext_map[n][1]):.1f},{sy(ext_map[n][mi]):.1f}" for n in sp["front_names"])
        s.append(f'  <polyline points="{f_pts}" fill="none" stroke="#64748B" stroke-width="1.6" stroke-dasharray="5,3.5"/>\n')

        # Subtle fill under CLEAVE E->A3->P
        p_pts = " ".join(f"{sx(r[1]):.1f},{sy(r[mi]):.1f}" for r in cleave_p)
        p_area = f"{sx(cleave_p[0][1]):.1f},{y0+ph:.1f} {p_pts} {sx(cleave_p[-1][1]):.1f},{y0+ph:.1f}"
        s.append(f'  <polygon points="{p_area}" fill="{C["indigo_soft"]}" opacity="0.22"/>\n')

        # StyleGallery vertical anchor note in Panel (b) — exact R3 S1 2000-draw CI
        if mi == 3:
            sgx = sx(0.6113)
            s.append(line(sgx, y0, sgx, y0 + ph, stroke=C["crimson"], sw=1.1, dash="3,3"))
            s.append(rect(sgx - 74, y0 + 10, 158, 24, fill=C["tint_rose"], stroke=C["crimson"], sw=1.0, rx=4))
            s.append(text(sgx + 5, y0 + 26, "+10.05pp CI>0 @ .611", size=10.8, cls="t-mono", anchor="middle", fill=C["crimson"]))

        # CLEAVE-One (Open-Ref dashed)
        one_pts = " ".join(f"{sx(r[1]):.1f},{sy(r[mi]):.1f}" for r in cleave_one)
        s.append(f'  <polyline points="{one_pts}" fill="none" stroke="{C["amber_mid"]}" stroke-width="2.0" stroke-dasharray="5,3.5"/>\n')
        for r in cleave_one:
            cx, cy = sx(r[1]), sy(r[mi])
            s.append(f'  <rect x="{cx-4.0:.1f}" y="{cy-4.0:.1f}" width="8.0" height="8.0" fill="#FFFFFF" stroke="{C["amber_mid"]}" stroke-width="2.0" transform="rotate(45 {cx:.1f} {cy:.1f})"/>\n')

        # CLEAVE E-Core (Teal)
        e_pts = " ".join(f"{sx(r[1]):.1f},{sy(r[mi]):.1f}" for r in cleave_e)
        s.append(f'  <polyline points="{e_pts}" fill="none" stroke="{C["teal"]}" stroke-width="2.8"/>\n')
        for r in cleave_e:
            cx, cy = sx(r[1]), sy(r[mi])
            s.append(f'  <rect x="{cx-4.5:.1f}" y="{cy-4.5:.1f}" width="9.0" height="9.0" fill="{C["teal"]}" stroke="#FFFFFF" stroke-width="1.5" transform="rotate(45 {cx:.1f} {cy:.1f})"/>\n')
            if r[0] in sp["e_labels"]:
                dx, dy, anc = sp["e_labels"][r[0]]
                s.append(text(cx + dx, cy + dy, r[0], size=11.0, cls="t-mono", anchor=anc, fill=C["teal"], halo=True))

        # CLEAVE E->A3->P (Indigo)
        s.append(f'  <polyline points="{p_pts}" fill="none" stroke="{C["indigo"]}" stroke-width="3.2"/>\n')
        for r in cleave_p:
            cx, cy = sx(r[1]), sy(r[mi])
            s.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.6" fill="{C["indigo"]}" stroke="#FFFFFF" stroke-width="1.6"/>\n')
            if r[0] in sp["p_labels"]:
                dx, dy, anc = sp["p_labels"][r[0]]
                s.append(text(cx + dx, cy + dy, r[0], size=11.2, cls="t-mono", anchor=anc, fill=C["indigo"], halo=True))

        # External Baselines
        for name, dc, ds, t1, ips, kind in ext:
            cx, cy = sx(dc), sy(ds if mi == 2 else t1)
            s.append(draw_ext_marker(cx, cy, kind))
            if name in sp["ext_off"]:
                dx, dy, anc = sp["ext_off"][name]
                wgt = "700" if kind == "star" else "600"
                s.append(text(cx + dx, cy + dy, name, size=11.0, cls="t-body", anchor=anc, fill=kind_color(kind), weight=wgt, halo=True))

    # -------------------------------------------------------------------------
    # PANEL (c): WARM SPEED (LOG) vs BALANCED NEGATIVE LOG-COMPOSITE SCORE
    #   S_comp = ln(C) + 0.5 * [ln(S) + ln(Top-1 / 100)]   (higher / closer to 0 is better!)
    # -------------------------------------------------------------------------
    x0 = xs[2]
    xmin_l, xmax_l = math.log10(0.02), math.log10(65.0)
    ymin_c, ymax_c = -2.65, -0.70
    def sxc(ips): return x0 + (math.log10(ips) - xmin_l) / (xmax_l - xmin_l) * pw
    def syc(sc):  return y0 + ph - (sc - ymin_c) / (ymax_c - ymin_c) * ph

    s.append(text(x0, y0 - 15, "(c) Speed (log) vs. Balanced Log-Composite ↑", size=14.2, cls="t-lbl", fill=C["ink"]))
    s.append(rect(x0, y0, pw, ph, fill="#FFFFFF", stroke="none", rx=0))

    # Subtle top-right dominance zone highlight
    zx = sxc(4.5)
    zy = syc(-1.18)
    s.append(rect(zx, y0 + 2, (x0 + pw) - zx - 2, zy - (y0 + 2), fill=C["tint_green"], stroke="none", rx=0))
    s.append(text(x0 + pw - 8, y0 + 18, "CLEAVE Dominance Zone", size=11.0, cls="t-lbl", anchor="end", fill=C["green"]))

    # Grid & Ticks
    for xt, xlbl in [(0.03, "0.03"), (0.1, "0.1"), (0.3, "0.3"), (1.0, "1"), (3.0, "3"), (10.0, "10"), (30.0, "30")]:
        gx = sxc(xt)
        s.append(line(gx, y0, gx, y0 + ph, stroke=C["grid"], sw=0.8))
        s.append(line(gx, y0 + ph, gx, y0 + ph + 5, stroke=C["axis"], sw=1.3))
        s.append(text(gx, y0 + ph + 21, xlbl, size=11.5, cls="t-mono", anchor="middle", fill=C["ink2"]))
    for yt in [-2.6, -2.2, -1.8, -1.4, -1.0]:
        gy = syc(yt)
        s.append(line(x0, gy, x0 + pw, gy, stroke=C["grid"], sw=0.8))
        s.append(line(x0 - 5, gy, x0, gy, stroke=C["axis"], sw=1.3))
        s.append(text(x0 - 9, gy + 4, f"{yt:.1f}", size=11.5, cls="t-mono", anchor="end", fill=C["ink2"]))

    # Frame
    s.append(line(x0, y0, x0, y0 + ph, stroke=C["axis"], sw=1.5))
    s.append(line(x0, y0 + ph, x0 + pw, y0 + ph, stroke=C["axis"], sw=1.5))
    s.append(line(x0, y0, x0 + pw, y0, stroke=C["line"], sw=0.8))
    s.append(line(x0 + pw, y0, x0 + pw, y0 + ph, stroke=C["line"], sw=0.8))

    s.append(text(x0 + pw / 2, y0 + ph + 42, "Warm RGB→RGB Speed (img/s, log) ↑", size=12.8, cls="t-lbl", anchor="middle", fill=C["ink"]))
    s.append(f'  <text x="{x0 - 54}" y="{y0 + ph/2}" font-size="12.2" class="t-lbl" fill="{C["ink"]}" text-anchor="middle" transform="rotate(-90 {x0-54} {y0+ph/2})">ln(C) + ½[ln(S) + ln(Top-1)] ↑</text>\n')

    # External literature Pareto frontier in Panel (c): StyleGallery -> StyTr2 -> Hist2Style
    c_front = ["StyleGallery", "StyTr²", "Hist2Style"]
    cf_pts = " ".join(f"{sxc(ext_map[n][4]):.1f},{syc(log_comp(ext_map[n][1], ext_map[n][2], ext_map[n][3])):.1f}" for n in c_front)
    s.append(f'  <polyline points="{cf_pts}" fill="none" stroke="#64748B" stroke-width="1.6" stroke-dasharray="5,3.5"/>\n')

    # Reference horizontal guide at StyleGallery's score (-1.104)
    sg_comp = log_comp(0.6113, 0.5604, 52.50)
    s.append(line(x0, syc(sg_comp), x0 + pw, syc(sg_comp), stroke=C["crimson"], sw=1.0, dash="3,3"))

    # External points in Panel (c)
    c_ext_off = {
        "StyleGallery": (9, -8, "start"),
        "Qwen-2.1T":    (9, 4, "start"),
        "Seedream":     (9, 13, "start"),
        "StyleShot":    (9, 17, "start"),
        "StyTr²":       (9, -6, "start"),
        "StyleID":      (-9, 14, "end"),
        "AesPA":        (9, 11, "start"),
        "Hist2Style":   (8, 12, "start"),
        "CUT":          (8, 4, "start"),
        "SaMam":        (8, 4, "start"),
    }
    for name, dc, ds, t1, ips, kind in ext:
        sc = log_comp(dc, ds, t1)
        cx, cy = sxc(ips), syc(sc)
        s.append(draw_ext_marker(cx, cy, kind))
        dx, dy, anc = c_ext_off[name]
        wgt = "700" if kind == "star" else "600"
        s.append(text(cx + dx, cy + dy, name, size=10.8, cls="t-body", anchor=anc, fill=kind_color(kind), weight=wgt, halo=True))

    # CLEAVE E->A3->P vertical operating range & 167-pt dense peak (4090: 14.3/s, P_s073 = -1.000)
    p_scores = [log_comp(r[1], r[2], r[3]) for r in cleave_p] + [log_comp(p_dense_peak[1], p_dense_peak[2], p_dense_peak[3])]
    px4 = sxc(14.3)
    s.append(line(px4, syc(min(p_scores)), px4, syc(max(p_scores)), stroke=C["indigo"], sw=3.2))
    for sc in p_scores:
        s.append(f'  <circle cx="{px4:.1f}" cy="{syc(sc):.1f}" r="3.6" fill="{C["indigo"]}" opacity="0.45"/>\n')
    p_best = max(p_scores)  # -0.9999 @ s=0.73
    s.append(f'  <circle cx="{px4:.1f}" cy="{syc(p_best):.1f}" r="6.8" fill="{C["indigo"]}" stroke="#FFFFFF" stroke-width="1.8"/>\n')
    s.append(text(px4 - 10, syc(p_best) - 10, f"P 4090 ({p_best:.2f})", size=11.4, cls="t-mono", anchor="end", fill=C["indigo"], halo=True))

    # CLEAVE E-Core vertical operating range & 167-pt dense peak (4090: 33.1/s, E_l090 = -1.069)
    e_scores = [log_comp(r[1], r[2], r[3]) for r in cleave_e]
    ex4 = sxc(33.1)
    s.append(line(ex4, syc(min(e_scores)), ex4, syc(max(e_scores)), stroke=C["teal"], sw=3.2))
    e_best = max(e_scores)  # -1.0695 @ l=0.90
    s.append(f'  <rect x="{ex4-5.5:.1f}" y="{syc(e_best)-5.5:.1f}" width="11.0" height="11.0" fill="{C["teal"]}" stroke="#FFFFFF" stroke-width="1.6" transform="rotate(45 {ex4:.1f} {syc(e_best):.1f})"/>\n')
    s.append(text(ex4 + 4, syc(e_best) + 46, f"E 4090 ({e_best:.2f})", size=11.2, cls="t-mono", anchor="end", fill=C["teal"], halo=True))

    # RTX 3060 A0-TRT verified markers (6.22/s P & 16.35/s E)
    px3 = sxc(6.22)
    s.append(f'  <circle cx="{px3:.1f}" cy="{syc(p_best):.1f}" r="5.6" fill="#FFFFFF" stroke="{C["indigo"]}" stroke-width="2.3"/>\n')
    s.append(text(px3 - 10, syc(p_best) + 12, "P 3060", size=10.8, cls="t-mono", anchor="end", fill=C["indigo"], halo=True))
    ex3 = sxc(16.35)
    s.append(f'  <rect x="{ex3-4.6:.1f}" y="{syc(e_best)-4.6:.1f}" width="9.2" height="9.2" fill="#FFFFFF" stroke="{C["teal"]}" stroke-width="2.2" transform="rotate(45 {ex3:.1f} {syc(e_best):.1f})"/>\n')
    s.append(text(ex3 + 12, syc(e_best) - 14, "E 3060", size=10.6, cls="t-mono", anchor="start", fill=C["teal"], halo=True))

    # CLEAVE-One (14.05/s B8, peak -1.218)
    one_best = max(log_comp(r[1], r[2], r[3]) for r in cleave_one)
    ox = sxc(14.05)
    s.append(f'  <rect x="{ox-4.8:.1f}" y="{syc(one_best)-4.8:.1f}" width="9.6" height="9.6" fill="#FFFFFF" stroke="{C["amber_mid"]}" stroke-width="2.2" transform="rotate(45 {ox:.1f} {syc(one_best):.1f})"/>\n')
    s.append(text(ox - 10, syc(one_best) + 6, f"One ({one_best:.2f})", size=10.8, cls="t-mono", anchor="end", fill=C["amber"], halo=True))

    # Crisp Speedup Annotation
    s.append(rect(x0 + 10, y0 + ph - 48, 224, 38, fill=C["tint_indigo"], stroke=C["indigo"], sw=0.9, rx=5))
    s.append(text(x0 + 122, y0 + ph - 32, "vs. StyleGallery (−1.10 @ 0.033/s):", size=10.8, cls="t-lbl", anchor="middle", fill=C["indigo"]))
    s.append(text(x0 + 122, y0 + ph - 17, "P: −1.00 @ 430×  |  E: −1.07 @ 1000×", size=10.8, cls="t-mono", anchor="middle", fill=C["ink"]))

    # -------------------------------------------------------------------------
    # CLEAN HORIZONTAL LEGEND BAR (LARGE 11.8px TEXT)
    # -------------------------------------------------------------------------
    ly = 486
    s.append(rect(24, ly - 20, W - 48, 38, fill=C["tint_slate"], stroke=C["line"], sw=1.0, rx=6))
    leg = [
        (42,  "p",    C["indigo"],    "CLEAVE E→A3→P (4090 / ○ 3060)"),
        (308, "e",    C["teal"],      "CLEAVE E-Core (1-NFE / ◇ 3060)"),
        (566, "one",  C["amber_mid"], "CLEAVE-One (Open-Ref)"),
        (764, "star", C["crimson"],   "StyleGallery"),
        (884, "tri",  C["violet"],    "Heavy Diff."),
        (998, "comm", C["amber_mid"], "API / VLM"),
        (1106,"sq",   C["slate"],     "Lightweight"),
    ]
    for lx, kind, col, lbl in leg:
        if kind == "p":
            s.append(line(lx, ly - 1, lx + 22, ly - 1, stroke=col, sw=3.0))
            s.append(f'  <circle cx="{lx+11}" cy="{ly-1}" r="5.0" fill="{col}" stroke="#FFFFFF" stroke-width="1.3"/>\n')
        elif kind == "e":
            s.append(line(lx, ly - 1, lx + 22, ly - 1, stroke=col, sw=2.8))
            s.append(f'  <rect x="{lx+7}" y="{ly-5}" width="8" height="8" fill="{col}" stroke="#FFFFFF" stroke-width="1.2" transform="rotate(45 {lx+11} {ly-1})"/>\n')
        elif kind == "one":
            s.append(line(lx, ly - 1, lx + 22, ly - 1, stroke=col, sw=2.0, dash="4,3"))
            s.append(f'  <rect x="{lx+7.5}" y="{ly-4.5}" width="7" height="7" fill="#FFFFFF" stroke="{col}" stroke-width="1.9" transform="rotate(45 {lx+11} {ly-1})"/>\n')
        elif kind == "star":
            s.append(f'  <polygon points="{star_pts(lx+11, ly-1, 7.6, 3.2)}" fill="{col}" stroke="#FFFFFF" stroke-width="1.0"/>\n')
        elif kind == "tri":
            s.append(f'  <polygon points="{lx+11},{ly-7} {lx+5.5},{ly+4} {lx+16.5},{ly+4}" fill="{col}" stroke="#FFFFFF" stroke-width="1.0"/>\n')
        elif kind == "comm":
            s.append(f'  <rect x="{lx+7}" y="{ly-5}" width="8" height="8" fill="{col}" stroke="#FFFFFF" stroke-width="1.0" transform="rotate(45 {lx+11} {ly-1})"/>\n')
        elif kind == "sq":
            s.append(f'  <rect x="{lx+7}" y="{ly-5}" width="8" height="8" fill="#FFFFFF" stroke="{col}" stroke-width="1.8" rx="1"/>\n')
        s.append(text(lx + 28, ly + 3.5, lbl, size=11.8, cls="t-lbl", fill=C["ink"]))

    s.append("</svg>\n")
    out_path = os.path.join(OUT_DIR, "fig1_pareto_triptych_en.svg")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("".join(s))
    print("Wrote", out_path)


# =============================================================================
# FIGURE 2: LARGE-TYPE CLEAVE DUAL-CORE ARCHITECTURE DIAGRAM (ENGLISH)
# =============================================================================
def build_fig2_architecture():
    W, H = 1280, 660
    s = [svg_header(W, H, "CLEAVE Architecture — Selective Information Filtering & Specialized Dual-Core E/P Transport")]

    uri_src = img_data_uri("thumb_src.png")
    uri_ref = img_data_uri("thumb_ref_ukiyo.png")
    uri_y = img_data_uri("thumb_luma_y.png")
    uri_lcn = img_data_uri("thumb_lcn_c64.png")
    uri_q32 = img_data_uri("thumb_stiefel_q32.png")
    uri_e = img_data_uri("thumb_out_e075.png")
    uri_p = img_data_uri("thumb_out_p100.png")

    # Header
    s.append(text(24, 30, "CLEAVE: Selective Information Filtering & Dual-Core E/P Latent Transport", size=19.0, cls="t-title"))
    s.append(text(24, 51, "Zero-DINO Closed-Set System (66.33M Gen+Dec · 112.84M Full Resident) — Retain Encoding, Strip 2nd-Order Gram, Split E/P, Prune Decoder", size=12.4, cls="t-sub"))
    s.append(line(24, 62, W - 24, 62, stroke=C["line"], sw=1.0))

    # =========================================================================
    # COL 1: STAGE 0 · ENCODING  [x=24..198]
    # =========================================================================
    s.append(stage_shell(24, 96, 174, 492, C["tint_slate"], C["slate"], "STAGE 0", "Full-Fidelity Encode"))

    s.append(text(111, 169, "Source x_s (512²)", size=12.0, cls="t-lbl", anchor="middle"))
    s.append(framed_thumb(59, 178, 104, uri_src, border_col=C["indigo"], sw=1.6))

    s.append(line(111, 285, 111, 310, stroke=C["slate"], sw=1.8, marker="arr-slate"))

    # Encoder Trapezoid
    s.append(f'  <polygon points="44,314 178,314 162,374 60,374" fill="#FFFFFF" stroke="{C["indigo"]}" stroke-width="1.6" filter="url(#soft-shadow)"/>\n')
    s.append(text(111, 338, "SD-VAE Enc. A0", size=12.2, cls="t-lbl", anchor="middle", fill=C["indigo"]))
    s.append(text(111, 358, "34.16M · Frozen", size=11.0, cls="t-mono", anchor="middle", fill=C["ink2"]))

    # Crisp Negative Control Badge
    s.append(rect(36, 386, 150, 38, fill=C["tint_rose"], stroke=C["crimson"], sw=1.1, rx=5, dash="3,2.5"))
    s.append(text(111, 402, "✗ enc20 (19.2M)", size=11.2, cls="t-lbl", anchor="middle", fill=C["crimson"]))
    s.append(text(111, 418, "4/6 Gates FAIL", size=10.8, cls="t-mono", anchor="middle", fill=C["ink2"]))

    s.append(line(38, 438, 184, 438, stroke=C["line"], sw=0.9, dash="3,2"))
    s.append(text(111, 458, "Target Movement y_t", size=11.8, cls="t-lbl", anchor="middle", fill=C["amber"]))
    s.append(framed_thumb(63, 466, 96, uri_ref, border_col=C["amber"], sw=1.6))
    s.append(text(111, 578, "Core-5 (e.g. Ukiyo-e)", size=11.0, cls="t-small", anchor="middle", fill=C["amber"]))

    # =========================================================================
    # COL 2: FILTER I · STIEFEL QUOTIENT  [x=218..532]
    # =========================================================================
    s.append(stage_shell(218, 96, 314, 492, C["tint_teal"], C["teal"], "FILTER I · CONDITIONING", "Stiefel Quotient & Bank"))

    # Card 1: Real Visual Feature Strip
    s.append(rect(232, 162, 286, 134, fill="#FFFFFF", stroke=C["line"], sw=1.1, rx=7, extra='filter="url(#soft-shadow)"'))
    s.append(text(244, 183, "ConvNeXt-S3 (12.35M · Zero-DINO)", size=12.0, cls="t-lbl", fill=C["teal"]))

    ty = 194
    s.append(framed_thumb(244, ty, 66, uri_y, border_col=C["slate"], sw=1.2))
    s.append(text(277, ty + 84, "Luma Y", size=11.5, cls="t-lbl", anchor="middle"))

    s.append(line(313, ty + 33, 338, ty + 33, stroke=C["teal"], sw=1.8, marker="arr-teal"))

    s.append(framed_thumb(342, ty, 66, uri_lcn, border_col=C["teal"], sw=1.3))
    s.append(text(375, ty + 84, "LCN C₆₄", size=11.5, cls="t-mono", anchor="middle", fill=C["teal"]))

    s.append(line(411, ty + 33, 436, ty + 33, stroke=C["indigo"], sw=1.8, marker="arr-indigo"))

    s.append(framed_thumb(440, ty, 66, uri_q32, border_col=C["indigo"], sw=1.3, crisp=True))
    s.append(text(473, ty + 84, "Stiefel Q₃₂", size=11.5, cls="t-lbl", anchor="middle", fill=C["indigo"]))

    # Card 2: Visual 5x5 Gram Neutralization
    s.append(rect(232, 308, 286, 128, fill="#FFFFFF", stroke=C["teal"], sw=1.2, rx=7, extra='filter="url(#soft-shadow)"'))
    s.append(text(244, 329, "Polar SVD:  Q₃₂ = √N·UVᵀ  ⇒  G = I₃₂", size=11.6, cls="t-mono", fill=C["teal"]))

    # 5x5 Pre-Gram
    gx1, gy1 = 246, 340
    s.append(rect(gx1, gy1, 56, 56, fill="#FFF5F5", stroke=C["crimson"], sw=1.1, rx=3))
    gv = [[.95,.58,.42,.28,.35],[.58,.92,.64,.36,.24],[.42,.64,.96,.52,.31],[.28,.36,.52,.91,.49],[.35,.24,.31,.49,.94]]
    for r in range(5):
        for c in range(5):
            s.append(f'  <rect x="{gx1+4+c*9.8:.1f}" y="{gy1+4+r*9.8:.1f}" width="8.4" height="8.4" rx="1.2" fill="{C["crimson"]}" opacity="{gv[r][c]:.2f}"/>\n')
    s.append(text(gx1 + 28, gy1 + 74, "95.7%", size=12.0, cls="t-mono", anchor="middle", fill=C["crimson"]))

    s.append(line(308, gy1 + 28, 340, gy1 + 28, stroke=C["teal"], sw=2.0, marker="arr-teal"))
    s.append(text(324, gy1 + 19, "SVD", size=11.0, cls="t-mono", anchor="middle", fill=C["teal"]))

    # 5x5 Post-Gram (Identity)
    gx2 = 346
    s.append(rect(gx2, gy1, 56, 56, fill=C["tint_teal"], stroke=C["teal"], sw=1.1, rx=3))
    for r in range(5):
        for c in range(5):
            fc = C["teal"] if r == c else "#E2E8F0"
            s.append(f'  <rect x="{gx2+4+c*9.8:.1f}" y="{gy1+4+r*9.8:.1f}" width="8.4" height="8.4" rx="1.2" fill="{fc}"/>\n')
    s.append(text(gx2 + 28, gy1 + 74, "20.7%", size=12.0, cls="t-mono", anchor="middle", fill=C["teal"]))

    # Quantitative Readout
    s.append(line(412, gy1 + 2, 412, gy1 + 78, stroke=C["grid"], sw=1.0))
    s.append(text(422, gy1 + 18, "Gram Probe:", size=11.2, cls="t-small"))
    s.append(text(422, gy1 + 36, "Chance 20%", size=11.8, cls="t-mono", fill=C["teal"]))
    s.append(text(422, gy1 + 58, "Layout Kept:", size=11.2, cls="t-small"))
    s.append(text(422, gy1 + 76, "76.3% Spat.", size=11.8, cls="t-mono", fill=C["ink"]))

    # Card 3: K=8 Sub-School Bank & Spherical Router
    s.append(rect(232, 448, 286, 128, fill="#FFFFFF", stroke=C["amber"], sw=1.2, rx=7, extra='filter="url(#soft-shadow)"'))
    s.append(text(244, 469, "K=8 Sub-School Bank (417-D)", size=12.0, cls="t-lbl", fill=C["amber"]))

    swatches = ["#1D3557", "#3A6B7C", "#6B9080", "#C87D55", "#E2C9A0"]
    for i, sc in enumerate(swatches):
        s.append(rect(246 + i * 26, 482, 22, 22, fill=sc, stroke=C["slate"], sw=0.7, rx=3))
    s.append(text(246, 524, "Oklab + Haar + CNX", size=11.2, cls="t-body"))
    s.append(text(246, 543, "4×4 Scene Router", size=11.2, cls="t-small"))
    s.append(text(246, 563, "→ u_k*, (μ, σ)", size=12.0, cls="t-mono", fill=C["amber"]))

    cx, cy, sr = 456, 524, 34
    s.append(f'  <circle cx="{cx}" cy="{cy}" r="{sr}" fill="url(#sphere-grad)" stroke="{C["amber"]}" stroke-width="1.3"/>\n')
    s.append(f'  <ellipse cx="{cx}" cy="{cy}" rx="{sr}" ry="10" fill="none" stroke="{C["amber"]}" stroke-width="0.9" stroke-dasharray="3,2.5" opacity="0.65"/>\n')
    for dx, dy in [(-18, -12), (-12, 16), (6, -20), (20, -2), (14, 16)]:
        s.append(f'  <circle cx="{cx+dx}" cy="{cy+dy}" r="2.8" fill="#94A3B8" stroke="#FFFFFF" stroke-width="0.7"/>\n')
    s.append(f'  <circle cx="{cx-14}" cy="{cy+10}" r="4.5" fill="{C["indigo"]}" stroke="#FFFFFF" stroke-width="1.1"/>\n')
    s.append(f'  <circle cx="{cx+15}" cy="{cy-12}" r="5.0" fill="{C["crimson"]}" stroke="#FFFFFF" stroke-width="1.2"/>\n')
    s.append(line(cx - 10, cy + 8, cx + 10, cy - 8, stroke=C["crimson"], sw=1.7, marker="arr-crimson"))

    # =========================================================================
    # COL 3: FILTER II · DUAL-CORE TRANSPORT  [x=554..1024]
    # =========================================================================
    s.append(stage_shell(554, 96, 470, 492, C["tint_indigo"], C["indigo"], "FILTER II · DUAL-CORE TRANSPORT", "Standalone E-Core vs. Deep E→A3→P"))

    # --- TOP CARD: STANDALONE E-CORE ---
    s.append(rect(568, 162, 442, 140, fill="#FFFFFF", stroke=C["teal"], sw=1.5, rx=8, extra='filter="url(#soft-shadow)"'))
    s.append(text(582, 183, "HIGH-CONTENT FAST PATH (λ ≤ 0.75) · 0 P-CORE CALLS", size=11.4, cls="t-sec", fill=C["teal"]))
    s.append(line(580, 192, 998, 192, stroke=C["teal_soft"], sw=1.1))

    # E-Core U-Net Schematic (intact 64^2 skips)
    ex = 584
    s.append(rect(ex, 218, 24, 54, fill=C["teal_soft"], stroke=C["teal"], sw=1.2, rx=3))
    s.append(text(ex + 12, 249, "64²", size=10.8, cls="t-mono", anchor="middle", fill=C["teal"]))
    s.append(rect(ex + 30, 224, 88, 42, fill=C["teal"], stroke=C["teal"], sw=1.2, rx=5))
    s.append(text(ex + 74, 243, "E-Core", size=13.0, cls="t-lbl", anchor="middle", fill="#FFFFFF"))
    s.append(text(ex + 74, 259, "11.13M · 1-NFE", size=10.6, cls="t-mono", anchor="middle", fill="#CCFBF1"))
    s.append(rect(ex + 124, 218, 24, 54, fill=C["teal_soft"], stroke=C["teal"], sw=1.2, rx=3))
    s.append(text(ex + 136, 249, "64²", size=10.8, cls="t-mono", anchor="middle", fill=C["teal"]))

    # Intact Skip Arrow
    s.append(path(f"M {ex+12} 218 L {ex+12} 205 L {ex+136} 205 L {ex+136} 215", stroke=C["teal"], sw=1.6, marker="arr-teal"))
    s.append(rect(ex + 34, 196, 80, 17, fill="#FFFFFF", stroke="none", rx=2))
    s.append(text(ex + 74, 208.5, "✓ 64² Skips", size=11.0, cls="t-lbl", anchor="middle", fill=C["teal"]))
    s.append(text(ex + 74, 290, "Exact Identity @ λ=0", size=11.0, cls="t-small", anchor="middle"))

    # Right summary inside E-Core
    s.append(line(748, 202, 748, 292, stroke=C["grid"], sw=1.0))
    s.append(text(764, 222, "DINO-C: 0.72 – 0.92", size=12.4, cls="t-mono", fill=C["teal"]))
    s.append(text(764, 244, "λ=.75: 45.3% Top-1 (> StyTr²)", size=11.8, cls="t-body"))
    s.append(text(764, 265, "Same150: 98.0 – 98.7%", size=11.8, cls="t-body"))
    s.append(text(764, 288, "4090: 33.1/s | 3060: 16.4/s", size=11.6, cls="t-mono", fill=C["ink"]))

    # --- HANDOFF ARROW E -> A3 ---
    s.append(path("M 642 302 L 642 350", stroke=C["amber"], sw=2.4, marker="arr-amber", halo=True))
    s.append(rect(658, 312, 292, 24, fill=C["amber_soft"], stroke=C["amber"], sw=1.0, rx=5))
    s.append(text(804, 328.5, "Draft z_E → Discrete Handoff (RMSE 0.194)", size=11.0, cls="t-mono", anchor="middle", fill=C["amber"]))

    # --- BOTTOM CARD: ANALYTIC A3 -> P-CORE ---
    s.append(rect(568, 346, 442, 230, fill="#FFFFFF", stroke=C["indigo"], sw=1.5, rx=8, extra='filter="url(#soft-shadow)"'))
    s.append(text(582, 367, "DEEP REDRAW PATH (s ∈ [0.60, 1.50]) · BREAK SOURCE-LOCK", size=11.4, cls="t-sec", fill=C["indigo"]))
    s.append(line(580, 376, 998, 376, stroke=C["indigo_soft"], sw=1.1))

    # Left Sub-Box: Analytic A3
    s.append(rect(580, 388, 152, 174, fill=C["tint_amber"], stroke=C["amber"], sw=1.3, rx=7))
    s.append(text(656, 411, "Analytic A3", size=13.5, cls="t-lbl", anchor="middle", fill=C["amber"]))
    s.append(text(656, 429, "0 Params · 0.21ms", size=11.0, cls="t-mono", anchor="middle", fill=C["ink2"]))

    s.append(rect(590, 440, 132, 34, fill="#FFFFFF", stroke=C["amber"], sw=0.9, rx=4))
    s.append(text(656, 461, "P_Y Luma Low", size=11.5, cls="t-mono", anchor="middle", fill=C["ink"]))

    s.append(rect(590, 482, 132, 34, fill="#FFFFFF", stroke=C["amber"], sw=0.9, rx=4))
    s.append(text(656, 503, "P_C Chroma Fit", size=11.5, cls="t-mono", anchor="middle", fill=C["ink"]))

    s.append(text(656, 536, "Lock Breakout:", size=11.0, cls="t-lbl", anchor="middle", fill=C["ink2"]))
    s.append(text(656, 554, "10.2% → 69.0%", size=12.4, cls="t-mono", anchor="middle", fill=C["amber"]))

    # Arrow A3 -> P-Core
    s.append(line(732, 474, 756, 474, stroke=C["indigo"], sw=2.2, marker="arr-indigo"))

    # Right Sub-Box: P-Core Bottleneck-Only U-Net
    s.append(rect(758, 388, 240, 174, fill=C["paper"], stroke=C["indigo"], sw=1.5, rx=7))
    s.append(text(878, 410, "P-Core (44.54M)", size=13.5, cls="t-lbl", anchor="middle", fill=C["indigo"]))
    s.append(text(878, 427, "28 P + 1 E = 29 Flow Evals", size=11.0, cls="t-mono", anchor="middle", fill=C["ink2"]))

    # Bottleneck U-Net Visual
    px = 772
    s.append(rect(px, 456, 30, 46, fill=C["indigo_soft"], stroke=C["indigo"], sw=1.2, rx=3))
    s.append(text(px + 15, 483, "64²", size=10.8, cls="t-mono", anchor="middle", fill=C["indigo"]))

    s.append(rect(px + 38, 459, 136, 42, fill=C["indigo"], stroke=C["indigo"], sw=1.2, rx=5))
    s.append(text(px + 106, 477, "16² Bottleneck", size=12.0, cls="t-lbl", anchor="middle", fill="#FFFFFF"))
    s.append(text(px + 106, 494, "Y₁₆ + γQ₃₂ + u_k*", size=10.8, cls="t-mono", anchor="middle", fill="#99F6E4"))

    s.append(rect(px + 182, 456, 30, 46, fill=C["indigo_soft"], stroke=C["indigo"], sw=1.2, rx=3))
    s.append(text(px + 197, 483, "64²", size=10.8, cls="t-mono", anchor="middle", fill=C["indigo"]))

    # Severed Skips indicator
    s.append(line(px + 28, 449, px + 184, 449, stroke=C["crimson"], sw=1.4, dash="3,3"))
    s.append(rect(px + 34, 437, 144, 20, fill=C["crimson_soft"], stroke=C["crimson"], sw=0.9, rx=4))
    s.append(text(px + 106, 451, "✕ 64² / 32² Skips Cut", size=11.0, cls="t-lbl", anchor="middle", fill=C["crimson"]))

    # P-Core Bottom Readout
    s.append(text(878, 524, "4-Branch Decoupled CFG", size=11.2, cls="t-body", anchor="middle"))
    s.append(text(878, 542, "s=1.0: 69.7% · s=1.5: 91.2%", size=11.5, cls="t-mono", anchor="middle", fill=C["indigo"]))
    s.append(text(878, 557, "4090: 14.3/s | 3060: 6.2/s", size=10.8, cls="t-mono", anchor="middle", fill=C["ink2"]))

    # =========================================================================
    # COL 4: FILTER III · S10B DECODER & DUAL REAL OUTPUTS  [x=1044..1256]
    # =========================================================================
    s.append(stage_shell(1044, 96, 212, 492, C["tint_rose"], C["crimson"], "FILTER III · DECODE", "Pruned S10B & Outputs"))

    # Compact S10B Pruning Card (precise -78.5% Params label)
    s.append(rect(1058, 162, 184, 152, fill="#FFFFFF", stroke=C["crimson"], sw=1.4, rx=7, extra='filter="url(#soft-shadow)"'))
    s.append(text(1150, 184, "S10B (10.66M)", size=13.4, cls="t-lbl", anchor="middle", fill=C["crimson"]))
    s.append(text(1150, 201, "−78.5% Params · 3.43×", size=10.9, cls="t-mono", anchor="middle", fill=C["ink"]))

    # 4 Proportional Pruning Bars
    bx0, by0 = 1076, 272
    for i, (res, fh, kh) in enumerate([("64²", 56, 27), ("128²", 56, 22), ("256²", 42, 16), ("512²", 28, 11)]):
        bx = bx0 + i * 38
        s.append(rect(bx, by0 - fh, 26, fh, fill="#F1F5F9", stroke="#94A3B8", sw=0.9, rx=2, dash="2.5,2"))
        s.append(rect(bx, by0 - kh, 26, kh, fill=C["crimson"], stroke="none", rx=2, extra='fill-opacity="0.85"'))
        s.append(text(bx + 13, by0 + 14, res, size=10.2, cls="t-mono", anchor="middle", fill=C["ink2"]))
    s.append(text(1150, 304, "+7.3 to +12.2pp Top-1", size=11.4, cls="t-mono", anchor="middle", fill=C["crimson"]))

    # Dual Real Output Thumbnails (Stacked Cleanly)
    s.append(text(1150, 338, "E-Only Output (λ=.75)", size=11.6, cls="t-lbl", anchor="middle", fill=C["teal"]))
    s.append(framed_thumb(1106, 345, 88, uri_e, border_col=C["teal"], sw=1.7))
    s.append(text(1150, 449, "C 0.720 · 45.3% Top-1", size=11.0, cls="t-mono", anchor="middle", fill=C["teal"]))

    s.append(text(1150, 472, "E→A3→P Output (s=1.0)", size=11.6, cls="t-lbl", anchor="middle", fill=C["indigo"]))
    s.append(framed_thumb(1106, 479, 88, uri_p, border_col=C["indigo"], sw=1.7))
    s.append(text(1150, 581, "69.7% (91.2% @ s=1.5)", size=11.0, cls="t-mono", anchor="middle", fill=C["indigo"]))

    # =========================================================================
    # CRISP INTER-STAGE WIRING (HALOED, ZERO OVERLAPS)
    # =========================================================================
    s.append(path("M 163 227 L 241 227", stroke=C["teal"], sw=1.9, marker="arr-teal", halo=True))
    s.append(path("M 159 514 L 230 514", stroke=C["amber"], sw=1.9, marker="arr-amber", halo=True))
    s.append(path("M 170 344 L 208 344 L 208 78 L 543 78 L 543 196 L 566 196", stroke=C["slate"], sw=1.9, marker="arr-slate", halo=True))
    s.append(rect(288, 66, 178, 22, fill="#FFFFFF", stroke=C["slate"], sw=1.0, rx=4))
    s.append(text(377, 81, "Latent z_s (4×64²)", size=11.5, cls="t-mono", anchor="middle", fill=C["slate"]))
    s.append(path("M 518 242 L 566 242", stroke=C["teal"], sw=2.0, marker="arr-teal", halo=True))
    s.append(path("M 518 512 L 578 512", stroke=C["amber"], sw=2.0, marker="arr-amber", halo=True))
    s.append(path("M 518 372 L 543 372 L 543 597 L 878 597 L 878 564", stroke=C["indigo"], sw=1.6, dash="4,3", marker="arr-indigo", halo=True))
    s.append(rect(632, 586, 206, 21, fill="#FFFFFF", stroke=C["indigo"], sw=0.9, rx=4))
    s.append(text(735, 600.5, "16² Bottleneck: (Y₁₆, γQ₃₂)", size=11.2, cls="t-mono", anchor="middle", fill=C["indigo"]))
    s.append(path("M 1010 226 L 1056 226", stroke=C["teal"], sw=2.2, marker="arr-teal", halo=True))
    s.append(path("M 1010 474 L 1034 474 L 1034 256 L 1056 256", stroke=C["indigo"], sw=2.2, marker="arr-indigo", halo=True))

    # =========================================================================
    # COMPACT BOTTOM LEDGER BAR
    # =========================================================================
    s.append(rect(24, 616, 756, 32, fill=C["tint_slate"], stroke=C["line"], sw=1.0, rx=5))
    s.append(text(40, 636, "Budget: A0 34.2M + CNX 12.4M + E 11.1M + P 44.5M + S10B 10.7M = 66.3M Gen+Dec (112.8M Full)", size=10.8, cls="t-mono", fill=C["ink"]))

    s.append(rect(794, 616, 462, 32, fill="#FFFFFF", stroke=C["indigo_mid"], sw=1.0, rx=5, dash="4,3"))
    s.append(text(810, 636, "Open-Ref CLEAVE-One: StyleMLP + Ref-A3 · Core-5 Unseen (54.8% Top-1)", size=11.5, cls="t-lbl", fill=C["indigo"]))

    s.append("</svg>\n")
    out_path = os.path.join(OUT_DIR, "fig2_cleave_architecture_en.svg")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("".join(s))
    print("Wrote", out_path)


# =============================================================================
# FIGURE 3: LARGE-TYPE 4-PANEL CONTROLLED MECHANISTIC EVIDENCE (ENGLISH)
# =============================================================================
def build_fig3_mechanistic():
    W, H = 1280, 700
    s = [svg_header(W, H, "Four Groups of Controlled Mechanistic Evidence — Cross600 Paired Bootstrap")]

    s.append(text(24, 30, "Four Groups of Controlled Mechanistic Evidence (Cross600, 150-Source Bootstrap)", size=19.0, cls="t-title"))
    s.append(text(24, 51, "Causal controls substantiate: (a) 2nd-order Gram suppression, (b) Draft+A3 breakout, (c) Dual-Core vs. Unified58M, (d) S10B vs. enc20 asymmetry", size=12.4, cls="t-sub"))
    s.append(line(24, 62, W - 24, 62, stroke=C["line"], sw=1.0))

    cards = [
        (24,  78, 608, 296, "(a) Filter I · Stiefel Q₃₂ Neutralizes 2nd-Order Gram", C["teal"]),
        (648, 78, 608, 296, "(b) Filter II · E-Draft + A3 Break Source-Lock (44M P)", C["amber"]),
        (24,  390, 608, 294, "(c) Specialization · Dual-Core E+P vs. Unified58M", C["indigo"]),
        (648, 390, 608, 294, "(d) Filter III · Pruned S10B vs. Pruned enc20 Asymmetry", C["crimson"]),
    ]
    for x, y, w, h, title, col in cards:
        s.append(rect(x, y, w, h, fill="#FFFFFF", stroke=C["line"], sw=1.1, rx=8))
        s.append(f'  <path d="M {x+8} {y} L {x+w-8} {y}" stroke="{col}" stroke-width="3.4" stroke-linecap="round"/>\n')
        s.append(text(x + 16, y + 27, title, size=14.0, cls="t-lbl", fill=C["ink"]))
        s.append(line(x + 14, y + 38, x + w - 14, y + 38, stroke=C["grid"], sw=0.9))

    # --- Panel (a): Gram Probe + Dual-Seed Gain ---
    ax0, ay0, ah = 54, 144, 174
    s.append(text(ax0 + 128, ay0 - 8, "5-Way Gram Probe ↓ (Chance = 20%)", size=11.6, cls="t-lbl", anchor="middle", fill=C["ink2"]))
    s.append(line(ax0, ay0, ax0, ay0 + ah, stroke=C["axis"], sw=1.3))
    s.append(line(ax0, ay0 + ah, ax0 + 260, ay0 + ah, stroke=C["axis"], sw=1.3))
    bars_a1 = [("Raw", 91.3, "#94A3B8"), ("PCA", 95.0, C["amber"]), ("Whiten", 95.7, C["crimson"]), ("Stiefel", 20.7, C["teal"])]
    chance_y = ay0 + ah - 20.0 / 108.0 * ah
    s.append(line(ax0, chance_y, ax0 + 260, chance_y, stroke=C["teal"], sw=1.2, dash="4,3"))
    for i, (lbl, val, col) in enumerate(bars_a1):
        bx = ax0 + 14 + i * 62
        bh = val / 108.0 * ah
        by = ay0 + ah - bh
        s.append(rect(bx, by, 42, bh, fill=col, stroke="none", rx=3))
        s.append(text(bx + 21, by - 6, f"{val:.1f}%", size=11.2, cls="t-mono", anchor="middle", fill=col if val < 50 else C["ink"]))
        s.append(text(bx + 21, ay0 + ah + 19, lbl, size=11.4, cls="t-lbl", anchor="middle", fill=C["ink2"]))

    bx0 = 352
    s.append(text(bx0 + 130, ay0 - 8, "Dual-Seed P3/P4 (s=1.00 Top-1 ↑)", size=11.6, cls="t-lbl", anchor="middle", fill=C["ink2"]))
    s.append(line(bx0, ay0, bx0, ay0 + ah, stroke=C["axis"], sw=1.3))
    s.append(line(bx0, ay0 + ah, bx0 + 260, ay0 + ah, stroke=C["axis"], sw=1.3))
    groups = [("Seed 1", 64.2, 69.0, "+4.8pp"), ("Seed 2", 63.2, 69.8, "+6.7pp")]
    for gi, (glbl, wv, sv, delta) in enumerate(groups):
        gx = bx0 + 20 + gi * 124
        for off, val, col in [(0, wv, "#94A3B8"), (48, sv, C["teal"])]:
            bh = (val - 50.0) / 29.0 * ah
            by = ay0 + ah - bh
            s.append(rect(gx + off, by, 40, bh, fill=col, stroke="none", rx=3))
            s.append(text(gx + off + 20, by - 6, f"{val:.1f}", size=11.0, cls="t-mono", anchor="middle", fill=C["ink"]))
        s.append(text(gx + 44, ay0 + ah + 19, glbl, size=11.4, cls="t-lbl", anchor="middle"))
        s.append(rect(gx + 8, ay0 + 6, 72, 22, fill=C["tint_teal"], stroke=C["teal"], sw=1.0, rx=4))
        s.append(text(gx + 44, ay0 + 21, delta, size=11.2, cls="t-mono", anchor="middle", fill=C["teal"]))
    s.append(text(328, 360, "Gray = Whiten-32 · Teal = Stiefel Q₃₂ (95% CI > 0 both seeds; 76.3% layout kept)", size=11.0, cls="t-small", anchor="middle", fill=C["teal"]))

    # --- Panel (b): Draft + A3 Breakout ---
    b_rows = [
        ("A0: Source Latent",       10.2, "#94A3B8", "Locked"),
        ("A1: Chroma Match",        17.2, "#64748B", "+7.0pp"),
        ("A2: E-Core Draft",        66.2, C["teal"], "+49.0pp"),
        ("A3: E-Core + A3",         69.0, C["amber"],"+.009 S"),
        ("A4: Wrong E / True P",    53.0, C["indigo_mid"], "−16.0pp"),
        ("A5: True E / Wrong P",     3.7, C["crimson"],    "−65.3pp"),
    ]
    px0, py0, bw_max = 842, 134, 290
    for idx, (lbl, val, col, note) in enumerate(b_rows):
        ry = py0 + idx * 36
        s.append(text(px0 - 12, ry + 18, lbl, size=11.8, cls="t-lbl", anchor="end", fill=C["ink"]))
        s.append(rect(px0, ry + 2, bw_max, 23, fill=C["tint_slate"], stroke="none", rx=4))
        bw = max(8.0, val / 75.0 * bw_max)
        s.append(rect(px0, ry + 2, bw, 23, fill=col, stroke="none", rx=4))
        vx = px0 + bw - 8 if bw > 64 else px0 + bw + 8
        va = "end" if bw > 64 else "start"
        vc = "#FFFFFF" if bw > 64 else C["ink"]
        s.append(text(vx, ry + 18, f"{val:.1f}%", size=11.5, cls="t-mono", anchor=va, fill=vc))
        s.append(text(px0 + bw_max + 10, ry + 18, note, size=11.2, cls="t-mono", fill=C["ink2"]))
    s.append(text(952, 360, "Identical 44.54M P weights & noise schedule (s = 1.00); A3 = 0 params / 0.21 ms", size=11.0, cls="t-small", anchor="middle", fill=C["amber"]))

    # --- Panel (c): Dual-Core vs Unified58M + Paradox ---
    cx0, cy0, ch = 54, 456, 162
    s.append(text(cx0 + 160, cy0 - 8, "Iso-Budget Top-1 ↑ (22M vs. 58M vs. E+P)", size=11.5, cls="t-lbl", anchor="middle", fill=C["ink2"]))
    s.append(line(cx0, cy0, cx0, cy0 + ch, stroke=C["axis"], sw=1.3))
    s.append(line(cx0, cy0 + ch, cx0 + 324, cy0 + ch, stroke=C["axis"], sw=1.3))
    c_groups = [
        ("Matched C=.50", [(68.2, "#94A3B8"), (55.6, C["crimson"]), (76.5, C["indigo"])]),
        ("Extreme s=1.5", [(76.0, "#94A3B8"), (74.7, C["crimson"]), (91.2, C["indigo"])]),
    ]
    for gi, (gtitle, bars) in enumerate(c_groups):
        gx = cx0 + 16 + gi * 160
        for bi, (val, col) in enumerate(bars):
            bx = gx + bi * 44
            bh = (val - 35.0) / 64.0 * ch
            by = cy0 + ch - bh
            s.append(rect(bx, by, 36, bh, fill=col, stroke="none", rx=3))
            s.append(text(bx + 18, by - 5, f"{val:.1f}", size=10.8, cls="t-mono", anchor="middle", fill=C["ink"]))
        s.append(text(gx + 62, cy0 + ch + 19, gtitle, size=11.4, cls="t-lbl", anchor="middle"))

    for i, (col, lbl) in enumerate([("#94A3B8", "22M P"), (C["crimson"], "Unified58M"), (C["indigo"], "E+P 55.7M")]):
        lx = 54 + i * 112
        s.append(rect(lx, 654, 12, 12, fill=col, stroke="none", rx=2))
        s.append(text(lx + 16, 664.5, lbl, size=11.2, cls="t-lbl", fill=C["ink2"]))

    # Right summary boxes in Panel (c)
    s.append(rect(396, 448, 222, 102, fill=C["tint_rose"], stroke=C["crimson"], sw=1.1, rx=6))
    s.append(text(408, 470, "260× Self-Paired Paradox", size=12.0, cls="t-lbl", fill=C["crimson"]))
    s.append(text(408, 492, "τ₀=0 gen: 20.0% → 49.3% ↑", size=11.4, cls="t-mono", fill=C["teal"]))
    s.append(text(408, 513, "τ₀=.7 edit: 10.7% → 6.7% ↓", size=11.4, cls="t-mono", fill=C["crimson"]))
    s.append(text(408, 535, "59% locked onto source", size=11.2, cls="t-small", fill=C["ink2"]))

    s.append(rect(396, 560, 222, 108, fill=C["tint_indigo"], stroke=C["indigo"], sw=1.1, rx=6))
    s.append(text(408, 582, "R3 B3 2×2 Factorial (s=1.0)", size=12.0, cls="t-lbl", fill=C["indigo"]))
    s.append(text(408, 604, "Raw 22→44M: −2.16pp", size=11.3, cls="t-mono", fill=C["crimson"]))
    s.append(text(408, 624, "E+A3 22→44M: +2.67pp", size=11.3, cls="t-mono", fill=C["teal"]))
    s.append(text(408, 646, "Interact: +4.83pp CI>0", size=11.6, cls="t-mono", fill=C["indigo"]))

    # --- Panel (d): S10B Pruned Decoder vs enc20 ---
    dx0, dy0, dh = 676, 456, 162
    s.append(text(dx0 + 174, dy0 - 8, "P9b Fixed-Latent Decoder Sweep (Top-1 ↑)", size=11.5, cls="t-lbl", anchor="middle", fill=C["ink2"]))
    s.append(line(dx0, dy0, dx0, dy0 + dh, stroke=C["axis"], sw=1.3))
    s.append(line(dx0, dy0 + dh, dx0 + 356, dy0 + dh, stroke=C["axis"], sw=1.3))
    d_groups = [
        ("l=.90",  48.2, 50.7, 57.3),
        ("s=.85",  50.5, 53.7, 57.8),
        ("s=1.0",  58.0, 63.5, 70.2),
        ("s=1.5",  82.8, 80.3, 91.2),
    ]
    for gi, (glbl, v0, v1, v2) in enumerate(d_groups):
        gx = dx0 + 10 + gi * 86
        for bi, (val, col) in enumerate([(v0, "#94A3B8"), (v1, C["amber_mid"]), (v2, C["crimson"])]):
            bx = gx + bi * 24
            bh = (val - 35.0) / 64.0 * dh
            by = dy0 + dh - bh
            s.append(rect(bx, by, 21, bh, fill=col, stroke="none", rx=2.5))
            if bi == 2:
                s.append(text(bx + 10.5, by - 5, f"{val:.1f}", size=10.8, cls="t-mono", anchor="middle", fill=C["crimson"]))
        s.append(text(gx + 34, dy0 + dh + 19, glbl, size=11.2, cls="t-mono", anchor="middle"))

    for i, (col, lbl) in enumerate([("#94A3B8", "SD-VAE 49.5M"), (C["amber_mid"], "WikiArt-FT"), (C["crimson"], "S10B 10.7M")]):
        lx = 676 + i * 124
        s.append(rect(lx, 654, 12, 12, fill=col, stroke="none", rx=2))
        s.append(text(lx + 16, 664.5, lbl, size=11.2, cls="t-lbl", fill=C["ink2"]))

    # Right Asymmetry Proof Box
    s.append(rect(1046, 448, 196, 220, fill=C["tint_slate"], stroke=C["line"], sw=1.1, rx=6))
    s.append(text(1144, 472, "Stage Asymmetry", size=12.6, cls="t-lbl", anchor="middle", fill=C["ink"]))
    s.append(line(1060, 484, 1228, 484, stroke=C["grid"], sw=1.0))
    s.append(text(1058, 507, "✓ Prune Decoder (S10B)", size=11.4, cls="t-lbl", fill=C["teal"]))
    s.append(text(1058, 527, "−78.5% params (10.7M)", size=11.0, cls="t-mono"))
    s.append(text(1058, 546, "+7.3 to +12.2pp Top-1", size=11.0, cls="t-mono", fill=C["teal"]))
    s.append(text(1058, 565, "3.43× decode speedup", size=11.0, cls="t-mono"))
    s.append(line(1060, 581, 1228, 581, stroke=C["grid"], sw=1.0))
    s.append(text(1058, 604, "✗ Prune Encoder (enc20)", size=11.4, cls="t-lbl", fill=C["crimson"]))
    s.append(text(1058, 624, "ΔC −0.006 to −0.009", size=11.0, cls="t-mono", fill=C["crimson"]))
    s.append(text(1058, 644, "4/6 test750 gates FAIL", size=11.2, cls="t-lbl", fill=C["crimson"]))

    s.append("</svg>\n")
    out_path = os.path.join(OUT_DIR, "fig3_mechanistic_evidence_en.svg")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("".join(s))
    print("Wrote", out_path)


# =============================================================================
# FIGURE 4: LARGE-TYPE F1 ARTIST-HOLDOUT-750 & RTX 3060 EFFICIENCY (ENGLISH)
# =============================================================================
def build_fig4_f1_and_deploy():
    W, H = 1280, 550
    s = [svg_header(W, H, "F1 Unseen Artist-Holdout-750 Generalization & RTX 3060 12GB Deployment Profile")]

    s.append(text(24, 30, "Unseen-Artist Generalization (Artist-Holdout-750) & RTX 3060 12GB Deployment", size=19.0, cls="t-title"))
    s.append(text(24, 51, "(a) 38 zero-overlap unseen source artists / 29 non-Core-5 movements (n=750, 15 arms); (b) RTX 3060 CUDA-event profile & warm throughput", size=12.4, cls="t-sub"))
    s.append(line(24, 62, W - 24, 62, stroke=C["line"], sw=1.0))

    # --- Panel (a): F1 Artist-Holdout-750 ---
    x0, y0, pw, ph = 78, 102, 534, 356
    xmin, xmax, ymin, ymax = 0.36, 0.90, 38.0, 100.0
    def sx(v): return x0 + (v - xmin) / (xmax - xmin) * pw
    def sy(v): return y0 + ph - (v - ymin) / (ymax - ymin) * ph

    s.append(text(x0, y0 - 15, "(a) F1 Artist-Holdout-750: DINO-C vs. Top-1 (n = 750)", size=14.2, cls="t-lbl", fill=C["ink"]))
    s.append(rect(x0, y0, pw, ph, fill="#FFFFFF", stroke="none", rx=0))
    for xt in [0.40, 0.50, 0.60, 0.70, 0.80, 0.88]:
        gx = sx(xt)
        s.append(line(gx, y0, gx, y0 + ph, stroke=C["grid"], sw=0.8))
        s.append(line(gx, y0 + ph, gx, y0 + ph + 5, stroke=C["axis"], sw=1.3))
        s.append(text(gx, y0 + ph + 21, f"{xt:.2f}", size=11.5, cls="t-mono", anchor="middle", fill=C["ink2"]))
    for yt in [40, 50, 60, 70, 80, 90, 100]:
        gy = sy(yt)
        s.append(line(x0, gy, x0 + pw, gy, stroke=C["grid"], sw=0.8))
        s.append(line(x0 - 5, gy, x0, gy, stroke=C["axis"], sw=1.3))
        s.append(text(x0 - 9, gy + 4, f"{yt}%", size=11.5, cls="t-mono", anchor="end", fill=C["ink2"]))

    s.append(line(x0, y0, x0, y0 + ph, stroke=C["axis"], sw=1.5))
    s.append(line(x0, y0 + ph, x0 + pw, y0 + ph, stroke=C["axis"], sw=1.5))
    s.append(line(x0, y0, x0 + pw, y0, stroke=C["line"], sw=0.8))
    s.append(line(x0 + pw, y0, x0 + pw, y0 + ph, stroke=C["line"], sw=0.8))

    s.append(text(x0 + pw / 2, y0 + ph + 43, "DINO-C Content Preservation ↑ (38 Unseen Source Artists)", size=12.6, cls="t-lbl", anchor="middle", fill=C["ink"]))
    s.append(f'  <text x="{x0 - 52}" y="{y0 + ph/2}" font-size="12.6" class="t-lbl" fill="{C["ink"]}" text-anchor="middle" transform="rotate(-90 {x0-52} {y0+ph/2})">CSD Target Top-1 (%) ↑</text>\n')

    f1_p = [("s=.60", 0.8210, 54.13), ("s=.85", 0.7071, 63.07), ("s=1.0", 0.5975, 72.13), ("s=1.5", 0.3987, 93.87)]
    f1_e = [("E .50", 0.8640, 47.20), ("E .75", 0.7945, 54.93), ("E 1.0", 0.6304, 73.07)]
    f1_one = [("τ=.65", 0.7254, 42.27), ("τ=.50", 0.5181, 56.93), ("τ=.35", 0.3976, 66.00)]
    f1_ext = [
        ("StyTr²",       0.7657, 50.93, C["slate"],   (-10, 14, "end")),
        ("AesPA",        0.5967, 43.47, C["slate"],   (10, 4, "start")),
        ("StyleGallery", 0.6994, 53.47, C["crimson"], (-10, 4, "end")),
    ]

    sgx = sx(0.6994)
    s.append(line(sgx, y0, sgx, y0 + ph, stroke=C["crimson"], sw=1.2, dash="4,3"))
    s.append(rect(x0 + 216, y0 + 10, 308, 72, fill=C["tint_indigo"], stroke=C["indigo"], sw=1.1, rx=6))
    s.append(text(x0 + 228, y0 + 30, "Paired CI vs. StyleGallery (@ C=0.699):", size=11.6, cls="t-lbl", fill=C["indigo"]))
    s.append(text(x0 + 228, y0 + 50, "Top-1: +10.24pp [+6.81, +13.44]", size=11.4, cls="t-mono", fill=C["ink"]))
    s.append(text(x0 + 228, y0 + 70, "DINO-S: +0.0023 (tied) · LPIPS −.018", size=11.2, cls="t-mono", fill=C["teal"]))

    # CLEAVE-One
    pts_one = " ".join(f"{sx(c):.1f},{sy(t):.1f}" for _, c, t in f1_one)
    s.append(f'  <polyline points="{pts_one}" fill="none" stroke="{C["amber_mid"]}" stroke-width="2.2" stroke-dasharray="5,3.5"/>\n')
    one_off = {"τ=.65": (-9, 14, "end"), "τ=.50": (9, 13, "start"), "τ=.35": (9, -6, "start")}
    for lbl, c, t in f1_one:
        cx, cy = sx(c), sy(t)
        s.append(f'  <rect x="{cx-4.2:.1f}" y="{cy-4.2:.1f}" width="8.4" height="8.4" fill="#FFFFFF" stroke="{C["amber_mid"]}" stroke-width="2.0" transform="rotate(45 {cx:.1f} {cy:.1f})"/>\n')
        dx, dy, anc = one_off[lbl]
        s.append(text(cx + dx, cy + dy, lbl, size=11.0, cls="t-mono", anchor=anc, fill=C["amber"], halo=True))

    # CLEAVE E-Core
    pts_e = " ".join(f"{sx(c):.1f},{sy(t):.1f}" for _, c, t in f1_e)
    s.append(f'  <polyline points="{pts_e}" fill="none" stroke="{C["teal"]}" stroke-width="2.8"/>\n')
    e_off = {"E .50": (-9, 16, "end"), "E .75": (-9, -10, "end"), "E 1.0": (10, -8, "start")}
    for lbl, c, t in f1_e:
        cx, cy = sx(c), sy(t)
        s.append(f'  <rect x="{cx-4.5:.1f}" y="{cy-4.5:.1f}" width="9.0" height="9.0" fill="{C["teal"]}" stroke="#FFFFFF" stroke-width="1.5" transform="rotate(45 {cx:.1f} {cy:.1f})"/>\n')
        dx, dy, anc = e_off[lbl]
        s.append(text(cx + dx, cy + dy, lbl, size=11.2, cls="t-mono", anchor=anc, fill=C["teal"], halo=True))

    # CLEAVE E->P
    pts_p = " ".join(f"{sx(c):.1f},{sy(t):.1f}" for _, c, t in f1_p)
    s.append(f'  <polyline points="{pts_p}" fill="none" stroke="{C["indigo"]}" stroke-width="3.2"/>\n')
    p_off = {"s=.60": (9, -8, "start"), "s=.85": (10, -8, "start"), "s=1.0": (-10, 14, "end"), "s=1.5": (10, 5, "start")}
    for lbl, c, t in f1_p:
        cx, cy = sx(c), sy(t)
        s.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.8" fill="{C["indigo"]}" stroke="#FFFFFF" stroke-width="1.6"/>\n')
        dx, dy, anc = p_off[lbl]
        s.append(text(cx + dx, cy + dy, lbl, size=11.4, cls="t-mono", anchor=anc, fill=C["indigo"], halo=True))

    # External F1 points
    for name, c, t, col, (dx, dy, anc) in f1_ext:
        cx, cy = sx(c), sy(t)
        if name == "StyleGallery":
            s.append(f'  <polygon points="{star_pts(cx, cy, 8.8, 3.8)}" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>\n')
        else:
            s.append(f'  <rect x="{cx-4.6:.1f}" y="{cy-4.6:.1f}" width="9.2" height="9.2" fill="#FFFFFF" stroke="{col}" stroke-width="1.9" rx="1"/>\n')
        s.append(text(cx + dx, cy + dy, f"{name} ({t:.1f}%)", size=11.4, cls="t-lbl", anchor=anc, fill=col, halo=True))

    # --- Panel (b): RTX 3060 12GB CUDA-Event Breakdown & Throughput ---
    bx = 648
    s.append(text(bx, y0 - 15, "(b) RTX 3060 12GB CUDA-Event Profile & Warm Throughput", size=14.2, cls="t-lbl", fill=C["ink"]))
    s.append(rect(bx, y0, 608, 356, fill="#FFFFFF", stroke=C["line"], sw=1.1, rx=8))

    bar_x, bar_w = bx + 18, 572
    s.append(text(bar_x, y0 + 26, "Non-Nested CUDA-Event Breakdown (RGB→RGB, B = 1)", size=12.2, cls="t-lbl", fill=C["ink"]))

    # Bar 1: E-Only
    s.append(text(bar_x, y0 + 51, "Standalone E-Only (115.2 ms)", size=11.6, cls="t-lbl", fill=C["teal"]))
    e_segs = [("A0 Enc 64.3%", 64.29, C["slate"]), ("S10B 27.2%", 27.15, C["crimson"]), ("E", 4.74, C["teal"]), ("IO", 3.82, "#CBD5E1")]
    cx_cur = bar_x
    for lbl, pct, col in e_segs:
        sw = pct / 100.0 * bar_w
        s.append(rect(cx_cur, y0 + 57, sw - 2, 28, fill=col, stroke="none", rx=3))
        if sw > 90:
            s.append(text(cx_cur + sw / 2, y0 + 75.5, lbl, size=11.4, cls="t-mono", anchor="middle", fill="#FFFFFF"))
        cx_cur += sw
    s.append(text(bar_x + bar_w, y0 + 101, "E-Core: 5.4 ms (4.7%) · CNX+Stiefel: 2.9 ms (2.5%)", size=11.0, cls="t-small", anchor="end"))

    # Bar 2: E->A3->P
    s.append(text(bar_x, y0 + 124, "Deep Redraw E→A3→P (230.1 ms · 29 Evals)", size=11.6, cls="t-lbl", fill=C["indigo"]))
    p_segs = [("P-Core 28 Evals: 50.1%", 50.11, C["indigo"]), ("A0 Enc 32.3%", 32.26, C["slate"]), ("S10B", 13.55, C["crimson"]), ("E+A3", 4.08, C["teal"])]
    cx_cur = bar_x
    for lbl, pct, col in p_segs:
        sw = pct / 100.0 * bar_w
        s.append(rect(cx_cur, y0 + 130, sw - 2, 28, fill=col, stroke="none", rx=3))
        if sw > 66:
            s.append(text(cx_cur + sw / 2, y0 + 148.5, lbl, size=11.2, cls="t-mono", anchor="middle", fill="#FFFFFF"))
        cx_cur += sw
    s.append(text(bar_x + bar_w, y0 + 174, "E-Draft: 5.2 ms · Analytic A3: 0.21 ms (0.09%) · S10B: 31.1 ms", size=11.0, cls="t-small", anchor="end"))

    s.append(line(bar_x, y0 + 188, bar_x + bar_w, y0 + 188, stroke=C["grid"], sw=1.0))
    s.append(text(bar_x, y0 + 210, "Accepted Warm Throughput (6/6 test750 Quality Gates PASS)", size=12.0, cls="t-lbl", fill=C["ink"]))

    t_rows = [
        ("4090 E-Only (B16)",       33.10, C["teal"],       "30.2 ms"),
        ("3060 A0-TRT E (B4)",      16.35, C["teal_mid"],   "61.2 ms · PASS"),
        ("4090 E→A3→P (B16)",       14.30, C["indigo"],     "69.8 ms"),
        ("3060 PyTorch E (B2)",     12.31, "#3B82F6",       "81.2 ms · PASS"),
        ("3060 A0-TRT E→P (B4)",     6.22, C["indigo_mid"], "160.9 ms · PASS"),
        ("StyleGallery (Diff.)",     0.03, C["crimson"],    "30,400 ms (470×)"),
    ]
    tx0, tw = bx + 190, 224
    for i, (lbl, fps, col, note) in enumerate(t_rows):
        ry = y0 + 220 + i * 22
        s.append(text(tx0 - 10, ry + 14, lbl, size=11.4, cls="t-lbl", anchor="end", fill=C["ink2"]))
        s.append(rect(tx0, ry + 2, tw, 15, fill=C["tint_slate"], stroke="none", rx=3))
        bw = max(5.0, fps / 35.0 * tw)
        s.append(rect(tx0, ry + 2, bw, 15, fill=col, stroke="none", rx=3))
        s.append(text(tx0 + bw + 7, ry + 14, f"{fps:.2f}/s", size=11.2, cls="t-mono", fill=col if fps > 1 else C["crimson"]))
        s.append(text(bar_x + bar_w, ry + 14, note, size=10.8, cls="t-small", anchor="end", fill=C["muted"]))

    # Bottom Footnote Bar (incl. 38-artist cluster CI)
    s.append(rect(24, 506, W - 48, 30, fill=C["tint_slate"], stroke=C["line"], sw=1.0, rx=5))
    s.append(text(W / 2, 525, "F1 Wrong-ID: P 11.3% (+60.8pp, 38-artist CI [+55.1,+66.7]) · One 11.6% (+45.3pp)  |  3060 Rejects: enc20 (4/6 fail), 1-branch CFG (−3.2 to −7.8pp)", size=11.2, cls="t-lbl", anchor="middle", fill=C["ink2"]))

    s.append("</svg>\n")
    out_path = os.path.join(OUT_DIR, "fig4_f1_and_deploy_en.svg")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("".join(s))
    print("Wrote", out_path)


if __name__ == "__main__":
    build_fig1_pareto_triptych()
    build_fig2_architecture()
    build_fig3_mechanistic()
    build_fig4_f1_and_deploy()
    print("All 4 large-type publication English SVG figures generated in", OUT_DIR)
