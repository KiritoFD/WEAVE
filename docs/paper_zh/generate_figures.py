#!/usr/bin/env python3
"""
Generate refined, publication-grade English vector figures (SVG) for CLEAVE (V35 Final + R3/F1).
Pure Python standard library — deterministic, zero external dependencies, exact verified ledger data.

Outputs (in docs/paper_zh/figures/):
  1. fig1_cleave_architecture_en.svg  -- Main System Architecture (English, IEEE/ICME publication grade)
  2. fig2_pareto_frontier_en.svg      -- Cross600 2-Panel Pareto Frontier (DINO-C vs DINO-S & CSD Top-1)
  3. fig3_mechanistic_evidence_en.svg -- 4-Panel Controlled Mechanistic Evidence (Filters I-III + Asymmetry)
  4. fig4_f1_and_deploy_en.svg        -- 2-Panel F1 Artist-Holdout-750 & RTX 3060/4090 Efficiency Breakdown
"""

import os
from html import escape

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT_DIR, exist_ok=True)

C = {
    "bg": "#FFFFFF",
    "paper": "#FAF9F6",
    "panel": "#F4F6F9",
    "ink": "#111827",
    "ink2": "#374151",
    "muted": "#6B7280",
    "line": "#D1D5DB",
    "grid": "#E5E7EB",
    "navy": "#1B365D",
    "navy_lt": "#EBF0F7",
    "navy_mid": "#3B6296",
    "teal": "#0F766E",
    "teal_lt": "#E6F4F1",
    "teal_mid": "#14B8A6",
    "amber": "#B45309",
    "amber_lt": "#FEF3E2",
    "crimson": "#9F1239",
    "crimson_lt": "#FCECEF",
    "plum": "#6D28D9",
    "plum_lt": "#F3EEFE",
    "slate": "#475569",
    "slate_lt": "#F1F5F9",
    "green": "#15803D",
    "green_lt": "#ECFDF3",
}

FONT_SANS = "'Inter', 'Helvetica Neue', 'Arial', sans-serif"
FONT_MONO = "'JetBrains Mono', 'SFMono-Regular', 'Consolas', monospace"

CLASS_DEFAULT_FILL = {
    "t-title": C["ink"],
    "t-sub": C["muted"],
    "t-sec": C["ink"],
    "t-lbl": C["ink"],
    "t-body": C["ink2"],
    "t-mono": C["ink"],
    "t-small": C["muted"],
}


def svg_header(w, h, title=""):
    # NOTE: Do NOT set `fill` in CSS classes so presentation `fill` attributes always win cleanly!
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <title>{escape(title)}</title>
  <defs>
    <style>
      .t-title {{ font-family: {FONT_SANS}; font-weight: 700; }}
      .t-sub {{ font-family: {FONT_SANS}; font-weight: 500; }}
      .t-sec {{ font-family: {FONT_SANS}; font-weight: 700; letter-spacing: 0.45px; }}
      .t-lbl {{ font-family: {FONT_SANS}; font-weight: 600; }}
      .t-body {{ font-family: {FONT_SANS}; font-weight: 400; }}
      .t-mono {{ font-family: {FONT_MONO}; font-weight: 600; }}
      .t-small {{ font-family: {FONT_SANS}; font-weight: 500; }}
    </style>
    <marker id="arr-navy" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{C["navy"]}"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{C["teal"]}"/>
    </marker>
    <marker id="arr-amber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{C["amber"]}"/>
    </marker>
    <marker id="arr-slate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{C["slate"]}"/>
    </marker>
    <marker id="arr-plum" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{C["plum"]}"/>
    </marker>
    <filter id="card-shadow" x="-3%" y="-3%" width="106%" height="110%">
      <feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#0F172A" flood-opacity="0.06"/>
    </filter>
  </defs>
  <rect x="0" y="0" width="{w}" height="{h}" fill="{C["bg"]}"/>
'''


def rect(x, y, w, h, fill="#FFFFFF", stroke="none", sw=1.2, rx=8, dash="", extra=""):
    d_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d_attr} {extra}/>\n'


def text(x, y, s, size=12, cls="t-body", anchor="start", fill=None, weight=None, style=""):
    col = fill if fill is not None else CLASS_DEFAULT_FILL.get(cls, C["ink"])
    w_attr = f' font-weight="{weight}"' if weight else ""
    st_attr = f' style="{style}"' if style else ""
    return f'  <text x="{x:.1f}" y="{y:.1f}" font-size="{size}" class="{cls}" text-anchor="{anchor}" fill="{col}"{w_attr}{st_attr}>{escape(str(s))}</text>\n'


def line(x1, y1, x2, y2, stroke=C["slate"], sw=1.6, dash="", marker=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="url(#{marker})"' if marker else ""
    return f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}"{d}{m}/>\n'


def path(d_str, stroke=C["slate"], sw=1.8, fill="none", dash="", marker=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="url(#{marker})"' if marker else ""
    return f'  <path d="{d_str}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"{d}{m}/>\n'


# =============================================================================
# FIGURE 1: MAIN ARCHITECTURE DIAGRAM (ENGLISH, PUBLICATION GRADE)
# =============================================================================
def build_fig1_architecture():
    W, H = 1480, 815
    s = [svg_header(W, H, "CLEAVE Final Architecture — Stage-Asymmetric Information Control")]

    # Header Banner
    s.append(text(32, 32, "CLEAVE: Stage-Asymmetric Information Control & Specialized Dual-Core Latent Transport", size=19, cls="t-title"))
    s.append(text(32, 52, "V35 Final Closed-Set Dual-Core Architecture (Zero-DINO Inference | 66.33M Gen+Dec | 112.84M Full Resident) & Open-Reference Extension", size=12.2, cls="t-sub"))
    s.append(line(32, 63, W - 32, 63, stroke=C["line"], sw=1.0))

    # Top Routing Bus Channel (y = 78) cleanly ABOVE the stage boxes (which start at y = 100)
    # Four Stage Column Zones
    zones = [
        (32,  100, 200, 574, C["slate_lt"], C["slate"], "STAGE 0 · ENCODING",  "High-Fidelity Retention"),
        (248, 100, 342, 574, C["teal_lt"],  C["teal"],  "STAGE 1 · FILTER I",  "2nd-Order Gram Quotient & Routing"),
        (608, 100, 606, 574, C["navy_lt"],  C["navy"],  "STAGE 2 · FILTER II", "Specialized Dual-Core Transport (E → A3 → P)"),
        (1230,100, 218, 574, C["plum_lt"],  C["plum"],  "STAGE 3 · FILTER III","Compact Pruned Synthesis"),
    ]
    for x, y, w, h, bg, col, tag, sub in zones:
        s.append(rect(x, y, w, h, fill=bg, stroke=col, sw=1.2, rx=10, extra='fill-opacity="0.45"'))
        s.append(rect(x, y, w, 40, fill=col, stroke="none", rx=10))
        s.append(f'  <rect x="{x}" y="{y+28}" width="{w}" height="12" fill="{col}"/>\n')
        s.append(text(x + 12, y + 17, tag, size=10.5, cls="t-sec", fill="#FFFFFF"))
        s.append(text(x + 12, y + 33, sub, size=10.4, cls="t-body", fill="#E2E8F0"))

    # ---------------- STAGE 0: INPUT + A0 ENCODER ----------------
    s.append(rect(52, 158, 160, 106, fill="#FFFFFF", stroke=C["slate"], sw=1.2, rx=8, extra='filter="url(#card-shadow)"'))
    s.append(text(132, 178, "Source Artwork x_src", size=11.8, cls="t-lbl", anchor="middle"))
    s.append(text(132, 194, "RGB 512 × 512 × 3", size=10.0, cls="t-mono", anchor="middle", fill=C["muted"]))
    s.append(rect(86, 203, 92, 48, fill="#F3EFE6", stroke=C["line"], sw=1.0, rx=4))
    s.append('  <path d="M 86 241 L 114 218 L 136 234 L 154 222 L 178 241 L 178 251 L 86 251 Z" fill="#94A3B8" opacity="0.58"/>\n')
    s.append('  <circle cx="158" cy="215" r="5.5" fill="#D97706" opacity="0.72"/>\n')

    s.append(line(132, 264, 132, 300, stroke=C["slate"], sw=1.8, marker="arr-slate"))

    s.append(rect(52, 304, 160, 146, fill="#FFFFFF", stroke=C["slate"], sw=1.5, rx=8, extra='filter="url(#card-shadow)"'))
    s.append(text(132, 326, "Frozen SD-VAE Enc.", size=12.2, cls="t-lbl", anchor="middle"))
    s.append(text(132, 342, "Art-Finetuned A0", size=10.8, cls="t-body", anchor="middle", fill=C["slate"]))
    s.append(rect(72, 351, 120, 22, fill=C["slate_lt"], stroke=C["slate"], sw=0.8, rx=4))
    s.append(text(132, 366, "34.16M params", size=10.2, cls="t-mono", anchor="middle", fill=C["navy"]))
    s.append(text(132, 391, "Latent z_src (4×64×64)", size=10.2, cls="t-body", anchor="middle"))
    s.append(text(132, 407, "Scaled ×0.18215", size=9.8, cls="t-small", anchor="middle"))
    s.append(line(66, 419, 198, 419, stroke=C["grid"], sw=0.9))
    s.append(text(132, 436, "FP16 / A0-TRT verified", size=9.6, cls="t-small", anchor="middle", fill=C["green"]))

    # Negative Control Inset
    s.append(rect(52, 474, 160, 96, fill=C["crimson_lt"], stroke=C["crimson"], sw=1.1, rx=7, dash="4,3"))
    s.append(text(132, 493, "Negative Control: enc20", size=10.3, cls="t-lbl", anchor="middle", fill=C["crimson"]))
    s.append(text(132, 509, "Pruned Enc. (19.23M)", size=9.8, cls="t-body", anchor="middle", fill=C["ink2"]))
    s.append(text(132, 526, "ΔC: −0.0064 to −0.0092", size=9.0, cls="t-mono", anchor="middle", fill=C["crimson"]))
    s.append(text(132, 542, "4/6 quality gates REJECTED", size=9.2, cls="t-lbl", anchor="middle", fill=C["crimson"]))
    s.append(text(132, 558, "⇒ Encoding needs full fidelity", size=9.2, cls="t-small", anchor="middle", fill=C["ink2"]))

    # Target Style ID Box
    s.append(rect(52, 592, 160, 52, fill="#FFFFFF", stroke=C["amber"], sw=1.4, rx=7))
    s.append(text(132, 613, "Target Style ID  y_tgt", size=11.2, cls="t-lbl", anchor="middle", fill=C["amber"]))
    s.append(text(132, 631, "Core-5 Movement (or Ref)", size=9.6, cls="t-small", anchor="middle"))

    # ---------------- STAGE 1: FILTER I (CONDITIONING) ----------------
    s.append(path("M 212 211 L 268 211", stroke=C["teal"], sw=1.8, marker="arr-teal"))

    # Box 1A: Grayscale ConvNeXt-Tiny Stage-3 + Stiefel Q32
    s.append(rect(270, 156, 300, 212, fill="#FFFFFF", stroke=C["teal"], sw=1.5, rx=8, extra='filter="url(#card-shadow)"'))
    s.append(text(284, 177, "Zero-DINO Structure Filter (Stiefel Quotient)", size=11.8, cls="t-lbl", fill=C["teal"]))
    s.append(text(284, 194, "Grayscale [Y,Y,Y] 256² → Frozen ConvNeXt-S3 (12.35M)", size=9.9, cls="t-body"))
    s.append(text(284, 209, "→ 384×256 tokens → Train-fit PCA W₃₂ → Polar Factor:", size=9.9, cls="t-body"))

    s.append(rect(284, 218, 272, 32, fill=C["teal_lt"], stroke=C["teal"], sw=0.9, rx=5))
    s.append(text(420, 238, "Q₃₂ = √N·UVᵀ   (1/N·Q₃₂Q₃₂ᵀ = I₃₂, N=256)", size=9.6, cls="t-mono", anchor="middle", fill=C["teal"]))

    # Mini Gram Matrices
    s.append(rect(290, 262, 54, 54, fill="#FDF2F2", stroke=C["crimson"], sw=1.0, rx=4))
    for ri in range(4):
        for ci in range(4):
            op = 0.85 if ri == ci else (0.45 if abs(ri - ci) == 1 else 0.25)
            s.append(f'  <rect x="{296+ci*11}" y="{268+ri*11}" width="9" height="9" rx="1.5" fill="{C["crimson"]}" opacity="{op}"/>\n')
    s.append(text(317, 330, "PCA / Whiten", size=9.0, cls="t-small", anchor="middle"))
    s.append(text(317, 343, "95.0–95.7% Gram", size=8.8, cls="t-mono", anchor="middle", fill=C["crimson"]))

    s.append(line(350, 289, 384, 289, stroke=C["teal"], sw=1.6, marker="arr-teal"))
    s.append(text(367, 282, "NS10", size=8.8, cls="t-mono", anchor="middle", fill=C["teal"]))

    s.append(rect(390, 262, 54, 54, fill=C["green_lt"], stroke=C["teal"], sw=1.0, rx=4))
    for ri in range(4):
        for ci in range(4):
            fc = C["teal"] if ri == ci else "#E2E8F0"
            s.append(f'  <rect x="{396+ci*11}" y="{268+ri*11}" width="9" height="9" rx="1.5" fill="{fc}"/>\n')
    s.append(text(417, 330, "Stiefel Q₃₂", size=9.0, cls="t-lbl", anchor="middle", fill=C["teal"]))
    s.append(text(417, 343, "20.7% (Chance)", size=8.8, cls="t-mono", anchor="middle", fill=C["teal"]))

    s.append(text(456, 276, "Spatial Layout:", size=9.5, cls="t-small"))
    s.append(text(456, 290, "76.33% retained", size=9.8, cls="t-mono", fill=C["ink"]))
    s.append(text(456, 310, "NS10 vs SVD:", size=9.5, cls="t-small"))
    s.append(text(456, 324, "5.1×10⁻⁵ RMSE", size=9.8, cls="t-mono", fill=C["teal"]))
    s.append(text(456, 343, "(2nd-order only)", size=8.9, cls="t-small"))

    # Box 1B: Multi-Scale Luminance
    s.append(rect(270, 384, 300, 96, fill="#FFFFFF", stroke=C["teal"], sw=1.3, rx=8, extra='filter="url(#card-shadow)"'))
    s.append(text(284, 405, "Multi-Scale Luminance Maps (Color-Stripped)", size=11.2, cls="t-lbl", fill=C["ink"]))
    s.append(rect(284, 415, 130, 52, fill=C["panel"], stroke=C["line"], sw=0.9, rx=5))
    s.append(text(349, 433, "C₆₄ (64×64)", size=10.5, cls="t-mono", anchor="middle", fill=C["teal"]))
    s.append(text(349, 449, "Y + Sobel + LCN", size=9.5, cls="t-small", anchor="middle"))
    s.append(text(349, 461, "→ E-Core Fine Skips", size=9.0, cls="t-small", anchor="middle", fill=C["teal"]))
    s.append(rect(426, 415, 130, 52, fill=C["panel"], stroke=C["line"], sw=0.9, rx=5))
    s.append(text(491, 433, "Y₁₆ (16×16)", size=10.5, cls="t-mono", anchor="middle", fill=C["navy"]))
    s.append(text(491, 449, "Coarse LCN Layout", size=9.5, cls="t-small", anchor="middle"))
    s.append(text(491, 461, "→ P-Core Bottleneck", size=9.0, cls="t-small", anchor="middle", fill=C["navy"]))

    # Box 1C: K=8 Bank
    s.append(rect(270, 496, 300, 152, fill="#FFFFFF", stroke=C["amber"], sw=1.4, rx=8, extra='filter="url(#card-shadow)"'))
    s.append(text(284, 517, "K = 8 Sub-School Bank & Scene Router (417-D)", size=11.2, cls="t-lbl", fill=C["amber"]))
    s.append(text(284, 535, "4×4 grayscale scene key routes y_tgt → sub-prototype p_k:", size=9.7, cls="t-body"))
    s.append(rect(284, 545, 68, 22, fill=C["amber_lt"], stroke=C["amber"], sw=0.8, rx=4))
    s.append(text(318, 560, "Oklab 27D", size=9.0, cls="t-mono", anchor="middle", fill=C["amber"]))
    s.append(rect(358, 545, 60, 22, fill=C["amber_lt"], stroke=C["amber"], sw=0.8, rx=4))
    s.append(text(388, 560, "Haar 6D", size=9.0, cls="t-mono", anchor="middle", fill=C["amber"]))
    s.append(rect(424, 545, 132, 22, fill=C["teal_lt"], stroke=C["teal"], sw=0.8, rx=4))
    s.append(text(490, 560, "RGB CNX-S3 384D", size=9.0, cls="t-mono", anchor="middle", fill=C["teal"]))
    s.append(text(284, 588, "• Spherical k-means inside train k-NN-30 core manifold", size=9.6, cls="t-body"))
    s.append(text(284, 606, "• Supplies target embedding p_k to E-Core & P-Core", size=9.6, cls="t-body"))
    s.append(text(284, 624, "• Supplies routed (μ_y, σ_y, μ_c, σ_c) priors to Analytic A3", size=9.6, cls="t-body"))

    s.append(path("M 212 618 L 268 618", stroke=C["amber"], sw=1.8, marker="arr-amber"))
    s.append(path("M 256 211 L 256 432 L 268 432", stroke=C["teal"], sw=1.4, marker="arr-teal"))
    s.append(path("M 256 432 L 256 556 L 268 556", stroke=C["teal"], sw=1.4, marker="arr-teal"))

    # ---------------- STAGE 2: FILTER II (DUAL-CORE TRANSPORT) ----------------
    # UPPER FAST PATH
    s.append(rect(624, 156, 574, 162, fill="#FFFFFF", stroke=C["teal"], sw=1.6, rx=9, extra='filter="url(#card-shadow)"'))
    s.append(rect(624, 156, 574, 26, fill=C["teal_lt"], stroke="none", rx=9))
    s.append(f'  <rect x="624" y="172" width="574" height="10" fill="{C["teal_lt"]}"/>\n')
    s.append(text(638, 173, "FAST PATH · HIGH-CONTENT STANDALONE (λ ≤ 0.75)  —  ZERO P-CORE CALLS", size=10.3, cls="t-sec", fill=C["teal"]))

    s.append(rect(642, 193, 248, 112, fill=C["paper"], stroke=C["teal"], sw=1.4, rx=7))
    s.append(text(766, 212, "E-Core  (UnifiedHybridUNet)", size=12.0, cls="t-lbl", anchor="middle", fill=C["teal"]))
    s.append(text(766, 229, "11.13M params · 1-NFE Single Step", size=9.8, cls="t-mono", anchor="middle", fill=C["ink"]))
    s.append(text(766, 247, "Inputs: z_src + C₆₄ (64²) + Q₃₂ + p_k", size=9.8, cls="t-body", anchor="middle"))
    s.append(text(766, 264, "Exact λ=0 Identity  |  2,800-step EMA", size=9.5, cls="t-small", anchor="middle"))
    s.append(text(766, 284, "Output: z_E = z_src + λ · Δz_E", size=10.0, cls="t-mono", anchor="middle", fill=C["teal"]))

    s.append(rect(918, 193, 264, 112, fill=C["teal_lt"], stroke=C["teal"], sw=1.0, rx=7, dash="4,3"))
    s.append(text(1050, 213, "Standalone E-Only Regime", size=11.2, cls="t-lbl", anchor="middle", fill=C["teal"]))
    s.append(text(1050, 232, "DINO-C: 0.720–0.917 | Same150: 98.7%", size=9.5, cls="t-mono", anchor="middle", fill=C["ink"]))
    s.append(text(1050, 250, "λ=0.75: Top-1 45.3% (> Seedream 37.3%)", size=9.8, cls="t-body", anchor="middle"))
    s.append(text(1050, 268, "4090: 33.1 img/s (B16) · 77.1 cached", size=9.5, cls="t-mono", anchor="middle", fill=C["teal"]))
    s.append(text(1050, 286, "3060 A0-TRT: 16.35 img/s (61.2 ms)", size=9.5, cls="t-mono", anchor="middle", fill=C["teal"]))

    s.append(line(890, 249, 916, 249, stroke=C["teal"], sw=2.0, marker="arr-teal"))

    # LOWER REDRAW PATH
    s.append(rect(624, 342, 574, 304, fill="#FFFFFF", stroke=C["navy"], sw=1.6, rx=9, extra='filter="url(#card-shadow)"'))
    s.append(rect(624, 342, 574, 26, fill=C["navy_lt"], stroke="none", rx=9))
    s.append(f'  <rect x="624" y="358" width="574" height="10" fill="{C["navy_lt"]}"/>\n')
    s.append(text(638, 359, "REDRAW PATH · DEEP STYLIZATION (s ∈ [0.60, 1.50])  —  BREAKING SOURCE-LOCK", size=10.3, cls="t-sec", fill=C["navy"]))

    # Vertical Handoff Arrow E -> A3
    s.append(path("M 710 305 L 710 379", stroke=C["amber"], sw=2.2, marker="arr-amber"))
    s.append(rect(722, 319, 224, 20, fill=C["amber_lt"], stroke=C["amber"], sw=0.9, rx=4))
    s.append(text(834, 332.5, "Discrete E→P Handoff (RMSE = 0.194)", size=9.3, cls="t-mono", anchor="middle", fill=C["amber"]))

    # Analytic A3 Box
    s.append(rect(640, 381, 178, 244, fill=C["amber_lt"], stroke=C["amber"], sw=1.5, rx=7))
    s.append(text(729, 401, "Analytic A3", size=12.2, cls="t-lbl", anchor="middle", fill=C["amber"]))
    s.append(text(729, 417, "0 Learnable Params", size=9.8, cls="t-mono", anchor="middle", fill=C["ink"]))
    s.append(line(654, 426, 804, 426, stroke=C["amber"], sw=0.8, dash="3,2"))

    s.append(rect(650, 435, 158, 36, fill="#FFFFFF", stroke=C["amber"], sw=0.8, rx=4))
    s.append(text(729, 450, "P_Y = ŵ_Yŵ_Yᵀ (19×19, σ=4.5)", size=8.4, cls="t-mono", anchor="middle", fill=C["ink"]))
    s.append(text(729, 464, "L_high Kept  |  L_low Matched", size=8.8, cls="t-body", anchor="middle", fill=C["amber"]))

    s.append(rect(650, 479, 158, 36, fill="#FFFFFF", stroke=C["amber"], sw=0.8, rx=4))
    s.append(text(729, 494, "P_C = I₄ − P_Y  (Chroma)", size=8.8, cls="t-mono", anchor="middle", fill=C["ink"]))
    s.append(text(729, 508, "Affine Match → (μ_c, σ_c)", size=8.8, cls="t-body", anchor="middle", fill=C["amber"]))

    s.append(text(729, 535, "z_seed = A3(z_E, p_k)", size=9.8, cls="t-mono", anchor="middle", fill=C["ink"]))
    s.append(text(729, 555, "E-Draft + A3 Gain (P1):", size=9.4, cls="t-lbl", anchor="middle", fill=C["ink"]))
    s.append(text(729, 571, "10.2% → 66.2% → 69.0%", size=9.5, cls="t-mono", anchor="middle", fill=C["amber"]))
    s.append(text(729, 588, "A3 alone: +0.0086 DINO-S", size=9.1, cls="t-small", anchor="middle", fill=C["ink2"]))
    s.append(text(729, 606, "Cost: 0.21 ms (0.09% 3060)", size=9.0, cls="t-mono", anchor="middle", fill=C["green"]))

    s.append(line(818, 503, 848, 503, stroke=C["navy"], sw=2.2, marker="arr-navy"))

    # P-Core Box
    s.append(rect(850, 381, 334, 244, fill=C["paper"], stroke=C["navy"], sw=1.7, rx=7))
    s.append(text(1017, 401, "P-Core  (PCoreSLFUNet · C2_44m_q32)", size=12.0, cls="t-lbl", anchor="middle", fill=C["navy"]))
    s.append(text(1017, 418, "44.54M params · Noise-to-Data Flow Matching", size=9.8, cls="t-mono", anchor="middle", fill=C["ink"]))

    # U-Net Bottleneck Schematic
    s.append(rect(868, 434, 40, 44, fill=C["navy_lt"], stroke=C["navy"], sw=1.0, rx=3))
    s.append(text(888, 460, "64²", size=9.8, cls="t-mono", anchor="middle", fill=C["navy"]))
    s.append(rect(915, 443, 36, 35, fill=C["navy_lt"], stroke=C["navy"], sw=1.0, rx=3))
    s.append(text(933, 464, "32²", size=9.8, cls="t-mono", anchor="middle", fill=C["navy"]))
    s.append(rect(960, 446, 114, 44, fill=C["navy"], stroke=C["navy"], sw=1.2, rx=5))
    s.append(text(1017, 463, "16×16 Bottleneck", size=9.6, cls="t-lbl", anchor="middle", fill="#FFFFFF"))
    s.append(text(1017, 479, "Y₁₆ + γ·Q₃₂ + p_k", size=9.2, cls="t-mono", anchor="middle", fill="#99F6E4"))
    s.append(rect(1083, 443, 36, 35, fill=C["navy_lt"], stroke=C["navy"], sw=1.0, rx=3))
    s.append(text(1101, 464, "32²", size=9.8, cls="t-mono", anchor="middle", fill=C["navy"]))
    s.append(rect(1126, 434, 40, 44, fill=C["navy_lt"], stroke=C["navy"], sw=1.0, rx=3))
    s.append(text(1146, 460, "64²", size=9.8, cls="t-mono", anchor="middle", fill=C["navy"]))

    # Crossed-out skips
    s.append(line(908, 438, 1126, 438, stroke=C["crimson"], sw=1.2, dash="3,3"))
    s.append(rect(960, 428, 114, 15, fill=C["crimson_lt"], stroke=C["crimson"], sw=0.8, rx=3))
    s.append(text(1017, 438.5, "✕ 64²/32² Skips Dropped", size=8.4, cls="t-lbl", anchor="middle", fill=C["crimson"]))

    # Solver box
    s.append(rect(864, 502, 306, 54, fill="#FFFFFF", stroke=C["line"], sw=0.9, rx=5))
    s.append(text(1017, 518, "4-Branch Decoupled CFG (ws=1.0, wc=1.2, Δτ₀=−0.05)", size=8.9, cls="t-mono", anchor="middle", fill=C["navy"]))
    s.append(text(1017, 534, "Nominal 6-Step DPM-2M (Midpoint 1st Step):", size=9.4, cls="t-body", anchor="middle"))
    s.append(text(1017, 549, "7×4 P-Evals + 1 E-Eval = 29 Total Flow Evals", size=9.5, cls="t-lbl", anchor="middle", fill=C["navy"]))

    s.append(text(1017, 574, "Train: Pseudo-Huber (δ=0.05) + 85% Core kNN / 15% Pool C", size=9.1, cls="t-small", anchor="middle"))
    s.append(text(1017, 590, "+ Pixel VGG/CNX Patch-SWD through diff. S10 (3,500 EMA)", size=9.1, cls="t-small", anchor="middle"))
    s.append(text(1017, 610, "Cross600: s=.85 57.8% | s=1.0 69.7% | s=1.5 91.2%", size=9.2, cls="t-mono", anchor="middle", fill=C["navy"]))

    # ---------------- CLEAN INTER-STAGE WIRING ----------------
    # z_src bus routed cleanly ABOVE Stage 1 & Stage 2 headers at y=80!
    s.append(path("M 212 372 L 238 372 L 238 80 L 732 80 L 732 191", stroke=C["slate"], sw=1.7, marker="arr-slate"))
    s.append(rect(395, 70, 140, 20, fill="#FFFFFF", stroke=C["slate"], sw=0.9, rx=4))
    s.append(text(465, 83.5, "z_src (4×64×64)", size=9.5, cls="t-mono", anchor="middle", fill=C["slate"]))

    # Q32 -> E-Core
    s.append(path("M 570 236 L 640 236", stroke=C["teal"], sw=1.7, marker="arr-teal"))
    s.append(rect(592, 221, 28, 13, fill="#FFFFFF", stroke="none", rx=2))
    s.append(text(606, 231, "Q₃₂", size=9.2, cls="t-mono", anchor="middle", fill=C["teal"]))

    # C64 -> E-Core
    s.append(path("M 570 422 L 594 422 L 594 274 L 640 274", stroke=C["teal"], sw=1.5, marker="arr-teal"))
    s.append(rect(604, 258, 28, 13, fill="#FFFFFF", stroke="none", rx=2))
    s.append(text(618, 268, "C₆₄", size=9.2, cls="t-mono", anchor="middle", fill=C["teal"]))

    # Y16 + Q32 -> P-Core Bottleneck (draw dashed path FIRST, then pill ON TOP!)
    s.append(path("M 570 458 L 600 458 L 600 660 L 1017 660 L 1017 627", stroke=C["navy"], sw=1.5, dash="5,3", marker="arr-navy"))
    s.append(rect(728, 650, 206, 19, fill="#FFFFFF", stroke=C["navy"], sw=0.9, rx=4))
    s.append(text(831, 663, "Bottleneck Only: (Y₁₆, γQ₃₂, p_k)", size=9.1, cls="t-mono", anchor="middle", fill=C["navy"]))

    # K=8 Bank -> Analytic A3 priors
    s.append(path("M 570 562 L 638 562", stroke=C["amber"], sw=1.8, marker="arr-amber"))
    s.append(rect(577, 544, 54, 14, fill="#FFFFFF", stroke="none", rx=2))
    s.append(text(604, 554, "p_k, μ, σ", size=8.8, cls="t-mono", anchor="middle", fill=C["amber"]))

    # ---------------- STAGE 3: FILTER III (S10B DECODER) ----------------
    s.append(path("M 1182 249 L 1244 249 L 1244 316 L 1252 316", stroke=C["teal"], sw=2.0, marker="arr-teal"))
    s.append(path("M 1184 503 L 1244 503 L 1244 398 L 1252 398", stroke=C["navy"], sw=2.0, marker="arr-navy"))

    s.append(rect(1254, 184, 178, 286, fill="#FFFFFF", stroke=C["plum"], sw=1.7, rx=9, extra='filter="url(#card-shadow)"'))
    s.append(text(1343, 207, "S10B Pruned Decoder", size=12.2, cls="t-lbl", anchor="middle", fill=C["plum"]))
    s.append(rect(1268, 217, 150, 22, fill=C["plum_lt"], stroke=C["plum"], sw=0.9, rx=4))
    s.append(text(1343, 232, "10.66M (−78.5% Params)", size=9.4, cls="t-mono", anchor="middle", fill=C["plum"]))
    s.append(text(1343, 253, "Taylor-pruned from 49.49M", size=9.4, cls="t-small", anchor="middle"))
    s.append(text(1343, 268, "Widths: [64, 128, 192, 256]", size=9.2, cls="t-mono", anchor="middle", fill=C["ink2"]))
    s.append(text(1343, 283, "pqc applied once (/0.18215)", size=9.1, cls="t-small", anchor="middle"))

    bar_y = 299
    s.append(text(1270, bar_y, "SD-VAE 49.5M", size=8.6, cls="t-small"))
    s.append(rect(1270, bar_y + 4, 144, 10, fill="#CBD5E1", stroke="none", rx=2))
    s.append(text(1270, bar_y + 28, "S10B 10.66M", size=8.6, cls="t-lbl", fill=C["plum"]))
    s.append(rect(1270, bar_y + 32, 31, 10, fill=C["plum"], stroke="none", rx=2))
    s.append(text(1306, bar_y + 40.5, "3.43× decode", size=8.8, cls="t-mono", fill=C["plum"]))

    s.append(line(1268, 355, 1418, 355, stroke=C["grid"], sw=0.9))
    s.append(text(1343, 375, "Fixed-Latent Gain (P9b):", size=9.8, cls="t-lbl", anchor="middle", fill=C["ink"]))
    s.append(text(1343, 394, "+7.33 to +12.17pp Top-1", size=9.8, cls="t-mono", anchor="middle", fill=C["plum"]))
    s.append(text(1343, 412, "s=1.00: 58.0% → 70.2%", size=9.5, cls="t-mono", anchor="middle", fill=C["ink2"]))
    s.append(text(1343, 429, "s=1.50: 82.8% → 91.2%", size=9.5, cls="t-mono", anchor="middle", fill=C["ink2"]))
    s.append(text(1343, 449, "Beats 49.5M WikiArt-FT", size=9.4, cls="t-small", anchor="middle", fill=C["green"]))

    s.append(line(1343, 470, 1343, 506, stroke=C["plum"], sw=2.0, marker="arr-plum"))
    s.append(rect(1254, 510, 178, 134, fill="#FFFFFF", stroke=C["plum"], sw=1.4, rx=8, extra='filter="url(#card-shadow)"'))
    s.append(text(1343, 530, "Stylized Output x_out", size=11.8, cls="t-lbl", anchor="middle"))
    s.append(text(1343, 546, "RGB 512 × 512 × 3", size=9.8, cls="t-mono", anchor="middle", fill=C["muted"]))
    s.append(rect(1296, 556, 94, 52, fill="#1E3A5F", stroke=C["plum"], sw=1.0, rx=4))
    s.append('  <path d="M 1296 598 Q 1320 568 1344 586 T 1390 578 L 1390 608 L 1296 608 Z" fill="#D97706" opacity="0.85"/>\n')
    s.append('  <circle cx="1368" cy="570" r="7" fill="#FDE68A"/>\n')
    s.append('  <path d="M 1304 570 Q 1324 560 1346 570" stroke="#93C5FD" stroke-width="2" fill="none"/>\n')
    s.append(text(1343, 628, "F1 Holdout: +10.24pp vs SG", size=9.1, cls="t-mono", anchor="middle", fill=C["navy"]))

    # ---------------- BOTTOM STRIP ----------------
    s.append(rect(32, 692, 770, 98, fill=C["panel"], stroke=C["line"], sw=1.1, rx=9))
    s.append(text(50, 714, "STAGE-ASYMMETRIC PARAMETER & EFFICIENCY SUMMARY (CLOSED-SET V35 FINAL)", size=10.3, cls="t-sec", fill=C["navy"]))
    summary_cols = [
        (50,  "Encoder (Retain)",    "A0: 34.16M (enc20 rejected)"),
        (240, "Filter I (Quotient)", "CNX-S3: 12.35M (Zero-DINO)"),
        (430, "Filter II (Dual-Core)", "E 11.13M + A3 0 + P 44.54M"),
        (625, "Filter III (Decode)", "S10B: 10.66M (−78.5% params)"),
    ]
    for cx, head, body in summary_cols:
        s.append(text(cx, 738, head, size=10.0, cls="t-lbl", fill=C["ink"]))
        s.append(text(cx, 755, body, size=9.3, cls="t-mono", fill=C["ink2"]))
    s.append(text(50, 777, "Total: 55.67M (E+P) · 66.33M (Gen+Dec) · 112.84M (Full Resident)   |   RTX 4090: 33.1 / 14.3 img/s   |   RTX 3060 A0-TRT: 16.35 / 6.22 img/s (6/6 PASS)", size=9.5, cls="t-small", fill=C["navy"]))

    s.append(rect(818, 692, 630, 98, fill=C["paper"], stroke=C["plum"], sw=1.1, rx=9, dash="5,3"))
    s.append(text(836, 714, "OPEN-REFERENCE EXTENSION · CLEAVE-ONE (V36/V37 — CORE-5 UNSEEN)", size=10.3, cls="t-sec", fill=C["plum"]))
    s.append(text(836, 736, "• Replaces K=8 bank with 0.94M StyleMLPEncoder + Reference-A3 (45.22M P, 6×3 CFG = 18 P evals)", size=9.8, cls="t-body"))
    s.append(text(836, 755, "• Trained on 76,319 paintings across 131 movements (Core-5 strictly excluded): Cross600 τ₀=0.35 → 54.83% Top-1", size=9.8, cls="t-body"))
    s.append(text(836, 775, "• Open Boundary: Trails StyleGallery on Instance-DINO-S (−0.090) & VLM Content (2.92); V37 Ref-E rejected", size=9.5, cls="t-small", fill=C["crimson"]))

    s.append("</svg>\n")
    out_path = os.path.join(OUT_DIR, "fig1_cleave_architecture_en.svg")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("".join(s))
    print("Wrote", out_path)


# =============================================================================
# FIGURE 2: REFINED 2-PANEL PARETO FRONTIER (CROSS600, ENGLISH)
# =============================================================================
def build_fig2_pareto():
    W, H = 1360, 595
    s = [svg_header(W, H, "CLEAVE Cross600 Pareto Frontier — Content vs Style Similarity & CSD Top-1")]

    s.append(text(30, 32, "Closed-Set & Open-Reference Pareto Frontiers vs. External Baselines (Cross600, 512×512)", size=17.5, cls="t-title"))
    s.append(text(30, 52, "Standalone E-Core covers high-content editing at 0 P-Core cost; E→A3→P spans DINO-C ∈ [0.34, 0.78] up to 91.17% CSD Top-1 (All metrics from frozen referee)", size=11.5, cls="t-sub"))
    s.append(line(30, 64, W - 30, 64, stroke=C["line"], sw=1.0))

    cleave_e = [("λ=.50", 0.8141, 0.4210, 31.67), ("λ=.75", 0.7204, 0.4671, 45.33), ("λ=1.0", 0.5675, 0.5077, 66.83)]
    cleave_p = [
        ("s=.60", 0.7813, 0.4636, 38.83), ("s=.75", 0.6875, 0.5101, 55.67), ("s=.85", 0.6514, 0.5261, 57.83),
        ("s=1.0", 0.5502, 0.5597, 69.67), ("s=1.25",0.4678, 0.5749, 80.83), ("s=1.5", 0.3435, 0.5919, 91.17),
    ]
    cleave_one = [("τ=.65", 0.7535, 0.4541, 26.33), ("τ=.50", 0.6399, 0.4836, 43.83), ("τ=.35", 0.5624, 0.5047, 54.83)]
    ext_t1 = [
        ("Hist2Style", 0.9083, 0.3643, 12.00), ("CUT", 0.8435, 0.3755, 5.67), ("SaMam", 0.8239, 0.3832, 2.50),
        ("StyTr²", 0.7023, 0.4074, 39.50), ("AesPA", 0.6075, 0.4661, 31.00),
    ]
    ext_t2 = [
        ("Seedream 4.5", 0.7343, 0.3885, 37.33), ("Qwen-Img-2.1T", 0.7016, 0.4660, 42.17),
        ("StyleGallery", 0.6113, 0.5604, 52.50), ("StyleID", 0.3885, 0.5143, 73.17), ("StyleShot", 0.3569, 0.5750, 92.62),
    ]

    panels = [
        {
            "title": "(a) Content Preservation vs. Style Similarity (DINO-S ↑)",
            "x0": 82, "y0": 106, "pw": 560, "ph": 388,
            "xmin": 0.30, "xmax": 0.94, "ymin": 0.34, "ymax": 0.618,
            "xticks": [0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.90],
            "yticks": [0.35, 0.40, 0.45, 0.50, 0.55, 0.60],
            "ylabel": "DINO-S Style Similarity ↑",
            "metric_idx": 2,
            "sg_note": ("Matched C=0.611:", "CLEAVE 0.539 vs SG 0.560 (−0.021)"),
            "offsets": {
                "Hist2Style": (-8, -10, "end"),
                "CUT": (10, -10, "start"),
                "SaMam": (-10, -8, "end"),
                "StyTr²": (-10, 4, "end"),
                "AesPA": (-10, 4, "end"),
                "Seedream 4.5": (-10, 14, "end"),
                "Qwen-Img-2.1T": (-10, 14, "end"),
                "StyleGallery": (10, -5, "start"),
                "StyleID": (10, 4, "start"),
                "StyleShot": (10, 14, "start"),
            },
            "p_offsets": {
                "s=.60": (9, -6, "start"),
                "s=.75": (9, -7, "start"),
                "s=.85": (9, -7, "start"),
                "s=1.0": (-10, -9, "end"),
                "s=1.25":(9, -10, "start"),
                "s=1.5": (10, -8, "start"),
            },
            "e_offsets": {
                "λ=.50": (9, 4, "start"),
                "λ=.75": (9, -7, "start"),
                "λ=1.0": (-10, 14, "end"),
            },
        },
        {
            "title": "(b) Content Preservation vs. Target Recognition (CSD Top-1 ↑)",
            "x0": 752, "y0": 106, "pw": 560, "ph": 388,
            "xmin": 0.30, "xmax": 0.94, "ymin": 0.0, "ymax": 102.0,
            "xticks": [0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.90],
            "yticks": [0, 20, 40, 60, 80, 100],
            "ylabel": "CSD Target Top-1 Accuracy (%) ↑",
            "metric_idx": 3,
            "sg_note": ("Matched C=0.611:", "CLEAVE 62.5% vs SG 52.5% (+10.0pp)"),
            "offsets": {
                "Hist2Style": (-8, -10, "end"),
                "CUT": (10, -4, "start"),
                "SaMam": (-10, 4, "end"),
                "StyTr²": (10, 12, "start"),
                "AesPA": (-10, 4, "end"),
                "Seedream 4.5": (10, 12, "start"),
                "Qwen-Img-2.1T": (-10, -10, "end"),
                "StyleGallery": (10, 4, "start"),
                "StyleID": (10, 4, "start"),
                "StyleShot": (10, -6, "start"),
            },
            "p_offsets": {
                "s=.60": (10, -5, "start"),
                "s=.75": (10, -6, "start"),
                "s=.85": (10, -8, "start"),
                "s=1.0": (10, -8, "start"),
                "s=1.25":(10, -8, "start"),
                "s=1.5": (-8, 16, "start"),
            },
            "e_offsets": {
                "λ=.50": (9, 4, "start"),
                "λ=.75": (10, -6, "start"),
                "λ=1.0": (-10, 12, "end"),
            },
        },
    ]

    for p in panels:
        x0, y0, pw, ph = p["x0"], p["y0"], p["pw"], p["ph"]
        def sx(v): return x0 + (v - p["xmin"]) / (p["xmax"] - p["xmin"]) * pw
        def sy(v): return y0 + ph - (v - p["ymin"]) / (p["ymax"] - p["ymin"]) * ph

        s.append(text(x0, y0 - 14, p["title"], size=13, cls="t-lbl", fill=C["navy"]))
        s.append(rect(x0, y0, pw, ph, fill=C["paper"], stroke=C["line"], sw=1.1, rx=4))

        for xt in p["xticks"]:
            gx = sx(xt)
            s.append(line(gx, y0, gx, y0 + ph, stroke=C["grid"], sw=0.9))
            s.append(text(gx, y0 + ph + 18, f"{xt:.2f}", size=10.2, cls="t-mono", anchor="middle", fill=C["muted"]))
        for yt in p["yticks"]:
            gy = sy(yt)
            s.append(line(x0, gy, x0 + pw, gy, stroke=C["grid"], sw=0.9))
            lbl = f"{yt:.2f}" if p["metric_idx"] == 2 else f"{int(yt)}%"
            s.append(text(x0 - 10, gy + 4, lbl, size=10.2, cls="t-mono", anchor="end", fill=C["muted"]))

        s.append(text(x0 + pw / 2, y0 + ph + 39, "DINO-C Content Preservation ↑", size=11.5, cls="t-lbl", anchor="middle", fill=C["ink2"]))
        s.append(f'  <text x="{x0 - 52}" y="{y0 + ph/2}" font-size="11.5" class="t-lbl" fill="{C["ink2"]}" text-anchor="middle" transform="rotate(-90 {x0-52} {y0+ph/2})">{escape(p["ylabel"])}</text>\n')

        sgx = sx(0.6113)
        s.append(line(sgx, y0, sgx, y0 + ph, stroke=C["amber"], sw=1.2, dash="4,4"))
        s.append(rect(sgx - 98, y0 + 10, 196, 36, fill=C["amber_lt"], stroke=C["amber"], sw=0.9, rx=5, extra='fill-opacity="0.96"'))
        s.append(text(sgx, y0 + 24, p["sg_note"][0], size=9.2, cls="t-lbl", anchor="middle", fill=C["amber"]))
        s.append(text(sgx, y0 + 38, p["sg_note"][1], size=8.9, cls="t-mono", anchor="middle", fill=C["ink"]))

        mi = p["metric_idx"]

        # CLEAVE-One
        pts_one = " ".join(f"{sx(r[1]):.1f},{sy(r[mi]):.1f}" for r in cleave_one)
        s.append(f'  <polyline points="{pts_one}" fill="none" stroke="{C["plum"]}" stroke-width="2.0" stroke-dasharray="5,4"/>\n')
        for lbl, dc, ds, t1 in cleave_one:
            cx, cy = sx(dc), sy(ds if mi == 2 else t1)
            s.append(f'  <rect x="{cx-4.2:.1f}" y="{cy-4.2:.1f}" width="8.4" height="8.4" fill="#FFFFFF" stroke="{C["plum"]}" stroke-width="2.0" transform="rotate(45 {cx:.1f} {cy:.1f})"/>\n')

        # E-Core
        pts_e = " ".join(f"{sx(r[1]):.1f},{sy(r[mi]):.1f}" for r in cleave_e)
        s.append(f'  <polyline points="{pts_e}" fill="none" stroke="{C["teal"]}" stroke-width="2.6"/>\n')
        for lbl, dc, ds, t1 in cleave_e:
            cx, cy = sx(dc), sy(ds if mi == 2 else t1)
            s.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.0" fill="{C["teal"]}" stroke="#FFFFFF" stroke-width="1.5"/>\n')
            dx, dy, anc = p["e_offsets"][lbl]
            s.append(text(cx + dx, cy + dy, lbl, size=9.2, cls="t-mono", anchor=anc, fill=C["teal"]))

        # E->A3->P
        pts_p = " ".join(f"{sx(r[1]):.1f},{sy(r[mi]):.1f}" for r in cleave_p)
        s.append(f'  <polyline points="{pts_p}" fill="none" stroke="{C["navy"]}" stroke-width="3.0"/>\n')
        for lbl, dc, ds, t1 in cleave_p:
            cx, cy = sx(dc), sy(ds if mi == 2 else t1)
            s.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.8" fill="{C["navy"]}" stroke="#FFFFFF" stroke-width="1.7"/>\n')
            dx, dy, anc = p["p_offsets"][lbl]
            s.append(text(cx + dx, cy + dy, lbl, size=9.3, cls="t-mono", anchor=anc, fill=C["navy"]))

        # External Tier 1
        for name, dc, ds, t1 in ext_t1:
            cx, cy = sx(dc), sy(ds if mi == 2 else t1)
            s.append(f'  <rect x="{cx-4.5:.1f}" y="{cy-4.5:.1f}" width="9" height="9" fill="#FFFFFF" stroke="{C["slate"]}" stroke-width="1.8" rx="1.5"/>\n')
            dx, dy, anc = p["offsets"][name]
            s.append(text(cx + dx, cy + dy, name, size=9.4, cls="t-body", anchor=anc, fill=C["slate"]))

        # External Tier 2
        for name, dc, ds, t1 in ext_t2:
            cx, cy = sx(dc), sy(ds if mi == 2 else t1)
            col = C["crimson"] if name in ("StyleGallery", "StyleShot") else C["amber"]
            s.append(f'  <polygon points="{cx:.1f},{cy-6.5:.1f} {cx-5.8:.1f},{cy+4.8:.1f} {cx+5.8:.1f},{cy+4.8:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="1.3"/>\n')
            dx, dy, anc = p["offsets"][name]
            wgt = "700" if name == "StyleGallery" else "500"
            s.append(text(cx + dx, cy + dy, name, size=9.6, cls="t-body", anchor=anc, fill=col, weight=wgt))

    # Legend Strip
    ly = 560
    s.append(rect(82, ly - 18, 1230, 34, fill=C["panel"], stroke=C["line"], sw=1.0, rx=6))
    items = [
        (104, C["navy"],    "circle", "CLEAVE E→A3→P (Closed-Set, 44.5M P, 14.3 img/s)"),
        (434, C["teal"],    "circle", "CLEAVE E-Only (1-NFE, 11.1M E, 33.1 img/s)"),
        (736, C["plum"],    "diamond","CLEAVE-One (Open-Ref, Core-5 Unseen)"),
        (998, C["slate"],   "square", "External Tier 1 (Lightweight)"),
        (1172,C["crimson"], "tri",    "External Tier 2 (Heavy/API)"),
    ]
    for ix, col, shape, lbl in items:
        if shape == "circle":
            s.append(f'  <line x1="{ix-12}" y1="{ly-1}" x2="{ix+12}" y2="{ly-1}" stroke="{col}" stroke-width="2.5"/>\n')
            s.append(f'  <circle cx="{ix}" cy="{ly-1}" r="4.5" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>\n')
        elif shape == "diamond":
            s.append(f'  <line x1="{ix-12}" y1="{ly-1}" x2="{ix+12}" y2="{ly-1}" stroke="{col}" stroke-width="2.0" stroke-dasharray="4,3"/>\n')
            s.append(f'  <rect x="{ix-4}" y="{ly-5}" width="8" height="8" fill="#FFFFFF" stroke="{col}" stroke-width="1.8" transform="rotate(45 {ix} {ly-1})"/>\n')
        elif shape == "square":
            s.append(f'  <rect x="{ix-4.5}" y="{ly-5.5}" width="9" height="9" fill="#FFFFFF" stroke="{col}" stroke-width="1.8" rx="1"/>\n')
        elif shape == "tri":
            s.append(f'  <polygon points="{ix},{ly-6.5} {ix-5.5},{ly+4} {ix+5.5},{ly+4}" fill="{col}"/>\n')
        s.append(text(ix + 16, ly + 3, lbl, size=10.1, cls="t-body", fill=C["ink"]))

    s.append("</svg>\n")
    out_path = os.path.join(OUT_DIR, "fig2_pareto_frontier_en.svg")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("".join(s))
    print("Wrote", out_path)


# =============================================================================
# FIGURE 3: REFINED 4-PANEL MECHANISTIC EVIDENCE (CROSS600, ENGLISH)
# =============================================================================
def build_fig3_mechanistic():
    W, H = 1380, 745
    s = [svg_header(W, H, "Four Groups of Controlled Mechanistic Evidence (Cross600)")]

    s.append(text(30, 32, "Four Groups of Controlled Mechanistic Evidence Across Stage-Asymmetric Filters (Cross600)", size=17.5, cls="t-title"))
    s.append(text(30, 52, "Causal ablations proving why second-order quotienting, E+A3 draft seeding, dual-core specialization, and asymmetric decoder pruning work", size=11.5, cls="t-sub"))
    s.append(line(30, 64, W - 30, 64, stroke=C["line"], sw=1.0))

    cards = [
        (30,  82, 650, 310, "(a) Filter I: Stiefel Q₃₂ Neutralizes 2nd-Order Gram Leakage (P3/P4)"),
        (700, 82, 650, 310, "(b) Filter II: Draft Seeding & Analytic A3 Break Source-Lock (P1, Fixed 44M P)"),
        (30,  410, 650, 310, "(c) Capacity Scaling & Dual-Core Specialization vs. Iso-Budget Shared Flow"),
        (700, 410, 650, 310, "(d) Stage Asymmetry: Pruned Decoder S10B (+7.3–12.2pp) vs. Rejected enc20"),
    ]
    for x, y, w, h, title in cards:
        s.append(rect(x, y, w, h, fill=C["paper"], stroke=C["line"], sw=1.1, rx=8))
        s.append(text(x + 16, y + 26, title, size=12.4, cls="t-lbl", fill=C["navy"]))

    # --- PANEL (a) ---
    ax0, ay0, aw, ah = 54, 140, 290, 200
    s.append(text(ax0 + aw / 2, ay0 - 10, "5-Way Linear Gram Style Probe (% ↓)", size=10.3, cls="t-lbl", anchor="middle", fill=C["ink2"]))
    s.append(line(ax0, ay0 + ah, ax0 + aw, ay0 + ah, stroke=C["slate"], sw=1.1))

    # 20% Chance line placed cleanly, label sits to the far right above the line with a crisp white tag
    cy20 = ay0 + ah - 0.20 * ah
    s.append(line(ax0, cy20, ax0 + aw, cy20, stroke=C["teal"], sw=1.2, dash="4,3"))
    s.append(rect(ax0 + 206, cy20 - 26, 78, 16, fill=C["teal_lt"], stroke=C["teal"], sw=0.7, rx=3))
    s.append(text(ax0 + 245, cy20 - 15, "Chance 20%", size=8.6, cls="t-mono", anchor="middle", fill=C["teal"]))

    a1_bars = [
        ("Raw CNX", 91.33, C["slate"]),
        ("PCA-32",  95.00, C["amber"]),
        ("Whiten",  95.67, C["crimson"]),
        ("Stiefel Q₃₂", 20.67, C["teal"]),
    ]
    bw = 42
    for i, (lbl, val, col) in enumerate(a1_bars):
        bx = ax0 + 16 + i * 64
        bh = (val / 105.0) * ah
        by = ay0 + ah - bh
        s.append(rect(bx, by, bw, bh, fill=col, stroke="none", rx=3))
        label_y = by - 5 if lbl != "Stiefel Q₃₂" else by + 16
        label_fill = col if lbl != "Stiefel Q₃₂" else "#FFFFFF"
        s.append(text(bx + bw / 2, label_y, f"{val:.1f}%", size=9.4, cls="t-mono", anchor="middle", fill=label_fill))
        s.append(text(bx + bw / 2, ay0 + ah + 16, lbl, size=9.4, cls="t-body", anchor="middle", fill=C["ink2"]))

    s.append(line(364, 130, 364, 374, stroke=C["grid"], sw=1.1))

    bx0, by0, bwp, bhp = 394, 140, 262, 200
    s.append(text(bx0 + bwp / 2, by0 - 10, "Downstream s=1.00 Top-1 (Dual Seeds ↑)", size=10.3, cls="t-lbl", anchor="middle", fill=C["ink2"]))
    s.append(line(bx0, by0 + bhp, bx0 + bwp, by0 + bhp, stroke=C["slate"], sw=1.1))
    def sy_a2(v): return by0 + bhp - ((v - 55.0) / 19.5) * bhp
    for yt in [60, 65, 70]:
        gy = sy_a2(yt)
        s.append(line(bx0, gy, bx0 + bwp, gy, stroke=C["grid"], sw=0.8))
        s.append(text(bx0 - 6, gy + 3.5, f"{yt}%", size=9.2, cls="t-mono", anchor="end", fill=C["muted"]))

    for i, (glbl, wv, sv, delta) in enumerate([
        ("Seed 1 (P3)", 64.17, 69.00, "+4.83pp"),
        ("Seed 2 (P4)", 63.17, 69.83, "+6.67pp"),
    ]):
        gx = bx0 + 32 + i * 116
        y1 = sy_a2(wv)
        s.append(rect(gx, y1, 34, by0 + bhp - y1, fill=C["crimson"], stroke="none", rx=3, extra='fill-opacity="0.80"'))
        s.append(text(gx + 17, y1 - 4, f"{wv:.1f}", size=9.2, cls="t-mono", anchor="middle", fill=C["crimson"]))
        y2 = sy_a2(sv)
        s.append(rect(gx + 40, y2, 34, by0 + bhp - y2, fill=C["teal"], stroke="none", rx=3))
        s.append(text(gx + 57, y2 - 4, f"{sv:.1f}", size=9.2, cls="t-mono", anchor="middle", fill=C["teal"]))
        s.append(rect(gx + 8, by0 + 4, 66, 18, fill=C["teal_lt"], stroke=C["teal"], sw=0.8, rx=4))
        s.append(text(gx + 41, by0 + 16, delta, size=9.0, cls="t-mono", anchor="middle", fill=C["teal"]))
        s.append(text(gx + 37, by0 + bhp + 16, glbl, size=9.6, cls="t-body", anchor="middle"))

    s.append(text(bx0 + bwp / 2, by0 + bhp + 35, "■ Whiten-32   ■ Stiefel Q₃₂ (95% CI > 0)", size=9.3, cls="t-small", anchor="middle", fill=C["ink2"]))

    # --- PANEL (b): Strictly Contained Inside Right Card (x <= 1335) ---
    px0, py0, pw_b = 908, 128, 250
    p1_rows = [
        ("Raw Source Latent (A₀)",     10.17, C["slate"],   "Source-locked"),
        ("Source Chroma Match (A₁)",   17.17, C["slate"],   "+7.0pp only"),
        ("E-Core Draft Only (A₂)",     66.17, C["teal"],    "+49.0pp vs A₁"),
        ("E-Core + Analytic A3 (A₃)",  69.00, C["navy"],    "+0.0086 DINO-S"),
        ("2×2: Target Draft / Wrong P",53.00, C["amber"],   "−16.0pp vs A₃"),
        ("2×2: Wrong Draft / Target P", 3.67, C["crimson"], "−65.3pp vs A₃"),
    ]
    for i, (lbl, val, col, note) in enumerate(p1_rows):
        ry = py0 + i * 37.5
        s.append(text(px0 - 10, ry + 15, lbl, size=9.9, cls="t-body", anchor="end", fill=C["ink"]))
        s.append(rect(px0, ry + 2, pw_b, 20, fill="#ECEFF4", stroke="none", rx=3))
        bw_v = (val / 76.0) * pw_b
        s.append(rect(px0, ry + 2, bw_v, 20, fill=col, stroke="none", rx=3))
        s.append(text(px0 + pw_b + 8, ry + 15.5, f"{val:4.1f}% ({note})", size=9.2, cls="t-mono", fill=col))

    s.append(rect(720, 357, 610, 24, fill=C["amber_lt"], stroke=C["amber"], sw=0.8, rx=4))
    s.append(text(1025, 372.5, "Fixed 44.5M P-Core & noise: E-Core draft breaks source-lock (+49.0pp); 0-param A3 adds +2.8pp & +0.0086 DINO-S", size=9.5, cls="t-lbl", anchor="middle", fill=C["amber"]))

    # --- PANEL (c) ---
    cx0, cy0, cw, ch = 82, 466, 370, 204
    s.append(line(cx0, cy0 + ch, cx0 + cw, cy0 + ch, stroke=C["slate"], sw=1.1))
    for yt in [40, 60, 80, 100]:
        gy = cy0 + ch - ((yt - 30.0) / 70.0) * ch
        s.append(line(cx0, gy, cx0 + cw, gy, stroke=C["grid"], sw=0.8))
        s.append(text(cx0 - 8, gy + 3.5, f"{yt}%", size=9.5, cls="t-mono", anchor="end", fill=C["muted"]))

    c_cols = [C["slate"], C["amber"], C["navy"]]
    for gi, (glbl, vals) in enumerate([
        ("Matched C = 0.50", [68.19, 55.63, 76.47]),
        ("Strong Redraw s = 1.50", [76.00, 74.67, 91.17]),
    ]):
        gx = cx0 + 28 + gi * 176
        for bi, (val, col) in enumerate(zip(vals, c_cols)):
            bx = gx + bi * 44
            by = cy0 + ch - ((val - 30.0) / 70.0) * ch
            s.append(rect(bx, by, 36, cy0 + ch - by, fill=col, stroke="none", rx=3))
            s.append(text(bx + 18, by - 5, f"{val:.1f}%", size=9.1, cls="t-mono", anchor="middle", fill=col))
        s.append(text(gx + 62, cy0 + ch + 18, glbl, size=10.1, cls="t-lbl", anchor="middle", fill=C["ink"]))

    s.append(rect(470, 458, 194, 96, fill="#FFFFFF", stroke=C["line"], sw=0.9, rx=6))
    s.append(text(482, 476, "Model Legend", size=10, cls="t-lbl", fill=C["ink"]))
    for li, (col, txt) in enumerate([
        (C["slate"], "22.3M P (Stage C0)"),
        (C["amber"], "58.04M Unified58M (P9e)"),
        (C["navy"],  "55.67M Specialized E+P"),
    ]):
        ly = 494 + li * 20
        s.append(rect(482, ly - 9, 11, 11, fill=col, stroke="none", rx=2))
        s.append(text(498, ly, txt, size=9.4, cls="t-body", fill=C["ink2"]))

    s.append(rect(470, 564, 194, 136, fill=C["crimson_lt"], stroke=C["crimson"], sw=1.0, rx=6, dash="4,3"))
    s.append(text(482, 583, "260× Scaling Paradox", size=9.9, cls="t-lbl", fill=C["crimson"]))
    s.append(text(482, 600, "Self-paired 0.13M → 34.2M:", size=9.2, cls="t-body"))
    s.append(text(482, 616, "• τ₀=0 gen: 20.0% → 49.3%", size=9.1, cls="t-mono", fill=C["ink2"]))
    s.append(text(482, 632, "• τ₀=0.7 edit: 10.7% → 6.7%", size=9.1, cls="t-mono", fill=C["crimson"]))
    s.append(line(480, 644, 654, 644, stroke=C["crimson"], sw=0.6))
    s.append(text(482, 660, "R3 B3 2×2 Factorial Note:", size=9.2, cls="t-lbl", fill=C["ink"]))
    s.append(text(482, 676, "s=1.00 inter. +4.83pp [2.3,7.5]", size=8.6, cls="t-mono", fill=C["navy"]))
    s.append(text(482, 691, "s=0.85 CI crosses 0 (regime-dep.)", size=8.6, cls="t-small"))

    # --- PANEL (d) ---
    dx0, dy0, dw, dh = 752, 466, 386, 204
    s.append(line(dx0, dy0 + dh, dx0 + dw, dy0 + dh, stroke=C["slate"], sw=1.1))
    for yt in [40, 60, 80, 100]:
        gy = dy0 + dh - ((yt - 30.0) / 70.0) * dh
        s.append(line(dx0, gy, dx0 + dw, gy, stroke=C["grid"], sw=0.8))
        s.append(text(dx0 - 8, gy + 3.5, f"{yt}%", size=9.5, cls="t-mono", anchor="end", fill=C["muted"]))

    d_cols = [C["slate"], C["amber"], C["plum"]]
    for gi, (glbl, vals, gain) in enumerate([
        ("E+A3 l=.90", [48.17, 50.67, 57.33], "+9.2"),
        ("P s=.85",    [50.50, 53.67, 57.83], "+7.3"),
        ("P s=1.00",   [58.00, 63.50, 70.17], "+12.2"),
        ("P s=1.50",   [82.83, 80.33, 91.17], "+8.3"),
    ]):
        gx = dx0 + 14 + gi * 94
        for bi, (val, col) in enumerate(zip(vals, d_cols)):
            bx = gx + bi * 25
            by = dy0 + dh - ((val - 30.0) / 70.0) * dh
            s.append(rect(bx, by, 21, dy0 + dh - by, fill=col, stroke="none", rx=2.5))
        top_y = dy0 + dh - ((vals[2] - 30.0) / 70.0) * dh
        s.append(text(gx + 60, top_y - 5, gain, size=9.0, cls="t-mono", anchor="middle", fill=C["plum"]))
        s.append(text(gx + 36, dy0 + dh + 18, glbl, size=9.6, cls="t-body", anchor="middle", fill=C["ink"]))

    s.append(rect(1150, 458, 186, 96, fill="#FFFFFF", stroke=C["line"], sw=0.9, rx=6))
    s.append(text(1160, 476, "Identical P8 Latents (P9b)", size=9.5, cls="t-lbl", fill=C["ink"]))
    for li, (col, txt) in enumerate([
        (C["slate"], "SD-VAE 49.49M (1.0×)"),
        (C["amber"], "WikiArt-FT 49.49M"),
        (C["plum"],  "S10B 10.66M (3.43×)"),
    ]):
        ly = 494 + li * 20
        s.append(rect(1160, ly - 9, 11, 11, fill=col, stroke="none", rx=2))
        s.append(text(1176, ly, txt, size=9.2, cls="t-body", fill=C["ink2"]))

    s.append(rect(1150, 564, 186, 136, fill=C["crimson_lt"], stroke=C["crimson"], sw=1.0, rx=6, dash="4,3"))
    s.append(text(1160, 583, "Asymmetry Contrast", size=9.9, cls="t-lbl", fill=C["crimson"]))
    s.append(text(1160, 600, "Prune Decoder (S10B):", size=9.2, cls="t-lbl", fill=C["plum"]))
    s.append(text(1160, 615, "−78.5% params ⇒ +7–12pp", size=8.8, cls="t-mono", fill=C["plum"]))
    s.append(line(1158, 626, 1328, 626, stroke=C["crimson"], sw=0.6))
    s.append(text(1160, 642, "Prune Encoder (enc20):", size=9.2, cls="t-lbl", fill=C["crimson"]))
    s.append(text(1160, 657, "34.2M → 19.2M fails 4/6", size=8.8, cls="t-mono", fill=C["crimson"]))
    s.append(text(1160, 673, "ΔC −0.0064 to −0.0092", size=8.8, cls="t-mono", fill=C["ink2"]))
    s.append(text(1160, 689, "ΔLPIPS +0.0044 to +0.0108", size=8.5, cls="t-mono", fill=C["ink2"]))

    s.append("</svg>\n")
    out_path = os.path.join(OUT_DIR, "fig3_mechanistic_evidence_en.svg")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("".join(s))
    print("Wrote", out_path)


# =============================================================================
# FIGURE 4: F1 ARTIST-HOLDOUT-750 & RTX 3060/4090 EFFICIENCY BREAKDOWN
# =============================================================================
def build_fig4_f1_deploy():
    W, H = 1380, 595
    s = [svg_header(W, H, "Independent Artist-Holdout-750 Generalization & RTX 3060/4090 Stage Latency")]

    s.append(text(30, 32, "Independent Unseen-Artist Generalization (F1 Artist-Holdout-750) & Hardware Efficiency", size=17.5, cls="t-title"))
    s.append(text(30, 52, "Fresh 2026-11-30 F1 benchmark (38 held-out artists, 29 non-Core-5 movements, zero overlap) & RTX 3060 12GB CUDA-event profiling", size=11.5, cls="t-sub"))
    s.append(line(30, 64, W - 30, 64, stroke=C["line"], sw=1.0))

    # ---------------- LEFT PANEL: F1 ARTIST-HOLDOUT-750 ----------------
    x0, y0, pw, ph = 82, 106, 560, 386
    s.append(text(x0, y0 - 14, "(a) F1 Artist-Holdout-750 (n=750, 38 Unseen Artists): Content vs. Target Top-1", size=12.4, cls="t-lbl", fill=C["navy"]))
    s.append(rect(x0, y0, pw, ph, fill=C["paper"], stroke=C["line"], sw=1.1, rx=4))

    xmin, xmax, ymin, ymax = 0.35, 0.90, 35.0, 100.0
    def sx(v): return x0 + (v - xmin) / (xmax - xmin) * pw
    def sy(v): return y0 + ph - (v - ymin) / (ymax - ymin) * ph

    for xt in [0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
        gx = sx(xt)
        s.append(line(gx, y0, gx, y0 + ph, stroke=C["grid"], sw=0.9))
        s.append(text(gx, y0 + ph + 18, f"{xt:.2f}", size=10.2, cls="t-mono", anchor="middle", fill=C["muted"]))
    for yt in [40, 50, 60, 70, 80, 90, 100]:
        gy = sy(yt)
        s.append(line(x0, gy, x0 + pw, gy, stroke=C["grid"], sw=0.9))
        s.append(text(x0 - 10, gy + 4, f"{yt}%", size=10.2, cls="t-mono", anchor="end", fill=C["muted"]))

    s.append(text(x0 + pw / 2, y0 + ph + 39, "DINO-C Content Preservation ↑", size=11.5, cls="t-lbl", anchor="middle", fill=C["ink2"]))
    s.append(f'  <text x="{x0 - 50}" y="{y0 + ph/2}" font-size="11.5" class="t-lbl" fill="{C["ink2"]}" text-anchor="middle" transform="rotate(-90 {x0-50} {y0+ph/2})">CSD Target Top-1 Accuracy (%) ↑</text>\n')

    f1_e = [("λ=.50", 0.8640, 47.20), ("λ=.75", 0.7945, 54.93), ("λ=1.0", 0.6304, 73.07)]
    f1_p = [("s=.60", 0.8210, 54.13), ("s=.85", 0.7071, 63.07), ("s=1.0", 0.5975, 72.13), ("s=1.5", 0.3987, 93.87)]
    f1_one = [("τ=.65", 0.7254, 42.27), ("τ=.50", 0.5181, 56.93), ("τ=.35", 0.3976, 66.00)]
    f1_ext = [
        ("StyTr²",       0.7657, 50.93, C["slate"],   (-10, 14, "end")),
        ("AesPA",        0.5967, 43.47, C["amber"],   (10, 4, "start")),
        ("StyleGallery", 0.6994, 53.47, C["crimson"], (-10, 10, "end")),
    ]

    s.append(f'  <polyline points="{" ".join(f"{sx(r[1]):.1f},{sy(r[2]):.1f}" for r in f1_one)}" fill="none" stroke="{C["plum"]}" stroke-width="2.0" stroke-dasharray="5,4"/>\n')
    for lbl, dc, t1 in f1_one:
        cx, cy = sx(dc), sy(t1)
        s.append(f'  <rect x="{cx-4.2:.1f}" y="{cy-4.2:.1f}" width="8.4" height="8.4" fill="#FFFFFF" stroke="{C["plum"]}" stroke-width="2.0" transform="rotate(45 {cx:.1f} {cy:.1f})"/>\n')
        s.append(text(cx - 8, cy + 13, lbl, size=9.0, cls="t-mono", anchor="end", fill=C["plum"]))

    s.append(f'  <polyline points="{" ".join(f"{sx(r[1]):.1f},{sy(r[2]):.1f}" for r in f1_e)}" fill="none" stroke="{C["teal"]}" stroke-width="2.5"/>\n')
    e_pos = {"λ=.50": (-8, 16, "end"), "λ=.75": (9, 13, "start"), "λ=1.0": (9, -6, "start")}
    for lbl, dc, t1 in f1_e:
        cx, cy = sx(dc), sy(t1)
        s.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.0" fill="{C["teal"]}" stroke="#FFFFFF" stroke-width="1.5"/>\n')
        dx, dy, anc = e_pos[lbl]
        s.append(text(cx + dx, cy + dy, lbl, size=9.2, cls="t-mono", anchor=anc, fill=C["teal"]))

    s.append(f'  <polyline points="{" ".join(f"{sx(r[1]):.1f},{sy(r[2]):.1f}" for r in f1_p)}" fill="none" stroke="{C["navy"]}" stroke-width="3.0"/>\n')
    p_pos = {"s=.60": (10, -6, "start"), "s=.85": (10, -9, "start"), "s=1.0": (-10, 14, "end"), "s=1.5": (10, 4, "start")}
    for lbl, dc, t1 in f1_p:
        cx, cy = sx(dc), sy(t1)
        s.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.8" fill="{C["navy"]}" stroke="#FFFFFF" stroke-width="1.7"/>\n')
        dx, dy, anc = p_pos[lbl]
        s.append(text(cx + dx, cy + dy, lbl, size=9.3, cls="t-mono", anchor=anc, fill=C["navy"]))

    for name, dc, t1, col, (dx, dy, anc) in f1_ext:
        cx, cy = sx(dc), sy(t1)
        s.append(f'  <polygon points="{cx:.1f},{cy-6.8:.1f} {cx-6.0:.1f},{cy+5.0:.1f} {cx+6.0:.1f},{cy+5.0:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="1.3"/>\n')
        s.append(text(cx + dx, cy + dy, name, size=9.8, cls="t-lbl", anchor=anc, fill=col))

    s.append(rect(x0 + 276, y0 + 14, 270, 110, fill="#FFFFFF", stroke=C["navy"], sw=1.1, rx=6, extra='fill-opacity="0.96"'))
    s.append(text(x0 + 288, y0 + 32, "Equal-Content Paired Bootstrap (95% CI)", size=9.6, cls="t-lbl", fill=C["navy"]))
    s.append(text(x0 + 288, y0 + 50, "P vs StyleGallery: +10.24pp [+6.8, +13.4]", size=9.0, cls="t-mono", fill=C["navy"]))
    s.append(text(x0 + 288, y0 + 65, "  ΔDINO-S +0.0023 (tied) | ΔLPIPS −0.018", size=8.8, cls="t-body", fill=C["ink2"]))
    s.append(text(x0 + 288, y0 + 82, "P vs AesPA:  +28.75pp | ΔS +0.1092", size=9.0, cls="t-mono", fill=C["teal"]))
    s.append(text(x0 + 288, y0 + 98, "P vs StyTr²: +7.54pp  | ΔS +0.0555", size=9.0, cls="t-mono", fill=C["teal"]))
    s.append(text(x0 + 288, y0 + 114, "Causal Wrong Control: +60.8pp (72.1 vs 11.3%)", size=8.7, cls="t-small", fill=C["amber"]))

    # ---------------- RIGHT PANEL: RTX 3060 STAGE BREAKDOWN & THROUGHPUT ----------------
    rx0, ry0, rw = 700, 106, 650
    s.append(text(rx0, ry0 - 14, "(b) RTX 3060 12GB Stage Latency Breakdown & Verified End-to-End Throughput", size=12.4, cls="t-lbl", fill=C["navy"]))
    s.append(rect(rx0, ry0, rw, 386, fill=C["paper"], stroke=C["line"], sw=1.1, rx=4))

    s.append(text(rx0 + 18, ry0 + 26, "CUDA-Event Stage Decomposition (RTX 3060 12GB, compile_ps, CPU RGB→RGB)", size=10.6, cls="t-lbl", fill=C["ink"]))

    e_b1 = [("A0 Enc", 73.71, C["slate"]), ("S10B Dec", 31.13, C["plum"]), ("E-Core", 5.43, C["teal"]), ("Cond+Xfer", 4.38, C["amber"])]
    p_b1 = [("A0 Enc", 73.96, C["slate"]), ("P-Core", 114.86, C["navy"]), ("S10B Dec", 31.05, C["plum"]), ("E-Core", 5.24, C["teal"]), ("Cond/A3", 4.12, C["amber"])]
    max_ms = 248.0
    bar_x = rx0 + 116
    bar_w = 452

    for idx, (row_lbl, total_lbl, segs) in enumerate([
        ("E-Only (B1)", "115.2 ms", e_b1),
        ("E→A3→P (B1)", "230.1 ms", p_b1),
    ]):
        by = ry0 + 46 + idx * 54
        s.append(text(bar_x - 10, by + 20, row_lbl, size=10.2, cls="t-lbl", anchor="end", fill=C["ink"]))
        cur_x = bar_x
        for slbl, ms, col in segs:
            sw_px = (ms / max_ms) * bar_w
            s.append(rect(cur_x, by + 2, sw_px, 28, fill=col, stroke="#FFFFFF", sw=1.0, rx=2))
            if sw_px > 50:
                s.append(text(cur_x + sw_px / 2, by + 20, f"{ms:.1f}ms", size=9.2, cls="t-mono", anchor="middle", fill="#FFFFFF"))
            cur_x += sw_px
        s.append(text(cur_x + 8, by + 20, total_lbl, size=9.8, cls="t-mono", fill=C["ink"]))

    leg_y = ry0 + 158
    for lx, col, txt in [
        (rx0 + 20,  C["slate"], "A0 Enc (64.3% / 32.3%)"),
        (rx0 + 184, C["navy"],  "P-Core (50.1%)"),
        (rx0 + 302, C["plum"],  "S10B Dec (27.2% / 13.5%)"),
        (rx0 + 478, C["teal"],  "E-Core (4.7% / 2.3%)"),
    ]:
        s.append(rect(lx, leg_y - 9, 10, 10, fill=col, stroke="none", rx=2))
        s.append(text(lx + 15, leg_y, txt, size=9.1, cls="t-body", fill=C["ink2"]))
    s.append(text(rx0 + 20, leg_y + 18, "■ Analytic A3 = 0.21 ms (0.09% share) + Conditioning CNX/Stiefel = 2.35 ms (1.02%) + H2D/D2H = 1.49 ms", size=9.0, cls="t-small", fill=C["amber"]))

    s.append(line(rx0 + 18, ry0 + 190, rx0 + rw - 18, ry0 + 190, stroke=C["grid"], sw=1.0))

    s.append(text(rx0 + 18, ry0 + 214, "Accepted Warm Throughput Comparison (RGB→RGB img/s ↑, 6/6 Quality Gate Verified)", size=10.6, cls="t-lbl", fill=C["ink"]))
    tp_rows = [
        ("4090 E-Only (B16)",       33.10, C["teal"],     "30.2ms (77.1 cached)"),
        ("3060 A0-TRT E-Only (B4)", 16.35, C["teal"],     "61.2ms (6/6 PASS)"),
        ("4090 E→A3→P (B16)",       14.30, C["navy"],     "69.8ms (6.52 GB)"),
        ("3060 PyTorch-Opt E (B2)", 12.31, C["teal_mid"], "81.2ms (6/6 PASS)"),
        ("3060 A0-TRT E→P (B4)",     6.22, C["navy"],     "160.9ms (6/6 PASS)"),
        ("3060 PyTorch-Opt P (B4)",  5.49, C["navy_mid"], "182.0ms (6/6 PASS)"),
        ("StyleGallery (Heavy Ref)", 0.033,C["crimson"],  "30,400ms (0.03 img/s)"),
    ]
    tx = rx0 + 174
    tw = 250
    for i, (lbl, ips, col, note) in enumerate(tp_rows):
        ty = ry0 + 228 + i * 21.5
        s.append(text(tx - 8, ty + 12, lbl, size=9.4, cls="t-body", anchor="end", fill=C["ink"]))
        s.append(rect(tx, ty + 2, tw, 13, fill="#ECEFF4", stroke="none", rx=2.5))
        bw_t = max(3.5, (ips / 35.0) * tw)
        s.append(rect(tx, ty + 2, bw_t, 13, fill=col, stroke="none", rx=2.5))
        s.append(text(tx + tw + 8, ty + 12, f"{ips:5.2f} ({note})" if ips >= 0.1 else f" 0.03 ({note})", size=8.7, cls="t-mono", fill=col))

    ly = 560
    s.append(rect(82, ly - 18, 1268, 34, fill=C["panel"], stroke=C["line"], sw=1.0, rx=6))
    s.append(text(716, ly + 3, "F1 Key Finding: Closed-set CLEAVE generalizes to 38 unseen source artists (+10.24pp vs StyleGallery at matched content); 3060 bottlenecks are A0 (64%) & P-Core (50%), with A3 < 0.1%.", size=10.1, cls="t-body", anchor="middle", fill=C["ink"]))

    s.append("</svg>\n")
    out_path = os.path.join(OUT_DIR, "fig4_f1_and_deploy_en.svg")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("".join(s))
    print("Wrote", out_path)


if __name__ == "__main__":
    build_fig1_architecture()
    build_fig2_pareto()
    build_fig3_mechanistic()
    build_fig4_f1_deploy()
    print("All 4 refined English SVG figures regenerated cleanly.")
