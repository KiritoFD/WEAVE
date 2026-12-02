#!/usr/bin/env python3
"""
Build a self-contained, 16:9 widescreen top-conference academic presentation deck
for CLEAVE (V35 Final + 167-pt Dense Sweep + R3 S1-S3 + F1 Artist-Holdout-750).

Output: present/cleave_presentation.html
Design standard: CVPR / ICCV / NeurIPS Keynote — editorial ivory canvas, crisp serif+sans
typography (Noto Serif SC / Noto Sans SC / Plus Jakarta Sans / JetBrains Mono), three-line
academic booktabs tables, real artwork visual comparisons, and inlined English vector SVGs.
"""

import base64
import os
import re

PRESENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(PRESENT_DIR, "figures")
ASSET_DIR = os.path.join(PRESENT_DIR, "assets")
OUT_HTML = os.path.join(PRESENT_DIR, "cleave_presentation.html")


def load_inline_svg(filename: str, prefix: str) -> str:
    path = os.path.join(FIG_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    raw = re.sub(r"<\?xml[^>]*\?>\s*", "", raw)
    # Namespace internal IDs (markers, filters, gradients, clipPaths) so multiple inlined SVGs never collide
    ids = set(re.findall(r'\bid="([^"]+)"', raw))
    for oid in ids:
        nid = f"{prefix}-{oid}"
        raw = raw.replace(f'id="{oid}"', f'id="{nid}"')
        raw = raw.replace(f"url(#{oid})", f"url(#{nid})")
        raw = raw.replace(f'href="#{oid}"', f'href="#{nid}"')
    raw = re.sub(
        r'<svg\s+[^>]*viewBox="([^"]+)"[^>]*>',
        r'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="\1" class="fig-svg">',
        raw,
        count=1,
    )
    return raw


def img_uri(filename: str) -> str:
    path = os.path.join(ASSET_DIR, filename)
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build() -> None:
    svg_arch = load_inline_svg("fig2_cleave_architecture_en.svg", "f2")
    svg_pareto = load_inline_svg("fig1_pareto_triptych_en.svg", "f1")
    svg_mech = load_inline_svg("fig3_mechanistic_evidence_en.svg", "f3")
    svg_f1 = load_inline_svg("fig4_f1_and_deploy_en.svg", "f4")

    t_src = img_uri("thumb_src.png")
    t_ref = img_uri("thumb_ref_ukiyo.png")
    t_y = img_uri("thumb_luma_y.png")
    t_c64 = img_uri("thumb_lcn_c64.png")
    t_q32 = img_uri("thumb_stiefel_q32.png")
    t_e075 = img_uri("thumb_out_e075.png")
    t_p100 = img_uri("thumb_out_p100.png")
    t_p150 = img_uri("thumb_out_p150.png")

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CLEAVE — 阶段非对称信息控制与双核潜空间画作风格迁移</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Noto+Sans+SC:wght@400;500;600;700&family=Noto+Serif+SC:wght@600;700&family=Plus+Jakarta+Sans:wght@500;600;700&display=swap" rel="stylesheet" />
  <style>
    :root {{
      --canvas: #E6E2DA;
      --paper: #FCFAF6;
      --surface: #FFFFFF;
      --tint: #F5F2EC;
      --ink: #12151C;
      --ink2: #363D4A;
      --muted: #666F7D;
      --rule: #D8D2C6;
      --rule-strong: #1B2433;
      --navy: #1B365D;
      --navy-soft: #EEF3F9;
      --teal: #0F766E;
      --teal-soft: #EAF5F3;
      --amber: #B45309;
      --amber-soft: #FCF3E8;
      --crimson: #9F1239;
      --crimson-soft: #FBEFF2;
      --plum: #6D28D9;
      --plum-soft: #F3EEFC;
      --font-serif: "Noto Serif SC", "Source Han Serif SC", "Songti SC", Georgia, serif;
      --font-sans: "Plus Jakarta Sans", "Noto Sans SC", "PingFang SC", "Microsoft YaHei", sans-serif;
      --font-mono: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
    }}

    * {{ box-sizing: border-box; margin: 0; padding: 0; }}

    html, body {{
      width: 100%;
      height: 100%;
      background: var(--canvas);
      color: var(--ink);
      font-family: var(--font-sans);
      overflow: hidden;
      -webkit-font-smoothing: antialiased;
    }}

    #stage {{
      position: relative;
      width: 100vw;
      height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 18px 22px 54px;
    }}

    .slide {{
      display: none;
      width: 1280px;
      height: 720px;
      background: var(--paper);
      border: 1px solid #CFC8BC;
      box-shadow: 0 24px 60px rgba(15, 22, 34, 0.14);
      position: relative;
      overflow: hidden;
      transform-origin: center center;
      flex-direction: column;
      padding: 36px 50px 28px;
    }}

    .slide.active {{ display: flex; }}

    /* Cover Slide */
    .slide.cover {{
      background: var(--paper);
      padding: 34px 52px 28px;
      justify-content: space-between;
    }}

    .cover-top-rule {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1.5px solid var(--rule-strong);
      padding-bottom: 10px;
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: var(--muted);
      flex-shrink: 0;
    }}

    .cover-grid {{
      display: grid;
      grid-template-columns: 1.44fr 0.78fr;
      gap: 36px;
      align-items: center;
      flex: 1;
      min-height: 0;
      padding: 12px 0;
    }}

    .cover-kicker {{
      font-size: 11.5px;
      font-weight: 700;
      letter-spacing: 0.15em;
      text-transform: uppercase;
      color: var(--teal);
      margin-bottom: 10px;
    }}

    .cover-title {{
      font-family: var(--font-serif);
      font-size: 36px;
      font-weight: 700;
      line-height: 1.24;
      color: var(--ink);
      letter-spacing: -0.01em;
      margin-bottom: 12px;
    }}

    .cover-en {{
      font-size: 15px;
      line-height: 1.48;
      color: var(--ink2);
      font-style: italic;
      margin-bottom: 18px;
      max-width: 660px;
    }}

    .cover-acronym {{
      font-size: 12.8px;
      line-height: 1.58;
      color: var(--muted);
      border-top: 1px solid var(--rule);
      padding-top: 12px;
    }}

    .cover-acronym strong {{ color: var(--navy); font-weight: 700; }}

    .cover-plate {{
      background: var(--surface);
      border: 1px solid var(--rule);
      padding: 12px 14px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}

    .plate-label-row {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      font-size: 10.5px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--muted);
      border-bottom: 1px solid #EAE5DC;
      padding-bottom: 6px;
    }}

    .plate-grid {{
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 9px;
    }}

    .plate-cell {{
      display: flex;
      flex-direction: column;
      gap: 4px;
    }}

    .plate-cell img {{
      width: 100%;
      height: 156px;
      object-fit: cover;
      border: 1px solid #DDD7CC;
      display: block;
    }}

    .plate-cap {{
      display: flex;
      justify-content: space-between;
      font-size: 10.5px;
      color: var(--ink2);
      font-variant-numeric: tabular-nums;
    }}

    .plate-cap strong {{ color: var(--navy); font-weight: 700; }}
    .plate-cap .teal {{ color: var(--teal); font-weight: 700; }}

    .cover-metrics {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      border-top: 1.5px solid var(--rule-strong);
      border-bottom: 1px solid var(--rule);
      padding: 10px 0;
      gap: 18px;
      flex-shrink: 0;
    }}

    .cm-item {{
      border-right: 1px solid var(--rule);
      padding-right: 16px;
    }}
    .cm-item:last-child {{ border-right: none; padding-right: 0; }}
    .cm-val {{
      font-family: var(--font-mono);
      font-size: 24px;
      font-weight: 600;
      color: var(--navy);
      font-variant-numeric: tabular-nums;
      line-height: 1.15;
    }}
    .cm-val.teal {{ color: var(--teal); }}
    .cm-label {{
      font-size: 11.5px;
      color: var(--muted);
      margin-top: 4px;
      line-height: 1.35;
    }}

    /* Standard Slide Header */
    .kicker-bar {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      border-bottom: 1px solid var(--rule);
      padding-bottom: 8px;
      margin-bottom: 14px;
      flex-shrink: 0;
    }}

    .kicker {{
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: var(--muted);
    }}

    .slide-idx {{
      font-family: var(--font-mono);
      font-size: 11.5px;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }}

    .slide-title {{
      font-family: var(--font-serif);
      font-size: 27px;
      font-weight: 700;
      line-height: 1.24;
      color: var(--ink);
      margin-bottom: 4px;
      flex-shrink: 0;
    }}

    .slide-sub {{
      font-size: 13.5px;
      color: var(--ink2);
      line-height: 1.48;
      margin-bottom: 14px;
      flex-shrink: 0;
    }}

    .body {{
      flex: 1;
      display: flex;
      flex-direction: column;
      min-height: 0;
      gap: 12px;
    }}

    .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; flex: 1; min-height: 0; }}
    .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; flex: 1; min-height: 0; }}
    .grid-2-asym {{ display: grid; grid-template-columns: 1.12fr 0.88fr; gap: 20px; flex: 1; min-height: 0; }}

    .card {{
      background: var(--surface);
      border: 1px solid var(--rule);
      border-top: 3px solid var(--navy);
      padding: 16px 18px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .card.teal {{ border-top-color: var(--teal); }}
    .card.amber {{ border-top-color: var(--amber); }}
    .card.crimson {{ border-top-color: var(--crimson); }}
    .card.plum {{ border-top-color: var(--plum); }}

    .card-kicker {{
      font-family: var(--font-mono);
      font-size: 10.5px;
      font-weight: 600;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--muted);
    }}
    .card.teal .card-kicker {{ color: var(--teal); }}
    .card.amber .card-kicker {{ color: var(--amber); }}
    .card.crimson .card-kicker {{ color: var(--crimson); }}
    .card.plum .card-kicker {{ color: var(--plum); }}

    .card h3 {{
      font-family: var(--font-serif);
      font-size: 16.5px;
      font-weight: 700;
      color: var(--ink);
      line-height: 1.3;
    }}

    .card p, .card li {{
      font-size: 13px;
      line-height: 1.56;
      color: var(--ink2);
    }}

    .card ul {{ padding-left: 16px; display: flex; flex-direction: column; gap: 5px; }}

    .big-num {{
      font-family: var(--font-mono);
      font-size: 28px;
      font-weight: 600;
      color: var(--navy);
      font-variant-numeric: tabular-nums;
      line-height: 1.15;
    }}
    .big-num.crimson {{ color: var(--crimson); }}
    .big-num.teal {{ color: var(--teal); }}
    .big-num.amber {{ color: var(--amber); }}

    .eq-box {{
      background: var(--tint);
      border-top: 1px solid var(--rule);
      border-bottom: 1px solid var(--rule);
      padding: 10px 14px;
      font-family: "Times New Roman", "Noto Serif SC", Georgia, serif;
      font-size: 15px;
      color: var(--ink);
      text-align: center;
      line-height: 1.45;
    }}

    table.booktabs {{
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
      font-variant-numeric: tabular-nums;
      background: var(--surface);
      border-top: 1.8px solid var(--rule-strong);
      border-bottom: 1.8px solid var(--rule-strong);
    }}

    table.booktabs thead th {{
      background: var(--tint);
      color: var(--ink);
      font-weight: 700;
      text-align: left;
      padding: 7px 8px;
      border-bottom: 1px solid var(--rule-strong);
      white-space: nowrap;
      font-size: 11.5px;
    }}

    table.booktabs thead th.num,
    table.booktabs tbody td.num {{
      text-align: right;
      font-family: var(--font-mono);
      font-size: 11.5px;
    }}

    table.booktabs tbody td {{
      padding: 5.5px 8px;
      border-bottom: 1px solid #ECE7DE;
      color: var(--ink2);
    }}

    table.booktabs tbody tr.group-sep td {{
      border-top: 1px solid #BDB5A7;
    }}

    table.booktabs tbody tr.hl-teal td {{
      background: #EFF8F6;
      color: var(--ink);
      font-weight: 600;
    }}

    table.booktabs tbody tr.hl-navy td {{
      background: #EEF3FA;
      color: var(--navy);
      font-weight: 600;
    }}

    .fig-frame {{
      flex: 1;
      min-height: 0;
      background: var(--surface);
      border: 1px solid var(--rule);
      padding: 8px 10px;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
    }}

    .fig-svg {{
      width: 100%;
      height: 100%;
      max-height: 100%;
      object-fit: contain;
      display: block;
    }}

    .caption-bar {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      font-size: 12px;
      color: var(--ink2);
      border-top: 1px solid var(--rule);
      padding-top: 8px;
      flex-shrink: 0;
      line-height: 1.42;
    }}

    .caption-bar strong {{ color: var(--navy); }}

    .visual-strip {{
      display: grid;
      grid-template-columns: repeat(5, 1fr);
      gap: 12px;
      background: var(--surface);
      border: 1px solid var(--rule);
      padding: 14px;
    }}

    .vs-item {{
      display: flex;
      flex-direction: column;
      gap: 6px;
    }}

    .vs-item img {{
      width: 100%;
      aspect-ratio: 1 / 1;
      object-fit: cover;
      border: 1px solid #D5CEC2;
      display: block;
    }}

    .vs-item.active-teal img {{ border: 2px solid var(--teal); }}
    .vs-item.active-navy img {{ border: 2px solid var(--navy); }}

    .vs-title {{
      font-size: 12px;
      font-weight: 700;
      color: var(--ink);
    }}

    .vs-meta {{
      font-family: var(--font-mono);
      font-size: 10.5px;
      color: var(--muted);
      line-height: 1.35;
    }}

    .mini-strip {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 10px;
      margin-top: 4px;
    }}
    .mini-strip .ms-cell {{
      display: flex;
      flex-direction: column;
      gap: 4px;
    }}
    .mini-strip img {{
      width: 100%;
      aspect-ratio: 1 / 1;
      object-fit: cover;
      border: 1px solid var(--rule);
    }}
    .mini-strip span {{
      font-family: var(--font-mono);
      font-size: 10.5px;
      color: var(--ink2);
      text-align: center;
    }}

    .slide-foot {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-top: 10px;
      padding-top: 6px;
      border-top: 1px solid #EAE5DC;
      font-size: 10.5px;
      color: var(--muted);
      flex-shrink: 0;
    }}

    #dock {{
      position: fixed;
      bottom: 10px;
      left: 50%;
      transform: translateX(-50%);
      background: rgba(20, 24, 32, 0.92);
      color: #F4F6F9;
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 6px 14px;
      border-radius: 6px;
      font-size: 12px;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
      z-index: 40;
      backdrop-filter: blur(8px);
    }}

    #dock button {{
      background: transparent;
      color: #E2E8F0;
      border: 1px solid rgba(255, 255, 255, 0.16);
      border-radius: 4px;
      padding: 4px 10px;
      font-size: 11.5px;
      cursor: pointer;
      font-family: var(--font-sans);
    }}
    #dock button:hover {{ background: rgba(255, 255, 255, 0.12); color: #FFFFFF; }}
    #dock .counter {{
      font-family: var(--font-mono);
      font-size: 12px;
      min-width: 54px;
      text-align: center;
      font-variant-numeric: tabular-nums;
      color: #CBD5E1;
    }}

    #progress {{
      position: fixed;
      top: 0;
      left: 0;
      height: 3px;
      background: var(--teal);
      transition: width 0.22s ease;
      z-index: 50;
    }}

    #overview {{
      position: fixed;
      inset: 0;
      background: rgba(15, 20, 28, 0.92);
      display: none;
      flex-direction: column;
      padding: 28px 36px;
      z-index: 60;
      overflow-y: auto;
    }}
    #overview.open {{ display: flex; }}
    .ov-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      color: #F8FAFC;
      margin-bottom: 18px;
      border-bottom: 1px solid rgba(255,255,255,0.14);
      padding-bottom: 12px;
    }}
    .ov-grid {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 14px;
    }}
    .ov-card {{
      background: #1C2330;
      border: 1px solid rgba(255,255,255,0.14);
      padding: 14px;
      color: #E2E8F0;
      cursor: pointer;
      text-align: left;
      border-radius: 4px;
    }}
    .ov-card:hover, .ov-card.current {{
      border-color: #2DD4BF;
      background: #232D3F;
    }}
    .ov-num {{
      font-family: var(--font-mono);
      font-size: 11px;
      color: #5EEAD4;
      margin-bottom: 4px;
    }}
    .ov-title {{
      font-size: 13px;
      font-weight: 600;
      line-height: 1.4;
    }}

    @media print {{
      @page {{ size: 1280px 720px landscape; margin: 0; }}
      html, body {{ background: #FFFFFF; overflow: visible; height: auto; }}
      #stage {{ display: block; padding: 0; height: auto; width: auto; }}
      #dock, #progress, #overview {{ display: none !important; }}
      .slide {{
        display: flex !important;
        transform: none !important;
        box-shadow: none;
        border: none;
        page-break-after: always;
        break-after: page;
      }}
    }}
  </style>
</head>
<body>
  <div id="progress"></div>
  <div id="stage">

    <!-- ==================== SLIDE 1: COVER ==================== -->
    <section class="slide cover active" data-title="CLEAVE 论文报告封面">
      <div class="cover-top-rule">
        <span>CLEAVE · V35 FINAL + 167-PT DENSE SWEEP + F1 ARTIST-HOLDOUT-750</span>
        <span>ACADEMIC PRESENTATION · 2026</span>
      </div>

      <div class="cover-grid">
        <div>
          <div class="cover-kicker">Stage-Asymmetric Information Control</div>
          <h1 class="cover-title">CLEAVE：面向轻量化潜空间画作风格迁移的阶段非对称信息控制与双核流传输</h1>
          <p class="cover-en">CLEAVE: Stage-Asymmetric Information Control and Dual-Core Latent Flow Transport for Efficient Artistic Style Transfer</p>
          <div class="cover-acronym">
            <strong>CLEAVE</strong> — <strong>C</strong>ontinuous <strong>L</strong>atent <strong>E</strong>diting and <strong>A</strong>bstraction <strong>V</strong>elocity <strong>E</strong>ngine<br />
            生成与解码核心仅 <strong>66.33M</strong>（全常驻 112.84M）· 推理零 DINOv2 依赖 · 消费级 12GB RTX 3060 过全部 6/6 质量非劣效门
          </div>
        </div>

        <div class="cover-plate">
          <div class="plate-label-row">
            <span>REAL PIPELINE OUTPUTS · 512×512</span>
            <span>MADONNA (1485) → UKIYO-E</span>
          </div>
          <div class="plate-grid">
            <div class="plate-cell">
              <img src="{t_src}" alt="Source painting" />
              <div class="plate-cap"><strong>Source x_s</strong><span>Early Ren.</span></div>
            </div>
            <div class="plate-cell">
              <img src="{t_e075}" alt="E-Core lambda 0.75" />
              <div class="plate-cap"><span class="teal">E-Core λ=0.75</span><span>1-NFE · 33.1/s</span></div>
            </div>
            <div class="plate-cell">
              <img src="{t_p100}" alt="E-A3-P s 1.00" />
              <div class="plate-cap"><strong>E→A3→P s=1.00</strong><span>Top-1 69.7%</span></div>
            </div>
            <div class="plate-cell">
              <img src="{t_p150}" alt="E-A3-P s 1.50" />
              <div class="plate-cap"><strong>E→A3→P s=1.50</strong><span>Top-1 91.2%</span></div>
            </div>
          </div>
        </div>
      </div>

      <div class="cover-metrics">
        <div class="cm-item">
          <div class="cm-val">66.33M</div>
          <div class="cm-label">生成 + 解码总参数<br />全常驻 112.84M · 零 DINOv2</div>
        </div>
        <div class="cm-item">
          <div class="cm-val teal">91.17%</div>
          <div class="cm-label">Cross600 CSD Top-1<br />反事实错标签对照仅 1.50%</div>
        </div>
        <div class="cm-item">
          <div class="cm-val">+10.24pp</div>
          <div class="cm-label">Artist-Holdout-750 vs StyleGallery<br />95% CI [+6.81, +13.44]pp · DINO-S 追平</div>
        </div>
        <div class="cm-item">
          <div class="cm-val teal">33.1 / 16.4</div>
          <div class="cm-label">暖机吞吐 (img/s · E-Only)<br />RTX 4090 / RTX 3060 A0-TRT B4</div>
        </div>
      </div>
    </section>

    <!-- ==================== SLIDE 2: THREE PARADOXES ==================== -->
    <section class="slide" data-title="核心问题：三大阶段非对称悖论">
      <div class="kicker-bar">
        <span class="kicker">01 · MOTIVATION &amp; DIAGNOSIS</span>
        <span class="slide-idx">02 / 12</span>
      </div>
      <h2 class="slide-title">核心机理发现：更大的容量反而会保留错误的信息</h2>
      <p class="slide-sub">在潜空间艺术风格迁移中，盲目扩容与保持全分辨率通路在三个阶段诱发截然不同的结构性失败，催生“阶段非对称信息控制”范式。</p>

      <div class="body">
        <div class="grid-3">
          <div class="card crimson">
            <div class="card-kicker">PARADOX I · LATENT TRANSPORT</div>
            <h3>自配对流网络 260× 扩容悖论</h3>
            <div class="big-num crimson">10.67% → 6.67%</div>
            <ul>
              <li>将单流 U-Net 扩容 <strong>260×</strong>（0.13M → 34.2M）：无源图纯噪声生成（τ₀=0）Top-1 由 20.0% 升至 <strong>49.3%</strong>。</li>
              <li>但切入保结构跨画派编辑点（SDEdit τ₀=0.7）时，跨画派 Top-1 反由 10.67% <strong>倒退至 6.67%</strong>，高达 <strong>59%</strong> 被锁回源画派。</li>
              <li><strong>命题 2 机理</strong>：高容量网络更精确拟合高 τ₀ 贝叶斯源域吸引盆。</li>
            </ul>
          </div>

          <div class="card amber">
            <div class="card-kicker">PARADOX II · CONDITIONING LEAK</div>
            <h3>灰度与对角白化的二阶 Gram 泄漏</h3>
            <div class="big-num amber">95.67% → 20.67%</div>
            <ul>
              <li>即使转为灰度并做 PCA-32 降维或逐通道对角白化，线性 5 类画派探针仍可仅靠 32×32 <strong>二阶通道协方差（Gram）</strong>准确识别源画派（95.00%–95.67%）。</li>
              <li>常规白化只归一化对角方差，放任非对角协方差持续向生成器回灌源画派指纹。</li>
              <li><strong>Filter I 解法</strong>：Stiefel 极分解商投影严格钳制 Gram = I₃₂。</li>
            </ul>
          </div>

          <div class="card teal">
            <div class="card-kicker">PARADOX III · ENCODER VS DECODER</div>
            <h3>编解码压缩的极端阶段非对称性</h3>
            <div class="big-num teal">+7.33–12.17pp</div>
            <ul>
              <li><strong>编码器压缩失败</strong>：将 A0（34.16M）裁至 19.23M（<code>enc20</code>），在 test750 高内容点诱发显著内容与 LPIPS 退化，<strong>4/6 质量门被拒</strong>。</li>
              <li><strong>解码器裁剪增效</strong>：将 49.49M SD-VAE 解码器按 Taylor 剪枝裁剪 <strong>78.5% 参数</strong>得 <code>S10B</code>（10.66M），固定潜变量下 <strong>3.43× 提速且 Top-1 净升 +7.3–12.2pp</strong>。</li>
            </ul>
          </div>
        </div>

        <div class="caption-bar">
          <div><strong>设计总纲</strong>：编码端坚守全容量（A0）→ 条件端精确去二阶 Gram（Stiefel）→ 传输端双核解耦打破源锁定（E→A3→P）→ 解码端激进裁剪（S10B）。</div>
          <div style="font-family:var(--font-mono);color:var(--navy);font-weight:600;">4 STAGES · ASYMMETRIC CAPACITY</div>
        </div>
      </div>
    </section>

    <!-- ==================== SLIDE 3: MAIN ARCHITECTURE (FIG 2) ==================== -->
    <section class="slide" data-title="CLEAVE 总体架构（论文图 2 精修英文版）">
      <div class="kicker-bar">
        <span class="kicker">02 · SYSTEM ARCHITECTURE (PUBLICATION FIG. 2)</span>
        <span class="slide-idx">03 / 12</span>
      </div>
      <h2 class="slide-title">CLEAVE 选择性信息过滤与双核 E/P 架构（英文大字版矢量图）</h2>
      <p class="slide-sub">完整呈现 Stage 0 全保真编码、Filter I 零 DINOv2 Stiefel 商投影与 K=8 路由、Filter II 双核传输及 Filter III S10B 解码，全部缩略图均为实测真实画作与特征图。</p>

      <div class="body">
        <div class="fig-frame">
          {svg_arch}
        </div>
        <div class="caption-bar">
          <div><strong>路径分工</strong>：高内容模式（λ ≤ 0.75）仅运行单步 <code>E-Core</code>（1-NFE，零 P 调用）；深度重绘模式经 0.21 ms <code>Analytic A3</code> 交由去 64²/32² 高频跳连的 <code>P-Core</code>（7×4+1=29 次流评估）。</div>
          <div style="font-family:var(--font-mono);color:var(--teal);font-weight:600;">GEN+DEC 66.33M · ZERO DINOV2</div>
        </div>
      </div>
    </section>

    <!-- ==================== SLIDE 4: FILTER I STIEFEL ==================== -->
    <section class="slide" data-title="Filter I：零 DINOv2 Stiefel 极分解商投影">
      <div class="kicker-bar">
        <span class="kicker">03 · METHODOLOGY — FILTER I (CONDITIONING)</span>
        <span class="slide-idx">04 / 12</span>
      </div>
      <h2 class="slide-title">Filter I：Stiefel 极分解商投影与 417 维 K=8 子画派路由</h2>
      <p class="slide-sub">以截断式灰度 ConvNeXt-S3（12.35M）取代 DINOv2，通过精确二阶行正交投影剥离源画派通道协方差指纹，同时保留空间几何构图。</p>

      <div class="body">
        <div class="grid-2-asym">
          <div class="card amber">
            <div class="card-kicker">PROPOSITION 1 · POLAR QUOTIENT OPTIMALITY</div>
            <h3>满行秩条件下的唯一 Frobenius 最近正交商投影</h3>
            <div class="eq-box">
              Q<sub>32</sub><sup>cnx</sup> = argmin<sub>Q ∈ ℝ<sup>32×N</sup></sub> ‖Q − Z̃‖<sub>F</sub>² &nbsp;&nbsp; s.t. &nbsp; (1/N) Q Qᵀ = I<sub>32</sub> &nbsp;⇒&nbsp; <strong>Q<sub>32</sub><sup>cnx</sup> = √N · U Vᵀ</strong>
            </div>
            <ul>
              <li><strong>精确中和二阶 Gram</strong>：由 von Neumann 迹不等式，当 rank(Z̃)=32 时极因子唯一最优，且自动维持空间零均值 Q<sub>32</sub><sup>cnx</sup><b>1</b>=0。</li>
              <li><strong>严谨数学边界</strong>：仅中和二阶通道协方差（Gram 探针 95.67% → <strong>20.67%</strong> 随机底噪），不宣称消除高阶空间风格（空间布局探针保留 <strong>76.33%</strong>）。</li>
              <li><strong>650 样本 NS10 / FP16 部署审计</strong>：100% 满行秩；同 FP32 下 10 步 Newton-Schulz 与精确 SVD 均值 RMSE = <strong>5.12×10⁻⁵</strong>（P95 9.14×10⁻⁵），FP16+NS10 均值 RMSE = <strong>0.00430</strong>（零 NaN/Inf）。</li>
            </ul>
            <div class="mini-strip">
              <div class="ms-cell"><img src="{t_src}" alt="src" /><span>Source RGB</span></div>
              <div class="ms-cell"><img src="{t_y}" alt="Y" /><span>Luma Y (BT.601)</span></div>
              <div class="ms-cell"><img src="{t_c64}" alt="C64" /><span>LCN+Sobel C₆₄</span></div>
              <div class="ms-cell"><img src="{t_q32}" alt="Q32" /><span>Stiefel Q₃₂ (16²)</span></div>
            </div>
          </div>

          <div style="display:flex;flex-direction:column;gap:14px;">
            <div class="card">
              <div class="card-kicker">STYLE ROUTING · K=8 SUB-STYLE BANK</div>
              <h3>417 维场景自适应原型库（每画派 K=8）</h3>
              <ul>
                <li>在训练集 <code>k-NN-30</code> 核心流形内构建 <strong>417 维风格向量</strong>：27 维 Oklab 色彩高阶矩 + 6 维三层 Haar 小波对数能量 + 384 维 RGB ConvNeXt-S3 均值。</li>
                <li>球面 k-means 聚类得 8 个子画派原型及配套潜空间低频亮度/色度统计先验。</li>
                <li>推理仅用源图 4×4 灰度场景键做余弦匹配（RTX 3060 仅耗 <strong>0.061 ms</strong>），避免明暗错配过曝。</li>
              </ul>
            </div>

            <div class="card teal">
              <div class="card-kicker">CONTROLLED PROOF · 2-SEED BOOTSTRAP</div>
              <h3>Filter I 受控消融结果（Cross600）</h3>
              <table class="booktabs" style="margin-top:4px;">
                <thead>
                  <tr><th>条件表示变体</th><th class="num">Gram 探针</th><th class="num">s=1.00 Top-1</th><th class="num">s=1.00 DINO-S</th></tr>
                </thead>
                <tbody>
                  <tr><td>PCA-32 (<code>Q2</code>)</td><td class="num">95.00%</td><td class="num">63.00%</td><td class="num">0.5374</td></tr>
                  <tr><td>Whiten-32 (<code>Q1/R1</code>)</td><td class="num">95.67%</td><td class="num">64.17 / 63.17%</td><td class="num">0.5417 / 0.5399</td></tr>
                  <tr class="hl-teal"><td><strong>Stiefel Q₃₂ (<code>Q0/R0</code>)</strong></td><td class="num"><strong>20.67%</strong></td><td class="num"><strong>69.00 / 69.83%</strong></td><td class="num"><strong>0.5570 / 0.5558</strong></td></tr>
                </tbody>
              </table>
              <p style="font-size:11.5px;color:var(--muted);margin-top:2px;">双种子成对 Bootstrap 95% CI 均严格 &gt; 0（+4.83pp / +6.67pp）；高内容锚点 C=0.70 处边际收益收敛至零（0.5010 vs 0.5013）。</p>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- ==================== SLIDE 5: FILTER II DUAL-CORE ==================== -->
    <section class="slide" data-title="Filter II：打破源风格锁定的非对称双核引擎">
      <div class="kicker-bar">
        <span class="kicker">04 · METHODOLOGY — FILTER II (DUAL-CORE TRANSPORT)</span>
        <span class="slide-idx">05 / 12</span>
      </div>
      <h2 class="slide-title">Filter II：命题 2 源锁定机理与 E-Core → Analytic A3 → P-Core 双核引擎</h2>
      <p class="slide-sub">主动将源潜变量移入目标流形邻域以压缩跨流派距离 Δ<sub>s→t</sub>，并用拓扑职责隔离彻底解除高 τ₀ 吸引盆锁定。</p>

      <div class="body">
        <div class="eq-box" style="text-align:left;padding:10px 18px;font-size:13.5px;font-family:var(--font-sans);">
          <strong style="color:var(--crimson);">命题 2（高 τ₀ 贝叶斯后验浓度）</strong>：当跨画派流形间距 Δ<sub>s→t</sub>(z<sub>s</sub>) 与起始保留度 τ₀ 满足
          <span style="font-family:'Times New Roman',serif;font-size:15.5px;margin:0 6px;">τ₀² Δ<sub>s→t</sub> / [2(1−τ₀)²] ≫ log[(1−η)/(η π<sub>y_s</sub>)]</span>
          时，高斯似然指数级压倒目标先验，容量越大的去噪器反而越顽固将端点浓缩于源潜变量 z<sub>s</sub> 的 O(1−τ₀) 邻域内。
        </div>

        <div class="grid-3">
          <div class="card teal">
            <div class="card-kicker">PATH A · HIGH-CONTENT FAST (0 P CALLS)</div>
            <h3>E-Core（11.13M · 1-NFE）</h3>
            <ul>
              <li><code>UnifiedHybridUNet</code>，保留 <strong>64² 精细跳连</strong>与单步残差形式，λ=0 解析恒等（误差 0.0）。</li>
              <li><strong>独立高内容模式（λ ≤ 0.75）</strong>：直接解码，<strong>零 P-Core 调用</strong>，λ=0.75 即以 <strong>45.33% Top-1 / 0.7204 C</strong> 超越 Seedream 4.5 与 StyTr²。</li>
              <li><strong>深度模式初稿引擎</strong>：仅需 <strong>5.24 ms</strong>（RTX 3060）将潜变量推出源吸引盆，固定 P 下 Top-1 从 10.2% 跃升至 <strong>66.2%</strong>。</li>
            </ul>
          </div>

          <div class="card plum">
            <div class="card-kicker">ZERO-PARAM BRIDGE · 0.21 MS</div>
            <h3>Analytic A3 正交频色算子</h3>
            <ul>
              <li>沿潜空间单位亮度方向 ŵ<sub>Y</sub> 构造正交投影 P<sub>Y</sub> 与色度投影 P<sub>C</sub>=I₄−P<sub>Y</sub>。</li>
              <li>经可分离 19×19 高斯核（σ=4.5）剥离高频轮廓 L<sub>high</sub> 并<strong>原样保护</strong>，仅对低频光影 L<sub>low</sub> 与色度做目标子原型仿射对齐。</li>
              <li><strong>零可学习参数</strong>、耗时仅 <strong>0.208 ms</strong>（0.091%），在 E 初稿上进一步带来 <strong>+2.83pp Top-1 / +0.0086 DINO-S</strong>。</li>
            </ul>
          </div>

          <div class="card">
            <div class="card-kicker">PATH B · DEEP REDRAW (29 FLOW EVALS)</div>
            <h3>P-Core（44.54M · 瓶颈单点注入）</h3>
            <ul>
              <li><code>PCoreSLFUNet</code> <strong>彻底移除 64² / 32² 高频跳连</strong>，仅在 <strong>16×16 瓶颈层</strong>注入 (Y₁₆, γQ₃₂, u<sub>y,k*</sub>)，从拓扑阻断源纹理直通。</li>
              <li>训练融合 Pseudo-Huber + 85% <code>k-NN</code> / 15% <code>Pool C</code> + 穿过冻结 S10 的像素 Patch-SWD 监督。</li>
              <li><strong>精确 NFE 计数</strong>：名义 6 步 DPM-2M 含首步中点修正，执行 <strong>7×4=28 次 P 评估 + 1 次 E = 29 次</strong>；双模式交界存在可测离散跳变（<strong>RMSE=0.1935</strong>）。</li>
            </ul>
          </div>
        </div>

        <div class="caption-bar">
          <div><strong>同预算架构证伪</strong>：专一化双核 <code>E+P</code>（55.67M）在 C=0.50 达 <strong>76.47% Top-1</strong>（高内容覆盖至 C=0.917），全面碾压更大单核 <code>Unified58M</code>（58.04M，55.63%，高内容自举崩塌至 C<sub>max</sub>=0.54）。</div>
          <div style="font-family:var(--font-mono);color:var(--navy);font-weight:600;">2×2 INTERACTION +4.83pp @ s=1.00</div>
        </div>
      </div>
    </section>

    <!-- ==================== SLIDE 6: FILTER III & CLEAVE-ONE ==================== -->
    <section class="slide" data-title="Filter III 紧凑解码与开放域 CLEAVE-One">
      <div class="kicker-bar">
        <span class="kicker">05 · FILTER III (S10B) &amp; OPEN-DOMAIN CLEAVE-ONE</span>
        <span class="slide-idx">06 / 12</span>
      </div>
      <h2 class="slide-title">Filter III 剪枝解码器 S10B 的减参增效，与开放域单参考边界</h2>
      <p class="slide-sub">同一套潜空间在不同编解码压缩策略下呈现截然相反的因果效应；开放域 CLEAVE-One 严格在剔除 Core-5 的 131 流派上训练并坦诚披露边界。</p>

      <div class="body">
        <div class="grid-2">
          <div class="card teal">
            <div class="card-kicker">FILTER III · TAYLOR-PRUNED S10B (10.66M)</div>
            <h3>裁剪 78.5% 参数量：3.43× 提速 + 固定潜变量 Top-1 净升</h3>
            <table class="booktabs" style="margin-top:4px;">
              <thead>
                <tr><th>固定潜变量解码器对照</th><th class="num">参数量</th><th class="num">s=0.85</th><th class="num">s=1.00</th><th class="num">s=1.50</th></tr>
              </thead>
              <tbody>
                <tr><td>原版 SD-VAE (<code>D0</code>)</td><td class="num">49.49M</td><td class="num">50.50%</td><td class="num">58.00%</td><td class="num">82.83%</td></tr>
                <tr><td>WikiArt 全量微调 (<code>D1</code>)</td><td class="num">49.49M</td><td class="num">53.67%</td><td class="num">63.50%</td><td class="num">80.33%</td></tr>
                <tr class="hl-teal"><td><strong>Taylor 剪枝 S10B (<code>D2</code>)</strong></td><td class="num"><strong>10.66M</strong></td><td class="num"><strong>57.83%</strong></td><td class="num"><strong>70.17%</strong></td><td class="num"><strong>91.17%</strong></td></tr>
              </tbody>
            </table>
            <ul style="margin-top:6px;">
              <li><strong>严谨训练与机理界定</strong>：经一阶 Taylor 结构化剪枝（通道 <code>[64,128,192,256]</code>，参数 −78.5%）+ L1/LPIPS 重建微调（<strong>非教师蒸馏</strong>），Haar-HH 高频能量降 45–58%。</li>
              <li><strong>不做过度外推</strong>：方向对比度专项检验测得（正−负）CSD 差值为 <code>-0.0148</code>，故准确归因为“削减冗余自然高频先验带来的固定潜变量风格识别与速度增益”。</li>
              <li><strong>反向负对照 <code>enc20</code></strong>：编码器裁至 19.23M 致 4/6 质量门被拒，确立阶段非对称铁律。</li>
            </ul>
          </div>

          <div class="card amber">
            <div class="card-kicker">OPEN-DOMAIN EXTENSION · CLEAVE-ONE (CORE-5 UNSEEN)</div>
            <h3>单参考任意未见流派扩展与诚实边界审计</h3>
            <ul>
              <li><strong>严格流派隔离</strong>：移除 K=8 原型库，引入 0.94M <code>StyleMLPEncoder</code> + 免训练 <code>Reference-A3</code> + 45.22M P-Core（6×3=18 次流评估）；全部权重与 PCA/Stiefel 统计仅在剔除 Core-5 的 <strong>131 流派 / 76,319 张画作</strong>上训练。</li>
              <li><strong>实证机制与实例响应</strong>：Core-5 严格未见 Cross600 达 <strong>54.83% Top-1</strong>（τ₀=0.35）；<code>Reference-A3</code> 将 Top-1 从 14.3% 抬至 43.8%；200 组实例互换 2-way 达 <strong>87.5%/92.0%</strong>，64 组等色对达 <strong>65.62%</strong>（固定 A3 下 78.12%）。</li>
              <li><strong>明确公开的当前短板</strong>：
                <br />• <strong>S2 B2 同参考实例级审计</strong>：<code>Artist-Holdout-750</code> 胜过 AesPA（+7.91pp），但较 StyleGallery 存在 −9.36pp Top-1 与 −0.0739 至 −0.1802 <code>Inst-DINO-S</code> 差距。
                <br />• 自然照片 150 对上 DINO-C 降至 <strong>0.2431</strong>；单参考 E-Core 经 8,402 步训练因目标 Q₃₂ 梯度占比 81.14% 引发快捷坍缩而判负。</li>
            </ul>
          </div>
        </div>
      </div>
    </section>

    <!-- ==================== SLIDE 7: PARETO TRIPTYCH (FIG 1) ==================== -->
    <section class="slide" data-title="Cross600 三联帕累托前沿与综合负对数分（图 1）">
      <div class="kicker-bar">
        <span class="kicker">06 · MAIN BENCHMARK — 3-PANEL PARETO TRIPTYCH (FIG. 1)</span>
        <span class="slide-idx">07 / 12</span>
      </div>
      <h2 class="slide-title">Cross600（512²）三联帕累托前沿：DINO-S、CSD Top-1 与均衡负对数综合分</h2>
      <p class="slide-sub">完整保留 ICME 第一页三联对比图并更新 167 点密集扫描峰值；右图 (c) 以 ln(C)+½[ln(S)+ln(Top-1)] 联合对数速度直观揭示 CLEAVE 的右上角优势区。</p>

      <div class="body">
        <div class="fig-frame">
          {svg_pareto}
        </div>
        <div class="caption-bar">
          <div><strong>167 点密集扫描峰值与 R3 锚点</strong>：<code>P_s073</code> 达 <strong>−1.000 @ 14.3/s</strong>、<code>E_l090</code> 达 <strong>−1.069 @ 33.1/s</strong>（较 StyleGallery −1.104 快 <strong>430–1000×</strong>）；R3 2000 抽样 C=0.611 锚点 Top-1 <strong>+10.05pp</strong> [+7.08, +13.01]（DINO-S −0.0211）。</div>
          <div style="font-family:var(--font-mono);color:var(--navy);font-weight:600;">167-PT SWEEP · 4090 &amp; 3060</div>
        </div>
      </div>
    </section>

    <!-- ==================== SLIDE 8: BOOKTABS QUANTITATIVE TABLE ==================== -->
    <section class="slide" data-title="Cross600 与 Same150 全量定量对比表">
      <div class="kicker-bar">
        <span class="kicker">07 · QUANTITATIVE BENCHMARK — THREE-LINE BOOKTABS</span>
        <span class="slide-idx">08 / 12</span>
      </div>
      <h2 class="slide-title">主基准全量三线表：跨越前馈模型与商用/扩散大模型</h2>
      <p class="slide-sub">所有指标均在统一 512² 冻结裁判上测得；† 标示 RTX 3060 A0-TRT-FP16（B4）已过全部 6/6 质量非劣效门的暖机吞吐。</p>

      <div class="body" style="justify-content:space-between;">
        <table class="booktabs">
          <thead>
            <tr>
              <th>组别 / 范式</th>
              <th>方法 / 工作点</th>
              <th class="num">CSD Top-1 ↑</th>
              <th class="num">DINO-S ↑</th>
              <th class="num">Affinity ↑</th>
              <th class="num">CLIP-S ↑</th>
              <th class="num">DINO-C ↑</th>
              <th class="num">LPIPS ↓</th>
              <th class="num">Same150 ↑</th>
              <th class="num">吞吐 (img/s)</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>外部 Tier 1 (任意)</td><td>Hist2Style / CUT / SaMam</td><td class="num">2.5–12.0%</td><td class="num">.364–.383</td><td class="num">.321–.340</td><td class="num">.643–.657</td><td class="num">.824–.908</td><td class="num">.388–.619</td><td class="num">92.7–96.0%</td><td class="num">0.71–5.00</td></tr>
            <tr><td>外部 Tier 1 (任意)</td><td>StyTr² [CVPR'22]</td><td class="num">39.50%</td><td class="num">0.4074</td><td class="num">0.3713</td><td class="num">0.6560</td><td class="num">0.7023</td><td class="num">0.7386</td><td class="num">94.67%</td><td class="num">0.33</td></tr>
            <tr><td>外部 Tier 1 (任意)</td><td>AesPA-Net [ICCV'23]</td><td class="num">31.00%</td><td class="num">0.4661</td><td class="num">0.4094</td><td class="num">0.6906</td><td class="num">0.6075</td><td class="num">0.6247</td><td class="num">92.67%</td><td class="num">0.54</td></tr>
            <tr class="group-sep"><td>外部 Tier 2 (API/扩散)</td><td>Seedream 4.5 (576/600)</td><td class="num">37.33%</td><td class="num">0.3885</td><td class="num">0.3433</td><td class="num">0.6744</td><td class="num">0.7343</td><td class="num">0.5202</td><td class="num">93.06%</td><td class="num">0.05 (20.0s)</td></tr>
            <tr><td>外部 Tier 2 (大模型)</td><td>Qwen-Img-2.1T (bnb4)</td><td class="num">42.17%</td><td class="num">0.4660</td><td class="num">0.4112</td><td class="num">0.6975</td><td class="num">0.7016</td><td class="num">0.6256</td><td class="num">—</td><td class="num">0.06 (16.1s)</td></tr>
            <tr><td>外部 Tier 2 (扩散)</td><td>StyleGallery (30.4 s/img)</td><td class="num">52.50%</td><td class="num">0.5604</td><td class="num">0.5040</td><td class="num">0.7259</td><td class="num">0.6113</td><td class="num">0.5576</td><td class="num">96.00%</td><td class="num">0.03 (30.4s)</td></tr>
            <tr><td>外部 Tier 2 (扩散)</td><td>StyleID / StyleShot (596/600)</td><td class="num">73.2 / 92.6%</td><td class="num">.514 / .575</td><td class="num">.468 / .535</td><td class="num">.780 / .815</td><td class="num">.389 / .357</td><td class="num">.555 / .770</td><td class="num">98.7 / 97.3%</td><td class="num">0.20 / 0.04</td></tr>
            <tr class="group-sep"><td>CLEAVE-One (未见)</td><td>P+Ref-A3 (τ₀=0.50 / 0.35)</td><td class="num">43.8 / 54.8%</td><td class="num">.484 / .505</td><td class="num">.431 / .452</td><td class="num">.709 / .720</td><td class="num">.640 / .562</td><td class="num">.576 / .632</td><td class="num">90.0 / 86.7%</td><td class="num">14.05 (4090)</td></tr>
            <tr class="group-sep hl-teal"><td>CLEAVE E-Only (闭集)</td><td><strong>E-Core (λ=0.75 · 1-NFE)</strong></td><td class="num"><strong>45.33%</strong></td><td class="num"><strong>0.4671</strong></td><td class="num">0.4135</td><td class="num">0.7039</td><td class="num"><strong>0.7204</strong></td><td class="num"><strong>0.4734</strong></td><td class="num">98.00%</td><td class="num"><strong>33.1 / 16.4†</strong></td></tr>
            <tr class="hl-teal"><td>CLEAVE E-Only (闭集)</td><td>E-Core (λ=0.90 峰值 / 1.00)</td><td class="num">55.8 / 66.8%</td><td class="num">.488 / .508</td><td class="num">.433 / .452</td><td class="num">.717 / .729</td><td class="num">.658 / .568</td><td class="num">.530 / .596</td><td class="num">98.7%</td><td class="num">33.1 / 16.4†</td></tr>
            <tr class="group-sep hl-navy"><td>CLEAVE E→A3→P</td><td>P-Core (s=0.73 峰值 / 0.85)</td><td class="num">54.7 / 57.8%</td><td class="num">.506 / .526</td><td class="num">.446 / .467</td><td class="num">.712 / .719</td><td class="num">.700 / .651</td><td class="num">.521 / .547</td><td class="num">96.0%</td><td class="num">14.3 / 6.2†</td></tr>
            <tr class="hl-navy"><td>CLEAVE E→A3→P</td><td><strong>P-Core (s=1.00 · 29 evals)</strong></td><td class="num"><strong>69.67%</strong></td><td class="num"><strong>0.5597</strong></td><td class="num">0.4988</td><td class="num">0.7366</td><td class="num">0.5502</td><td class="num">0.5960</td><td class="num">94.67%</td><td class="num">14.3 / 6.2†</td></tr>
            <tr class="hl-navy"><td>CLEAVE E→A3→P</td><td><strong>P-Core (s=1.50 · 极重绘)</strong></td><td class="num"><strong>91.17%</strong></td><td class="num"><strong>0.5919</strong></td><td class="num"><strong>0.5358</strong></td><td class="num">0.7686</td><td class="num">0.3435</td><td class="num">0.7233</td><td class="num">97.33%</td><td class="num">14.3 / 6.2†</td></tr>
          </tbody>
        </table>

        <div class="caption-bar">
          <div><strong>R3 S1 2000 抽样成对聚类 Bootstrap</strong>：<code>P s=0.72</code>（C=0.713）显著胜出 Qwen-Img-2.1T（<strong>+9.17pp Top-1</strong> [+0.50,+17.50], <strong>+0.0342 DINO-S</strong>）；等内容点全面胜出 StyTr²（+15.30pp / +0.0899 S）与 AesPA-Net（+31.74pp / +0.0735 S）；<code>s=0.85</code> 错标签仅 <strong>1.50%</strong>。</div>
        </div>
      </div>
    </section>

    <!-- ==================== SLIDE 9: MECHANISTIC EVIDENCE (FIG 3) ==================== -->
    <section class="slide" data-title="四组受控因果机制消融证据（图 3）">
      <div class="kicker-bar">
        <span class="kicker">08 · CONTROLLED MECHANISTIC ABLATIONS (FIG. 3)</span>
        <span class="slide-idx">09 / 12</span>
      </div>
      <h2 class="slide-title">四组受控因果消融：逐阶段验证阶段非对称信息控制机理</h2>
      <p class="slide-sub">每一阶段均以固定其余组件的单因素/双因素受控对照验证，拒绝事后拼凑，并如实标注各组净效应不可跨组简单线性累加。</p>

      <div class="body">
        <div class="fig-frame">
          {svg_mech}
        </div>
      </div>
    </section>

    <!-- ==================== SLIDE 10: QUALITATIVE VISUAL SWEEP ==================== -->
    <section class="slide" data-title="定性视觉对比与真实边界案例">
      <div class="kicker-bar">
        <span class="kicker">09 · QUALITATIVE CONFRONTATION &amp; BOUNDARY CASES</span>
        <span class="slide-idx">10 / 12</span>
      </div>
      <h2 class="slide-title">真实最终模型视觉对比：高保真快编、深度重绘与诚实边界</h2>
      <p class="slide-sub">Benozzo Gozzoli《Madonna and Child》(1485, 早期文艺复兴) → 浮世绘（参考：葛饰北斋《骏州大野新田》），全部为 512² 实测输出。</p>

      <div class="body" style="justify-content:space-between;">
        <div class="visual-strip">
          <div class="vs-item">
            <img src="{t_src}" alt="Source" />
            <div class="vs-title">Source x_s</div>
            <div class="vs-meta">Early Renaissance (1485)<br />写实透视与细腻明暗</div>
          </div>
          <div class="vs-item">
            <img src="{t_ref}" alt="Ref" />
            <div class="vs-title">Target Reference</div>
            <div class="vs-meta">Ukiyo-e (Hokusai)<br />平涂色块与硬朗墨线</div>
          </div>
          <div class="vs-item active-teal">
            <img src="{t_e075}" alt="E-Core 0.75" />
            <div class="vs-title" style="color:var(--teal);">E-Core λ=0.75 (0 P)</div>
            <div class="vs-meta">1-NFE · 33.1 img/s (4090)<br />DINO-C 0.720 · 轮廓完整保真</div>
          </div>
          <div class="vs-item active-navy">
            <img src="{t_p100}" alt="P-Core 1.00" />
            <div class="vs-title" style="color:var(--navy);">E→A3→P s=1.00</div>
            <div class="vs-meta">29 evals · 交界 RMSE=0.194<br />Top-1 69.7% · 过渡性木版重绘</div>
          </div>
          <div class="vs-item active-navy">
            <img src="{t_p150}" alt="P-Core 1.50" />
            <div class="vs-title" style="color:var(--navy);">E→A3→P s=1.50</div>
            <div class="vs-meta">Top-1 91.2% · DINO-S 0.592<br />彻底浮世绘平面造型重构</div>
          </div>
        </div>

        <div class="grid-3" style="flex:0 0 auto;">
          <div class="card teal">
            <div class="card-kicker">STRENGTH · DUAL-REGIME CLARITY</div>
            <h3>双模式视觉职责分明</h3>
            <p>独立 <code>E-Core</code> 保留 64² 跳连，适合人像与建筑高保真调色/轻笔触；<code>E→A3→P</code> 断开高频直通后真正重写流派笔法。</p>
          </div>
          <div class="card amber">
            <div class="card-kicker">HONEST BOUNDARY · HARD STYLES</div>
            <h3>流派非对称性与离散切换</h3>
            <p>印象派（93.3%）与极简主义（92.5%）在 s=0.85 即收敛；强透视流派（文艺复兴/浮世绘）需 s≥1.25 才彻底改写，且 E/P 交界存在 RMSE=0.194 跳变。</p>
          </div>
          <div class="card crimson">
            <div class="card-kicker">EXPLORATORY VLM AUDIT</div>
            <h3>VLM 盲评定位为探索性诊断</h3>
            <p>75 任务 Qwen3.8-27B 自动盲评显示闭集内容与洁净度高于 StyleGallery（4.55/3.89 vs 4.07/3.36），但负于 Seedream（9:27）；因 3060 复核未通过校准，不作人类偏好宣称。</p>
          </div>
        </div>
      </div>
    </section>

    <!-- ==================== SLIDE 11: ARTIST-HOLDOUT-750 & RTX 3060 (FIG 4) ==================== -->
    <section class="slide" data-title="未见艺术家泛化与 RTX 3060 消费级部署（图 4）">
      <div class="kicker-bar">
        <span class="kicker">10 · GENERALIZATION &amp; CONSUMER GPU DEPLOYMENT (FIG. 4)</span>
        <span class="slide-idx">11 / 12</span>
      </div>
      <h2 class="slide-title">严格零重叠未见艺术家泛化与 12GB RTX 3060 全量验收</h2>
      <p class="slide-sub">左侧：2026-11-30 重建 15 臂基准（38 位完全未见艺术家 / 29 非 Core-5 流派，n=750）；右侧：RTX 3060 非嵌套 CUDA-Event 剖析与 6/6 质量门。</p>

      <div class="body">
        <div class="fig-frame">
          {svg_f1}
        </div>
        <div class="caption-bar">
          <div><strong>Holdout 等内容锚点（2000 抽样）</strong>：<code>P</code> 分支相对 StyleGallery 达 <strong>+10.24pp Top-1</strong> [+6.81,+13.44]、<strong>−0.0178 LPIPS</strong>，且 <strong>DINO-S 统计追平（+0.0023）</strong>；相对 StyTr² 达 +7.54pp / +0.0555 S；错标签因果差 <strong>+60.80pp</strong>（38-artist CI [+55.12, +66.67]pp）。</div>
          <div style="font-family:var(--font-mono);color:var(--teal);font-weight:600;">RTX 3060 6/6 GATES PASS</div>
        </div>
      </div>
    </section>

    <!-- ==================== SLIDE 12: CONCLUSIONS & BOUNDARIES ==================== -->
    <section class="slide" data-title="总结、局限性与未来展望">
      <div class="kicker-bar">
        <span class="kicker">11 · CONCLUSIONS &amp; FUTURE DIRECTIONS</span>
        <span class="slide-idx">12 / 12</span>
      </div>
      <h2 class="slide-title">研究总结、坦诚边界与未来演进方向</h2>
      <p class="slide-sub">以机理驱动替代暴力堆参，在 66.33M 生成+解码预算内构筑理论闭环与消费级可落地的画作风格迁移系统。</p>

      <div class="body">
        <div class="grid-2">
          <div class="card teal">
            <div class="card-kicker">FOUR CORE CONTRIBUTIONS</div>
            <h3>核心研究结论</h3>
            <ul>
              <li><strong>阶段非对称信息控制范式</strong>：揭示并统一解释 260× 扩容悖论、95.7% 隐藏 Gram 泄漏及编解码反向剪枝响应。</li>
              <li><strong>零 DINOv2 Stiefel 商过滤（Filter I）</strong>：满行秩唯一极分解将二阶 Gram 探针压至 20.67%，NS10 RMSE 5.12×10⁻⁵。</li>
              <li><strong>双核解耦传输（Filter II）</strong>：单步 <code>E-Core</code>（零 P 调用）+ 0.21 ms <code>Analytic A3</code> + 瓶颈 <code>P-Core</code>（29 次评估），突破源锁定并超越同预算单核。</li>
              <li><strong>验证与落地闭环</strong>：<code>Artist-Holdout-750</code> 与 StyleGallery 追平 DINO-S 并领先 +10.24pp Top-1；12GB RTX 3060 过全部 6/6 质量门达 <strong>16.35 / 6.22 img/s</strong>。</li>
            </ul>
          </div>

          <div class="card amber">
            <div class="card-kicker">LIMITATIONS &amp; ROADMAP</div>
            <h3>坦诚局限性与下一步工作</h3>
            <ul>
              <li><strong>Cross600 DINO-S 差值与强造型流派</strong>：在 Cross600 C=0.611 锚点 DINO-S 仍落后 StyleGallery −0.0211；文艺复兴/浮世绘需高强度 s≥1.25 改写。</li>
              <li><strong>R5.1-Scratch 训练修复蓝图（待实施）</strong>：已定位 V35 训练期 <code>Y16</code> 微批均方分母与 <code>SWD First6</code> 早期文艺复兴 91.37% 曝光偏置，后续拟从零重训验证（当前交付仍以 V35 Final 为准）。</li>
              <li><strong>开放域 <code>CLEAVE-One</code> 与平滑切换</strong>：缩小实例保真差距（<code>Inst-DINO-S</code> −0.074 至 −0.180）与自然照片内容退化（C=0.243），并平滑 E/P 交界（RMSE=0.194）。</li>
              <li><strong>双盲人类主观评测</strong>：以去偏位置互换的人类双盲偏好实验替代当前探索性自动 VLM 审计。</li>
            </ul>
          </div>
        </div>

        <div class="slide-foot">
          <span>CLEAVE · Continuous Latent Editing and Abstraction Velocity Engine (V35 Final + 167-pt Sweep + F1 + RTX 3060)</span>
          <span>快捷键：← / → 翻页 · G 目录总览 · F 全屏 · 打印即可导出 16:9 矢量 PDF</span>
        </div>
      </div>
    </section>

  </div>

  <!-- Bottom Control Dock -->
  <div id="dock">
    <button id="btn-prev" type="button">← 上一页</button>
    <span class="counter" id="counter">1 / 12</span>
    <button id="btn-next" type="button">下一页 →</button>
    <button id="btn-grid" type="button">目录 (G)</button>
    <button id="btn-print" type="button">导出 PDF</button>
  </div>

  <!-- Slide Overview Modal -->
  <div id="overview">
    <div class="ov-head">
      <strong style="font-size:15px;letter-spacing:0.06em;">CLEAVE 学术汇报目录总览（12 页）</strong>
      <button id="btn-close-ov" type="button" style="background:transparent;color:#fff;border:1px solid rgba(255,255,255,0.25);padding:5px 12px;border-radius:4px;cursor:pointer;">关闭 (Esc)</button>
    </div>
    <div class="ov-grid" id="ov-grid"></div>
  </div>

  <script>
    (function() {{
      const slides = Array.from(document.querySelectorAll('.slide'));
      const total = slides.length;
      let idx = 0;
      const counter = document.getElementById('counter');
      const progress = document.getElementById('progress');
      const overview = document.getElementById('overview');
      const ovGrid = document.getElementById('ov-grid');

      function scaleSlides() {{
        const vw = window.innerWidth - 44;
        const vh = window.innerHeight - 74;
        const s = Math.min(vw / 1280, vh / 720, 1.35);
        slides.forEach(el => {{ el.style.transform = `scale(${{s}})`; }});
      }}

      function go(n) {{
        idx = (n + total) % total;
        slides.forEach((s, i) => s.classList.toggle('active', i === idx));
        counter.textContent = `${{idx + 1}} / ${{total}}`;
        progress.style.width = `${{((idx + 1) / total) * 100}}%`;
        Array.from(ovGrid.children).forEach((c, i) => c.classList.toggle('current', i === idx));
        try {{ window.location.hash = `slide-${{idx + 1}}`; }} catch (e) {{}}
      }}

      slides.forEach((s, i) => {{
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'ov-card';
        btn.innerHTML = `<div class="ov-num">SLIDE ${{String(i + 1).padStart(2, '0')}}</div><div class="ov-title">${{s.dataset.title || ''}}</div>`;
        btn.onclick = () => {{ overview.classList.remove('open'); go(i); }};
        ovGrid.appendChild(btn);
      }});

      document.getElementById('btn-prev').onclick = () => go(idx - 1);
      document.getElementById('btn-next').onclick = () => go(idx + 1);
      document.getElementById('btn-grid').onclick = () => overview.classList.toggle('open');
      document.getElementById('btn-close-ov').onclick = () => overview.classList.remove('open');
      document.getElementById('btn-print').onclick = () => window.print();

      window.addEventListener('keydown', (e) => {{
        if (e.key === 'Escape') {{ overview.classList.remove('open'); return; }}
        if (overview.classList.contains('open')) return;
        if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {{ e.preventDefault(); go(idx + 1); }}
        else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {{ e.preventDefault(); go(idx - 1); }}
        else if (e.key === 'g' || e.key === 'G') {{ overview.classList.toggle('open'); }}
        else if (e.key === 'f' || e.key === 'F') {{
          if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
          else document.exitFullscreen?.();
        }}
      }});

      window.addEventListener('resize', scaleSlides);
      window.addEventListener('hashchange', () => {{
        const hm = window.location.hash.match(/slide-(\\d+)/);
        if (hm) {{
          const target = Math.max(0, Math.min(total - 1, parseInt(hm[1], 10) - 1));
          if (target !== idx) go(target);
        }}
      }});
      const m = window.location.hash.match(/slide-(\\d+)/);
      scaleSlides();
      go(m ? Math.max(0, Math.min(total - 1, parseInt(m[1], 10) - 1)) : 0);
    }})();
  </script>
</body>
</html>
"""

    os.makedirs(os.path.dirname(OUT_HTML), exist_ok=True)
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Built {OUT_HTML} ({len(html):,} bytes)")


if __name__ == "__main__":
    build()
