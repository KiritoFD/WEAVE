#!/usr/bin/env python3
"""
Build a self-contained, 16:9 widescreen academic presentation deck (HTML/CSS/JS + inlined English SVGs)
for CLEAVE (V35 Final + V36/V37 + R3/F1, 2026-12-01).

Output: docs/presentation/cleave_presentation.html
Features:
  - Museum-editorial academic aesthetic (warm ivory paper, deep navy ink, terracotta & teal accents, hairline borders, zero-pill restraint)
  - 12 widescreen 16:9 slides with keyboard (Arrow/Space/G/F), click, progress rail, and slide overview grid
  - Inlined refined English SVG figures (with isolated marker/filter IDs) for infinite vector sharpness offline
  - Clean @media print 16:9 landscape layout for one-click Export-to-PDF
"""

import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "paper_zh", "figures")
OUT_HTML = os.path.join(ROOT, "presentation", "cleave_presentation.html")


def load_inline_svg(filename, prefix):
    path = os.path.join(FIG_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    # Strip XML declaration
    raw = re.sub(r"<\?xml[^>]*\?>\s*", "", raw)
    # Namespace internal IDs (markers, filters) so multiple inlined SVGs never collide
    ids = set(re.findall(r'\bid="([^"]+)"', raw))
    for oid in ids:
        nid = f"{prefix}-{oid}"
        raw = raw.replace(f'id="{oid}"', f'id="{nid}"')
        raw = raw.replace(f"url(#{oid})", f"url(#{nid})")
    # Make responsive inside slide container
    raw = re.sub(
        r'<svg\s+xmlns="http://www\.w3\.org/2000/svg"\s+viewBox="([^"]+)"\s+width="[^"]+"\s+height="[^"]+">',
        r'<svg xmlns="http://www.w3.org/2000/svg" viewBox="\1" class="fig-svg">',
        raw,
        count=1,
    )
    return raw


def build():
    svg_arch = load_inline_svg("fig1_cleave_architecture_en.svg", "f1")
    svg_pareto = load_inline_svg("fig2_pareto_frontier_en.svg", "f2")
    svg_mech = load_inline_svg("fig3_mechanistic_evidence_en.svg", "f3")
    svg_f1 = load_inline_svg("fig4_f1_and_deploy_en.svg", "f4")

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CLEAVE — 阶段非对称信息控制与双核潜空间画作风格迁移 (2026-12)</title>
  <style>
    :root {{
      --canvas: #EAE6DF;
      --paper: #FBF9F5;
      --white: #FFFFFF;
      --ink: #16181D;
      --ink2: #3F4652;
      --muted: #6E7480;
      --hair: #DED8CE;
      --navy: #1B365D;
      --navy-soft: #EEF3F9;
      --teal: #0F766E;
      --teal-soft: #E9F5F3;
      --amber: #B45309;
      --amber-soft: #FDF3E6;
      --crimson: #9F1239;
      --crimson-soft: #FCEEEF;
      --plum: #6D28D9;
      --plum-soft: #F4EFFD;
      --font-serif: "PingFang SC", "Hiragino Sans GB", "Noto Sans SC", "Microsoft YaHei", "Inter", sans-serif;
      --font-sans: "PingFang SC", "Hiragino Sans GB", "Noto Sans SC", "Microsoft YaHei", "Inter", "Helvetica Neue", Arial, sans-serif;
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

    /* Viewport Stage */
    #stage {{
      position: relative;
      width: 100vw;
      height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 20px 24px 52px;
    }}

    .slide {{
      display: none;
      width: 1280px;
      height: 720px;
      background: var(--paper);
      border: 1px solid #D5CEC2;
      box-shadow: 0 22px 54px rgba(18, 25, 38, 0.14);
      position: relative;
      overflow: hidden;
      transform-origin: center center;
      flex-direction: column;
      padding: 40px 52px 32px;
    }}

    .slide.active {{
      display: flex;
    }}

    .slide.cover {{
      background: linear-gradient(135deg, #132642 0%, #1B365D 62%, #17444A 100%);
      color: #F8FAFC;
      padding: 58px 68px 46px;
      justify-content: space-between;
    }}

    /* Editorial Top Kicker Rail */
    .kicker-bar {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      border-bottom: 1px solid var(--hair);
      padding-bottom: 10px;
      margin-bottom: 18px;
      flex-shrink: 0;
    }}

    .kicker {{
      font-size: 11.5px;
      font-weight: 600;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: var(--muted);
    }}

    .slide-idx {{
      font-family: var(--font-mono);
      font-size: 12px;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }}

    .slide-title {{
      font-family: var(--font-serif);
      font-size: 30px;
      font-weight: 700;
      line-height: 1.24;
      color: var(--navy);
      margin-bottom: 6px;
      letter-spacing: -0.01em;
    }}

    .slide-deck {{
      font-size: 14.5px;
      color: var(--ink2);
      line-height: 1.5;
      margin-bottom: 18px;
    }}

    .content {{
      flex: 1;
      display: flex;
      flex-direction: column;
      min-height: 0;
    }}

    /* Grid Helpers */
    .grid-3 {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 20px;
      flex: 1;
    }}

    .grid-2 {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 24px;
      flex: 1;
    }}

    .grid-asym {{
      display: grid;
      grid-template-columns: 1.15fr 0.85fr;
      gap: 24px;
      flex: 1;
    }}

    /* Editorial Cards (Hairline Borders, No Thick Side Bars) */
    .card {{
      background: var(--white);
      border: 1px solid var(--hair);
      border-radius: 6px;
      padding: 20px 22px;
      display: flex;
      flex-direction: column;
    }}

    .card-tint-navy {{ background: var(--navy-soft); border-color: #C7D7EB; }}
    .card-tint-teal {{ background: var(--teal-soft); border-color: #B8DFDA; }}
    .card-tint-amber {{ background: var(--amber-soft); border-color: #EDD3B1; }}
    .card-tint-crimson {{ background: var(--crimson-soft); border-color: #EBC3CD; }}
    .card-tint-plum {{ background: var(--plum-soft); border-color: #D7C8F6; }}

    .card-num {{
      font-family: var(--font-mono);
      font-size: 11px;
      letter-spacing: 0.1em;
      text-transform: uppercase;
      color: var(--muted);
      margin-bottom: 6px;
    }}

    .card h3 {{
      font-size: 18px;
      font-weight: 700;
      color: var(--ink);
      margin-bottom: 10px;
      line-height: 1.3;
    }}

    .card p, .card li {{
      font-size: 13.8px;
      line-height: 1.62;
      color: var(--ink2);
    }}

    .card ul {{
      padding-left: 18px;
      display: flex;
      flex-direction: column;
      gap: 7px;
    }}

    .metric-big {{
      font-family: var(--font-mono);
      font-size: 32px;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
      line-height: 1.1;
      margin: 10px 0 6px;
    }}

    .c-navy {{ color: var(--navy); }}
    .c-teal {{ color: var(--teal); }}
    .c-amber {{ color: var(--amber); }}
    .c-crimson {{ color: var(--crimson); }}
    .c-plum {{ color: var(--plum); }}

    .eq-box {{
      background: var(--white);
      border-top: 1.5px solid var(--navy);
      border-bottom: 1.5px solid var(--navy);
      padding: 13px 18px;
      margin: 12px 0;
      font-family: var(--font-mono);
      font-size: 14.5px;
      color: var(--navy);
      text-align: center;
    }}

    /* Figure Frame */
    .fig-wrap {{
      flex: 1;
      background: var(--white);
      border: 1px solid var(--hair);
      border-radius: 6px;
      padding: 10px 14px;
      display: flex;
      align-items: center;
      justify-content: center;
      min-height: 0;
      overflow: hidden;
    }}

    .fig-svg {{
      width: 100%;
      height: 100%;
      max-height: 100%;
      object-fit: contain;
    }}

    /* Footer Takeaway Strip */
    .takeaway {{
      margin-top: 12px;
      padding-top: 10px;
      border-top: 1px solid var(--hair);
      font-size: 13px;
      color: var(--ink2);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      flex-shrink: 0;
    }}

    .takeaway strong {{
      color: var(--navy);
    }}

    /* Clean Academic Table */
    table.ed-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      font-variant-numeric: tabular-nums;
      background: var(--white);
      border: 1px solid var(--hair);
    }}

    table.ed-table th {{
      background: var(--navy);
      color: #FFFFFF;
      text-align: left;
      padding: 9px 12px;
      font-weight: 600;
      font-size: 12px;
      letter-spacing: 0.02em;
    }}

    table.ed-table td {{
      padding: 8.5px 12px;
      border-bottom: 1px solid var(--hair);
      color: var(--ink2);
    }}

    table.ed-table tr.hi td {{
      background: var(--teal-soft);
      color: var(--ink);
      font-weight: 600;
    }}

    table.ed-table tr.rej td {{
      background: var(--crimson-soft);
      color: var(--crimson);
    }}

    .mono {{ font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}

    /* Cover Specific */
    .cover-kicker {{
      font-family: var(--font-mono);
      font-size: 12px;
      letter-spacing: 0.16em;
      text-transform: uppercase;
      color: #93C5FD;
      border-bottom: 1px solid rgba(255,255,255,0.2);
      padding-bottom: 14px;
      display: flex;
      justify-content: space-between;
    }}

    .cover-title {{
      font-family: var(--font-serif);
      font-size: 46px;
      font-weight: 700;
      line-height: 1.22;
      color: #FFFFFF;
      margin: 28px 0 16px;
      max-width: 1040px;
    }}

    .cover-en {{
      font-size: 19px;
      font-weight: 400;
      color: #CBD5E1;
      line-height: 1.48;
      max-width: 980px;
    }}

    .cover-thesis {{
      margin-top: 26px;
      padding: 16px 0;
      border-top: 1px solid rgba(255,255,255,0.22);
      border-bottom: 1px solid rgba(255,255,255,0.22);
      font-family: var(--font-serif);
      font-size: 18px;
      color: #FDE68A;
    }}

    .cover-stats {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 20px;
      margin-top: 28px;
    }}

    .cover-stat {{
      border-top: 1px solid rgba(255,255,255,0.25);
      padding-top: 12px;
    }}

    .cover-stat .val {{
      font-family: var(--font-mono);
      font-size: 26px;
      font-weight: 700;
      color: #FFFFFF;
    }}

    .cover-stat .lbl {{
      font-size: 12px;
      color: #CBD5E1;
      margin-top: 4px;
    }}

    /* Bottom Navigation Control Bar */
    #nav-bar {{
      position: fixed;
      bottom: 0;
      left: 0;
      right: 0;
      height: 44px;
      background: rgba(251, 249, 245, 0.96);
      border-top: 1px solid var(--hair);
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 24px;
      z-index: 100;
    }}

    .nav-group {{
      display: flex;
      align-items: center;
      gap: 10px;
    }}

    .nav-btn {{
      background: var(--white);
      border: 1px solid #CFC8BC;
      border-radius: 4px;
      padding: 5px 12px;
      font-size: 12.5px;
      color: var(--ink);
      cursor: pointer;
      font-family: var(--font-sans);
    }}

    .nav-btn:hover {{
      background: var(--navy);
      color: #FFFFFF;
      border-color: var(--navy);
    }}

    #progress-track {{
      flex: 1;
      max-width: 440px;
      height: 3px;
      background: #DED8CE;
      margin: 0 18px;
      position: relative;
      cursor: pointer;
    }}

    #progress-fill {{
      height: 100%;
      background: var(--navy);
      width: 8.33%;
      transition: width 0.2s ease;
    }}

    #counter {{
      font-family: var(--font-mono);
      font-size: 12.5px;
      color: var(--ink2);
      min-width: 60px;
      text-align: center;
    }}

    /* Overview Grid Modal */
    #overview {{
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(18, 25, 38, 0.88);
      z-index: 200;
      padding: 36px 48px;
      overflow-y: auto;
    }}

    #overview.open {{
      display: block;
    }}

    .ov-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      color: #FFFFFF;
      margin-bottom: 22px;
    }}

    .ov-grid {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 16px;
    }}

    .ov-item {{
      background: var(--paper);
      border: 2px solid transparent;
      border-radius: 6px;
      padding: 14px 16px;
      cursor: pointer;
      min-height: 112px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }}

    .ov-item.cur {{
      border-color: #F59E0B;
    }}

    .ov-item:hover {{
      transform: translateY(-2px);
    }}

    .ov-num {{
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--muted);
    }}

    .ov-title {{
      font-size: 14px;
      font-weight: 700;
      color: var(--navy);
      line-height: 1.35;
      margin-top: 6px;
    }}

    /* Print to 16:9 PDF Support */
    @page {{
      size: 1280px 720px landscape;
      margin: 0;
    }}
    @media print {{
      html, body {{ background: #FFFFFF; overflow: visible; height: auto; }}
      #nav-bar, #overview {{ display: none !important; }}
      #stage {{ display: block; padding: 0; width: auto; height: auto; }}
      .slide {{
        display: flex !important;
        transform: none !important;
        box-shadow: none !important;
        border: none !important;
        page-break-after: always;
        break-after: page;
      }}
    }}
  </style>
</head>
<body>
  <main id="stage">

    <!-- ==================== SLIDE 1: COVER ==================== -->
    <section class="slide cover active" data-title="CLEAVE：阶段非对称信息控制与双核流传输">
      <div class="cover-kicker">
        <span>WEAVE → CLEAVE RESEARCH BRIEFING · V35 FINAL + R3/F1</span>
        <span>2026-12-01 · ICME 2027 &amp; CHINESE EDITION</span>
      </div>
      <div>
        <h1 class="cover-title">CLEAVE：面向轻量化潜空间画作风格迁移的阶段非对称信息控制与双核流传输</h1>
        <p class="cover-en">Stage-Asymmetric Information Control &amp; Specialized Dual-Core Latent Flow Transport for Efficient Artistic Style Transfer</p>
        <div class="cover-thesis">核心科学命题：“更大的模型容量可能保留错误的信息”——风格迁移需要在编解码、条件过滤与传输阶段实施非对称信息控制。</div>
      </div>
      <div class="cover-stats">
        <div class="cover-stat">
          <div class="val">66.33M</div>
          <div class="lbl">生成+解码参数 (零 DINOv2 推理)</div>
        </div>
        <div class="cover-stat">
          <div class="val">91.17%</div>
          <div class="lbl">Cross600 CSD Top-1 (s=1.50)</div>
        </div>
        <div class="cover-stat">
          <div class="val">+10.24pp</div>
          <div class="lbl">F1 未见艺术家胜 StyleGallery</div>
        </div>
        <div class="cover-stat">
          <div class="val">33.1 / 16.4</div>
          <div class="lbl">img/s (4090 / 3060 A0-TRT)</div>
        </div>
      </div>
    </section>

    <!-- ==================== SLIDE 2: PROBLEM & 3 PARADOXES ==================== -->
    <section class="slide" data-title="核心问题：三大反直觉悖论与源风格锁定">
      <div class="kicker-bar">
        <span class="kicker">01 · PROBLEM STATEMENT &amp; MECHANISTIC DIAGNOSIS</span>
        <span class="slide-idx">02 / 12</span>
      </div>
      <h2 class="slide-title">为什么轻量潜流模型难以兼顾高画质与跨画派重绘？</h2>
      <p class="slide-deck">系统消融揭示了三个反直觉现象：问题不在“容量不够”，而在“错误阶段的冗余容量保留了源画派统计信息”。</p>
      <div class="content">
        <div class="grid-3">
          <div class="card card-tint-crimson">
            <div class="card-num">PARADOX 01 · 传输阶段</div>
            <h3>260× 自配对扩容悖论</h3>
            <div class="metric-big c-crimson">10.7% → 6.7%</div>
            <ul>
              <li>单流模型从 <strong>0.13M 扩至 34.2M</strong> 时，纯噪声生成（τ₀=0）Top-1 由 20.0% 升至 <strong>49.3%</strong>。</li>
              <li>但在保结构编辑点（τ₀=0.7），跨画派 Top-1 反而跌至 <strong>6.67%</strong>，高达 <strong>59% 样本被源风格锁定</strong>。</li>
              <li>根源：短视界高容量网络在条件歧义下优先“去噪修复”源画派高频统计。</li>
            </ul>
          </div>
          <div class="card card-tint-amber">
            <div class="card-num">PARADOX 02 · 条件阶段</div>
            <h3>二阶通道 Gram 隐蔽泄漏</h3>
            <div class="metric-big c-amber">95.67% 探针</div>
            <ul>
              <li>将条件图转灰度并用冻结 ConvNeXt-S3 提取特征后，即便做 PCA-32（95.0%）或逐通道对角白化（<strong>95.67%</strong>），线性分类器仍几乎完美识别源画派。</li>
              <li>常规内容条件分支实为“源风格后门”，不断将生成轨迹拉回源流派。</li>
              <li>需要几何级二阶协方差中和，而非简单归一化。</li>
            </ul>
          </div>
          <div class="card card-tint-plum">
            <div class="card-num">PARADOX 03 · 编解码阶段</div>
            <h3>编码与解码的极端非对称</h3>
            <div class="metric-big c-plum">+7.3–12.2pp</div>
            <ul>
              <li><strong>裁剪编码器 (enc20, 19.2M)</strong>：高内容区 DINO-C 跌 −0.0092、LPIPS 恶化，<strong>4/6 质量门被拒</strong>。</li>
              <li><strong>裁剪解码器 (S10B, 10.66M)</strong>：参数量骤降 <strong>−78.5%</strong>，在相同潜变量上反而使 Top-1 暴涨 <strong>+7.33–12.17pp</strong> 且提速 <strong>3.43×</strong>。</li>
              <li>结论：容量必须按阶段“保编码、滤条件、专双核、剪解码”。</li>
            </ul>
          </div>
        </div>
      </div>
      <div class="takeaway">
        <span><strong>核心转向</strong>：从“堆参数或通用扩散先验”转向<strong>阶段非对称信息控制（Stage-Asymmetric Information Control）</strong>。</span>
        <span class="mono">Source-Lock Diagnosis → CLEAVE</span>
      </div>
    </section>

    <!-- ==================== SLIDE 3: ARCHITECTURE (ENGLISH FIGURE) ==================== -->
    <section class="slide" data-title="CLEAVE 总体架构（论文英文主图）">
      <div class="kicker-bar">
        <span class="kicker">02 · SYSTEM ARCHITECTURE (PUBLICATION ENGLISH DIAGRAM)</span>
        <span class="slide-idx">03 / 12</span>
      </div>
      <h2 class="slide-title">CLEAVE 总体架构：四阶段非对称信息控制全景</h2>
      <div class="content">
        <div class="fig-wrap">
          {svg_arch}
        </div>
      </div>
      <div class="takeaway">
        <span><strong>精确预算与计数</strong>：E 11.13M + P 44.54M + S10B 10.66M = <strong>66.33M</strong>（全常驻 112.84M）；高内容 E-Only 零 P 调用，深度重绘精确计 <strong>7×4+1=29 次流评估</strong>。</span>
        <span class="mono">fig1_cleave_architecture_en.svg</span>
      </div>
    </section>

    <!-- ==================== SLIDE 4: INNOVATION I — FILTER I ==================== -->
    <section class="slide" data-title="核心创新 I：零 DINO Stiefel 极分解商空间">
      <div class="kicker-bar">
        <span class="kicker">03 · INNOVATION I · FILTER I CONDITIONING</span>
        <span class="slide-idx">04 / 12</span>
      </div>
      <h2 class="slide-title">Filter I：Stiefel 极分解商空间与 K=8 子画派场景路由</h2>
      <p class="slide-deck">彻底摆脱沉重的 DINOv2 推理依赖，仅用 12.35M ConvNeXt-S3 + 极分解在代数上截断二阶通道风格泄漏。</p>
      <div class="content">
        <div class="grid-asym">
          <div class="card">
            <div class="card-num">MATHEMATICAL FORMULATION</div>
            <h3>唯一 Frobenius 最近行正交投影</h3>
            <p>对灰度 [Y,Y,Y] 的 ConvNeXt-S3 特征经训练集 PCA 投影并空间中心化得 Z̃ = UΣVᵀ ∈ ℝ³²ˣ²⁵⁶，定义 Stiefel 极因子：</p>
            <div class="eq-box">Q₃₂ᶜⁿˣ = √N · U Vᵀ   ⇒   Q₃₂·1 = 0,   (1/N) Q₃₂ Q₃₂ᵀ = I₃₂</div>
            <ul>
              <li><strong>唯一性定理</strong>：在满行秩 rank(Z̃)=32 条件下，Q₃₂ 是距 Z̃ 最近的 Frobenius 行正交矩阵，令所有画作的二阶通道 Gram 矩阵恒为单位阵 I₃₂。</li>
              <li><strong>严谨边界</strong>：精准中和二阶中心化通道协方差（<strong>95.67% → 20.67%</strong> 随机底噪，同时保留 <strong>76.33%</strong> 空间布局），不夸大宣称去除高阶物体语义构图。</li>
              <li><strong>NS10 数值审计（R3 S3, 650 样本）</strong>：全样本满秩、零 NaN；FP32 NS10 vs SVD 均值 RMSE 仅 <span class="mono">5.12×10⁻⁵</span>（FP16 部署态 <span class="mono">0.0043</span>）。</li>
            </ul>
          </div>
          <div style="display:flex; flex-direction:column; gap:18px;">
            <div class="card card-tint-teal" style="flex:1;">
              <div class="card-num">EMPIRICAL GAIN (P3 / P4 DUAL SEEDS)</div>
              <h3>双种子下游重绘稳定增益</h3>
              <div class="metric-big c-teal">+4.83 / +6.67pp</div>
              <p>相对对角白化（Whiten-32），Stiefel Q₃₂ 在完整 44.5M P-Core 上双独立种子均显著提升 s=1.00 Top-1（64.2/63.2% → <strong>69.0/69.8%</strong>）与 DINO-S（<strong>+0.0153/+0.0159</strong>，95% CI 排除 0）。</p>
            </div>
            <div class="card card-tint-amber" style="flex:1;">
              <div class="card-num">K = 8 PROTOTYPE BANK (417-D)</div>
              <h3>子画派球面聚类与 4×4 场景路由</h3>
              <p>在训练集 k-NN-30 核心流形拼接 <strong>27D Oklab + 6D Haar + 384D RGB CNX-S3</strong>，球面 k-means 构建 K=8 子流派原型，推理期用 4×4 灰度明暗键自适应路由目标原型 p_k 与 A3 统计先验。</p>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- ==================== SLIDE 5: INNOVATION II — DUAL-CORE ==================== -->
    <section class="slide" data-title="核心创新 II：非对称双核传输 E → A3 → P">
      <div class="kicker-bar">
        <span class="kicker">04 · INNOVATION II · FILTER II DUAL-CORE TRANSPORT</span>
        <span class="slide-idx">05 / 12</span>
      </div>
      <h2 class="slide-title">Filter II：非对称双核 E-Core → Analytic A3 → P-Core 传输</h2>
      <p class="slide-deck">将“高保真单步编辑”与“深度跨画派重绘”解耦，先由毫秒级 E+A3 移出源吸引盆，再由去除高频跳连的 P-Core 放手重绘。</p>
      <div class="content">
        <div class="grid-3">
          <div class="card card-tint-teal">
            <div class="card-num">BRANCH A · 11.13M · 1-NFE</div>
            <h3>E-Core 高内容快速核</h3>
            <div class="metric-big c-teal">0 次 P 调用</div>
            <ul>
              <li><code>z_E = z_src + λ·Δz_E</code>，解析保证 λ=0 绝对恒等。</li>
              <li>保留 64² 亮度细节 C₆₄，独立覆盖高内容区（DINO-C 0.72–0.92，Same150 98.7%）。</li>
              <li>λ=0.75 即达 <strong>45.33% Top-1</strong>，超越 Seedream 4.5 与 StyTr²，仅耗 <strong>3.5–5.4ms</strong>（3060）。</li>
            </ul>
          </div>
          <div class="card card-tint-amber">
            <div class="card-num">BRIDGE · 0 PARAMS · 0.21ms</div>
            <h3>Analytic A3 正交频色对齐</h3>
            <div class="metric-big c-amber">0.09% 耗时</div>
            <ul>
              <li>正交分离潜空间亮度 <code>P_Y</code> 与色度 <code>P_C = I₄ − P_Y</code>。</li>
              <li>19×19 高斯核（σ=4.5）拆出高频轮廓 <code>L_high</code> <strong>原封不动保留</strong>，将 <code>L_low</code> 与 <code>P_C</code> 仿射对齐子画派先验。</li>
              <li>在 E 初稿（+49.0pp）基础上再贡献 <strong>+2.8–3.3pp</strong> Top-1 与 <strong>+0.0086</strong> DINO-S。</li>
            </ul>
          </div>
          <div class="card card-tint-navy">
            <div class="card-num">BRANCH B · 44.54M · 29 EVALS</div>
            <h3>P-Core 瓶颈单点重绘核</h3>
            <div class="metric-big c-navy">91.17% Top-1</div>
            <ul>
              <li><strong>删除 64²/32² 编码跳连</strong>，仅在 16×16 瓶颈注入 (Y₁₆, γQ₃₂, p_k)，根断源纹理直通拷贝。</li>
              <li>Noise-to-Data FM + Pseudo-Huber + 15% Pool C 反向配对 + 像素 VGG/CNX Patch-SWD。</li>
              <li>名义 6 步 DPM-2M（含首步中点）= <strong>7×4 P + 1 E = 29 次流评估</strong>；E→P 离散交界 RMSE=0.194。</li>
            </ul>
          </div>
        </div>
      </div>
      <div class="takeaway">
        <span><strong>为什么优于单一共享流？</strong> 等预算单核 Unified58M（58.04M）在 C=0.50（55.6% vs <strong>76.5%</strong>）与 s=1.50（74.7% vs <strong>91.2%</strong>）均大幅落后专一化 E+P（55.67M）。</span>
        <span class="mono">P1 / P9e Controlled Proof</span>
      </div>
    </section>

    <!-- ==================== SLIDE 6: INNOVATION III — ASYMMETRIC CODEC ==================== -->
    <section class="slide" data-title="核心创新 III：阶段非对称编解码（A0 vs S10B）">
      <div class="kicker-bar">
        <span class="kicker">05 · INNOVATION III · STAGE-ASYMMETRIC CODEC</span>
        <span class="slide-idx">06 / 12</span>
      </div>
      <h2 class="slide-title">Filter III：为什么“编码必须保真、解码越剪越准”？</h2>
      <p class="slide-deck">同一套 SD-VAE 编解码体系上，编码压缩触发质量崩塌，解码 Taylor 剪枝 −78.5% 参数量却带来精度与速度双赢。</p>
      <div class="content">
        <div class="grid-2">
          <div class="card card-tint-crimson">
            <div class="card-num">STAGE 0 · ENCODER NEGATIVE CONTROL (enc20)</div>
            <h3>编码端压缩：4/6 质量门明确拒绝</h3>
            <div class="metric-big c-crimson">34.16M → 19.23M (REJECT)</div>
            <ul>
              <li>裁剪编码器 <code>enc20</code> 在高内容 E/P 工作点造成系统性退化：<strong>ΔDINO-C −0.0064 至 −0.0092</strong>，<strong>ΔLPIPS +0.0044 至 +0.0108</strong>。</li>
              <li>仅在极端重绘 P s=1.50 勉强通过（−0.0009），整体 <strong>1 通过 / 4 拒绝 / 1 未决</strong>。</li>
              <li><strong>工程决策</strong>：保持冻结全容量 <code>A0</code>（34.16M），通过无损 <strong>A0 TRT FP16</strong> 编译解决 64.3% 编码耗时瓶颈（6/6 质量门全过）。</li>
            </ul>
          </div>
          <div class="card card-tint-plum">
            <div class="card-num">STAGE 3 · PRUNED DECODER S10B (P9b FIXED LATENT)</div>
            <h3>解码端剪枝：−78.5% 参数，+7.3–12.2pp 识别率</h3>
            <div class="metric-big c-plum">10.66M · 3.43× 加速</div>
            <ul>
              <li>基于 49.49M SD-VAE 解码器做 Taylor 剪枝（通道宽度 <code>[64,128,192,256]</code>）+ L1/LPIPS 恢复（非教师蒸馏），内置并恰好执行一次 <code>post_quant_conv</code>。</li>
              <li><strong>完全相同的 P8 潜变量对照（P9b）</strong>：s=0.85 <code>50.5→57.8%</code>、s=1.00 <code>58.0→70.2%</code>（+12.2pp）、s=1.50 <code>82.8→91.2%</code>，全面超越 49.5M SD-VAE 与 WikiArt-FT（63.5%）。</li>
              <li><strong>R3 S3 严谨边界</strong>：方向对比度差为 −0.0148，故严格表述为“固定潜变量目标识别率实证提升”，且仅以约 0.015 DINO-C 代价换取 3.43× 解码速度（74.8→21.8ms）。</li>
            </ul>
          </div>
        </div>
      </div>
    </section>

    <!-- ==================== SLIDE 7: MAIN RESULTS — PARETO ==================== -->
    <section class="slide" data-title="主基准性能：Cross600 帕累托前沿全景">
      <div class="kicker-bar">
        <span class="kicker">06 · MAIN BENCHMARK · CROSS600 PARETO FRONTIER</span>
        <span class="slide-idx">07 / 12</span>
      </div>
      <h2 class="slide-title">Cross600（512²）全景对比：跨区间领先轻量与商用模型</h2>
      <div class="content">
        <div class="fig-wrap">
          {svg_pareto}
        </div>
      </div>
      <div class="takeaway">
        <span><strong>核心胜出点</strong>：E (λ=0.75) 胜 Seedream 4.5 &amp; StyTr²；P (s=0.72) 配对显著胜 Qwen-Img-2.1T（+9.2pp）；StyleGallery 锚点 <strong>Top-1 +10.02pp</strong>（快 <strong>470×</strong>），诚实报告 DINO-S −0.0210。</span>
        <span class="mono">Causal Wrong-ID: 57.8% → 1.5% (+56.3pp)</span>
      </div>
    </section>

    <!-- ==================== SLIDE 8: MECHANISTIC EVIDENCE ==================== -->
    <section class="slide" data-title="四组受控机制消融实验">
      <div class="kicker-bar">
        <span class="kicker">07 · CAUSAL ABLATIONS · FOUR MECHANISTIC GROUPS</span>
        <span class="slide-idx">08 / 12</span>
      </div>
      <h2 class="slide-title">四组受控因果消融：逐项验证阶段非对称机理</h2>
      <div class="content">
        <div class="fig-wrap">
          {svg_mech}
        </div>
      </div>
      <div class="takeaway">
        <span><strong>统计纪律</strong>：150 源图聚类自助法（95% CI）；R3 B3 2×2 析因显示容量×初稿正交互在 s=1.00 显著（<strong>+4.83pp [2.33,7.50]</strong>）、s=0.85 跨零（区间依赖），固定旋钮增量不作简单累加。</span>
        <span class="mono">fig3_mechanistic_evidence_en.svg</span>
      </div>
    </section>

    <!-- ==================== SLIDE 9: F1 ARTIST-HOLDOUT & EFFICIENCY ==================== -->
    <section class="slide" data-title="独立泛化（F1 未见艺术家）与 3060 阶段剖析">
      <div class="kicker-bar">
        <span class="kicker">08 · INDEPENDENT GENERALIZATION &amp; HARDWARE PROFILING</span>
        <span class="slide-idx">09 / 12</span>
      </div>
      <h2 class="slide-title">最新 F1 未见艺术家独立基准（2026-11-30）与 3060 阶段剖析</h2>
      <div class="content">
        <div class="fig-wrap">
          {svg_f1}
        </div>
      </div>
      <div class="takeaway">
        <span><strong>F1 重大突破</strong>：38 位零重叠未见艺术家上，闭集 P 等内容锚点 <strong>Top-1 +10.24pp</strong> 胜 StyleGallery 且 <strong>DINO-S 追平 (+0.0023)</strong>、LPIPS 更优 (−0.0178)；错控因果差 <strong>+60.8pp</strong>。</span>
        <span class="mono">n=750 · 30/30 Paired Stats Complete</span>
      </div>
    </section>

    <!-- ==================== SLIDE 10: OPEN-REF CLEAVE-ONE & BOUNDARIES ==================== -->
    <section class="slide" data-title="开放域扩展 CLEAVE-One 与诚实负结果">
      <div class="kicker-bar">
        <span class="kicker">09 · OPEN-REFERENCE EXTENSION &amp; HONEST SCIENTIFIC BOUNDARIES</span>
        <span class="slide-idx">10 / 12</span>
      </div>
      <h2 class="slide-title">开放域单参考 CLEAVE-One（V36/V37）与探索性 VLM 审计</h2>
      <p class="slide-deck">将原型库替换为 0.94M StyleMLP + Reference-A3，在 131 流派 76,319 张画作（严格排除 Core-5）上验证开放域能力与清晰边界。</p>
      <div class="content">
        <div class="grid-3">
          <div class="card card-tint-plum">
            <div class="card-num">V36 CLEAVE-ONE · CORE-5 UNSEEN</div>
            <h3>未见画派迁移与实例响应</h3>
            <div class="metric-big c-plum">54.83% / 92.0%</div>
            <ul>
              <li>Cross600（τ₀=0.50/0.35）达 <strong>43.83% / 54.83% Top-1</strong>；F1 未见艺术家上显著超越 AesPA（+7.91pp）。</li>
              <li><strong>Ref-A3 消融</strong>：14.3% → 24.3% → 43.8%；2×2 交叉证实 A3 与神经 P 缺一不可。</li>
              <li><strong>F3 实例控制</strong>：参考图互换 2-way 达 <strong>87.5% / 92.0%</strong>；等色对 65.6%（固定 A3 78.1%），具备非色彩笔触响应。</li>
            </ul>
          </div>
          <div class="card card-tint-crimson">
            <div class="card-num">HONEST BOUNDARIES · R3 S2 B2 &amp; V37</div>
            <h3>严格同参考短板与 V37 负结果</h3>
            <div class="metric-big c-crimson">−0.090 Inst-S</div>
            <ul>
              <li><strong>R3 S2 B2 同参考 RGB 对照</strong>：V36 实例级 DINO-S（−0.090）与 CSD（−0.107）明确落后 StyleGallery；自然照片 F6 内容分降至 0.243。</li>
              <li><strong>V37 Ref-E 负结果（+8,402 步）</strong>：E0/E1 均未超越 V36 P+A3（E1+P 落后 −7.7~13.0pp），定位到 Task-A 目标 Q₃₂ 梯度占比高达 <strong>81.14%</strong> 导致快捷坍缩。</li>
            </ul>
          </div>
          <div class="card">
            <div class="card-num">EXPLORATORY VLM AUDIT · F2 &amp; R3 N1</div>
            <h3>自动 VLM 盲评（非校准人类偏好）</h3>
            <div class="metric-big c-navy">4.55 vs 4.07</div>
            <ul>
              <li>Qwen3.8-27B（75 任务）：闭集 s=0.85 内容（<strong>4.547</strong>）与洁净度（<strong>3.893</strong>）高于 StyleGallery（4.067 / 3.360），明显胜 StyTr²（24:12）与 AesPA（30:5）。</li>
              <li>成对负于更洁净的 Seedream 4.5（9:27）与自身 E λ=0.75（11:23），揭示重绘伪影代价；CLEAVE-One 内容分偏低（2.920）。</li>
              <li>注：R3 N1 未通过 N0 校准，严格定位为探索性诊断。</li>
            </ul>
          </div>
        </div>
      </div>
    </section>

    <!-- ==================== SLIDE 11: DEPLOYMENT ACCEPTANCE LEDGER ==================== -->
    <section class="slide" data-title="端到端工程部署与 12GB RTX 3060 质量验收">
      <div class="kicker-bar">
        <span class="kicker">10 · PRODUCTION ENGINEERING &amp; QUALITY-GATED DEPLOYMENT</span>
        <span class="slide-idx">11 / 12</span>
      </div>
      <h2 class="slide-title">RTX 4090 &amp; 12GB RTX 3060 端到端验收台账（RGB→RGB）</h2>
      <p class="slide-deck">严守“速度必须过 6/6 全量 test750 非劣效质量门”的工程铁律，明确区分验收通过、暂缓与拒绝方案。</p>
      <div class="content">
        <table class="ed-table">
          <thead>
            <tr>
              <th>硬件 / 运行时配置</th>
              <th>常驻参数</th>
              <th>Batch</th>
              <th>端到端耗时 (ms/img)</th>
              <th>吞吐 (img/s)</th>
              <th>质量门与工程决策</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>RTX 4090 Warm E-Only (P9)</td>
              <td class="mono">68.3M</td>
              <td class="mono">B1 / B16</td>
              <td class="mono">41.7 / 30.2</td>
              <td class="mono"><strong>24.0 / 33.1</strong></td>
              <td>潜变量缓存态 B16 达 77.1 img/s</td>
            </tr>
            <tr>
              <td>RTX 4090 Warm E→A3→P (P8, 29 Evals)</td>
              <td class="mono">112.84M</td>
              <td class="mono">B1 / B16</td>
              <td class="mono">108.7 / 69.8</td>
              <td class="mono"><strong>9.2 / 14.3</strong></td>
              <td>峰值显存 0.83 / 6.52 GB</td>
            </tr>
            <tr class="hi">
              <td>RTX 3060 PyTorch Optimized (E / E→P)</td>
              <td class="mono">68.3 / 112.8M</td>
              <td class="mono">B2 / B4</td>
              <td class="mono">81.2 / 182.0</td>
              <td class="mono"><strong>12.31 / 5.49</strong></td>
              <td><strong>PASS (6/6 门全过)</strong> · |ΔC|≤0.0004, |ΔTop-1|≤0.83pp</td>
            </tr>
            <tr class="hi">
              <td>RTX 3060 A0 TRT FP16 (E / E→P)</td>
              <td class="mono">112.84M</td>
              <td class="mono">B4</td>
              <td class="mono">61.15 / 160.87</td>
              <td class="mono"><strong>16.35 / 6.22</strong></td>
              <td><strong>PASS (6/6 门全过)</strong> · 精准消除 A0 64.3% 瓶颈</td>
            </tr>
            <tr>
              <td>RTX 3060 V36 CLEAVE-One (新参 / 缓存参)</td>
              <td class="mono">90.3M</td>
              <td class="mono">B1 / B4</td>
              <td class="mono">424.1 / 387.3</td>
              <td class="mono">2.36 / 2.58</td>
              <td>缓存参考态 B1 331.2ms / B4 312.4ms</td>
            </tr>
            <tr>
              <td>RTX 3060 Fast-5 (5 步 Euler) P</td>
              <td class="mono">112.84M</td>
              <td class="mono">B4</td>
              <td class="mono">153.55</td>
              <td class="mono">6.51</td>
              <td><strong>暂缓采用</strong>（Same150 s=1.00 CI [−4.0,+1.3] 未决）</td>
            </tr>
            <tr class="rej">
              <td>RTX 3060 enc20 / 单分支 CFG 蒸馏</td>
              <td class="mono">19.2M / 44M</td>
              <td class="mono">B4 (P)</td>
              <td class="mono">175.4 / 116.7</td>
              <td class="mono">5.7 / 8.57</td>
              <td><strong>明确拒绝</strong>（enc20 4/6 败；CFG 蒸馏掉 −3.2~7.8pp）</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="takeaway">
        <span><strong>3060 瓶颈洞见</strong>：E-Only 耗时由 A0（64.3%）+ S10B（27.2%）主导，E-Core 仅 4.7%；E→P 中 P-Core 占 50.1%、A3 仅 0.09%。</span>
        <span class="mono">Host Float32 RGB→RGB Contract</span>
      </div>
    </section>

    <!-- ==================== SLIDE 12: CONCLUSION & FUTURE ==================== -->
    <section class="slide" data-title="总结贡献与未来研究方向">
      <div class="kicker-bar">
        <span class="kicker">11 · SUMMARY &amp; FUTURE DIRECTIONS</span>
        <span class="slide-idx">12 / 12</span>
      </div>
      <h2 class="slide-title">研究总结与四项清晰演进方向</h2>
      <div class="content">
        <div class="grid-2">
          <div class="card card-tint-navy">
            <div class="card-num">CORE TAKEAWAYS</div>
            <h3>CLEAVE 的四项核心贡献</h3>
            <ul>
              <li><strong>科学洞察</strong>：以 260× 扩容悖论与编解码对照确立<strong>阶段非对称信息控制</strong>范式——“更多容量可能保留错误信息”。</li>
              <li><strong>几何过滤（Filter I）</strong>：零 DINOv2 的 ConvNeXt-S3 Stiefel Q₃₂ 精确中和二阶 Gram 泄漏（95.7%→20.7%），NS10 稳定可部署。</li>
              <li><strong>双核传输（Filter II）</strong>：E-Core + 0 参数 A3 + 瓶颈单点 P-Core 打破源锁定（+49pp），显著优于等预算单核 Unified58M。</li>
              <li><strong>实证与落地</strong>：Cross600 达 91.2%，F1 未见艺术家 +10.24pp 胜 StyleGallery 且 DINO-S 持平；12GB RTX 3060 达 16.35/6.22 img/s（6/6 门过）。</li>
            </ul>
          </div>
          <div class="card">
            <div class="card-num">OPEN FRONTIERS &amp; NEXT STEPS</div>
            <h3>未来工作的四个明确方向</h3>
            <ul>
              <li><strong>弥合 Cross600 DINO-S 差距与难迁移画派</strong>：针对早期文艺复兴与浮世绘，在不牺牲构图的前提下进一步提升风格几何重塑。</li>
              <li><strong>平滑双核交界</strong>：消除 E-Only 与 E→A3→P 之间的离散跳变（当前 RMSE = 0.1935），实现全区间连续可控体验。</li>
              <li><strong>突破开放域单参考瓶颈</strong>：重构无目标 Q₃₂ 快捷坍缩的参考条件结构监督，缩小 CLEAVE-One 与重型扩散在实例风格与自然照片上的差距。</li>
              <li><strong>去偏双盲人类主观评测</strong>：以位置互换与人工校准替代探索性 VLM，建立权威感知美学验收基准。</li>
            </ul>
          </div>
        </div>
      </div>
      <div class="takeaway">
        <span><strong>感谢聆听 · Q &amp; A</strong> — 中文论文见 <code>docs/paper_zh/CLEAVE_paper_zh.{{md,tex}}</code> · 英文高清矢量图见 <code>docs/paper_zh/figures/*.svg</code></span>
        <span class="mono">CLEAVE V35 Final · 2026-12</span>
      </div>
    </section>

  </main>

  <!-- Navigation Controls -->
  <footer id="nav-bar">
    <div class="nav-group">
      <button class="nav-btn" id="btn-prev" title="上一页 (←)">← 上一页</button>
      <span id="counter">01 / 12</span>
      <button class="nav-btn" id="btn-next" title="下一页 (→ / Space)">下一页 →</button>
    </div>
    <div id="progress-track" title="点击跳转">
      <div id="progress-fill"></div>
    </div>
    <div class="nav-group">
      <button class="nav-btn" id="btn-ov" title="总览 (G)">目录总览 (G)</button>
      <button class="nav-btn" id="btn-print" title="打印或另存为 16:9 PDF">导出 PDF</button>
    </div>
  </footer>

  <!-- Slide Overview Modal -->
  <div id="overview">
    <div class="ov-head">
      <h2 style="font-family:var(--font-serif); font-size:22px;">CLEAVE 演示文稿目录总览（共 12 页）</h2>
      <button class="nav-btn" id="btn-ov-close">关闭 (Esc)</button>
    </div>
    <div class="ov-grid" id="ov-grid"></div>
  </div>

  <script>
    (function () {{
      const slides = Array.from(document.querySelectorAll('.slide'));
      const total = slides.length;
      let idx = 0;

      const counterEl = document.getElementById('counter');
      const fillEl = document.getElementById('progress-fill');
      const ovEl = document.getElementById('overview');
      const ovGrid = document.getElementById('ov-grid');

      function scaleSlides() {{
        const availW = window.innerWidth - 48;
        const availH = window.innerHeight - 76;
        const s = Math.min(availW / 1280, availH / 720, 1.25);
        slides.forEach(sl => {{
          sl.style.transform = `scale(${{s.toFixed(4)}})`;
        }});
      }}

      function go(n) {{
        idx = Math.max(0, Math.min(total - 1, n));
        slides.forEach((sl, i) => sl.classList.toggle('active', i === idx));
        const cur = String(idx + 1).padStart(2, '0');
        const tot = String(total).padStart(2, '0');
        counterEl.textContent = `${{cur}} / ${{tot}}`;
        fillEl.style.width = `${{((idx + 1) / total) * 100}}%`;
        document.querySelectorAll('.ov-item').forEach((it, i) => it.classList.toggle('cur', i === idx));
        if (history.replaceState) {{
          history.replaceState(null, '', '#slide-' + (idx + 1));
        }}
      }}

      // Populate Overview
      slides.forEach((sl, i) => {{
        const item = document.createElement('div');
        item.className = 'ov-item' + (i === 0 ? ' cur' : '');
        item.innerHTML = `<div class="ov-num">SLIDE ${{String(i + 1).padStart(2, '0')}}</div><div class="ov-title">${{sl.dataset.title || ''}}</div>`;
        item.addEventListener('click', () => {{
          go(i);
          ovEl.classList.remove('open');
        }});
        ovGrid.appendChild(item);
      }});

      document.getElementById('btn-prev').addEventListener('click', () => go(idx - 1));
      document.getElementById('btn-next').addEventListener('click', () => go(idx + 1));
      document.getElementById('btn-ov').addEventListener('click', () => ovEl.classList.toggle('open'));
      document.getElementById('btn-ov-close').addEventListener('click', () => ovEl.classList.remove('open'));
      document.getElementById('btn-print').addEventListener('click', () => window.print());
      document.getElementById('progress-track').addEventListener('click', (e) => {{
        const r = e.currentTarget.getBoundingClientRect();
        const frac = (e.clientX - r.left) / r.width;
        go(Math.floor(frac * total));
      }});

      window.addEventListener('keydown', (e) => {{
        if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {{
          e.preventDefault(); go(idx + 1);
        }} else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {{
          e.preventDefault(); go(idx - 1);
        }} else if (e.key === 'Home') {{
          go(0);
        }} else if (e.key === 'End') {{
          go(total - 1);
        }} else if (e.key === 'g' || e.key === 'G') {{
          ovEl.classList.toggle('open');
        }} else if (e.key === 'Escape') {{
          ovEl.classList.remove('open');
        }}
      }});

      window.addEventListener('resize', scaleSlides);
      scaleSlides();

      // Support deep linking #slide-N
      const m = location.hash.match(/slide-(\\d+)/);
      if (m) {{
        go(parseInt(m[1], 10) - 1);
      }} else {{
        go(0);
      }}
    }})();
  </script>
</body>
</html>
"""

    os.makedirs(os.path.dirname(OUT_HTML), exist_ok=True)
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Wrote {OUT_HTML} ({len(html):,} bytes)")


if __name__ == "__main__":
    build()
