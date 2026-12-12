"""Build icme2027/HELIOS_展示PPT.pptx: native editable 16:9 PowerPoint presentation with speaker notes."""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
OUT = ROOT / "HELIOS_展示PPT.pptx"

NAVY = RGBColor(15, 23, 42)
SLATE = RGBColor(71, 85, 105)
WHITE = RGBColor(255, 255, 255)
LIGHT_BG = RGBColor(248, 250, 252)
CARD_BD = RGBColor(203, 213, 225)
TEAL = RGBColor(13, 148, 136)
TEAL_DARK = RGBColor(17, 94, 89)
TEAL_SOFT = RGBColor(240, 253, 250)
GRN = RGBColor(5, 150, 105)
GRN_SOFT = RGBColor(236, 253, 245)
CRIMSON = RGBColor(190, 18, 60)
CRIM_SOFT = RGBColor(255, 241, 242)
AMBER = RGBColor(180, 83, 9)
AMB_SOFT = RGBColor(255, 251, 235)
FONT = "Microsoft YaHei"


def set_run(run, text, size=13, bold=False, color=NAVY, font=FONT):
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def add_box(slide, x, y, w, h, fill=LIGHT_BG, border=CARD_BD, lw=1.0, radius=True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius:
        shp.adjustments[0] = 0.04
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if border is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = border
        shp.line.width = Pt(lw)
    return shp


def add_text(slide, x, y, w, h, lines, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    for idx, item in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(item.get("after", 4))
        for seg in item["runs"]:
            set_run(p.add_run(), seg[0], size=seg[1], bold=seg[2], color=seg[3])
    return tb


def chrome(slide, title, subtitle, page_no, total=14, notes=""):
    hdr = add_box(slide, 0, 0, 13.333, 0.82, fill=NAVY, border=None, radius=False)
    hdr.text_frame.text = ""
    add_box(slide, 0, 0.82, 13.333, 0.05, fill=TEAL, border=None, radius=False)
    add_text(slide, 0.45, 0.14, 8.6, 0.55, [
        {"runs": [(title, 17.5, True, WHITE)], "after": 0}
    ])
    add_text(slide, 8.9, 0.24, 4.0, 0.40, [
        {"runs": [(subtitle, 11, False, RGBColor(153, 246, 228))], "after": 0}
    ], align=PP_ALIGN.RIGHT)

    add_box(slide, 0, 7.12, 13.333, 0.38, fill=LIGHT_BG, border=None, radius=False)
    add_text(slide, 0.45, 7.15, 9.5, 0.30, [
        {"runs": [("HELIOS  |  面向实时全区间艺术风格迁移的混合生成双核架构（RTX 3060 部署）", 9.5, False, SLATE)], "after": 0}
    ])
    add_text(slide, 11.2, 7.15, 1.7, 0.30, [
        {"runs": [(f"{page_no} / {total}", 9.5, True, SLATE)], "after": 0}
    ], align=PP_ALIGN.RIGHT)
    if notes:
        slide.notes_slide.notes_text_frame.text = notes


def takeaway_bar(slide, text, y=6.42):
    add_box(slide, 0.45, y, 12.43, 0.56, fill=TEAL_SOFT, border=TEAL, lw=1.1)
    add_text(slide, 0.58, y + 0.08, 12.18, 0.42, [
        {"runs": [("核心结论：", 11.5, True, TEAL_DARK), (text, 11.5, False, NAVY)], "after": 0}
    ])


def add_table(slide, x, y, w, h, rows, col_widths, highlight_rows=(), font_size=10.5):
    tbl_shp = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shp.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)
    for ri, row in enumerate(rows):
        is_hdr = ri == 0
        is_hi = ri in highlight_rows
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.05)
            cell.margin_right = Inches(0.05)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.fill.solid()
            if is_hdr:
                cell.fill.fore_color.rgb = NAVY
            elif is_hi:
                cell.fill.fore_color.rgb = GRN_SOFT
            elif ri % 2 == 1:
                cell.fill.fore_color.rgb = LIGHT_BG
            else:
                cell.fill.fore_color.rgb = WHITE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            txt = str(val)
            bold = is_hdr or is_hi or txt.startswith("*")
            if txt.startswith("*"):
                txt = txt[1:]
            col = WHITE if is_hdr else (TEAL_DARK if is_hi else NAVY)
            set_run(p.add_run(), txt, size=font_size, bold=bold, color=col)
    return tbl_shp


def add_pic_fit(slide, path: Path, x, y, max_w, max_h):
    from PIL import Image
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w, h = iw * scale, ih * scale
    px = x + (max_w - w) / 2
    py = y + (max_h - h) / 2
    slide.shapes.add_picture(str(path), Inches(px), Inches(py), width=Inches(w), height=Inches(h))


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # 1. Title Slide
    s = prs.slides.add_slide(blank)
    add_box(s, 0, 0, 13.333, 3.35, fill=NAVY, border=None, radius=False)
    add_box(s, 0, 3.35, 13.333, 0.08, fill=TEAL, border=None, radius=False)
    add_text(s, 0.7, 0.42, 11.9, 2.75, [
        {"runs": [("ICME 2027 论文汇报  ·  匿名投稿", 12, True, RGBColor(153, 246, 228))], "after": 10},
        {"runs": [("HELIOS：面向实时全区间风格迁移的混合生成双核架构", 24.5, True, WHITE)], "after": 8},
        {"runs": [("HELIOS: Hybrid Generative Cores for Real-Time, All-Regime Artistic Style Transfer", 14.5, True, RGBColor(226, 232, 240))], "after": 6},
        {"runs": [("Hybrid Efficiency–Performance Latent Inference with Orthogonalized Statistics", 12, False, RGBColor(153, 246, 228))], "after": 0},
    ])
    kpis = [
        ("+22.8 / +42.4 pp", "混合专用与 E+A3 破锁\n破除单一流内容上限", GRN_SOFT, GRN),
        ("C ∈ [.38, .92]", "打通高内容/中段/深重绘\n全工作区间无短板覆盖", TEAL_SOFT, TEAL_DARK),
        ("0.6596 / +15.23pp", "BSS 第一且等内容反超\n(P 评估减半 28→14)", AMB_SOFT, AMBER),
        ("160.4 / 253.3 ms", "单张主流 RTX 3060\nPyTorch B4（抗单图方差）", CRIM_SOFT, CRIMSON),
    ]
    for i, (big, sub, bg, fg) in enumerate(kpis):
        kx = 0.7 + i * 3.05
        add_box(s, kx, 3.95, 2.80, 1.75, fill=bg, border=fg, lw=1.4)
        add_text(s, kx + 0.08, 4.18, 2.64, 1.38, [
            {"runs": [(big, 18.5, True, fg)], "after": 10},
            {"runs": [(sub, 11, False, NAVY)], "after": 0},
        ], align=PP_ALIGN.CENTER)
    add_text(s, 0.7, 6.15, 11.9, 0.8, [
        {"runs": [("外统三区间 · 内控三频段：以 1-NFE E-Core + 6 步 P-Core 协同，耦合 Stiefel 正交条件与 78.5% 剪枝解码", 12.2, False, SLATE)], "after": 0}
    ], align=PP_ALIGN.CENTER)
    s.notes_slide.notes_text_frame.text = "开场明确主线“外统三区间、内控三频段、消费卡实时”：HELIOS 用 1-NFE E-Core 与 6 步 P-Core 在单张 RTX 3060 上以 160.4–253.3 ms（PyTorch B4）统治全部编辑区间，远低于扩散基线报告的 5–30.4 s。"

    # 2. Bottleneck & Scaling Paradox
    s = prs.slides.add_slide(blank)
    chrome(s, "研究动机：三大工作区间割裂与单一模型“缩放悖论”", "All-Regime Fracture & Monolithic Scaling Paradox", 2,
           notes="首先讲清楚三大区间孤岛（高内容端、均衡中段、深度重绘端）及跨低/中/高频域冲突，再用 58.04M 单流 C=.556 崩塌对比 E+P 覆盖 C=.924。")
    add_box(s, 0.45, 1.12, 5.9, 2.45, fill=LIGHT_BG, border=CARD_BD)
    add_text(s, 0.62, 1.22, 5.55, 2.25, [
        {"runs": [("现有方法割裂成三个孤岛（Fig. 1）", 14.5, True, NAVY)], "after": 6},
        {"runs": [("• 高内容端 (C > .78)：", 11.8, True, NAVY), ("CUT / Hist2Style 保轮廓但 Top-1 ", 11.5, False, NAVY), ("< 29%", 11.5, True, CRIMSON)], "after": 5},
        {"runs": [("• 均衡中段 ([.52, .78])：", 11.8, True, NAVY), ("StyTr² 50.5%，StyleGallery 61.2% 耗时 ", 11.5, False, NAVY), ("30.4 s", 11.5, True, CRIMSON)], "after": 5},
        {"runs": [("• 深重绘端 (C < .52)：", 11.8, True, NAVY), ("StyleID / Shot 达 78–94% 却毁几何耗时 ", 11.5, False, NAVY), ("5–24.5 s", 11.5, True, CRIMSON)], "after": 0},
    ])
    add_box(s, 0.45, 3.74, 5.9, 2.44, fill=CRIM_SOFT, border=CRIMSON)
    add_text(s, 0.62, 3.84, 5.55, 2.22, [
        {"runs": [("根因：低/中/高空间频段的冲突需求", 14.5, True, CRIMSON)], "after": 6},
        {"runs": [("高内容保持需要 ", 11.5, False, NAVY), ("高频 64² 源轮廓", 11.5, True, NAVY), ("；但强重绘一旦保留高分源跳连、", 11.5, False, NAVY), ("中频 16² Gram 协方差", 11.5, True, NAVY), ("或 ", 11.5, False, NAVY), ("49.49M 完整解码高频先验", 11.5, True, NAVY), ("，源风格与照片纹理就会泄漏。", 11.5, False, NAVY)], "after": 0},
    ])
    add_box(s, 6.6, 1.12, 6.28, 5.06, fill=WHITE, border=TEAL, lw=1.3)
    add_text(s, 6.8, 1.24, 5.9, 0.55, [
        {"runs": [("缩放悖论：单一流扩参反而锁死安全内容上限", 14.5, True, TEAL_DARK)], "after": 0}
    ])
    add_table(s, 6.75, 1.82, 5.98, 3.55, [
        ["受控实验", "生成 / s=1.5", "跨风格 / C=.50", "安全内容上限"],
        ["单流 3.16M → 34.19M", "36.7 → 49.3%", "19.9 → 19.5%", "源锁定恶化至 71.2%"],
        ["统一共享单流 58.04M", "77.73%", "61.06%", "C=.556 后崩塌"],
        ["混合双核 E+P 55.67M", "*93.07%", "*83.85% (+22.8pp)", "*C=.924 (E λ=.25)"],
        ["剪除 78.5% 解码参数", "*92.40%", "*最高 +11.07 pp", "解码提速 3.43×"],
    ], [1.95, 1.15, 1.48, 1.40], highlight_rows=(3, 4), font_size=9.5)
    add_text(s, 6.8, 5.52, 5.88, 0.55, [
        {"runs": [("注：单流 3.16M→34.19M 为论文沿用的受控缩放对照；E+P 全区间跨度 C ∈ [0.382, 0.924]。", 10, False, SLATE)], "after": 0}
    ])
    takeaway_bar(s, "单一流无法靠强度旋钮覆盖全区间；把不同频段与编辑区间的职责拆解给异构双核，方能打破质量–速度极限。")

    # 3. Hybrid P/E Inspiration
    s = prs.slides.add_slide(blank)
    chrome(s, "核心设计直觉：异构计算 E/P-Core 结构与职责分工", "E-Core Allows Gated Source Pass-Through; P-Core Blocks Penetration", 3,
           notes="用混合 CPU 的 E/P-Core 类比引出架构核心差异：E-Core 允许 64^2 源结构经 g(lambda)=1-0.8*lambda 门控直通；P-Core 禁止高分辨率源结构穿透，仅在 16^2 瓶颈注入 Q32+Y16。")
    add_pic_fit(s, FIG / "intel_pe_core.jpg", 0.45, 1.18, 5.75, 4.55)
    add_text(s, 0.45, 5.82, 5.75, 0.4, [
        {"runs": [("图源：Intel 混合架构性能–能效示意（经 IndustrialPC 发布，仅作概念类比）", 9.5, False, SLATE)], "after": 0}
    ], align=PP_ALIGN.CENTER)
    add_box(s, 6.42, 1.16, 6.46, 2.40, fill=TEAL_SOFT, border=TEAL, lw=1.2)
    add_text(s, 6.60, 1.25, 6.12, 2.22, [
        {"runs": [("能效核 E-Core（11.13M，1-NFE，160.4 ms PT B4）", 14.5, True, TEAL_DARK)], "after": 5},
        {"runs": [("• 64→32→16→32→64 残差 U-Net；", 11.4, True, NAVY), ("64² 源结构经 g(λ)=1−0.8λ 门控释放；", 11.2, False, NAVY)], "after": 4},
        {"runs": [("• 16² Q32 + SPADE，32²/64² Spatial AdaGN 调制；", 11.2, False, NAVY)], "after": 4},
        {"runs": [("• 残差输出 z_E = z₀ + λΔ_θ，保证零强度像素恒等。", 11.2, False, NAVY)], "after": 0},
    ])
    add_box(s, 6.42, 3.74, 6.46, 2.40, fill=CRIM_SOFT, border=CRIMSON, lw=1.2)
    add_text(s, 6.60, 3.83, 6.12, 2.22, [
        {"runs": [("性能核 P-Core（44.54M，6 步 DPM-2M，253.3 ms 2B）", 14.5, True, CRIMSON)], "after": 5},
        {"runs": [("• Flow U-Net，移除外部高分辨率 source skips；", 11.4, True, NAVY)], "after": 4},
        {"runs": [("• 仅在 16² bottleneck 注入 Q32 + Y16；", 11.2, False, NAVY)], "after": 4},
        {"runs": [("• 经 E+A3 播种后，均衡段可释放内容分支为 2B（28→14 次评估；BSS 0.6596）。", 11.2, False, NAVY)], "after": 0},
    ])
    takeaway_bar(s, "E-Core 允许源结构经门控直通；P-Core 不允许源结构直接穿透——经 A3 衔接覆盖 C ∈ [.38, .92]。")

    # 4. Architecture Overview
    s = prs.slides.add_slide(blank)
    chrome(s, "HELIOS 总体架构：混合双核主导 + 跨频段选择性过滤", "All-Regime Hybrid-Core Dispatch Across Low/Mid/High Bands", 4,
           notes="总体架构图保持不变，底部明确三大模块分工：Hybrid Cores (E单步+A3校准+P流匹配)、Input Filter (ConvNeXt-S3->Stiefel Q32+K8/417-D库)、Output Filter (S10B [64,128,192,256])。")
    add_pic_fit(s, FIG / "fig3_prism_architecture.png", 0.35, 0.98, 12.63, 4.95)
    cards = [
        ("Hybrid Cores（混合生成双核）", "E-Core 单步 residual editing，A3 低频解析校准，P-Core 条件 Flow Matching。", TEAL_SOFT, TEAL_DARK),
        ("Input Filter（中高频输入过滤）", "灰度 ConvNeXt-S3 → Stiefel Q32；K8 / 417-D 离线风格条件。", LIGHT_BG, NAVY),
        ("Output Filter（高频输出过滤）", "S10B 采用 [64, 128, 192, 256] 通道宽度，抑制高频自然纹理恢复。", CRIM_SOFT, CRIMSON),
    ]
    for i, (ct, cb, bg, bd) in enumerate(cards):
        cx = 0.45 + i * 4.21
        add_box(s, cx, 6.02, 4.01, 0.96, fill=bg, border=bd, lw=1.1)
        add_text(s, cx + 0.1, 6.07, 3.8, 0.85, [
            {"runs": [(ct, 11.2, True, bd)], "after": 2},
            {"runs": [(cb, 10, False, NAVY)], "after": 0},
        ])

    # 5. Hybrid Generative Cores (§3.1)
    s = prs.slides.add_slide(blank)
    chrome(s, "§3.1 非对称混合生成双核：双套训练目标与打破轨迹源锁定", "Distinct Training Objectives for E-Core & P-Core + Decoupled A3", 5,
           notes="讲清楚我们不仅设计了双核网络，更专门设计了两套不同的训练目标：E-Core 是一致双档教师蒸馏+连续强度+Smooth-L1/Haar/感知/Projected GAN；P-Core 是 Noise-to-Data Flow Matching+Pseudo-Huber/Patch-SWD/独立dropout。")
    add_box(s, 0.45, 1.12, 6.25, 5.08, fill=LIGHT_BG, border=CARD_BD)
    add_text(s, 0.62, 1.22, 5.9, 4.88, [
        {"runs": [("为什么单一流重绘会“源锁定”？", 14.0, True, CRIMSON)], "after": 4},
        {"runs": [("类 SDEdit 从 z_τ0 = (1−τ0)ε + τ0 z_s 起步时，τ0 → 1 使分离目标分布的似然按 τ0²/(1−τ0)² 指数衰减，微小类源残余即可锁死轨迹。", 11.0, False, NAVY)], "after": 8},
        {"runs": [("双核两套专门训练目标 + A3 校准", 14.0, True, TEAL_DARK)], "after": 5},
        {"runs": [("E-Core 训练：", 11.6, True, NAVY), ("一致双档教师蒸馏 + 连续强度训练，联合 latent Smooth-L1、Haar 高频约束、解码感知损失与 Projected GAN。", 11.1, False, NAVY)], "after": 5},
        {"runs": [("A3 校准（0 参数）：", 11.6, True, NAVY), ("19×19 高斯分离高频亮度 L_high 原封透传，仅对齐低频亮度与色度目标统计矩。", 11.1, False, NAVY)], "after": 5},
        {"runs": [("P-Core 训练：", 11.6, True, NAVY), ("Noise-to-Data Flow Matching，采用 Pseudo-Huber、稀疏 Patch-SWD 与独立内容/风格 dropout。", 11.1, False, NAVY)], "after": 0},
    ])
    add_table(s, 6.95, 1.12, 5.93, 3.85, [
        ["固定 P 权重受控起点干预 (s=1.00)", "DINO-C↑", "DINO-S↑", "Top-1↑"],
        ["源潜变量 / 色度起点（源锁定）", ".7885 / .7634", ".5008 / .5046", "25.87 / 31.73%"],
        ["E-Core 草稿（无 A3）", ".5951", ".5684", "72.00%\n(+40.27pp)"],
        ["E-Core 草稿 + 解析 A3", ".6011", "*.5750", "*74.13%\n(+42.40pp)"],
        ["目标草稿 + 错误 P 条件", ".6101", ".5610", "61.33%\n(−12.80pp)"],
        ["错误草稿 + 目标 P 条件", ".6159", ".5362", "21.87%\n(−52.27pp)"],
    ], [2.53, 1.00, 1.00, 1.40], highlight_rows=(3,), font_size=10.0)
    add_box(s, 6.95, 5.15, 5.93, 1.05, fill=TEAL_SOFT, border=TEAL)
    add_text(s, 7.10, 5.23, 5.65, 0.9, [
        {"runs": [("安全内容上限对比（Group 1）：", 11.5, True, TEAL_DARK), ("58.04M 单一流超过 C=.556 即崩塌；混合 E+P 在 C=.50 高 +22.79 pp 并安全覆盖至 C=.924。", 11.2, False, NAVY)], "after": 0}
    ])
    takeaway_bar(s, "不仅设计了双核结构，更专门定制了两套互补训练目标，配合 A3 彻底打破轨迹源锁定。")

    # 6. Input Filter (§3.2)
    s = prs.slides.add_slide(blank)
    chrome(s, "§3.2 中高频输入滤波器：Stiefel Q32 + K8 路由 + Zero-DINO", "Zero-DINO ConvNeXt Conditioning, Gram Neutralization & K8 Routing", 6,
           notes="突出两项核心工程特色：Zero-DINO generation 用冻结 ConvNeXt-S3 替代推理路径中的 DINOv2 特征以降低成本；K8 场景自适应路由为每个画派离线编译 8 个子风格原型。")
    add_box(s, 0.45, 1.12, 6.55, 5.05, fill=LIGHT_BG, border=CARD_BD)
    add_text(s, 0.65, 1.24, 6.15, 4.82, [
        {"runs": [("1) Zero-DINO generation 与中频协方差泄漏", 14.0, True, NAVY)], "after": 5},
        {"runs": [("• Zero-DINO 推理：用冻结灰度 ConvNeXt-S3（12.35M）替代推理路径中的 DINOv2 特征以降低推理成本，中心化投影得 Z ∈ R^(32×256)。\n• 标准 PCA 或对角白化保留跨通道相关，5 类 Gram 探针仍达 ", 11.3, False, NAVY), ("95.0%–95.67%", 11.3, True, CRIMSON), ("。", 11.3, False, NAVY)], "after": 8},
        {"runs": [("2) Stiefel 极分解投影（命题 1）", 14.0, True, TEAL_DARK)], "after": 5},
        {"runs": [("Q_32(x) = √N · U Vᵀ = (Z Zᵀ / N)^(-1/2) Z", 13.5, True, TEAL_DARK)], "after": 5},
        {"runs": [("• 满足零均值与严格单位样本 Gram 协方差（Q Qᵀ / N = I_32）的唯一 Frobenius 最近矩阵；推理用 10 步 Newton–Schulz（RMSE 5.12×10⁻⁵），配合高频轮廓 C64。", 11.3, False, NAVY)], "after": 0},
    ])
    add_table(s, 7.25, 1.12, 5.63, 2.75, [
        ["源条件特征表示", "5 类 Gram 探针↓", "All750 Top-1 (s=1.0)↑"],
        ["原始 CNX-S3 / PCA-32", "91.33% / 95.00%", "69.33%"],
        ["Whiten-32（双种子）", "95.67%", "70.67% / 69.20%"],
        ["Stiefel Q32（双种子）", "*20.67% (近 20% 随机)", "*74.13% / 74.80%"],
    ], [2.15, 1.70, 1.78], highlight_rows=(3,))
    add_box(s, 7.25, 4.02, 5.63, 2.15, fill=AMB_SOFT, border=AMBER)
    add_text(s, 7.42, 4.12, 5.3, 1.95, [
        {"runs": [("K8 场景自适应路由（417-D 离线库）", 13.2, True, AMBER)], "after": 4},
        {"runs": [("每个画派离线编译 8 个子风格原型，通过源图粗布局选择目标风格统计，避免单一类别均值无法覆盖风格多模态。\n（且空间布局探针仍达 76.33%，双种子稳胜白化 +3.47/+5.60 pp）", 11.0, False, NAVY)], "after": 0},
    ])
    takeaway_bar(s, "Zero-DINO 条件 + Stiefel 中频正交过滤 + K8 场景路由：兼顾低推理成本、零风格泄漏与风格多模态。")

    # 7. Output Filter (§3.3)
    s = prs.slides.add_slide(blank)
    chrome(s, "§3.3 高频输出滤波器：S10B 工程剪枝与高频响应重塑", "Taylor Importance Pruning → L1+LPIPS Recovery → Same-Latent Verification", 7,
           notes="突出 S10B 的完整设计链路（Taylor 通道重要性剪枝 -> L1+LPIPS 感知恢复 -> 同 latent 验证），强调它不只是模型瘦身，还改变了风格化 latent 的解码高频响应。")
    add_box(s, 0.45, 1.15, 5.65, 5.0, fill=LIGHT_BG, border=CARD_BD)
    add_text(s, 0.62, 1.26, 5.3, 4.78, [
        {"runs": [("S10B 工程设计链路", 14.0, True, TEAL_DARK)], "after": 5},
        {"runs": [("Taylor 通道重要性剪枝 → L1 + LPIPS 感知恢复 → 同 latent 验证", 11.8, True, NAVY)], "after": 8},
        {"runs": [("改变对风格化 latent 的高频响应", 14.0, True, CRIMSON)], "after": 5},
        {"runs": [("• S10B 不只是把 49.49M 压缩为 ", 11.4, False, NAVY), ("10.66M", 11.4, True, TEAL_DARK), ("（宽度 [64,128,192,256]，独立解码快 3.43×），更在同潜变量上将 Haar-HH 自然高频恢复能量压低 ", 11.4, False, NAVY), ("1.78–2.03×", 11.4, True, CRIMSON), ("。\n• 全量 WikiArt 微调完整解码器会过度平滑细节（68.67%），不如选择性剪枝（75.07%）。", 11.4, False, NAVY)], "after": 0},
    ])
    add_table(s, 6.35, 1.15, 6.53, 3.35, [
        ["解码器（完全同一批潜变量）", "参数量", "E λ=.90", "P s=.85", "P s=1.00", "P s=1.50"],
        ["原版 SD-VAE", "49.49M", "57.33%", "59.07%", "64.00%", "84.67%"],
        ["WikiArt 全量微调 VAE", "49.49M", "59.47%", "62.40%", "68.67%", "80.93%"],
        ["剪枝 S10B（独立解码 3.43×）", "*10.66M", "*65.60%", "*65.47%", "*75.07%", "*92.40%"],
        ["较原版 SD-VAE 净增益", "−78.5%", "+8.27pp", "+6.40pp", "*+11.07pp", "+7.73pp"],
    ], [1.95, 0.82, 0.90, 0.90, 1.06, 0.90], highlight_rows=(3,), font_size=9.6)
    add_box(s, 6.35, 4.75, 6.53, 1.40, fill=GRN_SOFT, border=GRN)
    add_text(s, 6.52, 4.88, 6.2, 1.15, [
        {"runs": [("质量与速度双赢：", 13.5, True, GRN)], "after": 4},
        {"runs": [("在不改动任何上游潜空间轨迹的前提下，剪除 78.5% 解码器参数同时带来最高 +11.07 pp 目标风格准确率与 3.43× 独立解码提速。", 11.5, False, NAVY)], "after": 0},
    ])
    takeaway_bar(s, "解码器不是中性显示部件：紧凑剪枝本身就是阻断自然纹理回弹的第三道信息滤波器。")

    # 8. Protocol & BSS
    s = prs.slides.add_slide(blank)
    chrome(s, "评测协议与平衡风格迁移分数（BSS）", "All750 Benchmark & Scale-Calibrated Soft-Minimum", 8,
           notes="重点解释为什么 BSS 的尺度校准是客观等权的：C、风格增益 (S-S0)/0.25、特异性增益 (T-T0)/(1-T0) 均对齐到单位有效跨度，再用相同温度系数 beta=5 求软最小值。")
    add_box(s, 0.45, 1.15, 5.75, 5.0, fill=LIGHT_BG, border=CARD_BD)
    add_text(s, 0.65, 1.28, 5.35, 4.75, [
        {"runs": [("WikiArt All750 冻结评测基准", 15, True, NAVY)], "after": 8},
        {"runs": [("• 分辨率与流派：", 12, True, NAVY), ("512×512，五大流派（ER / Imp / Min / Roc / Uki，共 5,000 张训练画作，每派 1,000 张）。", 11.8, False, NAVY)], "after": 8},
        {"runs": [("• 任务范围：", 12, True, NAVY), ("150 张源图 × 5 目标画派 = 750 任务（600 跨画派 + 150 同画派）。", 11.8, False, NAVY)], "after": 8},
        {"runs": [("• 冻结裁判模型：", 12, True, NAVY), ("\n  - CSD-ViT-L：5 类目标风格 Top-1 准确率（T）\n  - DINOv2-small：对目标范例风格相似度（S）与对源图内容相似度（C）\n  - CLIP-S 与 LPIPS", 11.5, False, NAVY)], "after": 0},
    ])
    add_box(s, 6.45, 1.15, 6.43, 5.0, fill=TEAL_SOFT, border=TEAL, lw=1.3)
    add_text(s, 6.65, 1.28, 6.05, 4.75, [
        {"runs": [("Balanced Stylization Score（BSS，等权软最小值）", 15, True, TEAL_DARK)], "after": 8},
        {"runs": [("BSS = −(1/5) ln [ ( exp(−5 C̃) + exp(−5 S̃) + exp(−5 T̃) ) / 3 ]", 13.5, True, NAVY)], "after": 8},
        {"runs": [("其中恒等基线 S₀ = 0.411641, T₀ = 0.20（All750 Identity）：\n• C̃ = C（内容保持度）\n• S̃ = (S − S₀) / 0.25（对齐观测到的 DINO-S 超出基线的有效跨度）\n• T̃ = (T − T₀) / (1 − T₀)（超出随机猜测的特异性增益）", 11.5, False, NAVY)], "after": 10},
        {"runs": [("三大设计优势：", 12.5, True, TEAL_DARK)], "after": 4},
        {"runs": [("1. 基线归零校准：原图直通 Identity 仅 0.0804，不奖励源图天然相似度；\n2. 短板效应惩罚：三个尺度校准分量共享同一温度 β=5，任一维崩塌即受罚；\n3. 纯质量不混速度：直接作为纵轴与对数吞吐率绘制质量–速度帕累托前沿。", 11.2, False, NAVY)], "after": 0},
    ])
    takeaway_bar(s, "BSS 以同一温度系数 β=5 聚合尺度校准后的三大核心指标，零凑参嫌疑且在未见画家集上排序完全一致。")

    # 9. Fig 1 Pareto
    s = prs.slides.add_slide(blank)
    chrome(s, "All750 全区间质量–速度帕累托前沿：三区间同时领跑", "Deep-Redraw · Balanced Midrange · High-Content on RTX 3060", 9,
           notes="指着图 (a)(b) 上的三大工作区间与图 (c) 的 BSS-吞吐率说明：一个框架同时在左端深重绘、中段均衡区、右端高内容保持领跑，RTX 3060 同后端仅需 160.4/253.3 ms。")
    add_pic_fit(s, FIG / "fig1_cleave_pareto.png", 0.35, 1.05, 12.63, 5.15)
    takeaway_bar(s, "高内容端 E (λ=.50) 获最佳 LPIPS；均衡中段 K1+2B 对齐 SG 内容达 76.43% (+15.23 pp)、最佳 BSS (0.6596)；深重绘端 K1+4B (s=1.35) 获最高 DINO-S。")

    # 10. Main Table
    s = prs.slides.add_slide(blank)
    chrome(s, "All750 主表定量对比（BSS 位于速度前一列）", "512×512 WikiArt All750 Benchmark", 10,
           notes="主表重点看：E-Core λ=0.50（160.4 ms 最佳 LPIPS）、E-Core λ=0.90（160.4 ms 双轴超 StyleGallery）、E→P K1+2B s=0.90（BSS 0.6596 全场第一，253.3 ms）、E→P K1+4B s=1.35（最高 DINO-S 0.6326）。")
    add_table(s, 0.35, 1.05, 12.63, 5.00, [
        ["方法", "参考图", "参数", "CSD Top-1↑", "DINO-S↑", "DINO-C↑", "CLIP-S↑", "LPIPS↓", "BSS↑", "ms/图↓"],
        ["Identity 原图直通", "—", "0", "20.00%", "0.4116", "1.0000", "0.6581", "0.0000", "0.0804", "0"],
        ["CUT", "否", "7.0M", "23.07%", "0.4185", "0.8497", "0.6759", "0.6119", "0.1123", "400"],
        ["Hist2Style", "是", "*1.5M", "28.67%", "0.4115", "*0.9139", "0.6825", "0.4126", "0.1263", "200"],
        ["AesPA-Net", "是", "31M", "43.33%", "0.4983", "0.6286", "0.7126", "0.6064", "0.3783", "1840"],
        ["StyTr²", "是", "48M", "50.53%", "0.4482", "0.7215", "0.6862", "0.7114", "0.3039", "3040"],
        ["Seedream 4.5", "是", "API", "48.47%", "0.4306", "0.7565", "0.7044", "0.5026", "0.2461", "20000"],
        ["Qwen-Img-2.1T", "是", "7B", "53.60%", "0.4948", "0.7314", "0.7226", "0.5993", "0.4368", "16077"],
        ["StyleGallery", "是", "~1.2B", "61.20%", "0.5797", "0.6304", "0.7447", "0.5423", "0.5944(次佳)", "30400"],
        ["StyleID", "是", "1.1B", "78.27%", "0.5361", "0.4263", "0.7910", "0.5468", "0.5156", "5040"],
        ["StyleShot", "是", "2.4B", "*93.56%", "0.5852", "0.3924", "*0.8197", "0.7591", "0.5608", "24480"],
        ["HELIOS E (λ=.50)", "否", "68.3M", "45.73%", "0.4618", "0.8386", "0.7100", "*0.3510", "0.3279", "*160.4*"],
        ["HELIOS E (λ=.75)", "否", "68.3M", "57.20%", "0.4965", "0.7706", "0.7260", "0.3961", "0.4591", "*160.4*"],
        ["HELIOS E (λ=.90)", "否", "68.3M", "62.93%", "0.5084", "0.7322", "0.7309", "0.4213", "0.5063", "*160.4*"],
        ["HELIOS E→P (K1+2B, s=.90)", "否", "112.8M", "78.67%", "0.5787", "0.5996", "0.7572", "0.5380", "*0.6596(第一)", "253.3*"],
        ["HELIOS E→P (K1+4B, s=1.35)", "否", "112.8M", "92.80%", "*0.6326", "0.4032", "0.7860", "0.6829", "0.5915", "334.5*"],
    ], [2.20, 0.72, 0.85, 1.25, 1.02, 1.02, 1.02, 1.02, 1.65, 1.88], highlight_rows=(13, 14, 15), font_size=9.4)
    add_text(s, 0.45, 6.24, 12.43, 0.68, [
        {"runs": [("*注：HELIOS 耗时为单张消费级 RTX 3060 TensorRT FP16 B4 实测（PyTorch B2/B4 为 81.2 / 182.0 ms；B1 为 111.8 / 221.4 ms）；参数量含冻结 VAE 编码器与 ConvNeXt-S3。", 10.5, False, SLATE)], "after": 0}
    ])

    # 11. Qualitative Comparison
    s = prs.slides.add_slide(blank)
    chrome(s, "WikiArt 定性视觉对比：轮廓保真与深度艺术笔触兼备", "Qualitative Comparison (Including Qwen-Img-2.1T)", 11,
           notes="展示洛可可→印象派、早期文艺复兴→浮世绘两组配对对比：HELIOS E (61 ms) 保结构清晰，HELIOS P (161 ms) 重绘出浓郁印象派与浮世绘版画质感。")
    add_pic_fit(s, FIG / "fig5_qualitative.png", 0.35, 1.15, 12.63, 5.0)
    takeaway_bar(s, "HELIOS E（61 ms）精细保留人物面部与轮廓（高内容/快中段）；HELIOS P（161 ms）呈现浓郁流派笔触与版画肌理（深重绘）。")

    # 12. Mechanism Ablations
    s = prs.slides.add_slide(blank)
    chrome(s, "受控机制消融：双核全区间设计到跨频段过滤的因果链", "Ordered Mechanisms Matching Fig. 4 & Table 2", 12,
           notes="三组柱状图与新版正文 §4.3 顺序完全对齐：(a) 混合 E+P 胜过大单流并扩宽安全内容至 .924；(b) E 草稿 + A3 破源锁定 (+42.40 pp)；(c) 剪枝 S10B 抑制高频回弹 (+11.07 pp)。")
    add_pic_fit(s, FIG / "fig4_mechanism_contrasts.png", 0.45, 1.35, 6.85, 3.35)
    add_box(s, 0.45, 4.95, 6.85, 1.25, fill=LIGHT_BG, border=CARD_BD)
    add_text(s, 0.60, 5.05, 6.55, 1.05, [
        {"runs": [("冻结权重减法审计（补充材料）：", 12, True, NAVY)], "after": 4},
        {"runs": [("高重绘强度下移除 P 结构输入可继续提升目标特异性，在不改变主表模型的前提下定位训练后仍可剥离的残余源信息。", 11, False, SLATE)], "after": 0},
    ])
    abl_cards = [
        ("(a) 异构双核胜过更大共享单流（Group 1）", "匹配内容 C=.50：混合 E+P 达 83.85%（vs 58.04M 单流的 61.06%，+22.79 pp），且安全内容上限从 C=.556 扩展至 C=.924！", GRN_SOFT, GRN),
        ("(b) 草稿播种 + 解析 A3 破锁定（Group 2）", "固定 P 权重与噪声（s=1.00）：源色度 31.73% → E 草稿 72.00% → +A3 74.13%（累计 +42.40 pp）；双核交叉错配跌 52.3/12.8 pp。", TEAL_SOFT, TEAL_DARK),
        ("(c) 中频 Stiefel 与剪枝 S10B 过滤（Group 3–4）", "中频 Stiefel 稳胜白化 +3.47/+5.60 pp；同潜变量下 10.66M S10B 达 75.07%，显著超越全版 VAE（64.00%）与微调 VAE（68.67%）。", CRIM_SOFT, CRIMSON),
    ]
    for i, (ct, cb, bg, bd) in enumerate(abl_cards):
        cy = 1.15 + i * 1.72
        add_box(s, 7.55, cy, 5.33, 1.56, fill=bg, border=bd, lw=1.1)
        add_text(s, 7.70, cy + 0.10, 5.05, 1.35, [
            {"runs": [(ct, 12.6, True, bd)], "after": 4},
            {"runs": [(cb, 10.8, False, NAVY)], "after": 0},
        ])
    takeaway_bar(s, "四组单因素受控实验与正文顺序严格对齐：先证明双核分工拓展安全区间，再揭示跨频段过滤阻断三处源泄漏。")

    # 13. Generalization
    s = prs.slides.add_slide(blank)
    chrome(s, "泛化能力与实用优势：未见画家、抗单图方差与山水迁移", "Artist-Holdout-750 · Distribution Compilation Stability · Shan-Shui", 13,
           notes="重点讲透为什么 Ref.=No 是 ICME 多媒体系统优势：用户不必自备高清名画，而且单参考图带偏差 epsilon_r=f(x_r)-mu，定量验证比闭集跌 15.01 pp。")
    g_cards = [
        ("1. 未见源画家与留出集复验（Holdout & R5-WikiArt）",
         "• Holdout-750 新配置复验（s=0.90）：P00 K1+2B 达 77.87%（BSS 0.6625，较 K8+4B +9.07 pp，95% CI [6.80, 11.60]）；\n• Artist-Holdout-750（K8+4B）：s=1.00 达 72.13%，匹配内容领先 SG +10.24 pp；R5-WikiArt（4,400 张）：s=1.25 达 48.50%。",
         TEAL_SOFT, TEAL_DARK, 1.56),
        ("2. 为什么不用参考图反而是优势？（抗单图方差 ε_r）",
         "• 真实修图用户难备典型高清参考名画，且单张参考图 x_r 携个体色调/母题方差 ε_r = f(x_r)−μ_yt；\n• 定量铁证：131 流派单参考原型 HELIOS-One 在对齐 C=.6304 下从 76.43% (.5676 S) 跌至 55.54% (.5181 S)。",
         AMB_SOFT, AMBER, 1.98),
        ("3. 中国山水真实照片跨域迁移（右图）",
         "• 同架构在水墨、浅绛、青绿三亚型上重训，免参考图即可自然迁移云雾峰峦、峡江与林木。",
         LIGHT_BG, NAVY, 1.18),
    ]
    cy = 1.12
    for ct, cb, bg, bd, ch in g_cards:
        add_box(s, 0.45, cy, 6.75, ch, fill=bg, border=bd, lw=1.1)
        add_text(s, 0.62, cy + 0.08, 6.42, ch - 0.14, [
            {"runs": [(ct, 12.6, True, bd)], "after": 3},
            {"runs": [(cb, 10.9, False, NAVY)], "after": 0},
        ])
        cy += ch + 0.14
    add_pic_fit(s, FIG / "fig4_shanshui_comparison.png", 7.45, 1.05, 5.43, 5.18)
    takeaway_bar(s, "离线分布聚合相比单张参考图更具系统稳定性（76.43% vs 55.54%）；HELIOS 在未见画家与 BSS 上同样双双领跑。")

    # 14. Deployment & Conclusion
    s = prs.slides.add_slide(blank)
    chrome(s, "消费级 RTX 3060 实时部署与总结", "Mainstream GPU Deployment & All-Regime Take-Home Messages", 14,
           notes="收尾页：在单张消费级 RTX 3060 上通过全部 6 项质量门的 TensorRT FP16 仅需 61.15 / 160.87 ms，实现外统三区间、内控三频段的全域实时迁移。")
    add_text(s, 0.45, 1.10, 6.0, 0.45, [
        {"runs": [("RTX 3060 预热 RGB → RGB 端到端实测（Table 3）", 15, True, NAVY)], "after": 0}
    ])
    add_table(s, 0.45, 1.62, 6.05, 3.15, [
        ["部署路径", "批大小", "ms/图↓", "质量门"],
        ["3060 PyTorch E-Only", "B1 / B2", "111.8 / 81.2", "6/6 通过"],
        ["3060 PyTorch E→P", "B1 / B4", "221.4 / 182.0", "6/6 通过"],
        ["3060 TRT FP16 E / P", "*B4", "*61.15 / 160.87", "*6/6 通过"],
        ["3060 剪枝编码器 / 单分支", "B4", "175.4 / 116.7", "未过门限"],
    ], [2.25, 1.05, 1.55, 1.20], highlight_rows=(3,))
    add_box(s, 0.45, 4.98, 6.05, 1.25, fill=LIGHT_BG, border=CARD_BD)
    add_text(s, 0.60, 5.08, 5.75, 1.05, [
        {"runs": [("严格质量门控：", 12, True, NAVY), ("所有加速路径均在完整 All750 6 项质量门下验收；拒绝掉质量的激进编码器剪枝与单分支 CFG 代理。", 11.2, False, SLATE)], "after": 0}
    ])

    add_box(s, 6.75, 1.15, 6.13, 5.08, fill=NAVY, border=TEAL, lw=1.5)
    add_text(s, 7.00, 1.32, 5.65, 4.75, [
        {"runs": [("总结（Take-Home Messages）", 17, True, RGBColor(153, 246, 228))], "after": 12},
        {"runs": [("1. 外统三区间，内控三频段", 13.5, True, WHITE)], "after": 4},
        {"runs": [("单一流因低/中/高频需求冲突无法覆盖全区间（C=.556 上限），扩参反而加重源风格锁定。", 11.4, False, RGBColor(226, 232, 240))], "after": 11},
        {"runs": [("2. 非对称混合双核架构", 13.5, True, WHITE)], "after": 4},
        {"runs": [("HELIOS 以 1-NFE E-Core + 6 步 P-Core 协同实现 C ∈ [.38, .92] 全域覆盖，配合 Stiefel 正交条件与 78.5% 剪枝解码。", 11.4, False, RGBColor(226, 232, 240))], "after": 11},
        {"runs": [("3. 消费级实时与工程稳健", 13.5, True, WHITE)], "after": 4},
        {"runs": [("单张 RTX 3060 同后端仅需 160.4–253.3 ms（B4；2B 提速 1.32×），离线分布聚合抗单图方差，BSS 与未见画家基准均居第一。", 11.4, False, RGBColor(226, 232, 240))], "after": 0},
    ])
    takeaway_bar(s, "致谢聆听！代码、预烘焙风格库与评测协议均随补充材料归档支持完整复现。")

    prs.save(str(OUT))
    print(f"Saved {OUT} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
