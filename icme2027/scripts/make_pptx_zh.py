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
        {"runs": [("HELIOS  |  面向高速艺术风格迁移的混合生成双核架构（RTX 3060 实时部署）", 9.5, False, SLATE)], "after": 0}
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
    add_text(s, 0.7, 0.45, 11.9, 2.7, [
        {"runs": [("ICME 2027 论文汇报  ·  匿名投稿", 12, True, RGBColor(153, 246, 228))], "after": 10},
        {"runs": [("HELIOS：面向高速艺术风格迁移的混合生成双核架构", 25, True, WHITE)], "after": 8},
        {"runs": [("HELIOS: Hybrid Generative Cores for High-Speed Artistic Style Transfer", 15, True, RGBColor(226, 232, 240))], "after": 6},
        {"runs": [("Hybrid Efficiency–Performance Latent Inference with Orthogonalized Statistics", 12, False, RGBColor(153, 246, 228))], "after": 0},
    ])
    kpis = [
        ("189×–497×", "较 StyleGallery (30.4 s)\n消费级显卡百倍级提速", GRN_SOFT, GRN),
        ("+9.35 pp", "对齐内容 (C=.6304) 下\nCSD 目标 Top-1 反超", TEAL_SOFT, TEAL_DARK),
        ("0.6396", "平衡风格分数 BSS 第一\n(未见画家 0.6516 亦第一)", AMB_SOFT, AMBER),
        ("61.2 / 160.9 ms", "单张主流 RTX 3060\nTRT FP16（零参考图）", CRIM_SOFT, CRIMSON),
    ]
    for i, (big, sub, bg, fg) in enumerate(kpis):
        kx = 0.7 + i * 3.05
        add_box(s, kx, 3.95, 2.80, 1.75, fill=bg, border=fg, lw=1.4)
        add_text(s, kx + 0.08, 4.18, 2.64, 1.38, [
            {"runs": [(big, 19.5, True, fg)], "after": 10},
            {"runs": [(sub, 11, False, NAVY)], "after": 0},
        ], align=PP_ALIGN.CENTER)
    add_text(s, 0.7, 6.15, 11.9, 0.8, [
        {"runs": [("以 1-NFE 能效核（E-Core）+ 6 步性能核（P-Core）异构协同，配合 Stiefel 正交条件与 78.5% 剪枝解码阻断源风格泄漏", 12.5, False, SLATE)], "after": 0}
    ], align=PP_ALIGN.CENTER)
    s.notes_slide.notes_text_frame.text = "开场直击核心贡献：HELIOS 在单张主流消费级 RTX 3060 上以 61.2–160.9 ms 实现扩散级艺术风格迁移，比 30.4 秒的 StyleGallery 快 189–497 倍，且在对齐内容下 Top-1 反超 9.35 个百分点，综合指标 BSS 全场第一。"

    # 2. Bottleneck & Scaling Paradox
    s = prs.slides.add_slide(blank)
    chrome(s, "研究痛点：速度–质量鸿沟与单一模型“缩放悖论”", "Why Monolithic Scaling Stalls", 2,
           notes="解释为什么不能简单把一个单步/少步流模型做大：3.16M 扩到 34.19M 无条件生成涨了，但跨风格编辑停滞在 19.47%，源风格锁定反而恶化到 71.2%。")
    add_box(s, 0.45, 1.12, 5.9, 2.35, fill=LIGHT_BG, border=CARD_BD)
    add_text(s, 0.62, 1.24, 5.55, 2.1, [
        {"runs": [("现有风格迁移的两难困境", 15, True, NAVY)], "after": 8},
        {"runs": [("• 在线参考扩散编辑器", 12.5, True, NAVY), ("（StyleGallery / StyleShot）：\n  笔触表现力强，但依赖测试参考图且每图耗时 ", 12, False, NAVY), ("5–30.4 s", 12, True, CRIMSON)], "after": 8},
        {"runs": [("• 单通前馈网络", 12.5, True, NAVY), ("（StyTr² / AesPA / Hist2Style）：\n  耗时 ", 12, False, NAVY), ("0.2–3.0 s", 12, True, TEAL_DARK), ("，但 All750 Top-1 止步 50.53% 或丢结构", 12, False, NAVY)], "after": 0},
    ])
    add_box(s, 0.45, 3.68, 5.9, 2.50, fill=CRIM_SOFT, border=CRIMSON)
    add_text(s, 0.62, 3.80, 5.55, 2.25, [
        {"runs": [("三处源风格泄漏锁死单一管线", 15, True, CRIMSON)], "after": 8},
        {"runs": [("1. 条件端：", 12, True, NAVY), ("中心化特征的二阶 Gram 协方差仍携带源画派统计", 12, False, NAVY)], "after": 6},
        {"runs": [("2. 轨迹端：", 12, True, NAVY), ("类 SDEdit 从源邻域起步时后验被源分布指数级吸回", 12, False, NAVY)], "after": 6},
        {"runs": [("3. 解码端：", 12, True, NAVY), ("49.49M 完整解码器把风格化潜变量拉回自然照片纹理", 12, False, NAVY)], "after": 0},
    ])
    add_box(s, 6.6, 1.12, 6.28, 5.06, fill=WHITE, border=TEAL, lw=1.3)
    add_text(s, 6.8, 1.25, 5.9, 0.6, [
        {"runs": [("反直觉实证：盲目堆参数反而保留错误的源信息", 15, True, TEAL_DARK)], "after": 0}
    ])
    add_table(s, 6.8, 1.85, 5.88, 3.4, [
        ["受控扩容 / 减容实验", "无条件生成", "跨风格编辑 Top-1"],
        ["自配对流 3.16M → 34.19M", "36.67% → 49.33%", "19.87% → 19.47%\n(源锁定 71.2%)"],
        ["58.04M 统一共享单流 (C=.50)", "—", "61.06%"],
        ["55.67M 混合双核 E+P (C=.50)", "—", "*83.85% (+22.79 pp)"],
        ["解码器剪除 78.5% 参数 (同潜变量)", "—", "*最高 +11.07 pp\n(解码快 3.43×)"],
    ], [2.42, 1.36, 2.10], highlight_rows=(3, 4), font_size=10.0)
    add_text(s, 6.8, 5.42, 5.88, 0.6, [
        {"runs": [("注：自配对流 3.16M→34.19M 为论文沿用的受控缩放报告读数。", 10.5, False, SLATE)], "after": 0}
    ])
    takeaway_bar(s, "单一模型试图同时兼顾“保几何”与“强重绘”时，冗余容量会连同几何一起记住源图风格与照片纹理。")

    # 3. Hybrid P/E Inspiration
    s = prs.slides.add_slide(blank)
    chrome(s, "架构灵感：异构计算中的能效核 / 性能核（E/P-Core）分工", "Different Regimes Deserve Different Cores", 3,
           notes="用混合架构 CPU 的 E-Core / P-Core 分工作直觉类比：轻中度编辑走单步 E-Core 直出，强重绘才唤醒多步 P-Core。")
    add_pic_fit(s, FIG / "intel_pe_core.jpg", 0.45, 1.18, 5.95, 4.6)
    add_text(s, 0.45, 5.85, 5.95, 0.4, [
        {"runs": [("图源：Intel 混合架构性能–能效示意（经 IndustrialPC 发布，仅作概念类比）", 9.5, False, SLATE)], "after": 0}
    ], align=PP_ALIGN.CENTER)
    add_box(s, 6.65, 1.18, 6.23, 2.35, fill=TEAL_SOFT, border=TEAL, lw=1.2)
    add_text(s, 6.82, 1.30, 5.9, 2.1, [
        {"runs": [("能效核 E-Core（11.13M，1-NFE，61.2 ms TRT）", 15, True, TEAL_DARK)], "after": 8},
        {"runs": [("• 常开单步直出：", 12, True, NAVY), ("带门控 64² 结构跳连，单步完成 λ ≤ 0.75 保轮廓编辑，0 次 P-Core 调用（PyTorch 81.2 ms）。", 12, False, NAVY)], "after": 6},
        {"runs": [("• 破锁草稿播种：", 12, True, NAVY), ("为强重绘快速提供脱离源吸引域的初始化草稿（固定 P 下较源色度起点 +40.27 pp）。", 12, False, NAVY)], "after": 0},
    ])
    add_box(s, 6.65, 3.75, 6.23, 2.35, fill=CRIM_SOFT, border=CRIMSON, lw=1.2)
    add_text(s, 6.82, 3.87, 5.9, 2.1, [
        {"runs": [("性能核 P-Core（44.54M，6 步 DPM-2M，合计 160.9 ms）", 15, True, CRIMSON)], "after": 8},
        {"runs": [("• 按需深度重绘：", 12, True, NAVY), ("经零参数解析校准 A3 接力，仅在高风格强度区间唤醒（PyTorch 182.0 ms）。", 12, False, NAVY)], "after": 6},
        {"runs": [("• 剥离源跳连：", 12, True, NAVY), ("移除全部 64²/32² 高分辨率源跳连，仅在 16×16 瓶颈层注入正交几何特征。", 12, False, NAVY)], "after": 0},
    ])
    takeaway_bar(s, "起决定作用的是异构职责解耦而非参数堆砌：把合适强度的编辑交给专属核心，兼得实时吞吐与深度重绘。")

    # 4. Architecture Overview
    s = prs.slides.add_slide(blank)
    chrome(s, "HELIOS 总体架构：混合生成双核 + 首尾选择性信息过滤", "66.33M Gen+Dec · 112.84M Resident · Zero Ref", 4,
           notes="从左到右对应论文第 3 节三个子节：Input Filter（Stiefel Q32 + 离线风格库）→ Hybrid Generative Cores（E-Core / A3 / P-Core）→ Output Filter（剪枝 S10B）。")
    add_pic_fit(s, FIG / "fig3_prism_architecture.png", 0.35, 0.98, 12.63, 4.95)
    cards = [
        ("1. Input Filter（输入过滤）", "Stiefel Q32 钳位二阶协方差（91.3%→20.7%）+ 离线 417-D 风格库，免测试参考图。", LIGHT_BG, NAVY),
        ("2. Hybrid Generative Cores（双核）", "λ≤0.75 单步 E 直出；强重绘经零参数 A3 送入无源跳连 6 步四分支 CFG P-Core。", TEAL_SOFT, TEAL_DARK),
        ("3. Output Filter（输出过滤）", "Taylor 剪枝 78.5% 得 10.66M S10B，抑制自然照片高频复原，解码提速 3.43×。", CRIM_SOFT, CRIMSON),
    ]
    for i, (ct, cb, bg, bd) in enumerate(cards):
        cx = 0.45 + i * 4.21
        add_box(s, cx, 6.02, 4.01, 0.96, fill=bg, border=bd, lw=1.1)
        add_text(s, cx + 0.1, 6.07, 3.8, 0.85, [
            {"runs": [(ct, 11.5, True, bd)], "after": 2},
            {"runs": [(cb, 10, False, NAVY)], "after": 0},
        ])

    # 5. Input Filter
    s = prs.slides.add_slide(blank)
    chrome(s, "输入滤波器（Input Filter）：Stiefel 极分解商与离线风格库", "Stiefel Polar Quotient & Style Bank", 5,
           notes="强调为什么普通白化不够：对角白化后非对角相关仍让 5 类 Gram 探针高达 95.67%；Stiefel 极分解把样本协方差精确钳位为单位阵 I_32，探针降到 20.67%（随机 20%）。")
    add_box(s, 0.45, 1.12, 6.55, 5.05, fill=LIGHT_BG, border=CARD_BD)
    add_text(s, 0.65, 1.25, 6.15, 4.8, [
        {"runs": [("1) 二阶协方差泄漏诊断", 14.5, True, NAVY)], "after": 6},
        {"runs": [("• 灰度图经截断 ConvNeXt-S3（12.35M，无 DINOv2）投影并空间中心化得 Z ∈ R^(32×256)。\n• 标准 PCA 或对角白化保留跨通道相关，5 类线性 Gram 探针仍达 ", 11.8, False, NAVY), ("95.0%–95.67%", 11.8, True, CRIMSON), ("。", 11.8, False, NAVY)], "after": 10},
        {"runs": [("2) Stiefel 极分解投影（命题 1）", 14.5, True, TEAL_DARK)], "after": 6},
        {"runs": [("Q_32(x) = √N · U Vᵀ = (Z Zᵀ / N)^(-1/2) Z", 14, True, TEAL_DARK)], "after": 6},
        {"runs": [("• 满足零空间均值与严格单位样本 Gram 协方差（Q Qᵀ / N = I_32）的唯一 Frobenius 最近矩阵。\n• 部署采用 10 步 Newton–Schulz 迭代（NS10，RMSE = 5.12×10⁻⁵）。", 11.8, False, NAVY)], "after": 10},
        {"runs": [("3) 预烘焙离线风格库（417-D）", 14.5, True, AMBER)], "after": 4},
        {"runs": [("• 拼接 27-D Oklab + 6-D Haar 对数能量比 + 384-D ConvNeXt 均值，免除测试期选参考图。", 11.8, False, NAVY)], "after": 0},
    ])
    add_table(s, 7.25, 1.15, 5.63, 2.85, [
        ["源条件特征表示", "5 类 Gram 探针↓", "All750 Top-1 (s=1.0)↑"],
        ["原始 CNX-S3 / PCA-32", "91.33% / 95.00%", "69.33%"],
        ["Whiten-32（双种子）", "95.67%", "70.67% / 69.20%"],
        ["Stiefel Q32（双种子）", "*20.67% (近 20% 随机)", "*74.13% / 74.80%"],
    ], [2.15, 1.70, 1.78], highlight_rows=(3,))
    add_box(s, 7.25, 4.25, 5.63, 1.92, fill=GRN_SOFT, border=GRN)
    add_text(s, 7.42, 4.38, 5.3, 1.65, [
        {"runs": [("去风格同时完整保留几何构图", 14, True, GRN)], "after": 6},
        {"runs": [("• 源风格 Gram 探针从 91.33% 压至 20.67%（接近 5 类随机猜测 20%）；\n• 空间排布探针仍高达 76.33%；\n• 两个 P-Core 训练随机种子分别比白化提升 +3.47 / +5.60 pp。", 11.5, False, NAVY)], "after": 0},
    ])
    takeaway_bar(s, "Stiefel 极分解精确切断二阶统计泄漏通道，在无需迭代注意力的前提下为双核提供纯净几何结构条件。")

    # 6. Hybrid Generative Cores
    s = prs.slides.add_slide(blank)
    chrome(s, "混合生成双核（Hybrid Cores）：打破后验源锁定与 E→A3→P 协同", "Trajectory Source-Lock & Asymmetric Handoff", 6,
           notes="讲清楚校准调度 tau_0(s) ∈ (0,1) 和固定 P 权重的反事实实验：单靠 P 从源色度起步只有 31.73%，加上 E 草稿直接跳到 72.00%，加 A3 到 74.13%。")
    add_box(s, 0.45, 1.12, 6.25, 5.08, fill=LIGHT_BG, border=CARD_BD)
    add_text(s, 0.62, 1.24, 5.9, 4.85, [
        {"runs": [("为什么自配对流会“源锁定”？", 14.5, True, CRIMSON)], "after": 5},
        {"runs": [("从 z_τ0 = (1−τ0)ε + τ0 z_s 起步时，τ0 → 1 使分离目标分布的似然按 τ0²/(1−τ0)² 指数级衰减，微小类源残余即可主导后验均值。", 11.5, False, NAVY)], "after": 10},
        {"runs": [("三步非对称接力机制", 14.5, True, TEAL_DARK)], "after": 6},
        {"runs": [("1) 1-NFE E-Core（11.13M）：", 12, True, NAVY), ("门控释放源亮度与 C64，由预训练 P 教师离线目标 z* 与解码像素风格/结构损失训练，λ=0 严格像素恒等。", 11.5, False, NAVY)], "after": 6},
        {"runs": [("2) 零参数解析 A3：", 12, True, NAVY), ("19×19 高斯核保留高频亮度边缘，解析对齐目标画派的低频亮度与色度均值/标准差。", 11.5, False, NAVY)], "after": 6},
        {"runs": [("3) 6 步 P-Core（44.54M）：", 12, True, NAVY), ("在校准调度时刻 τ0(s) ∈ (0,1) 围绕 z_A3 初始化轨迹，剥离 64²/32² 源跳连，四分支解耦 CFG（共 7 次批量前向）。", 11.5, False, NAVY)], "after": 0},
    ])
    add_table(s, 6.95, 1.12, 5.93, 3.85, [
        ["固定 P 权重受控起点干预 (s=1.00)", "DINO-C↑", "DINO-S↑", "Top-1↑"],
        ["源潜变量 / 色度起点（源锁定）", ".7885 / .7634", ".5008 / .5046", "25.87 / 31.73%"],
        ["E-Core 草稿（无 A3）", ".5951", ".5684", "72.00%\n(+40.27pp)"],
        ["E-Core 草稿 + 解析 A3", ".6011", "*.5750", "*74.13%\n(+42.40pp)"],
        ["目标草稿 + 错误 P 标签", ".6101", ".5610", "61.33%\n(−12.80pp)"],
        ["错误草稿 + 目标 P 标签", ".6159", ".5362", "21.87%\n(−52.27pp)"],
    ], [2.53, 1.00, 1.00, 1.40], highlight_rows=(3,), font_size=10.0)
    add_box(s, 6.95, 5.15, 5.93, 1.05, fill=TEAL_SOFT, border=TEAL)
    add_text(s, 7.10, 5.23, 5.65, 0.9, [
        {"runs": [("反事实标签交错结论：", 11.5, True, TEAL_DARK), ("仅错草稿标签使 Top-1 暴跌 52.27 pp，仅错 P 标签跌 12.80 pp——E 负责跳出源吸引域，P 负责深层笔触合成。", 11.2, False, NAVY)], "after": 0}
    ])
    takeaway_bar(s, "1-NFE E-Core 既是高速独立编辑器，又是成本极低的破锁初始化器（+40.27 pp），与 P-Core 形成互补接力。")

    # 7. Output Filter
    s = prs.slides.add_slide(blank)
    chrome(s, "输出滤波器（Output Filter）：解码器并非中性渲染器", "Compact S10B Pruned Decoder", 7,
           notes="展示相同潜变量重解码实验：只换解码器，10.66M S10B 比 49.49M 原版 SD-VAE 高出最多 11.07 pp，且比全量 WikiArt 微调解码器更高。")
    add_box(s, 0.45, 1.15, 5.65, 5.0, fill=LIGHT_BG, border=CARD_BD)
    add_text(s, 0.62, 1.28, 5.3, 4.75, [
        {"runs": [("完整解码器的自然图像高频先验", 14.5, True, CRIMSON)], "after": 6},
        {"runs": [("• 49.49M 原版 SD-VAE 解码器在四个相同潜变量点上输出的 Haar-HH 高频能量是 S10B 的 ", 11.8, False, NAVY), ("1.78–2.03×", 11.8, True, CRIMSON), ("，把风格化潜变量拉回照片质感。", 11.8, False, NAVY)], "after": 10},
        {"runs": [("S10B Taylor 通道剪枝（−78.5% 参数）", 14.5, True, TEAL_DARK)], "after": 6},
        {"runs": [("• 裁剪为 [64, 128, 192, 256] 窄通道（10.66M），用 L1+LPIPS 恢复结构重建而不复原冗余自然高频。\n• 全量 WikiArt 微调完整解码器会过度平滑细节（68.67%），不如选择性剪枝（75.07%）。", 11.8, False, NAVY)], "after": 0},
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
    chrome(s, "All750 质量–速度帕累托前沿：百倍级提速下的全面领跑", "Quality–Speed Pareto Frontier on RTX 3060", 9,
           notes="指着右图 (c) 讲：横轴是对数吞吐率，纵轴是 BSS。HELIOS P (s=1.00) 以 0.6396 拿下最高 BSS，同时比 StyleGallery 快 189 倍；单步 E 快 497 倍。")
    add_pic_fit(s, FIG / "fig1_cleave_pareto.png", 0.35, 1.05, 12.63, 5.15)
    takeaway_bar(s, "对齐 StyleGallery 内容（C=.6304）时 Top-1 达 70.55%（+9.35 pp）并保留 97.4% DINO-S，快 189×；BSS（0.6396 vs 0.5944）稳居全场第一。")

    # 10. Main Table
    s = prs.slides.add_slide(blank)
    chrome(s, "All750 主表定量对比（Table 1 核心结果）", "512×512 WikiArt All750 Benchmark", 10,
           notes="主表重点看三行：E-Core λ=0.90（61.2 ms 双轴超 StyleGallery）、E→P s=1.00（BSS 0.6396 全场第一）、E→P s=1.50（DINO-S 0.6047 全场第一，Top-1 92.40%）。")
    add_table(s, 0.45, 1.05, 12.43, 5.00, [
        ["方法", "参考图", "参数量", "CSD Top-1↑", "DINO-S↑", "DINO-C↑", "BSS↑", "LPIPS↓", "ms/图↓"],
        ["Identity 原图直通", "—", "0", "20.00%", "0.4116", "1.0000", "0.0804", "0.0000", "0"],
        ["CUT", "否", "7.0M", "23.07%", "0.4185", "0.8497", "0.1123", "0.6119", "400"],
        ["Hist2Style", "是", "*1.5M", "28.67%", "0.4115", "*0.9139", "0.1263", "0.4126", "200"],
        ["AesPA-Net", "是", "31M", "43.33%", "0.4983", "0.6286", "0.3783", "0.6064", "1840"],
        ["StyTr²", "是", "48M", "50.53%", "0.4482", "0.7215", "0.3039", "0.7114", "3040"],
        ["Seedream 4.5", "是", "API", "48.47%", "0.4306", "0.7565", "0.2461", "0.5026", "20000"],
        ["Qwen-Img-2.1T", "是", "7B", "53.60%", "0.4948", "0.7314", "0.4368", "0.5993", "16077"],
        ["StyleID", "是", "1.1B", "78.27%", "0.5361", "0.4263", "0.5156", "0.5468", "5040"],
        ["StyleShot", "是", "2.4B", "*93.56%", "0.5852", "0.3924", "0.5608", "0.7591", "24480"],
        ["StyleGallery", "是", "~1.2B", "61.20%", "0.5797", "0.6304", "0.5944 (次佳)", "0.5423", "30400"],
        ["HELIOS E-Core (λ=.75)", "否", "68.30M", "55.87%", "0.4972", "0.7633", "0.4547", "0.4063", "*61.2*"],
        ["HELIOS E-Core (λ=.90)", "否", "68.30M", "64.27%", "0.5139", "0.7079", "0.5215", "0.4504", "*61.2*"],
        ["HELIOS E→P (s=1.00)", "否", "112.84M", "74.67%", "0.5780", "0.5845", "*0.6396 (第一)", "0.5574", "160.9*"],
        ["HELIOS E→P (s=1.50)", "否", "112.84M", "92.40%", "*0.6047", "0.3822", "0.5629", "0.6929", "160.9*"],
    ], [2.45, 0.88, 1.05, 1.35, 1.15, 1.15, 1.65, 1.15, 1.60], highlight_rows=(12, 13, 14), font_size=9.8)
    add_text(s, 0.45, 6.24, 12.43, 0.68, [
        {"runs": [("*注：HELIOS 耗时为单张消费级 RTX 3060 TensorRT FP16 B4 实测（PyTorch B2/B4 为 81.2 / 182.0 ms；B1 为 111.8 / 221.4 ms）；参数量含冻结 VAE 编码器与 ConvNeXt-S3。", 10.5, False, SLATE)], "after": 0}
    ])

    # 11. Qualitative Comparison
    s = prs.slides.add_slide(blank)
    chrome(s, "WikiArt 定性视觉对比：轮廓保真与深度艺术笔触兼备", "Qualitative Comparison (Including Qwen-Img-2.1T)", 11,
           notes="展示洛可可→印象派、早期文艺复兴→浮世绘两组配对对比：HELIOS E (61 ms) 保结构清晰，HELIOS P (161 ms) 重绘出浓郁印象派与浮世绘版画质感。")
    add_pic_fit(s, FIG / "fig5_qualitative.png", 0.35, 1.15, 12.63, 5.0)
    takeaway_bar(s, "HELIOS E（61 ms）精细保留人物面部与构图几何；HELIOS P（161 ms）生成浓郁流派肌理，避免扩散基线的结构崩坏或源纹理残留。")

    # 12. Mechanism Ablations
    s = prs.slides.add_slide(blank)
    chrome(s, "受控机制消融：三大核心设计的因果证据", "Controlled Single-Factor Ablations (Fig. 4 & Table 2)", 12,
           notes="三组柱状图分别对应：E 草稿+A3 破锁 (+42.40 pp)、混合双核胜过更大单流 (+22.79 pp)、剪枝 S10B 胜过完整/微调 VAE (+11.07 pp)。")
    add_pic_fit(s, FIG / "fig4_mechanism_contrasts.png", 0.45, 1.35, 6.85, 3.35)
    add_box(s, 0.45, 4.95, 6.85, 1.25, fill=LIGHT_BG, border=CARD_BD)
    add_text(s, 0.60, 5.05, 6.55, 1.05, [
        {"runs": [("冻结权重减法审计（补充材料）：", 12, True, NAVY)], "after": 4},
        {"runs": [("将 8 子流派场景路由替换为单一类均值风格库，在匹配内容下 All750 Top-1 再高 +2.11～+2.49 pp；高重绘强度下去除 P 结构输入可继续提升特异性。", 11, False, SLATE)], "after": 0},
    ])
    abl_cards = [
        ("(a) E 草稿播种 + A3 破除源锁定", "固定 P 权重与噪声（s=1.00）：源色度起点 31.73% → E 草稿 72.00% → E+A3 74.13%（累计 +42.40 pp）。", TEAL_SOFT, TEAL_DARK),
        ("(b) 异构双核胜过更大共享单流", "匹配内容 C=.50：55.67M 混合双核 E+P 达 83.85%，远超 58.04M 共享单流的 61.06%（+22.79 pp）；P 从 22.3M 扩至 44.5M 则使 s=1.50 从 78.93% 升至 93.07%。", GRN_SOFT, GRN),
        ("(c) 剪枝解码消除自然纹理回弹", "同一批潜变量（s=1.00）：10.66M S10B 达 75.07%，显著高于 49.49M 原版 SD-VAE（64.00%）与全量 WikiArt 微调 VAE（68.67%）。", CRIM_SOFT, CRIMSON),
    ]
    for i, (ct, cb, bg, bd) in enumerate(abl_cards):
        cy = 1.15 + i * 1.72
        add_box(s, 7.55, cy, 5.33, 1.56, fill=bg, border=bd, lw=1.1)
        add_text(s, 7.70, cy + 0.10, 5.05, 1.35, [
            {"runs": [(ct, 13, True, bd)], "after": 4},
            {"runs": [(cb, 11, False, NAVY)], "after": 0},
        ])
    takeaway_bar(s, "四组单因素受控实验形成完整证据闭环：去协方差、双核分工接力与紧凑剪枝解码缺一不可。")

    # 13. Generalization
    s = prs.slides.add_slide(blank)
    chrome(s, "泛化能力与边界：未见源画家、中国山水迁移与开集扩展", "Artist-Holdout-750, Shan-Shui & HELIOS-One", 13,
           notes="诚实交代泛化优势与闭集边界：38 位未见源画家上等内容领先 StyleGallery +10.24 pp、BSS 0.6516 vs 0.5288；中国山水为重训后的跨域照片迁移；HELIOS-One 展示了开集扩展与分布编译的价值。")
    g_cards = [
        ("1. 未见源画家泛化（Artist-Holdout-750，38 位未见画家）",
         "• s=1.00 Top-1 达 72.13%（错标签反事实控制仅 11.33%）；\n• 匹配内容下领先 StyleGallery +10.24 pp（95% CI [6.81, 13.44]）；\n• BSS 复核同样第一：HELIOS P 0.6516 vs StyleGallery 0.5288 / StyTr² 0.3592。",
         TEAL_SOFT, TEAL_DARK, 1.72),
        ("2. 分布编译 vs. 开放单参考原型（HELIOS-One）",
         "• 在其余 131 个 WikiArt 画派上训练风格编码器，未见 Core-5 达 61.20% Top-1；\n• 等内容 C=.6304 下开集为 55.54% vs 闭集 70.55%——证明“流派是分布而非单张画”，少样本流派编译是自然下一步。",
         AMB_SOFT, AMBER, 1.65),
        ("3. 中国山水真实照片跨域迁移（右图）",
         "• 同架构在水墨、浅绛、青绿三亚型上重训，推理仅需子风格标签即可自然处理云雾峰峦、峡江与山居林木。",
         LIGHT_BG, NAVY, 1.25),
    ]
    cy = 1.12
    for ct, cb, bg, bd, ch in g_cards:
        add_box(s, 0.45, cy, 6.75, ch, fill=bg, border=bd, lw=1.1)
        add_text(s, 0.62, cy + 0.10, 6.42, ch - 0.18, [
            {"runs": [(ct, 13, True, bd)], "after": 4},
            {"runs": [(cb, 11.2, False, NAVY)], "after": 0},
        ])
        cy += ch + 0.16
    add_pic_fit(s, FIG / "fig4_shanshui_comparison.png", 7.45, 1.05, 5.43, 5.18)
    takeaway_bar(s, "HELIOS 在 38 位未见画家与 BSS 上全面领先，同时以开放原型与山水重训坦诚界定了分布编译的适用边界。")

    # 14. Deployment & Conclusion
    s = prs.slides.add_slide(blank)
    chrome(s, "消费级 RTX 3060 实时部署与总结", "Mainstream GPU Deployment & Conclusions", 14,
           notes="收尾页：在单张消费级 RTX 3060 上通过全部 6 项质量门的 TensorRT FP16 仅需 61.15 / 160.87 ms，兼顾实时性与前沿艺术质量。")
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
        {"runs": [("总结（Take-Home Messages）", 17, True, RGBColor(153, 246, 228))], "after": 14},
        {"runs": [("1. 科学诊断", 13.5, True, WHITE)], "after": 4},
        {"runs": [("单一模型盲目扩容受困于三处源信息残留：轨迹后验源锁定、二阶条件 Gram 协方差与解码器自然纹理先验。", 11.5, False, RGBColor(226, 232, 240))], "after": 12},
        {"runs": [("2. 混合生成双核架构", 13.5, True, WHITE)], "after": 4},
        {"runs": [("HELIOS 以 1-NFE E-Core + 6 步 P-Core 非对称接力解耦保结构与强重绘，首尾配以 Stiefel 正交过滤与 78.5% 剪枝 S10B 解码。", 11.5, False, RGBColor(226, 232, 240))], "after": 12},
        {"runs": [("3. 百毫秒级质量–速度前沿", 13.5, True, WHITE)], "after": 4},
        {"runs": [("单张消费级 RTX 3060 仅需 61.2–160.9 ms（快 189×–497×，零测试参考图），等内容 Top-1 领先 StyleGallery +9.35 pp，BSS 在 All750 与未见画家基准双双第一。", 11.5, False, RGBColor(226, 232, 240))], "after": 0},
    ])
    takeaway_bar(s, "致谢聆听！代码、预烘焙风格库与评测协议均随补充材料归档支持完整复现。")

    prs.save(str(OUT))
    print(f"Saved {OUT} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
