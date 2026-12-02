# `/present` — CLEAVE 中文论文、英文精修图表与学术答辩 PPT

本目录集中收纳了 **CLEAVE（V35 Final + R3 S1–S3 审计 + 167 点密集帕累托扫描 + Fresh F1 15 臂未见艺术家实测 + RTX 3060 12GB 验收）** 的全套可发表中文论文、英文大字版矢量图表、学术答辩 PPT 与交互预览门户，完全自包含，可直接随仓库提交。

## 目录结构

```text
present/
├── README.md                              # 本说明文档
├── CLEAVE_paper_zh.md                     # 中文顶会精炼版论文（Markdown + LaTeX 数学）
├── CLEAVE_paper_zh.tex                    # 配套双栏 IEEEtran XeLaTeX 源码
├── cleave_presentation.html               # 16:9 学术答辩 PPT（12 页离线单文件）
├── portal.html                            # 三标签交互阅读门户（图表 / 中文论文 / PPT）
├── figures/
│   ├── fig1_pareto_triptych_en.svg        # 图 1：Cross600 三联帕累托前沿 + 均衡负对数综合分
│   ├── fig2_cleave_architecture_en.svg    # 图 2：CLEAVE 双核架构图（嵌入真实画作与特征图）
│   ├── fig3_mechanistic_evidence_en.svg   # 图 3：四组受控机理消融证据板
│   ├── fig4_f1_and_deploy_en.svg          # 图 4：Fresh F1 15 臂未见艺术家 & RTX 3060 剖析
│   └── fig5_qualitative.svg               # 图 5：最终模型真实输出定性对比与边界案例
├── assets/                                # 8 张用于架构图与 PPT 的真实画作/特征 PNG 缩略图
└── scripts/
    ├── generate_figures.py                # 纯标准库 Python 矢量图复现脚本
    └── build_presentation.py              # 纯标准库 Python 离线 PPT 构建脚本
```

## 快速复现与查看

- **交互预览**：运行根目录 `npm run dev` 后打开 `http://localhost:3000/`（自动展示 `/present/portal.html`，支持单栏 / IEEE 双栏切换、KaTeX 公式排版、图表点击放大与全套源文件下载）。
- **重生成英文图表与 PPT**（纯 Python 标准库，无第三方依赖）：
  ```bash
  python3 present/scripts/generate_figures.py
  python3 present/scripts/build_presentation.py
  ```
- **编译双栏中文 PDF**：先将 `present/figures/fig{1..5}*.svg` 转为同名 `.pdf`（如 `inkscape` / `rsvg-convert`），再在 `present/` 目录执行 `xelatex CLEAVE_paper_zh.tex`。
