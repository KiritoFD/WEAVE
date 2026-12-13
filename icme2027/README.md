# HELIOS — ICME 2027

当前英文投稿工程独立放在仓库根目录，避免被历史文档淹没。

- 论文：[`paper.tex`](paper.tex) · [`paper.pdf`](paper.pdf)
- 中文稿：[`paper_zh.tex`](paper_zh.tex) · [`paper_zh.pdf`](paper_zh.pdf)
- 中文讲解：[`CLEAVE_论文中文讲解稿.md`](CLEAVE_论文中文讲解稿.md)
- 中文演示：[`slides_zh.tex`](slides_zh.tex) · [`slides_zh.pdf`](slides_zh.pdf)；可编辑 PowerPoint：[`HELIOS_展示PPT.pptx`](HELIOS_展示PPT.pptx)，源生成器：[`scripts/make_pptx_zh.py`](scripts/make_pptx_zh.py)
- 宏与文献：[`macros.tex`](macros.tex) · [`refs.bib`](refs.bib)
- 图：[`figures/`](figures/)
- 绘图脚本：[`scripts/`](scripts/)（原始图像路径见来源文档；成稿图 PDF 随工程保存）
- 图表来源与口径缺口：[`FIGURE_PROVENANCE.md`](FIGURE_PROVENANCE.md)
- 匿名补充材料：[`supplementary.tex`](supplementary.tex) · [`supplementary.pdf`](supplementary.pdf) · [`supplementary.zip`](supplementary.zip)（七节八页，含十个文件，附匿名源图统计、配对复算和交互演示）
- 同源机制视觉对照：[`figures/fig_s2_mechanism_visual.pdf`](figures/fig_s2_mechanism_visual.pdf)；图像和原始批次映射见 [`figures/mechanism_task009/provenance.json`](figures/mechanism_task009/provenance.json)，提取与绘制脚本为 `python -m icme2027.scripts.mechanism.extract`、`python -m icme2027.scripts.mechanism.render`。
- 山水交互录屏：[`submission/demo.mp4`](submission/demo.mp4)；本地启动 `python -m src.shanshui.app --config configs/training/shanshui_p0_3styles_v3.json --device cuda` 后运行 `python icme2027/scripts/record_shanshui_demo.py`，脚本用 Playwright 拖动真实页面控件并以 FFmpeg 导出 MP4。
- 官方模板：[`template/`](template/)（IEEE SPS `ieeeconf` V1.1，2026/11/02；保留原始类文件与示例）
- 在仓库根运行 `python icme2027/scripts/package_supplement.py`。构建需要 TeX Live、Python 3.10+、PyMuPDF、NumPy 和 Matplotlib 3.6+。构建脚本从 [submission](submission) 读取冻结数据，生成 S3 曲线表、编译两份 PDF 并将预览渲染到 `tmp/icme-review`。程序校验文件名单、大小、CRC 和 PDF 哈希，在临时目录解包并执行复算，通过后才替换 ZIP。
- 参考[官方初稿要求](https://2027.ieeeicme.org/authors/initial-author-instructions)，主文含参考文献六页，附件单一匿名 ZIP，按 20,000,000 字节检查。
- 论文英文版本采用 E00 和 P11。实际训练池 4,400 幅，与评分参考和源图均无作品重合。单参考基线另用 5,000 幅候选库。主表、跨画派拆分与历史机制实验分开报告。中文稿、演示文档和内部旧资料未随本轮同步。
