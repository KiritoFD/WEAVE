# CLEAVE — ICME 2027

当前英文投稿工程独立放在仓库根目录，避免被历史文档淹没。

- 论文：[`paper.tex`](paper.tex) · [`paper.pdf`](paper.pdf)
- 宏与文献：[`macros.tex`](macros.tex) · [`refs.bib`](refs.bib)
- 图：[`figures/`](figures/)
- 绘图脚本：[`scripts/`](scripts/)（原始图像路径见来源文档；成稿图 PDF 随工程保存）
- 图表来源与口径缺口：[`FIGURE_PROVENANCE.md`](FIGURE_PROVENANCE.md)
- 匿名补充材料：[`supplementary.tex`](supplementary.tex) · [`supplementary.pdf`](supplementary.pdf) · [`supplementary.zip`](supplementary.zip)（含 357 点原始分口径 CSV、All750 审计图和山水扩展样例）
- 官方模板：[`template/`](template/)（IEEE SPS `ieeeconf` V1.1，2026/11/02；保留原始类文件与示例）
- 一键构建：`bash icme2027/build.sh`

投稿约束：[ICME 2027 官方初稿要求](https://2027.ieeeicme.org/authors/initial-author-instructions)：`ieeeconf` 10pt 双栏、`doubleanonymous` 双盲、US Letter、不超过 6 页（含图表与参考文献），摘要约 100–150 词；字体、页边距和排版间距由官方类文件控制。当前 PDF 按用户要求通过 `\nolinenumbers` 隐藏审稿模式的行号，保留匿名作者栏。当前论文中 WikiArt 基线、方法和正文消融统计统一为 **All750**，跨域山水仅展示定性样例。主线是 **CLEAVE 的三处源信息泄漏、专用双核传输与选择性解码**；完整减法审计另存补充材料，原始 357 点 CSV 保留其 Cross600/Same150 分口径字段。
