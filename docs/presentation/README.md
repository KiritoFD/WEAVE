# 中文报告与学术演示

## 中文论文稿

中文稿的实验节给出起点、原型、瓶颈条件和引导的消融结果。山水节并排展示 10 张照片在四种方法上的输出。 [Markdown 正文](CLEAVE_TECHNICAL_REPORT_CN.md) · [PDF](CLEAVE_TECHNICAL_REPORT_CN.pdf) · [HTML](CLEAVE_TECHNICAL_REPORT_CN.html)

图 1 是 Cross600 Pareto 三联图。图 2 至图 4 复用 ICME 系统架构、机制消融和 WikiArt 定性结果。图 5 与图 6 是新跑的山水对照。 [前五张](figures/shanshui_comparison_1.png) · [后五张](figures/shanshui_comparison_2.png)

运行 `python docs/presentation/build_report.py` 重建 HTML 与 PDF。PDF 由 Edge 无界面打印并逐页检查。

## 可编辑演示

当前可编辑演示有 24 页、11 张可编辑图表及嵌入式工作簿。第 2 页和第 8 页给出起点对照，第 19 页和第 20 页展示山水结果。[Verified PPTX](CLEAVE_RESEARCH_CN_VERIFIED.pptx) · [预览 PDF](CLEAVE_RESEARCH_CN_VERIFIED_ARTIFACT_PREVIEW.pdf) · [构建源](../../src/research_assets/build_deck.mjs)。旧 `CLEAVE_ACADEMIC_TALK_CN.pptx` 与 `CLEAVE_RESEARCH_CN_FINAL.pptx` 是 SHA 相同的副本，均由 Verified 版取代。

`CLEAVE_RESEARCH_CN_FINAL.pptx` 的重复文件已移除；为兼容旧文件名使用方，可在 Git 历史中取回完全相同的6,303,029字节文件。当前入口只链接 Verified 演示。

图表工作簿的数值是按本仓库报告或评测JSON生成的静态快照，并不与上游JSON自动刷新。源图、任务、scope和指标写入相应图表的备注与workbook source单元格。[新版三联图](figures/pareto_overview.html)与[绘图工作点索引](figures/pareto_points.json)保留全部数据及公式；用 `python src/research_assets/plot_pareto.py` 可重建SVG、PNG、两页PDF及HTML。版式参考ICME论文首页，SaMST移至图外左下并标真实读数。速度面板使用负对数综合分 `Q = −ln[exp(−10C)+exp(−15S)]`，只画E/P各自最高的一个离散实测点，不连成竖线：All750 E λ=.75，Q=6.848799；P s=.65，Q=6.995913。Cross600单列，其最高点为E λ=.75、P s=.68。论文原有balanced log-composite定义不同，另列于JSON。

WikiArt 样例出处见图 4 的生成脚本。山水样例和配对参考图见新运行的清单。 [WikiArt 定性图源码](../../icme2027/scripts/make_qualitative_figure.py) · [山水输入与输出](../exp/SHANSHUI_BASELINE_COMPARISON.md)

## 历史展示

[早期12页HTML演示](cleave_presentation.html)与[网站目录](portal.html)保留作历史材料；其旧研究版本不替代当前PDF报告和可编辑PPTX。
