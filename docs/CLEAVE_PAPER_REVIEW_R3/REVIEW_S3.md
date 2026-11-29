# REVIEW_S3｜3060 部署与数值审计

更新时间：2026-11-29T08:56:17.009619+00:00

| 工作点 | 控制 DINO-C/S/Top-1 | TRT DINO-C/S/Top-1 | 非劣 CI 门 |
|---|---|---|---|
| e_l075 | 0.7296/0.4633/43.17% | 0.7296/0.4633/43.17% | pass |
| p_s072 | 0.7213/0.4960/50.00% | 0.7213/0.4960/50.83% | pass |

NS10：650 张真实样本，150 张 test 源图与 500 张 WikiArt；非有限项 0。
NS10 对 exact SVD 的 Q 余弦均值 0.9999996。病态矩阵的结果及具体采样 SHA 见审计 JSON；NS10 没有自动回退，不能将良好自然图均值推广到所有矩阵。

P9B 方向有限差分（S10B − D0，Cross600）：
- s100_csd：-0.0148，95% CI [-0.0175, -0.0118]。
- s100_dino_s：+0.0033，95% CI [-0.0002, +0.0066]。

生成和裁判分进程，S10B 解码契约固定。TRT 引擎使用 WSL 当前版本独立构建；不覆盖 Windows 引擎。`pass` 要求所有预注册 95% CI 通过门槛；`inconclusive/reject` 均是完成的实测结论。

B3、部署两点、NS10 的完成状态和完整来源 SHA 见 `evidence/paper_results_r3.json`。F1 未恢复原始名单，不能声称整个 R3 包的独立外部验证已完成。

## 3060 速度实测（RGB 输入到 RGB 输出）

| 点 | Variant | Batch | A0 引擎 Batch | 填充条数 | img/s |
|---|---|---:|---:|---:|---:|
| e 0.75 | a0trt | 1 | 4 | 3 | 4.14 |
| e 0.75 | a0trt | 4 | 4 | 0 | 7.82 |
| p 0.72 | a0trt | 1 | 4 | 3 | 2.33 |
| p 0.72 | a0trt | 4 | 4 | 0 | 3.43 |
| e 0.75 | optimized | 1 | 1 | 0 | 5.81 |
| e 0.75 | optimized | 4 | 4 | 0 | 6.18 |
| p 0.72 | optimized | 1 | 1 | 0 | 2.81 |
| p 0.72 | optimized | 4 | 4 | 0 | 3.07 |

Batch 1 TRT 测试使用 Linux/TRT 11.4 可加载的 batch 4 A0 引擎，并将单条输入填充到 4；上表保留填充数。这项 throughput 是含填充成本的保守实现读数，不能当作原生 batch 1 引擎性能。其余速度测量使用对应原生 batch。

F1 Artist-Holdout-750 未完成：原始 frozen spec、selected records 与 38-artist audit 未从本地、3060 或 4090 的定向位置恢复。未重抽替代集。核心 B3、E/P TRT 与 NS10 数值门均已完成，但这不能算作 S1/S2 全计划完成。

## enc20 六点敏感性与执行边界

原始同轮 paired summary 的六点 CI 已整理为 [敏感性数据](evidence/encoder_sensitivity_existing.json) 并绘入 [R3 诊断图](../performance/figures/r3_evidence_diagnostics.svg)：E .50/.60、P .60/.85 均 reject；P 1.00 inconclusive；P 1.50 pass。ΔC 随 P 强编辑档下降到约 −.00091，而 E 两档为 −.00824/−.00919。两核的旋钮不是连续物理剂量；这支持已测工作点的敏感性差异，不能单独证明误差吸收机制。没有原联合逐行数据时，不新造跨档联合 CI。

3060 于 2026-11-29 17:43:43（UTC+8）实查：GPU 0%、422/12288MiB，无 CUDA compute-app，无 WSL Python/paper_evidence 进程，tmux 无 server。`continuation/status.json` 的七阶段均 complete，末次更新时间 14:31:31（UTC+8）。此为完成队列的现场快照；本轮没有可验证的统一 GPU 占用总时长，不拿计划 26h 代替实测机时。
