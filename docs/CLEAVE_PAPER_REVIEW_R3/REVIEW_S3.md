# REVIEW_S3｜3060 部署与数值审计

更新时间：2026-11-29（S3 full-FP32 补充审计后）

| 工作点 | 控制 DINO-C/S/Top-1 | TRT DINO-C/S/Top-1 | 非劣 CI 门 |
|---|---|---|---|
| e_l075 | 0.7296/0.4633/43.17% | 0.7296/0.4633/43.17% | pass |
| p_s072 | 0.7213/0.4960/50.00% | 0.7213/0.4960/50.83% | pass |

NS10：650 张真实样本，150 张 test 源图与 500 张 WikiArt；非有限项 0。
NS10 对 exact SVD 的 Q 余弦均值 0.9999996。病态矩阵的结果及具体采样 SHA 见审计 JSON；NS10 没有自动回退，不能将良好自然图均值推广到所有矩阵。

### 新鲜 FP32 ConvNeXt + 精确 SVD 对照

随后按同一冻结 v2 名单补齐精度对照，未覆盖原 NS10 文件。650/650 图像逐项核验路径和 SHA（150 test + 500 WikiArt）；ConvNeXt FP32 权重从原 bundle 独立新鲜加载，没有将半精度权重 cast 回 FP32。精确参考关闭 TF32/autocast；部署路径使用 FP16 ConvNeXt、NS10 和 TF32。

| 比较 | 极因子 RMSE 均值 | P95 | P99 | 最大 | 满秩 / nonfinite |
|---|---:|---:|---:|---:|---:|
| 相同 FP32 特征输入：NS10 vs SVD | 0.00005118 | 0.00009135 | 0.00174479 | 0.00369773 | 650 / 0 |
| FP16 特征 + 精确 SVD vs full-FP32 精确路径 | 0.00418339 | 0.00922121 | 0.02847273 | 0.06311303 | 650 / 0 |
| 部署 FP16 特征 + NS10 vs full-FP32 精确路径 | 0.00429587 | 0.00927618 | 0.02856807 | 0.06310602 | 650 / 0 |
| 部署 NS10 vs 同 FP16 特征输入的精确 SVD | 0.00087280 | 0.00095121 | 0.00204530 | 0.00391093 | 650 / 0 |

这拆分表明：NS10 与同精度精确 SVD 的差远小于 FP16 特征相对完整 FP32 路径的差。样本中数值秩均为32；本自然图样本结论不推广到病态/秩亏矩阵，NS10 实现没有自动条件数回退。C64/Y16 对照复用了零 latent，误差为零仅属算法稳定性控制，不是实际 latent 精度或 P8 质量结论。82 个 batch、batch=8 单次运行 87.46 秒；峰值分配显存 0.476 GiB，该时间不是 steady-state 延迟承诺。

原始逐样本、singular values、Gram/极因子统计、batch 计时和输入 SHA 见 [`stiefel_ns10_full_fp32_audit.json`](../../runs/paper_audit/f7_3060/stiefel_ns10_full_fp32_audit.json)（SHA256 `333a6b65e75e21c7df2bba01ea67fbfbdd491f7015f2485185e0636a29673928`）。

P9B 方向有限差分（S10B − D0，Cross600）：
- s100_csd：-0.0148，95% CI [-0.0175, -0.0118]。
- s100_dino_s：+0.0033，95% CI [-0.0002, +0.0066]。

因此仅保留固定 latent 的目标表达/Top-1 收益；不能声称同一连续裁判下的正确减错误方向区分增强。

生成和裁判分进程，S10B 解码契约固定。TRT 引擎使用 WSL 当前版本独立构建；不覆盖 Windows 引擎。`pass` 要求所有预注册 95% CI 通过门槛；`inconclusive/reject` 均是完成的实测结论。

B3、部署两点、NS10 的完成状态和完整来源 SHA 见 `evidence/paper_results_r3.json`。F1恢复输入的fresh合同已冻结、9000生成和原生评分完成，统一评分与外部750仍在接续；整体独立外部验证尚未完成。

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

F1 Artist-Holdout-750正在独立rebuilt_v1目录执行：原输入已确定性恢复，150源/38画家审计和参考合同完成，原spec历史字节仍不可验真。新9000生成/原生评分完成；外部750、统一referee统计尚未全部完成。B3、E/P TRT与NS10数值门维持已完成结论。

## enc20 六点敏感性与执行边界

原始同轮 paired summary 的六点 CI 已整理为 [敏感性数据](evidence/encoder_sensitivity_existing.json) 并绘入 [R3 诊断图](../performance/figures/r3_evidence_diagnostics.svg)：E .50/.60、P .60/.85 均 reject；P 1.00 inconclusive；P 1.50 pass。ΔC 随 P 强编辑档下降到约 −.00091，而 E 两档为 −.00824/−.00919。两核的旋钮不是连续物理剂量；这支持已测工作点的敏感性差异，不能单独证明误差吸收机制。没有原联合逐行数据时，不新造跨档联合 CI。

3060 于 2026-11-29 17:43:43（UTC+8）实查：GPU 0%、422/12288MiB，无 CUDA compute-app，无 WSL Python/paper_evidence 进程，tmux 无 server。`continuation/status.json` 的七阶段均 complete，末次更新时间 14:31:31（UTC+8）。此为完成队列的现场快照；本轮没有可验证的统一 GPU 占用总时长，不拿计划 26h 代替实测机时。
