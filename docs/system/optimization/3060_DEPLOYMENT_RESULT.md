# RTX 3060 推理加速部署结果

日期：2026-12-01  
设备：RTX 3060 12GB（WSL2 Ubuntu 22.04）  
候选：`deploy/configs/compile_ps.json`  
质量协议：固定部署S3基线、同一checkpoint与750个任务（Cross600+Same150），源图/目标/noise/S10不变；来源聚类paired bootstrap 2,000次。

## 结论

选择性编译P-Core和S10解码，在B1和B4下都带来稳定端到端加速；E-only路径同样受益于编译S10。E l=.75和P s=.72均通过完整test750的DINO-C、DINO-S、CSD Top-1、Same150 Top-1和LPIPS非劣门。正式speed与quality结果绑定到相同配置、冻结代码、bundle和checkpoint哈希。

| 路径 | B | S3基线P50 / P95 ms/img | `compile_ps` P50 / P95 ms/img | 加速 |
|---|---:|---:|---:|---:|
| E-only | 1 | 170.27 / 171.28 | 112.93 / 116.49 | 1.51× |
| E-only | 4 | 160.25 / 160.90 | 107.26 / 108.09 | 1.49× |
| E→P | 1 | 357.05 / 358.69 | 225.94 / 226.72 | 1.58× |
| E→P | 4 | 325.90 / 326.51 | 210.54 / 211.08 | 1.55× |

上述为常驻模型、CPU RGB→CPU RGB延迟，包含H2D/D2H，不含文件读写。每档8次warm-up，稳态采样30次。NCHW eager和只编译S10在速度上有收益，但P路径仍慢于编译P-Core+S10：NCHW为E/P B1 128.42/315.23、B4 145.33/311.21 ms/img；compile-S10为112.50/299.61、107.21/273.40 ms/img。

## 全量质量门

非劣界限：Cross600 DINO-C/S CI下界≥−0.005；Cross600 CSD Top-1 CI下界≥−2pp；Same150 Top-1 CI下界≥−2pp；LPIPS CI上界≤+0.005。

| 固定点 | 指标变化（候选−S3） | 95% CI | 结果 |
|---|---|---|---|
| E l=.75 DINO-C | −0.000019 | [−0.000095, +0.000057] | pass |
| E l=.75 DINO-S | −0.000034 | [−0.000108, +0.000043] | pass |
| E l=.75 CSD Top-1 | −0.17pp | [−0.83, +0.33] | pass |
| E l=.75 Same150 Top-1 | +0.67pp | [0.00, +2.00] | pass |
| E l=.75 LPIPS | −0.000003 | [−0.000017, +0.000010] | pass |
| P s=.72 DINO-C | −0.000017 | [−0.000091, +0.000059] | pass |
| P s=.72 DINO-S | +0.000020 | [−0.000042, +0.000088] | pass |
| P s=.72 CSD Top-1 | +0.83pp | [+0.17, +1.67] | pass |
| P s=.72 Same150 Top-1 | 0.00pp | [0.00, 0.00] | pass |
| P s=.72 LPIPS | −0.000010 | [−0.000024, +0.000003] | pass |

两路任务各750/750，`acceptance.json`总状态为`passed`。探针输入与8样本分层逐层比较、30次延迟样本、全量逐任务分数均留在`runs/deploy_3060/`。

## 可复现信息

- 部署配置：[compile_ps.json](../../../deploy/configs/compile_ps.json)
- 推理/打包/运行说明：[deploy README](../../../deploy/README.md)
- 验收JSON：`runs/deploy_3060/acceptance.json`
- 探针JSON：`runs/deploy_3060/probe.json`
- 离线部署包：`runs/deploy_3060/package/`（包含SHA256SUMS及发布manifest）
- 接受状态：`runs/deploy_3060/package/release_manifest.json`
- 冻结推理源Git commit：`5512681e9f83ca243e3bd6f646197a7dee6bc706`
- 部署实现release commit：见release manifest
- 候选配置SHA256：`be0b9f4563d0e515efd9b76c57803ad7b707260bcca9585af53c4b0610f37fcc`
- 冻结源manifest SHA256：`952e8b808?`
- 模型bundle manifest SHA256：`297a4428238b1c8fb297b581c738cf2634308a7641963592679c352e77c8d845`

只有当部署包记录的配置、冻结源和bundle哈希与验收JSON一致时才可标记为accepted。改变模型精度、checkpoint、预处理、CFG或solver需重新验收。
