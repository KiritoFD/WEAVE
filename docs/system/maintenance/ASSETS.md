# R4.1 训练资产与独立诊断

> 历史资产快照：以下“可读”“存在”“通过”均限于2026-11-29至30日的检查；2026-12-01只整理文档，没有重新检查机器、GPU或远端文件。运行前以实际资产manifest和只读检查结果为准。文中的`runs/`和`backups/`是机器本地证据，不属于可移植Git源码；未跟踪源码另待代码整合。

核验时间：2026-11-29 22:21–23:40（Asia/Shanghai），本地缺项复核更新于 2026-11-30。此页按机器区分实测状态，不是持续监控。Z 盘与 G 盘逐项比较显示 ccf、Pool C、V22 教师池、ConvNeXt、VGG16 都在两盘存在且 SHA256 一致；P/E 只读 `train.py --check` 现均通过。完整可移植备份见 备份说明（`backups/r4_assets_20261129_2303/README.md`，本地工作副本） 和逐文件 manifest（`backups/r4_assets_20261129_2303/manifest.json`，本地工作副本）。

## 已核验文件与数据关系

- 本地资产报告（`runs/r4_assets_20261129_223144/assets.json`，本地工作副本）：原审计时本地 E/P/S10、CNX cache 与 analytic priors 可读；ccf、E 教师池和 Pool C 当时未同步。本页后续备份已纳入全部这些训练资产，见上方 tar 和逐文件清单。本地训练原图按真实训练 ID 映射，4400/4400 成功，缺失 0：WikiArt 1978、Distinct5 2422。
- 4090 资产报告（`runs/r4_assets_20261129_223144/remote4090/assets.json`，本地工作副本）：远端 ccf、E 教师池、Pool C、foundation、E/P/S10 和 CNX cache 真实可读；原图也映射 4400/4400。报告原件在 `/root/Workspace/WEAVE/runs/r4_assets_20261129_223144/assets.json`，这里只保存独立副本。
- 真实训练 ID 索引（`runs/r4_assets_20261129_223144/remote4090/train_index.json`，本地工作副本）：顺序 SHA256 `f21eaddf8df33ac68c568e81f78a55d040f91fa1a758a24867ed7abe026c0d83`，五类各 880。ccf 另有 holdout 300，未混入原图 builder 的训练行。
- E 教师池 7500 对：1500 个真实 train source，每个恰好五个不同 target；Same1500、Cross6000，`same == train.sid[src] == tid` 核验通过。
- Pool C 1200 行：ER600、Uki600，`real_idx` 在 train 范围内，`tid == train.sid[real_idx]`，`z_real == train.z[real_idx].half()` 均通过。`z_syn/z_fwd/z_shuf` 是独立缓存目标。

小于 256 MiB 的远端文件已重新读字节计算 SHA256，包括 E、P、S10、test750 structure、bank、foundation、evaluation sources 与 CNX backbone。更大 cache 的全文件 SHA 未重算，JSON 明确记录 `sha256_verified=false`；已核验其 CPU mmap schema、行数与索引关系，不把 hash 缺省写成校验通过。

## 每臂依赖与状态

统一评价依赖 test750 structure、固定任务表、源 latent、S10 与既有裁判。P 联合评价另需原 E、CNX route bank、analytic class priors；E-only 不调用 P。具体文件名和机器状态由 assets CLI（`exp/r4_recipe_tuning/continuation/runtime/assets.py`，本地工作副本） 的 `arm_requirements` 输出。

| 臂 | 训练依赖 | 4090 状态 / 特例 |
|---|---|---|
| R0 控制、R1 连续 schedule | 原 E/P、test750、CNX cache、class priors、S10 | 已存在；冻结推理 |
| P F0/F1/F2/F3/F4/F5、J0/J1、LR/Burn/beta/EMA/参数组/Tail | 原 P、ccf 自配对、Pool C、CNX cache/bank/stats、VGG/CNX/S10 | 已存在；不需要 E 的 7500 对池 |
| E F0/Cap/StyleRamp/HuberRelax、LR/Burn/beta/EMA/参数组/Tail | 原 E、ccf、7500 对 hiC/hiS、CNX cache/stats、VGG/CNX/S10 | 已存在；warm-start 用 E checkpoint 自带 raw_stats/priors，不需要重建 foundation |
| F6b-S / D | 上述 E 资产 + style feature-target gradient parity JSON | 数据已存在；CLI 已提供，真实 CUDA parity 尚未执行；Haar 保留原式 |
| F6b-H / SH | 上述 E 资产 + 独立 Haar 目标及 RGB 证据 | 条件候选；此门禁不适用于 S |
| raw50/raw100 | 上述 E 资产 + 原图派生 C64/Q32 cache | cache 已在续跑快照构建完成（约208 MiB）；真实 300 行对比 C64 相对 L2=.09193、Q32 cosine=.79787。只支持“raw 输入分布与 cache 输入有差异”，不是质量收益门槛或 teacher 替代证据 |
| raw C64/Q32 builder | ccf.train 的有序 ID、原图、保存的 Stiefel basis、CNX backbone | **不依赖 S10、A0、style bank 或教师 RGB**；显式选择设备 |
| raw pixel target | pair-src/tid 对齐的教师 RGB、512px preprocessing、端点/lambda provenance | 未发现；不能拿训练 source 原图代替 teacher target |
| P/E Muon | 对应普通训练资产 + 配方/初始化匹配的 shadow calibration JSON 和 checkpoint | 基础训练池存在；校准是可计算产物，执行器状态由主队列负责 |
| R6 续训/联合评价 | 选中 winner checkpoint + 对应目标资产及正式评价资产 | 基础资产存在；等待真实 winner/执行，不写成“无训练池” |
| R1 A3 K8-hard/shrunk | 原 CNX bank 的可证明成员 + train latent + class priors | 单独身份缺口；不影响普通 E/P 调参 |

## K8 身份边界

远端原 CNX bank 的 core180×5 与 V20 core indices 完全一致。保存的是 FP16 `norm_417_all`、FP32 `sub_raw417` 和 FP16 route prototypes，没有原始 labels 或全精度逐图 raw417。22:21 的 CPU 原式 KMeans35 重建在 style=1、cluster=5 失败：raw 最大差 `0.15235701`、route 最大差 `0.0045013428`。JSON 保存真实错误，没有硬编码历史失败。

另外找到 `runs/v29_biglittle/cache/k8_raw417_bank.pt` 与 `runs/v34_frontier/cache/v34_style_instances.pt`。前者也是 4400×417 FP16，但 V29 生产源码（`exp/v29_biglittle/phase0_scout.py`，本地工作副本） 用 RGB DINO 分量，不是 V32 CNX 特征；后者 `inst_417` 是 [原 FP16 norm_417 再归一化](../../../exp/v34_frontier/train_common.py) 的 FP16 值。二者都未提供可证明的原 CNX 成员身份。不能用最近原型、另拟合 KMeans 或普通 knn8 伪造 membership。

## 已完成的 E300 CPU 诊断

完整 teacher_bands.json（`runs/r4_assets_20261129_223144/remote4090/teacher_bands.json`，本地工作副本） 保存 300 个不重复 cross pair 行，五个目标各 60；每行含 source train ID、target sid、mode、lambda、alpha。使用真实 `_compute_targets` 与 `_sample_strengths_and_targets`，mode 计数 90/90/60/60，目标映射误差 0，mode0=hiC、mode1=hiS 核验通过。

报告包含两级 Haar 的 LH/HL/HH 端点能量、相关、插值能量、重心能量、逐通道亏损和恒等式误差；另有 lambda=.45/.50/.60/.75/1.00 的固定网格。最大能量恒等式误差 `3.5763e-7`。这些是**缩放 latent 的教师频带读数**，未测 RGB，也未测 E 自身频带响应，不能推出 F6b-H 或 F6b-S 的质量收益，不并入正式 Pareto 质量点。

## 交接命令

只读资产检查与 CPU 频带诊断可前台运行；不占用 GPU、不启动训练：

```bash
python -m exp.r4_recipe_tuning.continuation.assets --root . --load-caches --output runs/r4_assets_NEW/assets.json
python -m exp.r4_recipe_tuning.continuation.diagnostics --mode teacher-bands --pairs 300 --output runs/r4_assets_NEW/teacher_bands.json
```

首次 BF16 style parity 已在 4090 执行并保留原始失败 JSON：各损失对 prediction 的梯度检查通过，E 参数梯度比较 relative L2=.00329、cosine=.999995、max abs=.000244，按原 BF16 allclose 条件失败。不能把此结果改记为通过。现在有明确的 FP32 隔离模式；应在 4090 主队列空出后用新文件名执行并检查实际结果：

```bash
TORCH_HOME=/root/.cache/torch WEAVE_EVAL_CACHE_ROOT=/root/eval_cache HF_HUB_OFFLINE=1 \
python -m exp.r4_recipe_tuning.continuation.diagnostics --mode feature-parity --device cuda:0 \
  --precision float32 --output runs/r4_continuation/diagnostics/endpoint_gradient_parity_fp32.json
```

所需资产仅 E checkpoint、ccf、E 教师池、CNX Stiefel cache、S10、VGG 与 CNX backbone，均已在 4090 存在。实现用真实 E strict 加载和固定噪声产生四行预测，经 S10/VGG/CNX，分别核验 moments、VGG-SWD、CNX-SWD、组合损失及 E 参数梯度。参照式显式枚举 `(1-alpha)*sample(A)+alpha*sample(B)`；Same/低强度保留原目标。两边均关闭结构分量以隔离 style，Haar 不变。BF16 容差及完整 hashes 存入 JSON，失败退出码为 1；没有运行就没有 `passed=true`。这是四行数值契约检查，不是质量评测或抽样方差结论。

raw 输入候选需要时，在同一空闲 GPU 上继续串行预计算：

```bash
TORCH_HOME=/root/.cache/torch WEAVE_EVAL_CACHE_ROOT=/root/eval_cache HF_HUB_OFFLINE=1 \
python -m exp.r4_recipe_tuning.continuation.assets --root . --build-raw-conditions \
  --device cuda:0 --batch-size 16 --output runs/r4_assets_NEW/raw_build.json
```

builder 使用真实 `v28.data_map.load_rgb_512_tensor`（PIL RGB，必要时 BILINEAR 到 512²）、`src.utils.structure.rgb_to_structure_64`、V32 `extract_gray_layout`、旧 FP16 灰度 cache 边界与 `extract_cnx_q32(saved W)`。不重新拟合 basis；保存精确 ID 顺序、basis hash、CNX weight hash、逐原图 hash 与 preprocessing。已有 output/cache 一律拒绝覆盖。

## 定向验证

`python -m pytest tests/test_r4_assets.py -q`：**6 passed**。覆盖 dataset 身份隔离、ID/basis/灰度精度合同、重复 target 检出、P/E/S/H 依赖分离、E300 唯一均衡取样与反相 Haar 恒等式；另用真实图片 loader、旧 C64 和真实 Q32 投影、假的 CNX 特征提供器，确认缺 S10 时 CPU raw builder 仍可落盘。该测试未加载 GPU/backbone，不冒充真实 raw cache 已完成。

本轮未启动 GPU/训练任务，未修改 runner/matrix/execution/trainer，未提交。只交付资产脚本、独立 diagnostics CLI、此文档和 assets tests；运行报告是独立产物。
