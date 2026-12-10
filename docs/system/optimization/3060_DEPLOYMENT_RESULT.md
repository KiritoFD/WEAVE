# RTX 3060 推理加速部署结果

日期：2026-12-01。正式候选为 `deploy/configs/compile_ps.json`；只编译 P-Core 和 S10，权重、FP16、Midpoint 六步、四分支 CFG、源图预处理和 S10 解码保持验收设置。模型调用实测为 E=1，P=7次四分支批量调用，含 E 共29次单条件等价评估。

名义六步不可当作六次模型调用：midpoint启动首步要预测中点再完成该名义区间校正，实际为7个四分支P批量调用，即28次单条件等价P评估，加1次E，共29 NFE。调用数由pipeline模型计数器核验；配置里的`steps=6`只是solver名义区间数。

后续[四/六步与原型库精简实验](3060_SIMPLIFICATION_RESULTS.md)五臂已完成。四步在预设容差内通过，但DINO-C/S微降；无精选库未通过完整门控。当前发布包默认仍为本页验收的六步Core K8，新的训练消融另记状态。

在 RTX 3060 12GB、WSL2 Ubuntu 22.04 上，E λ=.75 和 P s=.72 各完成750/750新生成任务，五项预设非劣门全部通过。相同最终源码快照下，常驻模型端到端加速为1.48–1.57倍。结论范围仅为这两个固定档位及本次质量协议，不宣称像素逐位一致或所有旋钮均已验收。

## 最终速度

同一进程内对照S3基线；每档8次预热、30次稳态采样。CPU RGB→CPU RGB，包含H2D/D2H，不含文件读写、模型载入和首次编译。发布包不携带平台相关的编译缓存，首次调用需预热。

| 路径 | Batch | S3 P50/P95 ms/图 | compile_ps P50/P95 ms/图 | 加速 |
|---|---:|---:|---:|---:|
| E-only λ=.75 | 1 | 169.72 / 170.66 | 112.44 / 116.98 | 1.51× |
| E-only λ=.75 | 4 | 160.95 / 161.50 | 108.44 / 109.10 | 1.48× |
| E→P s=.72 | 1 | 357.08 / 360.67 | 227.83 / 229.09 | 1.57× |
| E→P s=.72 | 4 | 327.15 / 327.75 | 211.82 / 213.01 | 1.54× |

测速证据为 `runs/deploy_3060/final_speed/probe.json`；其源码/权重合同与正式质量验收完全一致。NCHW eager、仅编译S10先导比较均已完成；P-Core+S10编译胜出。全编译、独立CUDA Graph配置仅保留为实验入口，不列入已验证收益。

### 当前打包快照的分段耗时

随后在同一 final_v2 冻结源码、bundle、`compile_ps` 配置与GPU上补测了分段计时（profile合同SHA见 `runs/deploy_3060/components/profile_final.json`；[精简汇总](../../performance/data/3060_deploy_components.json)及[逐次计时原始记录](../../performance/data/3060_deploy_components_raw.json)）。profile_final的bundle/frozen/config/runtime SHA逐项与final_v2验收合同一致。每档8次预热，另做3次插桩预热；12次分段样本使用预分配的非嵌套CUDA event，每个完整请求后同步。`host_uninstrumented` 是分段插桩前同一进程的CPU RGB→CPU RGB对照，`host_instrumented` 和 `stream_instrumented` 明确保留用于评估采样开销。占比以分段event平均时间总和归一化，**不是可相加的host请求wall时间**。

| 路径 / batch | 不插桩Host P50 (ms/图) | 插桩Host P50 | 分段Stream P50 | 占插桩stream时间较大的阶段 |
|---|---:|---:|---:|---|
| E-only / B1 | 115.23 | 115.70 | 114.49 | A0编码 64.3%；S10解码 27.2%；E-Core 4.7%；Conditioning 2.3%；其余输入输出传输约1.5% |
| E-only / B4 | 109.85 | 109.92 | 109.66 | A0编码 63.8%；S10解码 30.5%；E-Core 3.2%；Conditioning 1.4%；H2D+D2H 1.0% |
| E→P / B1 | 230.07 | 230.31 | 229.32 | P轨迹 50.1%；A0编码 32.3%；S10解码 13.5%；E-Core 2.3%；其余各段约1.8% |
| E→P / B4 | 216.22 | 217.48 | 217.17 | P轨迹 49.0%；A0编码 32.5%；S10解码 15.5%；E-Core 1.7%；Conditioning/传输合计约1.3% |

各段是按模块包围的device stream时间；主机launch、依赖同步和事件边界开销不能唯一归属某个模块。第二轮Profile中，B1 P-Core事件约114.9ms、完整E→P stream约229.3ms；其余时间分布于A0、解码、其他前向和框架/调度，不可解释为测漏的一个阶段。插桩后的host P50与未插桩相比漂移不超过约1.3ms。两轮Profile均指出A0和P轨迹是最大阶段；S10占P路径约13.5–15.5%，已经compile但仍值得进一步评估。A0/TRT、跨分支重用或融合尚未在质量合同下验证。

## 完整750任务验收

`runs/deploy_3060/final_v2/acceptance.json`：`status=passed`。E、P各750任务；主质量用Cross600，Same150单列。150个源聚类、2,000次paired bootstrap。冻结非劣界限为 DINO-C/S 的CI下界≥−.005，Cross600与Same150 Top-1下界≥−2pp，LPIPS上界≤+.005。

| 设置 | DINO-C | DINO-S | Cross600 Top-1 | LPIPS | Same150 Top-1 |
|---|---:|---:|---:|---:|---:|
| E λ=.75 | .729597 | .463326 | 43.17% | .462071 | 98.00% |
| P s=.72 | .721255 | .495940 | 50.33% | .505148 | 97.33% |

| 设置/指标 | 候选−S3 | 配对95% CI | 结果 |
|---|---:|---|---|
| E DINO-C | −.000008 | [−.000088, +.000074] | pass |
| E DINO-S | −.000018 | [−.000089, +.000054] | pass |
| E Cross600 Top-1 | 0.00pp | [−.67, +.67]pp | pass |
| E Same150 Top-1 | 0.00pp | [0, 0]pp | pass |
| E LPIPS | −.000004 | [−.000018, +.000008] | pass |
| P DINO-C | +.000004 | [−.000073, +.000080] | pass |
| P DINO-S | −.000058 | [−.000129, +.000012] | pass |
| P Cross600 Top-1 | +.33pp | [−.50, +1.17]pp | pass |
| P Same150 Top-1 | 0.00pp | [0, 0]pp | pass |
| P LPIPS | −.000010 | [−.000022, +.000003] | pass |

[完整Pareto图](../../performance/figures/cleave_pareto_latest.html)保留两个固定实测点，不外推旋钮曲线；[部署质量/速度图](../../performance/figures/3060_deploy_acceptance.html)单独显示3060常驻速度，避免混入其他硬件或冷启动口径。[机器可读摘要](../../performance/data/3060_deploy_summary.json)保存绝对指标、CI、配对门和原始证据SHA。

## 部署与复现

实现位于独立 [deploy/](../../../deploy/README.md)，从Git对象冻结旧推理依赖，不依赖正在重构的主线文件。发布目录为 `runs/deploy_3060/package/`，归档为 `runs/deploy_3060/cleave_3060_compile_ps.tar.gz`。包含8个权重文件（合计522.19MB）、172个冻结Python文件、统一配置、验收/逐任务分数/测速证据、版本固定的依赖清单及SHA256SUMS。模型输入为512×512 RGB；档位和五画派目标映射见部署README。

```bash
# 解包后，从发布目录运行；环境安装步骤见 deploy/README.md
python -m deploy.verify
python -m deploy.infer --input input.png --output output.png --target 1 --mode p --strength .72
```

E路径默认强度为.75，P默认.72。单图CLI每次进程启动支付初始化/编译成本；实际服务复用 `deploy.runtime.make_pipeline` 实例和已编译组件。B1/B4为已优化形状，其他批量回退eager。依赖安装需网络与兼容CUDA驱动；模型推理权重已全部打包，无需下载。全量质量复评另需原始测试图片、S3基线输出及裁判资产，未将这些研究数据混入部署包。

- 冻结推理源commit：`5512681e9f83ca243e3bd6f646197a7dee6bc706`
- 部署release commit：见包内 `release_manifest.json.git_commit`
- 配置SHA256：`be0b9f4563d0e515efd9b76c57803ad7b707260bcca9585af53c4b0610f37fcc`
- 冻结manifest SHA256：`952e8b46c95d535c6fad311728c00ccfad8a5c97726aea20eab88b53891dfe48`
- 模型bundle manifest SHA256：`297a4428238b1c8fb297b581c738cf2634308a7641963592679c352e77c8d845`
- 正式acceptance SHA256：`ced3e2608b95572097d6b36cc0c8098ae9761eb23a056513a01df0a2035ae40a`

## 证据完整性

第一次验收期间修补裁判数据路径，起始冻结哈希与最终值不一致，已排除出发布证据；保留原始日志和JSON。正式final_v2在不可变快照上从头完成两路750任务，起止源码/权重合同相同。

final_v2生成器没有写结构化 `generation_contract`，其receipt哈希对应JSON `null`。发布验证据此保留legacy说明，同时核验实际runner/runtime源码、raw meta与eval字节、source/config/bundle SHA、完整任务顺序、模式和强度；没有补造当时不存在的字段。后续生成器已补齐结构化合同。

原冻结manifest还保留一条错误的 `run_isolated_python` patch注释；代码核查确认实际只修改REPO路径赋值，函数本身与源Git函数一致。为保留原验收哈希没有改写旧manifest，修正说明在release manifest的 `frozen_metadata_corrections` 中；未来freeze不再生成该注释。模型/求解器/预处理源码均与冻结源Git字节一致。
