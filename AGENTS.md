# WEAVE 工程协作规范

## 当前项目入口

WEAVE 当前交付主线是 V35 派生 HELIOS：E-Core `E00_pixel4_frozen`、P-Core `P11_dc65_k8`、A0、Q32/K8/A3 条件与 S10B
解码。模型及证据导航从
[README](README.md) 和 [docs 总导航](docs/README.md) 开始；唯一最终配方是
[V35_PRODUCTION.md](docs/training/V35_PRODUCTION.md)，缓存和训练资产边界见
[ASSETS_AND_REBUILD.md](docs/training/ASSETS_AND_REBUILD.md)。历史 V0–V35/Vxx 文件只作证据，不据目录名推断现役状态。

`icme2027/` 是投稿冻结区。不得改稿、改图、重打包替换提交候选或公开推送本轮维护内容。CMT 上传字节未经核验时必须标成 `SUBMITTED_BYTES_UNVERIFIED`。

## 实现与运行纪律

- 新增活跃 Python 实现放在 `src/` 或已有稳定入口目录；不为满足布局规则搬动仍有消费者的历史研究代码。优先复用现有 loader、builder、评测协议与配置解析。
- 新文件保持单文件少于 1,500 行、目录不超过 10 个直接 `.py` 文件。写代码前查清消费者、真实配置与运行状态；代码按最小直接实现，删除因此失效的死代码。
- 训练入口统一为 `python train.py --config <JSON>`。配置解析到严格类型结构；缺少必需字段或资产时应在边界明确失败。`--check`不等于训练，smoke
  不等于正式质量评测。
- 仅支持 NVIDIA CUDA 训练。禁用 CPU/MPS/NPU 降级路径；冻结的 VAE、文本或特征编码器按训练合同设为 eval、冻结梯度并在无梯度上下文使用。
- 训练步内不把 GPU 张量转到主机；`.item()`等同步操作仅在记录间隔使用。注意力使用 SDPA/FlexAttention/FlashAttention；卷积 U-Net 使用
  channels-last。BF16、融合
  AdamW、`zero_grad(set_to_none=True)`及 checkpoint `use_reentrant=False`按活跃训练合同执行。
- EMA 使用向量化 foreach 更新。新增训练/缓存逻辑不引入静默 fallback、吞错异常、隐式 CPU 备选或缺字段默认值。错误配置和非法硬件状态应尽早失败。
- 不覆盖现存 run、权重或活动进程正在读取的源码。长任务先核对 PID、命令行、日志、输出和 GPU 使用；不得因显存空闲推断没有活动作业。
- 每个阶段确认稳定运行（进度推进、GPU 利用率与日志无异常）后，可以直接 sleep 到该阶段 ETA 再接着工作，不必短间隔反复巡检；唤醒后先复核状态与产物完整性，再推进下一阶段。

## 模型、解码与条件合同

- E-only 与 E→A3→P 是两条不同推理路径。当前 P 路径使用 P11、K1 推理均值、2B 调度和已采纳的 I09 参数；P00 仅按证据承担参考测速/消融角色。
- S10 接收仓库定义的 scaled latent；使用 `src.utils.decode_s10`，由函数内部除以 `.18215`。S10 权重带
  `post_quant_conv`，不得绕过封装或重复应用 PQC。
- P 的 2B 调度、条件 K1/K8、训练 Pool C 与推理 A3 的角色不得互换。具体张量形状、数据顺序、配置和来源以各组件页及机器 manifest 为准。
- 公共裁判、训练特征模型、最终 E/P 权重、A0/S10、源数据和生成 cache 是不同角色。不得用相似文件名、模型版本或目录前缀代替身份核验。

## 评测与研究记录

- 固定 `Test750 = Cross600 + Same150`；两组分列。对 C、DINO-S、CSD Top-1 各自先算 `All750 = 0.8×Cross600 + 0.2×Same150`，再用聚合后的指标计算一次非线性 BSS；禁止加权平均两个 split 的 BSS。固定任务、样本顺序、分割、解码和裁判版本不可静默变更。
- 报告同时写明数据域、任务数、模型/EMA、训练 seed、推理工作点、裁判、GPU、精度与 batch。Test750 是已使用的闭集评测，不是未触碰的泛化集；Holdout
  的画家重叠按现有协议说明。
- 保留负结果、失败机制和不确定性；不能把不同 seed、指标、decoder、任务或中间 checkpoint 拼成单一冠军。提交的论断必须能追溯至权威数据表与原始来源。
- 新缓存需进入 [资产重建合同](docs/training/ASSETS_AND_REBUILD.md)与机器可读
  manifest，记录必要输入、builder、顺序、键、shape、dtype、hash
  及验证等级。现行依赖迁出并有隔离构建验证后，才可退役大 cache。

## 资产保护与收束

- 保留白名单按现行资产角色和身份制定：最终 E/P 可用权重、训练闭包、必要唯一源数据、裁判、论文和研究知识。已淘汰 WEAVE checkpoint、optimizer/EMA 轨迹、raw
  latent、整图库和派生 cache
  经信息提炼与消费者排除后可按收束规范退役，无需为“唯一副本”冷存。
- 不按扩展名或 Vxx 前缀全盘删除。每次远端批次先确认真实主机、卷、项目根、任务/锁、链接目标和清单，再小批执行并记录实际回收；不得运行 `git clean -fdx`、共享 cache
  prune 或无界删除。
- 保护当前任务、活动服务、投稿冻结资产、原始数据、跨项目文件、共享模型缓存、用户凭据和无关改动。不得复制全仓或把退休资产搬到其他卷冒充回收。
- Git 只暂存本任务明确改动；提交前核对分支、`git status`与 diff，不修改他人未提交内容，不重写 Git 历史。
- 禁止使用 Git LFS；不得配置 LFS 跟踪、迁移文件或将项目资产转为 LFS 对象。数据集、大权重和缓存仍按资产边界管理，不进入 Git。

## 路径与验证

- 仓库根目录由 `paths.py` 确定；脚本使用相对路径或该入口，不写特定机器的绝对路径入库。数据集与大权重默认不进入 Git。
- 修改文档后运行 `pytest -q tests/test_markdown_links.py tests/test_no_absolute_paths.py
  tests/test_paths.py`。清理脚本或资产路径变化后再运行
  `tests/test_72_cleanup_smoke.py`、`tests/test_r4_assets.py`及对应 scratch/build smoke。
- 测试失败需保留真实 traceback，并修复当前改动引入的问题；已知历史债务单独定位，不能删断链目标或跳过测试来制造通过。
- 维护任务状态和已验证的回收/恢复结果写入
  [PROJECT_CLOSURE.md](docs/engineering/PROJECT_CLOSURE.md)。不要另建重复的权威配方、总账或并行项目主页。

## 配置与计算

- 必需训练字段使用类型化配置，并在解析阶段校验；训练入口通过 `python train.py --config <path.json>` 读取配置。新实现不扩建第二套 trainer
  或旧默认值分支。
- 训练循环把标量统计保留在设备端，只在日志间隔读取一次；禁止在 `forward()` 或每步更新中使用 `.item()`、`.cpu()`、`.tolist()`、`.numpy()`或打印
  Tensor。
- PyTorch 注意力只调用 SDPA、FlexAttention 或 FlashAttention，不另写手工 `einsum`/`matmul` 注意力。DiT 新块使用 64/128
  对齐的 head dim，并将 RoPE cache 预先生成在 GPU。
- 新增 DiT/ResNet 重复块时，在 block 或 loss 边界区域编译；AdaLN 调制与门控合并到直接热路径。不要为单次运行引入大型编译框架。
- 默认 BF16 autocast，不使用 GradScaler；master weights、timestep embedding、diffusion noise schedule 与 SNR
  权重维持 FP32。U-Net 卷积输入和权重统一 channels-last。
- 分布式训练采用 `fully_shard`、`DeviceMesh` 与 DTensor 的 FSDP2。激活检查点使用 `use_reentrant=False`；优化器优先 fused
  AdamW，梯度清零使用 `set_to_none=True`。

## 数据、缓存与路径

- 把源图、拟合/holdout 切分、评测任务、冻结裁判特征和派生 cache 分开登记；任何重建都保留样本顺序、split 身份、预处理版本、模型 revision 与必要 hash。
- 构建器写入显式目标目录，不默默读取历史 archive 或另一个版本的 cache。空目录 smoke 只验证列明样本和阶段，不宣称完整 cache 可重建。
- 每个现行 cache 记录真实 loader keys、shape、dtype、finite 检查、来源和 build command。重建等级只能依据实际验证结果；近似重建必须标出输入差异。
- 数据源有多个硬链接、junction 或符号链接时，先解析实际目标与共享关系。清理只作用于明确的项目资产，不跟随链接跨到原始数据或其他项目。
- 所有仓库文档链接使用相对路径。特定主机绝对路径只放在本地运行回执或机密/未跟踪配置，不写入公共源码和通用入口。

## 文档、证据与交接

- 根 README 和 AGENTS 只说明当前主线、稳定规则和入口。每类信息保留一个权威页；其他兼容页给出简短指针，不复制会漂移的配方。
- 当前模型数值写清实验臂、checkpoint/EMA、seed、任务集合、strength、decoder、referee
  与硬件。提交论文中的汇总指标前，按规范化逐任务数据重算并保存程序、输入身份和输出。
- 研究台账保留失败路线与未解决缺口；历史 `EXACT_RESUME`、warm-start、`LOAD_ONLY`、`BLOCKED` 只用于描述已有证据，不构成本次训练门槛。没有拿到的指标、原始提交字节或训练状态不补猜测值。
- 收尾文档只更新已核实的动作和实测空间账；逻辑删除字节、卷空闲空间与并发变化分开记录。一个任务的缓存回收不代表另一台机器或其他卷也已完成。
