# 训练权重的正式 Test750 评测

入口复用 `src.eval.ablation.runner.generate_arm`、正式 raw RGB→A0 预处理、同序 `tasks_750.json`、固定 `EVAL_SEED`、S10 PNG writer 与进程隔离裁判；不是历史缓存 latent 评测。

E 每份权重固定评五臂：纯 E、无 A3 的 λ=.50/.75/.90/1，及 E→A3→固定 production P 的 s=1。P 每份权重替换 P，固定 production E，评 s=.60/.85/1/1.25/1.5。P 路径均使用 matched K8、完整四分支 CFG 与固定 production schedule；6 个名义步含 midpoint 首步，共 7 次批量 P 调用、28 个条件分支评估。

`online` 与 `fixed_994` 是独立 checkpoint 条目，分别保存完整结果，不以各臂最佳权重替换同类型比较。当前入口只接受与 production 参数键和形状一致的 B 组 E/P 权重；C2/C3 非 tensor 路由属性或新拓扑须另外接通正式 loader 后评测。

## 请求 JSON

所有字段必填，未知字段和缺字段直接报错；相对路径相对于仓库根，建议两卡使用相同相对路径与逐字一致的请求 JSON。

```json
{
  "schema_version": 1,
  "component": "E",
  "production_bundle": "runs/deploy_bundle_v35",
  "production_manifest_sha256": "<生产 manifest.json 的 SHA256>",
  "production_assets": {
    "ecore.pt": "<SHA256>",
    "pcore.pt": "<SHA256>",
    "a0_encoder.pt": "<SHA256>",
    "s10b_decoder.pt": "<SHA256>",
    "k8_bank.pt": "<SHA256>",
    "a3_priors.pt": "<SHA256>",
    "tiny_tensors.pt": "<SHA256>",
    "convnext_tiny.pth": "<SHA256>"
  },
  "output_dir": "runs/ablation_trained_e_test750",
  "checkpoints": [
    {
      "name": "B1_full_seed42_online",
      "path": "<训练输出路径>/online.pt",
      "sha256": "<权重文件 SHA256>",
      "weight_type": "online",
      "step": 2800,
      "seed": 42,
      "training_request": "<实际用于训练的 JSON 路径>",
      "training_request_sha256": "<实际训练 JSON 的 SHA256>"
    },
    {
      "name": "B1_full_seed42_fixed994",
      "path": "<同一训练输出路径>/fixed_994.pt",
      "sha256": "<权重文件 SHA256>",
      "weight_type": "fixed_994",
      "step": 2800,
      "seed": 42,
      "training_request": "<相同实际训练 JSON 路径>",
      "training_request_sha256": "<相同实际训练 JSON 的 SHA256>"
    }
  ],
  "batch_size": 8,
  "referee_batch": 16,
  "compile_mode": "reduce-overhead",
  "referee_csd_fp16": false,
  "referee_files": {
    "runs/v6_r2/cache/tasks750_source_features.pt": "<SHA256>",
    "eval_protocol/cache/references_v1_features.pt": "<SHA256>"
  }
}
```

`production_assets` 可从 `hash_bundle(bundle)["assets"]` 取得；每个 checkpoint SHA256、metadata `weight_type/step/recipe.seed/paired_rng`、实际训练 JSON 的 seed/updates/paired_rng 及模型参数键和形状都会在 CPU 预检中交叉核对。P 请求使用 `component="P"`、`step=3500` 及实际 P 训练 JSON。

`referee_files` 至少锁定示例中的两个缓存；部署时还应列出实际使用的 CSD prototype、CSD/DINO/CLIP/LPIPS/AlexNet 权重和预处理配置文件，使用真实文件路径与 SHA256。程序核验声明的每个文件；不自动发现未声明的裁判权重，也不将未声明资产算作已锁定。`referee_csd_fp16` 显式设置评分子进程的 `WEAVE_CSD_FP16`，跨卡共用请求时保持该协议字段一致。

## 执行

```text
python -m src.eval.ablation.trained.runner --config requests/trained_e.json --validate-only
python -m src.eval.ablation.trained.runner --config requests/trained_e.json --device cuda:0 --generate-only
python -m src.eval.ablation.trained.runner --config requests/trained_e.json --device cuda:0 --score-only
```

省略模式选项时，每份 checkpoint 串行生成五臂，释放 Pipeline 与 CUDA allocator 后，再用独立进程评分。`--generate-only` 和 `--score-only` 可在两张卡分别执行；迁移时保留完整输出目录、相同请求、训练权重/训练 JSON，以及请求中的固定资产。入口不负责 SSH、tmux 或同卡任务调度，由外层队列保证每卡串行。

每份 checkpoint 使用 `bundles/<name>/` 的独立文件副本，只替换 E 或 P；原生产 bundle 不写入。派生 manifest 保留生产创建时间，加入训练权重身份并重新计算替换资产及总字节，因此相同请求可在另一根目录重建字节一致的 manifest。复跑会核验已有 bundle；部分拷贝只复用哈希一致的完整资产，不删除或覆盖不匹配文件。

## 产物与断点

- `run_manifest.json`：请求、权重、训练 JSON、production 全资产、裁判声明文件、任务/参考清单、源图及相关源码哈希；推理与训练种子分开记录。
- `png/<arm>/images/*.png` 与 `meta.json`：完整 750 张无损 S10 图，逐批同序 task ID、逐图像素 SHA256、权重和请求合同。
- `measured/<arm>/eval.json`、`summary_arm.json` 与 `score_receipt.json`：750/600/150 行数、同序任务、source/target 标签及文件哈希校验；硬件和评分组耗时单独记录。
- `receipts/<checkpoint>_generation.json`：生成硬件、batch/compile 设置及本次补跑耗时；该耗时不冒称原始完整运行成本。
- `trained_summary.json`：每份 checkpoint 各五臂的明文指标汇总，`partial` 与 `measured` 分开。统计比较、三 seed 汇总及 Pareto 登记由报告收集阶段完成。

已完成 PNG 在复跑时全部逐像素重验，完整评测还核验 task 顺序和标签；缺评分 receipt 的已有 `eval.json` 会重新评分，避免把中断遗留结果直接验收。`--score-only` 要求五臂完整 PNG，裁判的 `--no-png` 仅禁止再写一份图，不删除已有图。

CPU 验证命令为 `python -m src.eval.ablation.trained.cpu_verify`，记录在 `cpu_validation.json`；合成 fixture 的成功不等于 CUDA smoke、真实生成或正式指标验收。
