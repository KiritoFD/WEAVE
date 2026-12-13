# HELIOS 评价复现

**Status:** fixed evaluation contract for the adopted E00/P11 system. Adopted paper readouts are in the frozen [`icme2027/ADOPTED_CKPT_AND_RECIPE.md`](../../icme2027/ADOPTED_CKPT_AND_RECIPE.md); this page owns protocol and runnable evaluation boundaries. Strictly distinguish generating model outputs from measuring saved outputs.

## Current HELIOS single-image inference

The current CLI uses [`deploy/helios/weights.json`](../../deploy/helios/weights.json). It supports E-only strengths `0.30, 0.40, 0.50, 0.75, 0.90, 1.00` and P11 strengths `0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.10, 1.25`, matching the frozen measured grid. These are discrete supported points; no interpolation or quality claim is made between them. E-only loads E assets and does not instantiate P. P uses the corresponding frozen `lambda_e/tau0/CFG/gamma/rescale` schedule, K1 mean, two branches and six-step DPM-2M.

From the package/repository root, after configuring `WEAVE_ROOT`, `WEAVE_ASSET_ROOT` (the root containing the adopted private P11), and `WEAVE_EVAL_CACHE_ROOT` (for pinned public model downloads):

```powershell
python -m deploy.helios.infer --mode e --strength 0.30 --input data/test/Early_Renaissance/Early_Renaissance__andrea-mantegna_adoration-of-the-magi-central-panel-from-the-altarpiece.jpg --output work/e_only.png --target 1 --seed 20261185
python -m deploy.helios.infer --mode p --strength 1.25 --input data/test/Early_Renaissance/Early_Renaissance__andrea-mantegna_adoration-of-the-magi-central-panel-from-the-altarpiece.jpg --output work/p11_s125.png --target 1 --seed 20261185
```

The commands use adopted E00/P11/A0/S10B identities, write an adjacent JSON receipt with weight and image hashes, and apply S10 scaling/PQC once. Single-image smoke does not replace full Test750 scoring. Historically recorded GPU single-image evidence covers E-only λ=1.00 and P11 `s=.90`; any new point is a path smoke, not a new quality evaluation.

## Historical accepted 3060 deployment release

冻结发布包在 `runs/deploy_3060/package/`，manifest 的 `acceptance_status=accepted`，设备为 RTX 3060 12GB WSL2、`compile_ps`。它包含早期 V35 E/C2 模型，不包含采纳的 E00/P11；因此它仍证明自己的部署版本通过了发布门控，但不是当前最终权重验收或训练来源。包内有8个推理模型/条件资产、冻结源码、环境/配置、完整任务结果和 SHA 清单；不含训练原始数据、教师池或完整裁判资产，不能用于从零复训。

解包并按 [`deploy/README.md`](../../deploy/README.md) 安装兼容环境后：

```bash
python -m deploy.verify
python -m deploy.infer --input input.png --output output.png --target 1 --mode p --strength .72 --seed 42
python -m deploy.infer --input input.png --output output.png --target 1 --mode e --strength .75 --seed 42
```

目标标签顺序：Early Renaissance=0、Impressionism=1、Minimalism=2、Rococo=3、Ukiyo-e=4。P的默认强度为`.72`，E为`.75`。单图命令只验证选中请求的实际调用，不替代完整750任务质量验收；每个新CLI进程都重新初始化，常驻服务可以复用同一pipeline和编译组件。

固定闭集合同以 `eval_protocol/tasks_750.json` 为750任务顺序，包含Cross600与Same150，不旁路Same。source/target、epsilon、预处理、solver、实际P调用数、S10解码、裁判资产与权重都要固定。历史统一评测epsilon seed为`20261185`；3060发布包部署parity使用按任务ID hash生成的seed42，两个身份不可互换。

## 1. 固定闭集合同

[`eval_protocol/tasks_750.json`](../../eval_protocol/tasks_750.json) 固定 750 个任务及其顺序，含 Cross600/Same150。任务文件 SHA256 是 `8b578c2bc421f954fba2d76c64ed763d1a91c01522c29181d88f1231b83bbb12`。参考集合 [`references_v1.json`](../../eval_protocol/references_v1.json) 固定 5 派各 30 张 reference 图。测试任务源图在 `data/test/`。不要基于目录顺序重新采样或在 benchmark 中手工跳过 Same150。

完整比较需要固定权重、task file、task 顺序、source/target、随机 epsilon、preprocess、solver、P 调用次数、S10 decoder、referee 权重和配置。历史 test750 的 shared epsilon seed 为 `20261185`。3060 accepted release 的部署 parity 使用任务 ID hash epsilon seed 42。二者是两个明确的 reproducibility identity。

对 C、DINO-S、CSD Top-1 各自先计算 `All750 = 0.8×Cross600 + 0.2×Same150`，再由这三个聚合值计算一次非线性 BSS；禁止对 Cross600/Same150 的 BSS 分数做加权平均。

## 历史 3060 release

此处的 RGB→RGB 单图示例只适用于历史 [`runs/deploy_3060/package/`](../../runs/deploy_3060/package/release_manifest.json)，manifest 的 `acceptance_status` 是 `accepted`，bundle/checksum 已只读校验。该包使用早期 E/C2 权重，不是当前 HELIOS 推理入口；安装 CUDA/PyTorch 版本需遵循包内 [`deploy/README.md`](../../deploy/README.md)。

执行以下命令可核对 bundle 文件完整性并对单张图片做已选中发布路径的功能性调用：

```bash
python -m deploy.verify
python -m deploy.infer --input input.png --output output.png --target 1 --mode p --strength .72 --seed 42
```

目标标签顺序为 Early Renaissance=0、Impressionism=1、Minimalism=2、Rococo=3、Ukiyo-e=4。高内容 E-only 路径为：

```bash
python -m deploy.infer --input input.png --output output.png --target 1 --mode e --strength .75 --seed 42
```

这两个单图命令产生输出并报告该请求的实际模型调用数，不能替代 750 任务统计。单图 CLI 每个新进程都重新初始化；常驻服务可在同一 pipeline 实例上复用编译缓存。

## 3. 保存输出后的离线测量

本地 `src.infer` runner 产生可由独立评价器读取的 `raw/<arm>/`。它与测量模块分开，后者不重新生成模型输出。CLI schema 和参数可由 `src/eval/measure.py` 读取：

```powershell
python -m src.eval.measure --raw runs/<run>/raw/<arm> --out runs/<run>/measured/<arm> --device cuda
```

`--pairs raw_a::out_a raw_b::out_b` 可在单个进程共享一次 FeatureStack 初始化；`--no-png` 禁止额外导出 PNG，默认从 raw 载荷计算。`--limit N` 适合只读抽样调试，不是完整 750 评价。`measure` 需要目标图像、参考 manifest、source feature cache、reference feature cache、CSD prototype 和 DINO/CSD/CLIP/LPIPS referee 权重；路径见[资产清单](ASSET_MANIFEST.md)。

对于独立源图 Holdout，应使用 Holdout 自己的 spec/runner，不能将 `tasks_750.json` 或 reference features 移植过去。跨方法比较可复用已测 raw `eval.json`，前提是逐任务 task ID 和源目标合同一致。

## 4. Published adopted results and historical release gate

The adopted E00/P11 paper endpoints and their measured quality/strength trade-offs are in `icme2027/ADOPTED_CKPT_AND_RECIPE.md`; they are not the older deployment bundle's acceptance test. The release's `evidence/acceptance.json` is valid only for its frozen early V35 E/C2 `compile_ps` package: E λ=.75 and E→P s=.72 each ran 750 tasks and passed the stated five non-inferiority checks against the package's optimized baseline. It must not be cited as a quality gate for P11. The report is [3060 deployment result](../system/optimization/3060_DEPLOYMENT_RESULT.md), and its raw/eval hashes remain under the frozen release `evidence/`.

To generate a complete deployment test for a new frozen package, the deployment code exposes:

```bash
python -m deploy.optimize --stage full --candidate deploy/configs/compile_ps.json
```

This command operates on the frozen source tree, bundle and target device recorded by that deployment path. It requires a GPU, pinned environment, fixed inputs and referee assets. A new adopted E00/P11 package needs its own frozen source contract and full 750-task gate; old package acceptance does not transfer. No new full 750 run is implied by this protocol page.

## 5. R6 checkpoint curve 的前置门

R6.1 curve evaluator 强制约束 evaluator SHA、tasks JSON SHA、源模块 SHA、每个 checkpoint 和已复用 eval SHA。它拒绝 lazy CUDA 重建缺失 cache。先用纯计划输出确认输入合同：

```powershell
python -m src.train.evaluate_checkpoints --config configs/training/r6_1_checkpoint_curve.json --plan-only
```

若有冻结原 checkout 和 checkpoint，可用：

```powershell
python -m src.train.evaluate_checkpoints --config configs/training/r6_1_checkpoint_curve.json --source-root G:\path\to\frozen\checkout --check-inputs
```

当前本机 snapshot 不含密集 P checkpoint，且配置列出的部分 cache 与 Linux referee 路径不可用。因此第二条命令按源码设计会报缺失项；这是只读资产核验，不应用另一条 seed 的同编号模型去补洞。此配置的正式评测是 GPU 工作，本次没有执行。
