# 当前复现资产清单

本文是 2026-12-04 `G:\WEAVE` 当前 Windows worktree 的只读文件审计。相对路径按仓库根解析；assets 路径不代表它们已被 Git 追踪或由新 clone 提供。权重哈希为文件级 SHA256。对权重内容没有在此执行 GPU 加载推理，路径存在和张量 key/shape 检查也不能替代运行验收。

## Manifest schema

当前资产审计定义 `cleave_workspace_assets_v1` schema；维护时保留可复核的 repo-relative path、职责、bytes、SHA256、状态和需要的 run/component。当前清单正文是该 schema 的可读 inventory，机器可读列含义如下：

| 字段 | 内容 |
|---|---|
| `schema` | 固定值 `cleave_workspace_assets_v1` |
| `audit_date` | ISO 日期；本审计为 `2026-12-04` |
| `repo_root` | 被检查的 repository root。复制到其他 machine 时重置，不硬编码为来源机路径 |
| `assets[]` | 路径清单 |
| `assets[].path` | repo-relative 路径，或 `WEAVE_ASSET_ROOT`、`WEAVE_EVAL_CACHE_ROOT` 下的外部相对路径 |
| `assets[].role` | 训练、推理、referee、数据或部署用途 |
| `assets[].status` | `present_verified`、`missing`、`external_required` 或 `not_needed_for_single_image` |
| `assets[].bytes` / `sha256` | 文件大小及 SHA256；缺失项为 null |
| `assets[].required_by` | 要运行的具体模型、训练入口或评价入口 |
| `assets[].notes` | schema、读取边界和数据 lineage 的必要限定 |

在工作区资产发生变化时，应从文件系统重新生成值。本页采用 Markdown 表便于审阅，没有把本地绝对路径伪装成可移植 JSON manifest。训练程序写入每 run `asset_manifest.json`、`recipe.json` 和 `config/effective.json` 时，实际记录格式分别由 [`src/train/parser.py`](../../src/train/parser.py) 与 [`src/train/train.py`](../../src/train/train.py) 决定；那份运行时记录是具体训练 run 的执行时 manifest。

## V35 Final 正式模型资产

| path | bytes | SHA256 | 内容/字段核对 | 状态 |
|---|---:|---|---|---|
| `runs/v32_nodino/ecore/ECore_NoDINO/ECore_NoDINO_final.pt` | 44,586,942 | `9e226f6f8d1fc82f5aaf4d0f74954447008355f58b50080171fc89f4283535dc` | `ema,raw_stats,priors,step,params,arch,nodino`; step 2800 | `present_verified` |
| `runs/v34_frontier/stage_c/C2_44m_q32/C2_44m_q32_final.pt` | 178,204,478 | `50bcbb4fbc3daf527a0349d2e68b604914c216fae3ac9746b2a49efb3c36ad4c` | `ema,cfg,step,train_min,peak_vram_gb,nodino`; step 3500; params 44,540,532 | `present_verified` |
| `deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt` | 42,682,134 | `ac0bf25007d28b2234aa6afcfeab3dd35242f5aef69f9ed49194a9a2ba83a58d` | S10 decoder body + checkpoint PQC | `present_verified` |
| `runs/a0/a0_encoder_only.pt` | 136,691,814 | `70715532435ad6c254d69c21090d08a22f33f63b242320da034bdadcbbff1eee` | frozen art-finetuned A0 encoder asset | `present_verified` |

S10 standalone metadata 报告 body 10,657,923 个参数，PQC 20 个参数，总 10,657,943。E+P+S10B 训练/生成/解码参数合计 66,329,743。A0 编码活跃参数 34,163,664；系统完整并集约 112,841,407。该并集不是一次请求的执行参数或显存数字。

## 训练 cache 和条件资产

| path | bytes | SHA256 | 只读 key/shape 核对 | 状态 |
|---|---:|---|---|---|
| `runs/v18/cache/ccf_pool_cache.pt` | 1,426,688,822 | `1da54ebb4f084818487aebe894430808aba74766c7fb16943ed3aa0f1ad1fdd2` | `train.z [4400,4,64,64]`, `sid [4400]`, `c_64 [4400,4,64,64]`, `y_64 [4400,1,64,64]`; `holdout [300,...]` | `present_verified` |
| `runs/v28_unified/pools/pool_V22_clean.pt` | 491,649,830 | `d572da4987763ffba68b1afcc6fb373f67e4348829ac5131b559158a2213f591` | E targets `src,tid,same,hiC,hiS`, 7500 rows | `present_verified` |
| `runs/v28_unified/pools/pool_C.pt` | 463,970,065 | `c6bd799201c55eb6f14ef0b567a59a9ef7480dd1ce5171fbbe481d5fc5e783b1` | `real_idx,tid,z_real,z_syn,q_32,y_64,...`, 1200 rows | `present_verified` |
| `runs/v19/cache/v19_foundation.pt` | 23,754,782 | `4eb2e981d7ead0d5129535cff5f4def4dca2c37b1dcabc9f3269f3011fd6711a` | V19 latent/style foundation | `present_verified` |
| `runs/v32_nodino/cache/cnx_stiefel_cache.pt` | 1,101,876,204 | `6ff639b1a8f584fc58c765b4470ebbfa2c30a910eee4e93d502246c7cfb652da` | 4400 train Q32 `[4400,32,16,16]`, 300 holdout, 750 `test750`, `W_stiefel_cnx` | `present_verified` |
| `runs/v32_nodino/cache/k8_cnx417_bank.pt` | 5,552,862 | `481851e86278161bc7b77de2c514646e0d9f0ca0f5184412072783de710ff43a` | `norm_417_all`, `sub_raw417`, `sub_scene`, `core_idx_per_style`, K=8 | `present_verified` |
| `runs/v32_nodino/cache/ecore_raw_stats_cnx417.pt` | 9,703 | `345efe5da633e3996077b0f9caea6998c2a94a4030635d4a637d59955d5cc293` | `raw_stats` | `present_verified` |
| `runs/v35_final/cache/v35_tiny_tensors.pt` | 51,117 | `0562a9ec95d89d13b05157e7e9783eff65a6b97b9c79b77fd05f0341e58bf755` | `W_stiefel_cnx`, `luma_proj` | `present_verified` |
| `runs/v34_frontier/cache/v34_analytic_priors.pt` | 3,208 | `ae88d1423af9643dcaf779a46c848c2cecb6260f86021d776a79590667af0571` | A3 prior tensor file | `present_verified` |
| `runs/v18/cache/test750_struct_cache.pt` | 172,033,574 | `533cddc93fafcddb8783f962e9f702b3345316a5cc0c57b8e6e2a2d69e898dea` | fixed task source structure cache | `present_verified` |
| `runs/v9_local_4070/cache/n2c_z.pt` | 147,524,687 | `aef988aa2d4ce7d41d01738765037d4e29205d0a074a38c07bbc5dc4ae3b2ce9` | legacy normalized-noise latent evaluation cache | `present_verified` |
| `runs/v20/cache/core_knn_bank.pt` | — | — | KNN core source bank used to regenerate CNX bank on cache miss | `missing` |
| `runs/v34_frontier/cache/v34_style_instances.pt` | — | — | optional continuous instance bank used only by those instance/ablation paths | `missing` |

**Missing core KNN interpretation:** R5 scratch `src.train.core.assets.load_r5_cnx_training_assets` reads the training split from Stiefel cache plus `k8_cnx417_bank.pt` or E raw stats. `src.train.parser.validate_assets` checks these present files and does not request `core_knn_bank.pt`. The non-R5 trainer asks `build_or_load_cnx_assets`; it returns the three existing CNX assets directly when all are present. If any of those outputs must be rebuilt, `build_cnx_assets.py` reaches for `core_knn_bank.pt`. Its absence currently blocks rebuild from upstream cache, but not the extant-cache training load path. No CPU replacement for its historical `core_idx_per_style` is defined.

The missing V20 core bank means some archaeology and original bank regeneration steps remain unavailable. It does not revoke the 417-D K8 index already saved inside the current V32 bank. V18/V19 assets do not contain the exact V20 `core_idx_per_style` source bank.

## Test data, referee and preprocessing assets

| path | bytes | SHA256 | role | state |
|---|---:|---|---|---|
| `eval_protocol/tasks_750.json` | 547,742 | `8b578c2bc421f954fba2d76c64ed763d1a91c01522c29181d88f1231b83bbb12` | 750 frozen task records | `present_verified` |
| `eval_protocol/references_v1.json` | 65,146 | `e1666131c4e8b51fa62419e48b18ee057ccf19fbeee8805ed529f3220dbedff6` | 150 frozen references, 30/style | `present_verified` |
| `eval_protocol/cache/references_v1_features.pt` | 244,917 | `2cbbd306b4b59ba5922a85b6336a83ab1d82baaab6e5274d4007e2751394e5bc` | frozen DINO/CLIP reference features/prototypes | `present_verified` |
| `runs/v6_r2/cache/tasks750_source_features.pt` | 482,857,209 | `e5f14575030a7dc352d121afcb10613cdce82f49a1a93b4c48677aa022f634c6` | source RGB, DINO and CSD feature cache | `present_verified` |
| `data/test/` | 150 files | — | 150 task source artworks | `present_verified` |
| `datasets/distinct5_512/train/` | 5,000 files | — | training RGB assets | `present_verified` |
| `datasets/wikiart_new_512/` | 10,545 files | — | normalized WikiArt image collection | `present_verified` |
| `pseudo_gt_24h/csd_proto.pt` (`WEAVE_ASSET_ROOT`) | 24,761 | `915cf398d57daf8f26d6f8b5bf050e620e51bafe829d6672a364d68569e80a93` | frozen five-style CSD prototype vectors | `present_verified` |
| `eval_cache/hf/hub/models--tomg-group-umd--CSD-ViT-L/snapshots/5bc26a6fb0487f3f00a2a7313135103a005b1b67/pytorch_model.bin` (`WEAVE_EVAL_CACHE_ROOT`) | 2,438,228,893 | hash not recalculated in this audit | official CSD ViT-L referee | `present_verified` |
| `eval_cache/hf/hub/models--facebook--dinov2-small/snapshots/ed25f3a31f01632728cabb09d1542f84ab7b0056/model.safetensors` | 88,249,960 | not recalculated | DINOv2-small referee | `present_verified` |
| `eval_cache/hf/hub/models--openai--clip-vit-base-patch32/snapshots/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/pytorch_model.bin` | 605,247,071 | not recalculated | CLIP ViT-B/32 referee | `present_verified` |
| `eval_cache/torch/hub/checkpoints/convnext_tiny-983f1562.pth` | 114,419,221 | `983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d` | frozen ConvNeXt feature trunk | `present_verified` |
| `eval_cache/torch/hub/checkpoints/vgg16-397923af.pth` | 553,433,881 | `397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0` | frozen VGG feature trunk | `present_verified` |

Referee loaders resolve models under `WEAVE_EVAL_CACHE_ROOT/hf` and PyTorch weights under `WEAVE_EVAL_CACHE_ROOT/torch`; defaults are the repository parent's `eval_cache/`. `src/utils/features.py` requests CLIP with `local_files_only=True`, but DINO's historical loader can call `from_pretrained` from the cache and the evaluator dependency set still must be installed. AlexNet LPIPS comes from the `lpips` package and its package checkpoint/cache should be verified before offline measurement. A path present on this worktree is not proof that every HF/PyTorch blob is present on a new machine.

## Accepted deployment bundle

[`runs/deploy_3060/package/release_manifest.json`](../../runs/deploy_3060/package/release_manifest.json) has `acceptance_status=accepted`, source revision `5512681e9f83ca243e3bd6f646197a7dee6bc706`, deployment revision `cb7d2e019bf8a5ccb8253218cb57ab93231b7f51`, config `compile_ps`, frozen manifest SHA `952e8b46c95d535c6fad311728c00ccfad8a5c97726aea20eab88b53891dfe48`, bundle manifest SHA `297a4428238b1c8fb297b581c738cf2634308a7641963592679c352e77c8d845`, and acceptance SHA `ced3e2608b95572097d6b36cc0c8098ae9761eb23a056513a01df0a2035ae40a`.

The package has these assets: `pcore.pt`, `ecore.pt`, `a0_encoder.pt`, `s10b_decoder.pt`, `k8_bank.pt`, `a3_priors.pt`, `convnext_tiny.pth`, and `tiny_tensors.pt`. Its bundle contains eight weights and its freeze tree contains 172 Python files. `python -m deploy.verify runs/deploy_3060/package` successfully checked all 211 release entries against `SHA256SUMS` during this audit. The deploy bundle suffices for single-image inference. It intentionally does not include the original training pool, source image datasets or referee suite required for re-running Test750 or training.

## Training-run manifest and exact fields

The standard entry is `python train.py --config <json>`. Before a non-R6 scratch training request the CLI checks the model/asset contract, constructs a `source_manifest.json`, hashes configured asset paths and writes `recipe.json`, `asset_manifest.json`, `config/input.json`, and `config/effective.json` under the run directory. A normal request gets a canonical config SHA. R6 zero-copy does not produce this same provenance guarantee and writes an explicit integrity-exception string.

An evaluation/training run should keep these fields:

```json
{
  "schema": "cleave_run_assets_v1",
  "run_name": "<unique run name>",
  "config_sha256": "<resolved JSON digest>",
  "source_files": ["<relative source path>"],
  "assets": {
    "<logical name>": {
      "path": "<repo-relative or resolved external path>",
      "bytes": 0,
      "sha256": "<file SHA256>"
    }
  },
  "task_file_sha256": "<tasks_750.json SHA256>",
  "checkpoint_sha256": "<model SHA256>",
  "decoder_sha256": "<S10 SHA256>",
  "evaluation": {
    "protocol": "test750",
    "n_total": 750,
    "n_cross": 600,
    "n_same": 150,
    "same_bypass": false,
    "eval_seed": 20261185
  }
}
```

The object above specifies useful evidence fields; the runtime writer emits its current parser-defined representation, so external consumers must not assume it already has exactly this wrapper schema. Release `release_manifest.json` and `evidence/acceptance.json` use their own versioned schemas.

## Current blocking gaps

- `runs/v20/cache/core_knn_bank.pt` is absent. Existing training reads current K8/CNX cache without it, but regenerating those cache outputs needs the missing upstream bank.
- `runs/v34_frontier/cache/v34_style_instances.pt` is absent. Closed-set V35 K8 production path does not need it; continuous instance-style research/evaluation paths do.
- The R6.1 dense `P111` checkpoint tree and source checkout `/root/Workspace/WEAVE_r61_b128_e96_20261202_101929` are not present on this Windows worktree. The configured full-curve evaluator also lists absolute Linux referee roots. Historical summary JSONs do not replace the raw checkpoints or those frozen paths.
- The old system handoff `docs/performance-final/03_SYSTEM_AND_REPRODUCTION.md` records several pool/cache assets as absent based on its earlier local snapshot. Current presence is as listed above. Preserve that source report as a dated historical audit; use this file for the present CPU inventory.
- A Git clone alone does not provide all large caches, model weights or test/referee dependencies. The accepted deployment bundle is the available self-contained route for a single inference request, not for full research regeneration or training.
