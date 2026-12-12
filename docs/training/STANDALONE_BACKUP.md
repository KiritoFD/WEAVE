# WEAVE V35 独立备份包

本包用于将已验收的 V35 五风格训练/推理快照和所选四个 R5 恢复点移到用户控制的网盘或冷备。它**不是**“从任意原图重新训练”的全源复现包：payload 绑定的是 2026-12-09 已验收 V35 文件闭包和当日代码内容，历史 V20 `core_knn_bank.pt`、部分祖先 teacher/index manifest、完整 FID/ArtFID 计算依赖仍缺。不得把包内快照文件替换成当前 Git HEAD 文件后仍声称哈希闭包相同。

## 包内组成

根目录有：

| 路径 | 用途 |
|---|---|
| `payload/` | 原样复制本地已验收 `backups/training_v35_20261209/payload`，包括 7,113 文件/5,801,832,416 B：V35 源码快照、配置、requirements、5,000 张 distinct5 训练图、150 张 Test750 测试源图、V18/V28/V32 训练 cache/pools、A0/E/P/S10、VGG16/ConvNeXt、本地任务与部分评测特征。构建器会把已存在的 CSD/DINO/CLIP referee snapshot 和 `pseudo_gt_24h/csd_proto.pt` 安装到同一 `payload/eval_cache`/`payload/pseudo_gt_24h` 布局。 |
| `retest_r5/` | 原样复制 `backups/retest_r5_20261209`，包括 E00/E01/P00/P04 四份完整恢复状态及原 manifest/receipts，4,387,755,651 B。R5 是旁置恢复选择，不替代 V35 Production。 |
| `manifests/source_*/manifest.json` | 原始来源 manifest；备份来源含绝对源路径，保留原件并供审计。 |
| `manifests/package_files.jsonl` | 包根下每个文件的相对路径、字节数和 SHA-256，不含自身。 |
| `DOWNLOAD_EXTERNAL_ASSETS.ps1` | 在 `eval_cache/hf/hub` 下载三类固定版评测器；按仓库 pinned revision 下载 DINO、CLIP、CSD。OpenAI `clip` Python 包另按 CSD upstream commit 安装。 |
| `README_STANDALONE.md` | 本说明的封装副本、恢复命令、外部依赖及限制。 |

预计包内基础资产约 **10.19 GB**，加 CSD/DINO/CLIP referee snapshot、CSD prototype、LPIPS 权重和 Git source archive 后约 **13–17 GB**；压缩后的精确字节以生成的 `.zip` 和总 manifest 为准。请把 `.zip` 与同目录的 `.zip.sha256` 一起上传网盘。若平台会对大文件二次封装，下载后先核 SHA-256。

## 自举步骤

1. 解压至一个新的空目录，运行 `python verify_package.py <解压目录>`。只有 manifest 所列文件全部存在、大小及 SHA-256 全部通过，才视为包完整。
2. 在 CUDA 兼容环境安装 `payload/requirements.txt` 对应依赖；先安装与服务器驱动匹配的 PyTorch/torchvision CUDA wheel，再执行 requirements。包内 requirements 含范围版本而非锁定快照，故只能保证依赖清单可见；跨年份环境仍需记录实际 `pip freeze` 和 GPU/驱动版本。
3. 可从包根运行：

   ```powershell
   $env:WEAVE_ROOT = (Resolve-Path .\payload).Path
   $env:WEAVE_ASSET_ROOT = $env:WEAVE_ROOT
   $env:WEAVE_EVAL_CACHE_ROOT = Join-Path $env:WEAVE_ROOT 'eval_cache'
   python .\payload\train.py --config .\payload\configs\training\e_core_v35.json --check
   python .\payload\train.py --config .\payload\configs\training\p_core_v35.json --check
   ```

   `--check` 只验证 JSON/资产/调用合同，不启动训练，不证明历史逐步复现或质量验收。P 示例的物理 micro 在历史 C2 运行中未知，配置中 `micro:null` 由 runtime tiering 处理。真正训练须先为新 run 指定唯一 `run_name/output_dir`，不要覆盖本包内冻结资产。
4. 完整 Test750 使用包内冻结的 source feature 和 reference feature cache，并需要包内 CSD referee/prototypes、DINO、CLIP 和 LPIPS；执行 `DOWNLOAD_EXTERNAL_ASSETS.ps1 -CacheRoot .\payload\eval_cache\hf\hub` 只在包内 referee 缺失时补下载。脚本不会伪造缺失的论文参考图或指标。

## 外部依赖与已知缺口

| 依赖 | 状态 | 获取方式/边界 |
|---|---|---|
| ConvNeXt-Tiny、VGG16 | 已在 payload 中，manifest/SHA 验证 | 可公开下载重建，地址和预期 SHA 起始码见 `payload/docs/training/ASSETS_AND_REBUILD.md`。 |
| CSD-ViT-L | 构建器从当前本机缓存纳入，缺失时可下载 | Hugging Face `tomg-group-umd/CSD-ViT-L`，revision `5bc26a6fb0487f3f00a2a7313135103a005b1b67`，模型约2.44 GB；脚本固定版本。 |
| DINOv2-small | 构建器从当前本机缓存纳入，缺失时可下载 | Hugging Face `facebook/dinov2-small`，revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`；脚本固定版本。 |
| CLIP ViT-B/32 | 构建器从当前本机缓存纳入，缺失时可下载 | Hugging Face `openai/clip-vit-base-patch32`，revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`；脚本固定版本。 |
| CSD 五风格原型 | 构建器从当前 `G:\pseudo_gt_24h\csd_proto.pt` 纳入 | CSD 模型权重和五风格 prototype 是两个独立资产；缺 prototype 不能完成 CSD target-class scoring。 |
| LPIPS AlexNet 权重 | 随 `lpips` pip 包提供，环境隔离时需验证包内 `weights/v0.1/alex.pth` | 公开包 `lpips==0.1.4`；可联网装包或把该小权重作为经过哈希的依赖扩展。 |
| 参考画 | payload 原始路径包含 110/150 张目标参考 JPEG；评测使用的 150 条 DINO/CLIP reference features 已完整缓存 | 当前 WikiArt manifest 可找到其余 40 条的来源身份，其中 29 条有完全相同 SHA，11 条是重编码 drift，不能冒充原始字节。缓存评分仍可运行；若要重建 reference features 或展示原图，需补齐原始 150 张并按 manifest SHA 校验。 |
| 原始 5,000 张训练图 | 已在 payload 中 | 仅 V35 的 `distinct5_512/train`；不是完整 10,545 张 WikiArt 重建集合。 |
| 训练 ancestors | 部分已有 cache/pools | 当前更新可用，但不能从这 5,000 张图和本 Git alone 重新构建所有祖先；原 A0/teacher/核心索引链条并非全由包内源代码与公开下载链接重现。 |

`payload` 是在当前 HEAD `49f741ad1258afd887d60089f10026a570ec68ed` 前制作的已验证备份快照，其 manifest 未记录一个可证明该 payload 完整对应的 Git commit；33 个当前跟踪文件已与 payload 版本不同。为避免代码/权重/配方混装，此包始终保留原 payload 字节，并在 `manifests/SOURCE_VERSION_NOT_BOUND.md` 明示这一点。当前 HEAD source 另以 Git archive 单独收录，供阅读/移植，**不用于替换 payload 运行**。4090 已验证环境为 Python 3.10.18、PyTorch 2.5.1+cu121、torchvision 0.20.1+cu121、transformers 4.36.2、diffusers 0.32.2、accelerate 0.20.0、numpy 2.2.6、scipy 1.15.3、Pillow 12.3.0、safetensors 0.8.0、scikit-learn 1.7.2、lpips 0.1.4；OpenAI `clip` 包来自 `https://github.com/openai/CLIP.git` commit `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`，LPIPS Alex 权重 SHA 为 `df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0`。

## 构建与重新校验

项目内构建器：`python scripts/build_standalone_backup.py --output-dir backups/standalone_20261211`。它只从已验收本地 payload、四份已验收 R5 recovery 文件、当前 HEAD Git archive 与文档快照组包；下载器只取固定公开模型版本，不复制当前 4090 活动目录。脚本输出包 manifest、SHA sidecar、zip 和验证日志。构建后必须重新解包到临时目录，运行 verifier 全量校验。

本包不含任何 4090 新域输出包、ShanShui 原始集、CSD-only 专属 raw，也不含未验收的归档快照。需要这类资产时必须在新清单中单列来源、权限、字节、hash 与协议身份；不能仅凭名称把它们拼进包内。
