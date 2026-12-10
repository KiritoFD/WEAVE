# CLEAVE 环境与入口

更新：2026-12-08。项目从源码目录运行，当前训练入口为 `python train.py --config <JSON>`，活跃实现位于 `src/`；旧15-epoch、batch8与根 `config.json` 配方见[历史安装说明](docs/archive/historical/setup/INSTALL_LEGACY.md)，不作为当前 E/P 复训规格。

## 环境选择

使用 NVIDIA CUDA 环境。`requirements.txt` 当前要求 Python依赖包括 `torch>=2.3`、`torchvision>=0.18`；Torch与torchvision须选择同一兼容版本及适合驱动的CUDA wheel，安装命令见[依赖文件](requirements.txt)。旧说明的Torch2.1.2 pin已移至历史页。

远端运行使用各自冻结环境和release中的源码，不在正在训练或提供推理服务的环境执行升级。4090现有消融使用 `/opt/conda/envs/cu121/bin/python`；3060本轮评测使用 `C:\Program Files\Python312\python.exe`、Torch2.11.0+cu128。两者是本次运行环境记录，不能据此声称干净clone在任意版本上均已验证。

新建独立环境后，从仓库根安装依赖：

```bash
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
```

运行所需的checkpoint、teacher/latent/结构缓存、原图、裁判权重另行提供。`pip install`不准备它们，Git checkout也不包含全部生成资产；先核[资产清单](docs/reproduction/ASSET_MANIFEST.md)和[复现合同](docs/reproduction/README.md)。

## 检查与执行

```bash
python train.py --config configs/training/ablation/small_batch_e_4090.json --check
```

`--check`校验typed JSON、训练配方和资产合同，成功不等于训练或GPU质量验收；该例是本轮E小batch合同，应在完整资产可用的独立release中执行。正式执行去掉 `--check`，每卡串行并保存完整运行manifest、online/EMA与恢复状态；具体预算、配对随机数与三seed边界见[消融训练合同](docs/ablation/training_contract.md)。

推理和完整Test750按[评测合同](docs/reproduction/EVALUATION.md)执行，S10解码的缩放与PQC恰好各应用一次。已测硬件/精度/batch、生产采用与研究候选见[工程首页](docs/engineering/README.md)及[3060部署结果](docs/system/optimization/3060_DEPLOYMENT_RESULT.md)。

## 当前维护位置

[项目文档首页](docs/README.md)集中连接模型、方法、理论、工程、复现和论文；[消融进度](docs/ablation/progress.md)记录双卡真实状态，[项目收束记录](docs/engineering/PROJECT_CLOSURE.md)记录本轮入口整理与实际清理。历史[REPRODUCE](REPRODUCE.md)保留旧论文口径，当前规格以 `docs/reproduction/` 为准。
