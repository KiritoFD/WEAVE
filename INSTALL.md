# WEAVE 安装说明

本页说明运行当前 HELIOS 工作流所需的软件环境。模型权重、训练 cache、源数据和裁判权重不由 `pip install` 或 Git clone
自动提供；逐项资产以[机器清单](docs/reproduction/ASSET_MANIFEST.md)为准。

## 运行环境

- NVIDIA GPU、可用 NVIDIA 驱动及与其匹配的 CUDA PyTorch wheel。
- Python 与依赖范围见 [`requirements.txt`](requirements.txt)。不要在活动的 4090/3060
  训练或服务环境里升级依赖；使用独立环境或对应机器已冻结的项目 release。
- PyTorch 与 torchvision 需要相互兼容。CUDA wheel 版本按目标驱动和机器环境选取，不从旧报告的单次版本记录推断通用版本。

新建独立环境后，在仓库根目录安装并核对：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
```

选择 NVIDIA 官方提供、与显卡驱动匹配的 PyTorch/torchvision wheel；如果 `requirements.txt` 将来显式约束该组合，以维护中的依赖文件和 lock
记录为准。

## 运行检查

```powershell
python train.py --help
python train.py --config <E00-or-P11-config.json> --check
```

训练入口为 `python train.py --config <JSON>`；`--check`只验证配置、当前代码和可见资产合同，不进行训练，也不证明历史训练状态已恢复。E00/P11 的精确
warm-start 或 resume 配置、命令和验收等级由[唯一训练配方](docs/training/V35_PRODUCTION.md)记录。正式训练去掉 `--check`
前，先确认任务、输出目录、配置、checkpoint、cache 和 GPU 状态。

推理、cache 构建、完整 Test750
与裁判下载见[复现入口](REPRODUCE.md)、[资产重建合同](docs/training/ASSETS_AND_REBUILD.md)和[评测协议](docs/reproduction/EVALUATION.md)。
