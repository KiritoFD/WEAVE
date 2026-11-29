# 3060 Stage 1 环境交接

更新时间：2026-11-28。Stage 1 当前按用户要求停止；本文记录已验证的代码、Python 环境、权重和缓存，不启动实验。

## 工作树与保留文件

- 代码：`I:\Latent_Style\WEAVE`
- Python：`C:\Program Files\Python312\python.exe`，Python 3.12
- tmux：Chocolatey `psmux` 3.3.6，命令 `C:\ProgramData\chocolatey\bin\tmux.exe`
- 训练 cache：工作树内 `runs/v36_art_foundation/cache`，复用既有 I 盘副本；不再从 4090 搬运
- 训练终点：`runs/v36_art_foundation/checkpoints/v36_main_p1_final.pt`（184,663,194 B）、`v36_main_p2_final.pt`（184,663,002 B）
- E 起点：`runs/v37_editing/checkpoints/initial4500.pt`（203,023,723 B）
- Stage 1 输出：`runs/stage1_recipe/`

三个权重均已通过严格结构加载。Seen-Dev 300、Artist-OOD 1000、Movement-OOD 500 与 Core750 750 条数据均通过 CPU 装包。Stage 1 第一条 P1 Seen-Dev 基线已生成 300 张；评分中止，缓存输出、日志与来源签名保留。没有正式训练权重或质量结果。

## Python 依赖修复

使用原有系统 Python 环境，保留 CUDA PyTorch 与 NumPy 1.26.4；将不兼容 NumPy `<2.6` 的 CuPy 14 调整为 CuPy 13.6.0，并补齐原环境缺失的测试和图像质量评测包。

| 包 | 验证版本 |
|---|---:|
| torch / torchvision | 2.11.0+cu128 / 0.26.0+cu128 |
| numpy / cupy-cuda12x | 1.26.4 / 13.6.0 |
| regex | 2026.4.4 |
| pytest / pre-commit | 9.2.0 / 4.7.0 |
| pyiqa / facexlib | 0.1.15.post2 / 0.3.0 |

`python -m pip check` 无依赖冲突。CUDA 设备通过 `nvidia-smi` PCI ID `0x250110DE` 核验；CUDA 张量运算和 CuPy 运算都通过。模型与工作流核验通过：P1/P2/E4500 三个 checkpoint strict load、S10、SD-VAE encoder、ConvNeXt、VGG、Q32 proxy，以及 DINO/CSD/CLIP/LPIPS referee 的单样本调用。完整版本清单保存在 `runs/stage1_recipe/preparation/requirements_3060_verified.txt`，逐项检查记录保存在 `environment_verified.json`。检查只做单样本环境验收，没有启动实验队列。

远端 Stage 1 专项 CPU 测试：19 passed；Stage 1 资产和分割装包检查通过。Windows 终端通过 `PYTHONUTF8=1` 和 `PYTHONIOENCODING=utf-8` 使用 UTF-8。Administrator 账户可见其自身 user site-packages。执行入口 `exp/stage1_recipe/run_3060.ps1 -Mode Execute` 会检查现存 Stage 1 进程和同名 tmux session，再在当前管理员会话中创建可 attach 的 `weave-stage1` tmux；不会注册 Windows 计划任务。`Plan` 和 `Audit` 不启动实验。

## 停止状态与恢复约定

- 追加的 `WEAVE-Stage1-Recipe` 计划任务已注销。
- 临时 `_stage1_*` 启动脚本已清除；tmux 入口 smoke 脚本、环境验证脚本和结果作为 `preparation/` 记录保留。
- 没有 Stage 1 Python worker 存活；没有删除 cache、任何旧实验产物或最终 checkpoint。
- 本轮未执行恢复。用户要求停止；若未来另行授权，使用管理员账户与现有 tmux，在该 shell 设置 UTF-8、`TORCH_HOME=I:\Latent_Style\eval_cache\torch`、`WEAVE_EVAL_CACHE_ROOT=I:\Latent_Style\eval_cache`，然后从仓库根运行原配置。原队列的 STOP/deadline 语义会阻止未经审查的旧队列续跑；应先核对 `manifest.json`、`STOP` 和 worker 状态，再决定新输出目录或受控恢复。
- 已保存的旧 `S1_baseline_initial_P0_000_score.json` 表示执行中 worker 的状态，不是有效的完成标志；检查结果完整性时须确认 metrics 文件存在且输出签名匹配。


