# 已验收部署路径

冻结发布目录位于 `runs/deploy_3060/package/`，发布 manifest 中状态为 `accepted`，设备为 RTX 3060 12GB WSL2，配置 `compile_ps`。它内含 8 个模型/条件资产、冻结源码、环境、配置、验收文件、逐任务结果和 SHA256 清单。单图推理不需要重新下载模型。

安装依赖和新环境要求见 [`deploy/README.md`](../../deploy/README.md)。解包后，在发布目录执行：

```bash
python -m deploy.verify
python -m deploy.infer --input input.png --output output.png --target 1 --mode p --strength .72
```

五个闭集目标标签为 Early Renaissance `0`、Impressionism `1`、Minimalism `2`、Rococo `3`、Ukiyo-e `4`。高内容编辑路径用 `--mode e`，默认 λ=.75；重绘路径 `--mode p`，默认 s=.72。保持 pipeline 实例常驻可复用编译组件。

生产验证使用 Cross600 主表，Same150 分列。E/P 固定工作点的全部 750 任务均通过与 S3 的 paired non-inferiority 门。速度、CI、完整来源和历史 legacy contract 边界见[3060 部署结果](../system/optimization/3060_DEPLOYMENT_RESULT.md)及其内嵌 manifest。

该部署包能复现推理，不包含复训用原始数据集、教师池、referee 全套资产。完整复训需求见[资产清单](../exp/BEST_RECIPES.md)。
