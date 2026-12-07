# 山水风格迁移图像对比

从推理服务的 36 张预置照片中选出 10 张。先查看 CLEAVE 在水墨、浅绛和青绿下的输出，挑选画派特征鲜明且保留山体轮廓、江流或树木位置的样例，最终展示水墨 4 张、浅绛 3 张、青绿 3 张。每行使用同一份 512×512 原图。StyTr²、AesPA-Net 和 StyleGallery 共用同行参考图，CLEAVE 使用目标画派标签。

[前五张](../presentation/figures/shanshui_comparison_1.png) · [后五张](../presentation/figures/shanshui_comparison_2.png) · [输入与输出清单](data/shanshui_showcase10_manifest.json)

CLEAVE 由推理服务同一推理引擎出图，使用山水 V3、S10B、`s=1.00`、6 步积分和 seed 42。三个 baseline 在 RTX 3060 使用各自的推理入口。StyTr² 和 AesPA-Net 沿用论文的公开权重，StyleGallery 沿用 LCM 设置。 [Baseline 运行代码](../../src/shanshui_styles/compare_baselines.py) · [排图代码](../../src/research_assets/render_shanshui_panel.py)
