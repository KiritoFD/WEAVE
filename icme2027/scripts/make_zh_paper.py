"""Build icme2027/paper_zh.tex: polished 6-page Chinese two-column counterpart of paper.tex.
Tables are spliced directly from paper.tex so numbers never drift."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
en = (ROOT / "paper.tex").read_text(encoding="utf8")
main_tab = re.search(r"\\begin\{tabular\}.*?\\end\{tabular\}", en, flags=re.S).group(0)
abl_block = re.search(r"\\begin\{minipage\}\{\\columnwidth\}.*?\\end\{minipage\}", en, flags=re.S).group(0)

TR = {
    "Identity source": "原图直通",
    "Target exemplar": "目标范例",
    r"\textbf{Ref.}": r"\textbf{参考图}",
    "Yes": "是",
    "No": "否",
    r"\textbf{Params}": r"\textbf{参数量}",
    r"\textbf{Method}": r"\textbf{方法}",
    r"\textbf{ms/img}$\downarrow$": r"\textbf{ms/图}$\downarrow$",
    r"\textbf{(a) Core Specialization}": r"\textbf{(a) 混合双核专用化}",
    r"\textbf{(b) Draft Initialization (Fixed P, $s=1.00$)}": r"\textbf{(b) 草稿初始化（固定 P，$s=1.00$）}",
    r"\textbf{(c) Stiefel Conditioning ($Q_{32}^{\mathrm{cnx}}$)}": r"\textbf{(c) Stiefel 条件过滤（$Q_{32}^{\mathrm{cnx}}$）}",
    r"\textbf{(d) Decoder Pruning ($3.43\times$ decode; Same Latents)}": r"\textbf{(d) 解码器剪枝（解码 $3.43\times$；同潜变量）}",
    r"\textbf{Model (Params)}": r"\textbf{模型（参数）}",
    r"\textbf{Max C}": r"\textbf{安全 C}",
    r"\textbf{Initialization}": r"\textbf{初始化起点}",
    r"\textbf{Condition}": r"\textbf{条件表示}",
    r"\textbf{Decoder (Params)}": r"\textbf{解码器（参数）}",
    "Smaller P (22.29M)": "较小 P (22.29M)",
    "Shared flow (58.04M)": "共享单流 (58.04M)",
    r"\textbf{Hybrid E+P (55.67M)}": r"\textbf{混合 E+P (55.67M)}",
    "Source latent start": "源潜变量起点",
    "Source chroma start": "源色度起点",
    "E draft, no A3": "E 草稿，无 A3",
    r"\textbf{E draft + analytic A3}": r"\textbf{E 草稿 + 解析 A3}",
    "Target draft / wrong P": "目标草稿 / 错误 P",
    "Wrong draft / target P": "错误草稿 / 目标 P",
    "PCA-32 (Raw CNX-S3)": "PCA-32 (原始 CNX-S3)",
    "Whiten-32 (seed 1)": "Whiten-32 (种子 1)",
    "Whiten-32 (seed 2)": "Whiten-32 (种子 2)",
    r"\textbf{Stiefel $Q_{32}$ (seed 1)}": r"\textbf{Stiefel $Q_{32}$ (种子 1)}",
    r"\textbf{Stiefel $Q_{32}$ (seed 2)}": r"\textbf{Stiefel $Q_{32}$ (种子 2)}",
    "Full SD-VAE (49.49M)": "完整 SD-VAE (49.49M)",
    "WikiArt SD-VAE (49.49M)": "WikiArt 微调 VAE (49.49M)",
    r"\textbf{Pruned \methoddec{} (10.66M)}": r"\textbf{剪枝 \methoddec{} (10.66M)}",
}
for k, v in TR.items():
    if k in ("Yes", "No"):
        main_tab = re.sub(rf"(?<=&\s){k}(?=\s*&)", v, main_tab)
    else:
        main_tab = main_tab.replace(k, v)
        abl_block = abl_block.replace(k, v)

header = en[:en.index(r"\begin{abstract}")]
header = header.replace(
    r"\documentclass[10pt,doubleanonymous]{ieeeconf}",
    r"\documentclass[10pt,doubleanonymous]{ieeeconf}" + "\n" + r"\usepackage[UTF8,fontset=windows,linespread=1.10]{ctex}",
)
header = re.sub(r"\\title\{.*?\}\n", lambda _: "\\title{\\method：面向实时全区间风格迁移的\\\\混合生成双核架构}\n", header)
header = header.replace(r"{proposition}{Proposition}", r"{proposition}{命题}")
header = header.replace(
    r"\crefname{equation}{}{}",
    r"\crefname{equation}{}{}" + "\n"
    + r"\crefname{figure}{图}{图}\Crefname{figure}{图}{图}"
    + r"\crefname{table}{表}{表}\Crefname{table}{表}{表}"
    + r"\crefname{section}{§}{§}\Crefname{section}{§}{§}"
    + r"\crefname{proposition}{命题}{命题}"
    + "\n" + r"\renewcommand{\figurename}{图}\renewcommand{\tablename}{表}",
)

doc = header + r"""\begin{abstract}
交互式艺术编辑需要可复用的风格表征，以及从保结构风格化到深度绘画重绘的可控过渡。现有前馈方法与迭代生成编辑器往往各自局限于这一内容--风格权衡的局部区间。本文提出 \textbf{\method}（\textbf{H}ybrid \textbf{E}fficiency--Performance \textbf{L}atent \textbf{I}nference with \textbf{O}rthogonalized \textbf{S}tatistics），一种面向流派条件艺术风格化的非对称混合双核流架构，利用离线编译的流派统计实现免测试期参考图的跨区间推理。带门控高分辨率跳连的 1-NFE 能效核（\methodecore{}）负责保轮廓编辑，并为移除高分辨率源跳连的 6 步性能核（\methodpcore{}）提供初始化草稿以执行深度绘画重绘；跨低、中、高频段的选择性信息过滤通过解析校准（A3）对齐目标矩、以 Stiefel 极分解商中和条件协方差，并借助剪枝解码器减少自然照片高频纹理恢复。在单张 RTX~3060 的 WikiArt All750 基准上，\method{} 耗时仅 \textbf{$160.4$--$253.3$\,ms}（PyTorch FP16 B4），匹配内容（$C=.50$）下超越更大规模的 $58.04$M 统一流 \textbf{$+22.79$\,pp} Top-1，取得峰值 BSS \textbf{$0.6734$}，并在对齐 $C=.6304$ 时在目标流派特异性上领先 StyleGallery \textbf{$+18.43$\,pp}（$79.63\%$ 对 $61.20\%$），同时将 P-Core 条件评估次数减半（$28\to 14$）。性能增益源于将保源编辑与绘画重绘专门化分工，而非单纯扩大共享生成器；相同的内容--风格权衡亦在源图不相交的 R5-WikiArt 划分上复现。
\end{abstract}

\begin{figure*}[b]\centering
\includegraphics[width=0.98\textwidth]{figures/fig1_cleave_pareto.pdf}
\caption{\textbf{WikiArt All750 全区间质量--速度前沿（$512\times512$）。}竖直虚线将内容--风格平面划分为深度重绘（$C<.52$）、均衡中段（$[.52,.78]$）与高内容保持（$C>.78$）三区间。采用免参考图推理，RTX~3060 上独立 E（$160.4$\,ms PyTorch B4）与 2 分支引导 E$\to$A3$\to$P（$253.3$\,ms B4；$14$ 次 P 评估）覆盖全工作域：\textbf{(a)} DINO-C 对 DINO-S；\textbf{(b)} DINO-C 对目标流派特异性 CSD Top-1（对齐 $C=0.6304$ 达 $79.63\%$，领先 StyleGallery $+18.43$\,pp）；\textbf{(c)} BSS 对吞吐率（对数轴；流派条件 \method{} 对参考图条件基线）。}
\label{fig:page1}\end{figure*}

\section{引言}
\begin{figure*}[t]\centering
\includegraphics[width=0.87\textwidth]{figures/fig3_prism_architecture.pdf}
\caption{\textbf{\method{} 全区间混合双核架构。}非对称 \methodecore{}（1-NFE）与 \methodpcore{}（名义 6 步）经零参数 A3 校准分工覆盖各编辑区间，并由中频 Stiefel 输入过滤与高频剪枝 \methoddec{} 解码协同支撑。}
\label{fig:arch}\end{figure*}
在摄影风格化与交互式艺术滤镜等应用中，用户往往希望获得某一艺术流派的可识别特征，而非某一张特定参考画作的外观；跨代表性画作离线聚合风格统计可提供可复用的条件控制，免去每次编辑重选参考图的负担。现有方法仍将内容--风格平面割裂为互不兼容的孤岛（\cref{fig:page1}）。快速前馈方法~\cite{deng2022stytr2,hong2023aespa,park2020cut,liu2024samam,galor2026hist2style} 耗时 $0.2$--$3.0$\,s，却停留在\emph{高内容弱风格区间}（$C>.84$ 时 CUT/Hist2Style 的 Top-1 低于 $29\%$）或止步于\emph{均衡中段}（StyTr$^2$ 仅 $50.53\%$）；相反，参考图条件扩散编辑器~\cite{chung2024style,gao2024styleshot,he2026stylegallery,seedream2025,qwenimage21turbo} 虽能触及中段（StyleGallery $61.20\%$）或\emph{深度重绘极值端}（StyleID/StyleShot 在 $C\approx .39$--.43 达 $78.27\%$--$93.56\%$），却需耗时 $5$--$30.4$\,s 迭代注意力。如何在不引入迭代扩散开销的前提下跨大幅变化的编辑强度保持目标流派控制，仍是有待解决的问题，这也引出了从保结构编辑到深度绘画重绘的交互式静态图像风格化需求。

为何不能直接放大单一快速流模型以覆盖全区间？受控扩容实验揭示了\textbf{缩放悖论}：将自配对单一流由 $3.16$M 扩至 $34.19$M，All750 无条件生成 Top-1 虽从 $36.67\%$ 升至 $49.33\%$，跨风格编辑却陷入停滞（$19.87\%\to19.47\%$，源风格锁定率反从 $58.4\%$ 恶化至 $71.2\%$）。即便扩至 $58.04$M，单一流在 $C=.50$ 仅得 $61.06\%$ Top-1（且安全内容上限卡死于 $C=.556$），而 $55.67$M 混合双核流高达 $83.85\%$ 并上探至 $C=.924$。同理，剪除 $78.5\%$ 解码器参数反而在同潜变量上最高提升 $11.07$\,pp。单一管线无法统筹全区间，根源在于不同区间对空间频段存在结构冲突：高内容保持依赖高频 $64^2$ 源轮廓，而深度重绘会被高分辨率源跳连、中频条件 Gram 协方差及自然图像高频解码先验所污染。

\textbf{不同编辑区间理应配备不同的生成核心，并跨空间频段协同过滤。}为此本文提出 \textbf{\method}（\cref{fig:arch}；生成+解码 $\genDecParams$，常驻总计 $\fullResidentParams$，推理零参考图、零 DINO）：
\begin{enumerate}
\item \textbf{全区间混合生成双核（\methodecore{} 与 \methodpcore{}）：}带门控 $64^2$ 高频跳连的 1-NFE \textbf{能效核（\methodecore{}，$11.13$M）}统筹高内容及快中段编辑（$\lambda\le 0.90$）；面向深度重绘，\methodecore{} 经零参数解析校准（\textbf{A3}）为剥离 $64^2/32^2$ 源跳连的 6 步\textbf{性能核（\methodpcore{}，$44.54$M）}播种，在固定 P 权重下较源色度起点提升 $+42.40$\,pp。
\item \textbf{跨频域选择性过滤（Stiefel 条件与剪枝 \methoddec{}）：}在中频 $16\times16$ 瓶颈处，Stiefel 极分解商将中心化 Gram 协方差钳制为单位阵（5 类探针 $91.33\%\to20.67\%$）并保留空间布局，配合离线流派库；输出端 $10.66$M 剪枝解码器（\textbf{\methoddec{}}）压制自然高频纹理恢复（Haar-HH 降 $1.78$--$2.03\times$），解码提速 $3.43\times$。
\item \textbf{交互式全区间前沿：}在消费级 RTX~3060 上，\method{} 在 \textbf{$160.4$--$253.3$\,ms}（PyTorch B4；B1 为 $169.8$--$290.5$\,ms）内横扫 WikiArt All750 $C\in[0.30,0.92]$——在 E-Core+A3 初始化后将 P-Core 条件评估减半（$28\to 14$）——跨区间取得最佳 LPIPS、最佳 BSS（$0.6734$）、对齐 $C=.6304$ 领先 StyleGallery $+18.43$\,pp 目标特异性与最高 DINO-S（$0.6326$），并在中国山水画上重训后保持有效（\cref{fig:shanshui}）。
\end{enumerate}

\section{相关工作}
\begin{figure*}[t]\centering
\includegraphics[width=0.83\textwidth]{figures/fig5_qualitative.pdf}
\caption{\textbf{WikiArt 视觉对比。}源图与目标风格范例，以及匹配的洛可可$\to$印象派、早期文艺复兴$\to$浮世绘输出。}
\label{fig:qualitative}\end{figure*}
\textbf{风格--内容分离。}以 Gram 优化~\cite{gatys2016image,simonyan2014vgg}、AdaIN~\cite{huang2017arbitrary} 与 WCT~\cite{li2017universal} 为代表的经典统计方法匹配全局特征矩；ArtFlow~\cite{an2021artflow} 则利用可逆流避免连续编辑下的内容漂移。单次前馈与变换器方法——包括 CUT~\cite{park2020cut}、Hist2Style~\cite{galor2026hist2style}、SaMam~\cite{liu2024samam}、StyTr$^2$~\cite{deng2022stytr2} 与 AesPA-Net~\cite{hong2023aespa}——在更强结构约束下单步融合内容与风格；相反，StyleID~\cite{chung2024style}、StyleShot~\cite{gao2024styleshot}、StyleGallery~\cite{he2026stylegallery}、Seedream~4.5~\cite{seedream2025} 与 Qwen-Img-2.1T~\cite{qwenimage21turbo} 等扩散编辑器在数秒内迭代注入参考注意力以换取更高绘画自由度。如何在较低计算开销下连续覆盖不同程度的内容--风格权衡仍属开放问题。

\textbf{离线风格知识。}艺术风格既可在每次编辑时由参考图像提供，也可预先编译为可复用表征以跨多次编辑分摊风格获取成本。近期工作沿这一离线范式展开：ArtBank~\cite{zhang2024artbank} 构建可复用隐式提示库，LSAST~\cite{zhang2024lsast} 提出面向扩散的步态与层感知提示，SaMST~\cite{liu2024samst} 学习可插拔多风格嵌入。沿袭这一思路，\method{} 聚合流派级统计特征并将目标风格条件与源依赖空间信息分离，从而无需在线挑选范例即可实现高效风格化。

\textbf{潜空间传输与解码。}在轨迹起点处，流匹配~\cite{lipman2022flow,liu2022rectified} 与潜空间桥~\cite{chadebec2025lbm,kim2024latentsb} 实现快速确定性传输，而类 SDEdit~\cite{meng2021sdedit} 的带噪源潜变量初始化则直接决定几何保真与源邻域吸引的权衡；在轨迹终点处，既有 VAE 压缩~\cite{sadat2024litevae,lin2023favae,molchanov2019importance} 主要优化重建保真或延迟，解码器容量如何抑制风格化潜变量上的自然照片高频恢复仍待深入考察。

\section{方法}
给定由冻结 SD-VAE~\cite{rombach2022high} 编码器 $\mathcal{E}$ 映射为 $z_s=\mathcal{E}(x_s)\in\R^{4\times64\times64}$ 的源图 $x_s\in[0,1]^{3\times512\times512}$ 及目标画派 $y_t\in\{1,\dots,5\}$，\method{} 通过非对称混合双核调度覆盖全部编辑区间（\cref{fig:arch}）：
\begin{equation*}
\hat{x} = \mathcal{D}_{\text{S10B}}\!\left(\mathbb{I}_{\text{fast}}\cdot z_{\mathrm{E}}(\lambda) + (1-\mathbb{I}_{\text{fast}})\cdot \mathcal{T}_{\mathrm{P}}\big(\mathrm{A}_3(z_{\mathrm{E}}), y_t, s\big)\right),
\end{equation*}
其中 $\mathbb{I}_{\text{fast}}=1$ 时由独立 \methodecore{} 直出高内容及快中段编辑，$\mathbb{I}_{\text{fast}}=0$ 时路由至 \methodecore{}$\to$A3$\to$\methodpcore{} 执行中段至深度重绘。全链路跨频段抑制源风格泄漏：低频矩校准（A3 与离线风格库）、$16\times16$ 中频 Stiefel Gram 中和（$Q_{32}^{\mathrm{cnx}}$）及高频轮廓门控（$C_{64}$）耦合自然先验剪枝解码（$\mathcal{D}_{\text{S10B}}$）。

\subsection{非对称混合生成双核（全区间传输）}
\textbf{歧义条件下的后验集中。}在自配对流~\cite{lipman2022flow} 上执行 SDEdit~\cite{meng2021sdedit} 时，采样由 $z_{\tau_0}=(1-\tau_0)\epsilon+\tau_0z_s$（$z_s\sim\Prob_{y_s}$）出发并在目标条件 $y_t\ne y_s$ 下积分。以有效混合分布 $\tilde{\Prob}_{y_t}=(1-\eta)\Prob_{y_t}+\eta\Prob_{\mathrm{amb}}$ 刻画不完美条件（$\eta\in(0,1)$，$\Prob_{\mathrm{amb}}$ 在 $z_s$ 邻域具正测度；此为歧义示意而非标签丢弃恒等式），其后验均值为
\begin{equation}\hat z_{\tau_0}(y_t)=\frac{\int z\exp\!\Big(-\frac{\norm{z_{\tau_0}-\tau_0z}_2^2}{2(1-\tau_0)^2}\Big)d\tilde{\Prob}_{y_t}(z)}{\int\exp\!\Big(-\frac{\norm{z_{\tau_0}-\tau_0z}_2^2}{2(1-\tau_0)^2}\Big)d\tilde{\Prob}_{y_t}(z)}.\label{eq:posterior-lock}\end{equation}
当 $\tau_0\to1$ 时高斯似然急剧集中于 $z_s$ 邻域；若目标支撑集分离，其似然按 $\tau_0^2/(1-\tau_0)^2$ 缩放的平方距离呈指数衰减，微弱类源质量即可主导后验。为此须先由 E 将起点推向目标分布再交由 P 精修（\cref{tab:ablation} 已验证）。

\textbf{1) 独立高内容 \methodecore{}（$\ecoreParams$，1-NFE）。}面向保结构编辑（$\lambda\in[0,1.0]$，默认高内容 $\lambda\le0.75$），\methodecore{} 单步前向直出、无需调用 \methodpcore{}。记 $\operatorname{Align}_C$ 为目标类潜色度对齐，$g(\lambda)=\operatorname{clip}(1-0.8\lambda,0,1)$ 为随强度递增逐步释放源亮度与高频轮廓 $C_{64}$ 的输入门控：
\begin{equation}\begin{aligned}z_0&=z_s+0.35\lambda\big(\operatorname{Align}_C(z_s,y_t)-z_s\big),\\ z_{\mathrm{E}}&=z_0+\lambda\Delta_{\theta_{\mathrm{E}}}\!\left([z_0,gP_Yz_s,gC_{64},0.12\lambda\epsilon],Q_{32}^{\mathrm{cnx}},y_t,\lambda\right).\end{aligned}\label{eq:ecore}\end{equation}
训练包含 $80\%$ 跨画派配对（端点与插值强度）及 $20\%$ 同画派恒等配对。令 $z^*$ 为预训练 \methodpcore{} 教师在插值强度上离线生成的配对目标，E 的目标结合潜回归、像素损失与渐进投影判别器：
\begin{equation}\begin{aligned}\mathcal{L}_{\mathrm{lat}}&=\mathbb{E}\!\left[w_{\mathrm{L1}}(\lambda)\operatorname{SmoothL1}_{.06}(z_{\mathrm{E}},z^*)\right]+0.20\mathcal{L}_{\mathrm{Haar}}^{\mathrm{LH,HL,HH}},\\ \mathcal{L}_{\mathrm{E}}&=\mathcal{L}_{\mathrm{lat}}+0.38\mathcal{L}_{\mathrm{pix}}+w_{\mathrm{adv}}(t)\mathcal{L}_{\mathrm{adv}}.\end{aligned}\label{eq:e-loss}\end{equation}
潜回归权重随 $\lambda$ 递增而衰减以避免模糊；残差确保 $\lambda=0$ 时 $z_{\mathrm{E}}=z_s$，配合源图直通实现精确像素恒等。

\begin{table*}[t]
\centering\footnotesize\renewcommand{\arraystretch}{0.88}\setlength{\tabcolsep}{4.6pt}
\caption{\textbf{$512\times512$ 下 All750 WikiArt 主对比。}“参考图”表示测试期参考画作条件，\method{} 则采用离线画派分布聚合；所有方法均在相同冻结源--目标配对与统一输出空间指标下评测。HELIOS 参数量含冻结 VAE 编码器与 ConvNeXt-S3。非锚点最佳/次佳分别以粗体/下划线标出（并列共享名次）。$^*$RTX~3060 PyTorch FP16 B4 单图时间（E / E$\to$P 2B / E$\to$P 4B：$160.4 / 253.3 / 334.5$\,ms；B1：$169.8 / 290.5 / 375.4$\,ms），外部方法采用各自报告设置。StyleShot 有效输出 745 张，Seedream 为 720 张。}
\label{tab:main}
""" + main_tab + r"""
\end{table*}

\textbf{2) 频段解耦解析校准（A3，$0$ 参数）。}路由至 \methodpcore{} 时，\textbf{A3} 跨频段对齐 $z_{\mathrm{E}}$ 与目标类矩。记亮度轴 $\hat w_Y$，$P_Y=\hat w_Y\hat w_Y^\top$，$P_C=I_4-P_Y$，$G_{4.5}$ 为 $19\times19$ 高斯核：
\begin{equation}\begin{aligned}L_{\mathrm{low}}&=G_{4.5}*(P_Yz_{\mathrm{E}}),\quad L_{\mathrm{high}}=P_Yz_{\mathrm{E}}-L_{\mathrm{low}},\\ z_{\mathrm{A3}}&=L_{\mathrm{high}}+\hat w_Y\mathcal{M}_Y(\hat w_Y^\top L_{\mathrm{low}};y_t)+P_C\mathcal{M}_C(P_Cz_{\mathrm{E}};y_t).\end{aligned}\label{eq:a3}\end{equation}
$\mathcal{M}_Y,\mathcal{M}_C$ 校准低频亮度与色度统计矩，而高频结构亮度 $L_{\mathrm{high}}$ 原封透传给 \methodpcore{}。

\textbf{3) 深度重绘 \methodpcore{}（$\pcoreParams$，名义 6 步 / 14--28 次 P 评估）。}\methodpcore{} 采用目标画作噪声到数据流匹配及高 $\tau$ 稀疏端点监督。推理时围绕校准草稿 $z_{\mathrm{A3}}$ 在校准调度时刻 $\tau_0=f_\tau(s)\in(0,1)$（如 $s=1.00$ 时 $\tau_0=0.585$，见补充材料）按 $z_{\tau_0}=(1-\tau_0)\epsilon+\tau_0 z_{\mathrm{A3}}$ 初始化并积分至 $\tau=1$。网络剥离全部 $64^2/32^2$ 源跳连，完整四分支 CFG 仅在 $16\times16$ 瓶颈层注入 $(Y_{16},\gamma Q_{32}^{\mathrm{cnx}})$：
\begin{equation}v_{\mathrm{CFG}}=v_{00}+w_c(v_{0c}-v_{00})+w_s(v_{sc}-v_{0c})+w_{sp}(v_{s0}-v_{00}).\label{eq:pcore-cfg}\end{equation}
在 \methodecore{}+A3 初始化轨迹后，可释放 P-Core 的显式内容分支（$l_{\mathrm{scale}}=0$），此时 $v_{sc}=v_{s0}$ 且 $v_{0c}=v_{00}$，\cref{eq:pcore-cfg} 严格简化为两分支风格引导：
\begin{equation}v_{\mathrm{2B}}=v_{00}+(w_s+w_{sp})(v_{s0}-v_{00}).\label{eq:pcore-2b}\end{equation}
该 2B 模式保留全部 $44.54$M 参数、6 步中点 DPM-2M 求解器、E-Core 的 $Q_{32}$ 提取及训练期过滤，同时将单条件 P 评估减半（$28\to14$；含 E 共 $29\to15$）。最终均衡配置（P11）以 $0.65$ 内容丢弃率训练 \methodpcore{} 并于 $s=.90$ 配合 $I_{09}$ 调度（$\tau_0{=}0.67,\lambda{=}0.90,w_{\mathrm{mul}}{=}1.20$）；深度重绘（$s=1.35$）保留 P00 K1+4B。

\subsection{中高频输入滤波器：Stiefel 极分解商与风格库}
\textbf{高频亮度轮廓（$C_{64},Y_{16}$）。}取 ITU-R BT.601 灰度亮度 $Y(x)$ 下采样至 $64\times64$，记局部残差 $\Delta_kY=Y_{64}-\mathcal{A}_k(Y_{64})$（$k\in\{5,13\}$），局部对比度归一化定义为
\begin{equation}\mathrm{LCN}_k(Y_{64})=\tfrac13\mathrm{clip}\!\left(\frac{\Delta_kY}{\sqrt{\max(\mathcal{A}_k(\Delta_kY^2),\delta_0)}+\varepsilon_k},-3,3\right),\label{eq:lcn}\end{equation}
（$\delta_0=10^{-8}$），与第 95 百分位 Sobel 及 RMS Laplacian 堆叠为供 \methodecore{} 的 $C_{64}(x)\in[-1,1]^{4\times64\times64}$，并池化为 $16\times16$ $\mathrm{LCN}_3(Y_{16})$ 供 \methodpcore{} 使用。

\textbf{中频 Stiefel 极分解商（$Q_{32}^{\mathrm{cnx}}$）。}截断 ImageNet 预训练 ConvNeXt-Tiny~\cite{liu2022convnext} 至 Stage~3（$\cnxParams$，步长 16 处 $D=384$），在 $256\times256$ 灰度 $[Y,Y,Y]$ 上提取空间特征 $P_{\mathrm{cnx}}\in\R^{384\times256}$（零 DINOv2 开销）。投影至训练拟合基 $W_{32}^{\mathrm{cnx}}\in\R^{384\times32}$ 并空间中心化得 $Z=(W_{32}^{\mathrm{cnx}})^\top P_{\mathrm{cnx}}(I_N-\tfrac1N\mathbf1\mathbf1^\top)\in\R^{32\times N}$（$N=256$）。标准 PCA 或对角白化保留非对角相关，线性 5 类 Gram 探针仍达 $95.0\%\text{--}95.67\%$：

\begin{proposition}[Stiefel 极分解投影与二阶 Gram 中和]
设中心化矩阵 $Z\in\R^{32\times N}$（$N=256\ge32$）行满秩，紧 SVD $Z=U\Sigma V^\top$（$U\in O(32),\Sigma\succ0,V^\top V=I_{32}$），则
\begin{equation}Q_{32}^{\mathrm{cnx}}(x)=\sqrt N\,UV^\top=(ZZ^\top/N)^{-1/2}Z\label{eq:stiefel-q}\end{equation}
是满足零空间均值（$Q_{32}^{\mathrm{cnx}}\mathbf1=\mathbf0$）与单位 Gram 协方差（$\frac1N Q_{32}^{\mathrm{cnx}}(Q_{32}^{\mathrm{cnx}})^\top=I_{32}$）且距 $Z$ 最近的唯一矩阵。
\end{proposition}

重排为 $32\times16\times16$ 后，推理采用 10 步 Newton--Schulz 迭代（650 样本上相对 FP32 SVD 的 RMSE 仅 $5.12\times10^{-5}$），将 5 类 Gram 探针由 $91.33\%$ 压至近随机（$20\%$）的 $20.67\%$，同时保留 $76.33\%$ 空间布局准确率。离线 $417$ 维流派级风格库（27 维 Oklab 统计、6 维 Haar 子带对数能量、384 维 RGB ConvNeXt-S3 均值）预编译每画派 8 个子流派原型。训练期间以实例统计（$75\%$）与 8 个子原型（$25\%$）让模型接触流派内变化；推理时 K1 条件取该 8 个已编译原型的等权均值 $u_{y_t}=\frac{1}{8}\sum_{k=1}^8 u_{y_t,k}$，为不同源图提供固定的目标风格条件，从而避免测试期选图与路由波动。

\subsection{高频输出滤波器：解码器并非中性渲染器}
完整 SD-VAE 合成滤波器（$49.49$M）会在风格化潜变量上恢复自然照片高频：在 4 个相同潜变量工作点上其 Haar-HH 能量达 \methoddec{} 的 $1.78\text{--}2.03\times$（$s=1.00$ Top-1 仅 $64.00\%$ 对 $75.07\%$，\cref{tab:ablation}）。Taylor 通道剪枝~\cite{molchanov2019importance} 裁去 $78.5\%$ 参数得到 \textbf{\methoddec{}}（$\decParams$，宽度 $[64,128,192,256]$），以 L1+LPIPS 恢复重建并避免冗余高频，在同一点亦击败 WikiArt 全微调 SD-VAE（$68.67\%$）且解码提速 $3.43\times$。

\section{实验}
\subsection{基准分层与评测协议}
在 $512\times512$ 分辨率、五个画派（共 $5{,}000$ 张训练画作，每派 $1{,}000$ 张）上评测：\emph{早期文艺复兴}（ER）、\emph{印象派}（Imp）、\emph{极简主义}（Min）、\emph{洛可可}（Roc）与\emph{浮世绘}（Uki）。冻结 All750 基准将 $150$ 张源图与五个目标画派全配对（600 跨画派 + 150 同画派任务），每项任务指定源图与目标流派：\method{} 接收离线编译的流派条件，参考图条件基线接收对应的目标范例。\Cref{fig:page1,tab:main,tab:ablation} 统一采用该范围。冻结裁判模型计算 \textbf{CSD-ViT-L}~\cite{somepalli2024csd} 5 类目标流派特异性 Top-1（$T$）、\textbf{DINOv2-small}~\cite{oquab2023dinov2} 对目标范例的风格相似度（$S$）与对源图的内容相似度（$C$）、\textbf{CLIP-S}~\cite{radford2021clip} 及 \textbf{LPIPS}~\cite{zhang2018unreasonable}。同时报告辅助平衡风格迁移分数 $\mathrm{BSS}=-\tfrac{1}{5}\ln\bigl(\tfrac{1}{3}(e^{-5\tilde{C}}+e^{-5\tilde{S}}+e^{-5\tilde{T}})\bigr)$，即在恒等基线（$S_0=0.411641, T_0=0.20$）之上对尺度校准内容 $\tilde{C}=C$、风格增益 $\tilde{S}=(S-S_0)/0.25$（近似观测到的 DINO-S 有效跨度）与特异性增益 $\tilde{T}=(T-T_0)/(1-T_0)$ 求等权软最小值（$\beta=5$）。StyleShot 有效输出为 $745/750$，Seedream~4.5 为 $720/750$，Qwen-Img-2.1T 为全部 $750$。

\subsection{交互式全区间前沿与基线对比}
\Cref{tab:main} 与 \cref{fig:page1} 展示了 \method{} 如何在消费级 RTX~3060 上横扫 All750 全部区间：
\textbf{(1) 高内容区间（$C>.78$）。}独立 \methodecore{}（$160.4$\,ms PyTorch B4；旧 TRT $61.2$\,ms）在 $\lambda=.50$ 保持 $.8386$ DINO-C，获全场最佳 LPIPS（$0.3510$）与 $45.73\%$ Top-1，超越 CUT（$23.07\%$）与 Hist2Style（$28.67\%$、$0.4126$ LPIPS）；$\lambda=.75$（$C=.7706$）达 $57.20\%$ Top-1，在精度与内容双轴超越 StyTr$^2$（$3{,}040$\,ms）与 Seedream~4.5（$20{,}000$\,ms）。
\textbf{(2) 均衡中段（$C\in[.52,.78]$）。}独立 E 在 $\lambda=.90$ 达 $62.93\%$ Top-1 与 $.7322$ DINO-C，超越 StyleGallery（$61.20\%$、$.6304$；$160.4$\,ms 对其报告的 $30.4$\,s）。切换至 P11 K1+2B 的 E$\to$A3$\to$P（$253.3$\,ms PyTorch B4）后，在保持相近 DINO-S 的同时显著提升目标流派特异性：在 StyleGallery 精确内容点（$C=.6304$）取得 \textbf{$79.63\%$ Top-1}（$+18.43$\,pp）与 $.5677$ DINO-S（$97.9\%$ 保持率）；$s=0.90$ 达 $84.00\%$ Top-1、$.5896$ DINO-S 与全场最高 BSS（\textbf{$0.6734$} 对 P00 K1+2B $0.6596$、原 P8 $0.6396$ 与 StyleGallery $0.5944$）。
\textbf{(3) 深度重绘极端（$C<.52$）。}在深重绘端保留 4 分支引导（P00 K1+4B）于 $s=1.35$ 取得 $92.80\%$ Top-1 与全场最高 DINO-S（$0.6326$），以 $334.5$\,ms 对其报告的 $24.5$\,s 匹配 StyleShot（$745/750$ 样本 $93.56\%$、$.5852$ DINO-S）。

\subsection{受控机制消融}
\begin{figure}[t]\centering
\includegraphics[width=0.96\columnwidth]{figures/fig4_mechanism_contrasts.pdf}
\caption{\textbf{混合双核生成与跨频域过滤的核心证据。}(a) 匹配 DINO-C 下混合双核 E+P 优于更大的共享流；(b) 固定 P 权重下 E-Core 播种与解析 A3 打破轨迹源锁定；(c) 剪枝解码器在同潜变量上避免自然高频恢复（数值见\cref{tab:ablation}）。}
\label{fig:mechanism}\end{figure}

\begin{table}[t]
\centering
\caption{\textbf{WikiArt All750 上的 \method{} 消融实验。}四组受控实验分别评估双核专用化、草稿校准、Stiefel 条件过滤与解码器剪枝；第 (d) 组使用相同已存潜变量，Top-1 单位为 \%。}
\label{tab:ablation}
""" + abl_block + r"""
\end{table}

\Cref{tab:ablation} 按混合双核专用化到频域过滤器的顺序组织四组受控消融；\cref{fig:mechanism} 突出三组决定性落差，\cref{fig:qualitative} 呈现跨区间视觉对比。

\textbf{1) 全区间混合双核专用化与单一流对比。}将 \methodpcore{} 由 $22.29$M 扩至 $44.54$M 使 All750 $s=1.50$ Top-1 从 $78.93\%$ 升至 $93.07\%$；关键在于更大的 $58.04$M 共享单一流在超过 $C=.556$ 安全上限后崩溃，且在 $C=.50$ 仅得 $61.06\%$ Top-1，而混合 E+P 高达 $83.85\%$（$+22.79$\,pp）并安全覆盖至 $C=.924$。

\textbf{2) 非对称双核协同（草稿与 A3）。}固定 \methodpcore{} 权重与 $s=1.00$ 调度，\methodecore{} 草稿将 Top-1 由源色度起点 $31.73\%$ 提至 $72.00\%$，频段解耦 A3 进一步升至 $74.13\%$（合计 $+42.40$\,pp）；单改草稿标签或 P 标签分别跌落 $52.27$ 与 $12.80$\,pp。

\textbf{3) 中频输入滤波器（$Q_{32}^{\mathrm{cnx}}$）与阶段性内容释放。}在独立源图探针集上 Stiefel $Q_{32}$ 将 5 类 Gram 泄漏由 $91.33\%$ 压至 $20.67\%$，并在 All750（$s=1.00$）上双种子均显著超越白化（$+3.47$/$+5.60$\,pp），验证了训练期与 E 草稿阶段的协方差过滤。一旦 E$\to$A3 锚定轨迹，2$\times$2 推理消融（K8/K1 $\times$ 4B/2B；完整 90 点曲线见补充材料）表明：在 $s=.90$ 处用 K1 流派均值替代场景路由并释放 P 的显式 4B 内容分支（2B），使 Top-1 逐级升至 $72.67\%\to 74.00\%\to 78.67\%$（BSS $0.6305\to 0.6406\to 0.6596$），同时 P 评估次数减半（$28\to 14$）。错草稿训练的 P10 虽提升纠错能力（$s=.75$ 时 $71.47\%$ 对 $61.33\%$），却整体拉低正常输入前沿。

\textbf{4) 高频输出滤波器（同潜变量解码器）。}在完全相同的风格化潜变量上，$10.66$M \methoddec{} 较 $49.49$M SD-VAE 在 $s=.85/1.00/1.50$ 分别提升 $+6.40$/$+11.07$/$+7.73$\,pp 且提速 $3.43\times$，并在 $s=1.00$ 超越 WikiArt 全微调解码器（$75.07\%$ 对 $68.67\%$）。

\textbf{选择性遗忘审计。}补充材料中的冻结权重减法审计表明，高重绘强度下移除 P 的结构输入可继续提高目标特异性，证明训练后仍可进一步剥离残余源信息，而不改变主表所用模型。

\begin{figure}[t]\centering
\includegraphics[width=0.92\columnwidth]{figures/fig4_shanshui_comparison.pdf}
\caption{\textbf{中国山水照片迁移。}水墨、浅绛、青绿三类画法对比；照片右下角插图为外部基线使用的参考图，\method{} 仅输入子风格标签。}
\label{fig:shanshui}\end{figure}

\section{泛化与讨论}
\textbf{中国山水照片迁移。}我们针对水墨、浅绛、青绿三类国画重新训练混合双核架构。\Cref{fig:shanshui} 在同一真实风景照片与目标子风格上对比三种参考条件基线：\method{} 仅接收子风格标签，外部基线接收插图范例。补充材料视频展示了运行中的系统对艺术流派的交互式选择与连续强度调节。

\textbf{未见源图与未见画家留出集复验。}在作品不相交的 \emph{Holdout-750}（未见源图与画作）上，旧版 P8 双种子 $s=0.85$ 取得 $65.73/65.47\%$ Top-1；在 $s=0.90$ 上复验 P00 推理配置，All750 Top-1 由 K8+4B 的 $68.80\%$（$0.6407$ BSS）升至 K1+4B 的 $73.60\%$（$0.6656$ BSS）与 K1+2B 的 $77.87\%$（$0.6625$ BSS；$+9.07$\,pp，150 簇 bootstrap $95\%$ CI $[6.80,11.60]$\,pp），而最终 P11+$I_{09}$ K1+2B 达到 \textbf{$85.47\%$ Top-1}（$0.5897$ C，$0.5847$ S，\textbf{$0.6791$ BSS}）。在包含 $38$ 位未见源画家的 \emph{Artist-Holdout-750}（相同五个目标流派）上，先前的 K8+4B 在 $s=0.85/1.00$ 分别达 $63.07\%/72.13\%$ Top-1（错标签控制 $11.33\%$），匹配内容领先 StyleGallery $+10.24$\,pp（$[6.81,13.44]$\,pp），BSS 为 $0.6516$ 对 $0.5288$。

\textbf{独立划分复现。}我们在源图不相交的 R5-WikiArt 划分（$4{,}400$ 张训练画作，零源图重叠）上不改动混合双核结构重新训练 \method{} 作为独立划分复现实验，复现了相同的内容--风格前沿并在 $s=1.25$ 达到 $48.50\%$ Top-1，超越 StyTr$^2$/AesPA-Net $+16.50/+20.83$\,pp。

\textbf{可复用风格表征与基于参考图的扩展探索。}\method{} 离线聚合艺术统计量以支持无需挑选单张范例的重复风格化。我们亦在核心五派之外的 $131$ 个流派上初步探索了单参考图扩展原型（\methodone{}，详见补充材料）。初步实验在留出流派上验证了参考图依赖的风格化能力，但同时兼顾内容保持与实例级特定风格仍具挑战性；将混合双核架构拓展至参考图条件与少样本流派编译是值得继续推进的方向。

\section{部署效率与结论}
\textbf{硬件部署。}在单张消费级 RTX~3060 同后端 PyTorch FP16 运行时下（$512^2$），将 4 分支 P-Core 推理（$28$ 次评估）替换为 2 分支引导（$14$ 次评估），使 P 轨迹在 B4 提速 $1.88\times$（$174.6\to 92.8$\,ms/图）、B1 提速 $1.70\times$（$208.8\to 122.8$\,ms/图），端到端预热 RGB$\to$RGB 在 B4 达 \textbf{$253.3$\,ms/图}（$3.95$\,img/s；B1 为 $290.5$\,ms），相比 K1+4B（$334.5$\,ms）全链路提速 $1.32\times$（显存 $1.95$\,GB），独立 E-Core 为 $160.4$\,ms（B1 $169.8$\,ms）。2B 与 $l_{\mathrm{scale}}=0$ 4B 的潜空间最大绝对误差仅 $3.5\times 10^{-3}$；历史 4 分支 TensorRT FP16 耗时与质量门见补充材料表~S1。

\textbf{结论。}\method{} 以非对称混合双核流（\methodecore{} 与 \methodpcore{}）耦合跨频段选择性过滤与阶段性结构释放，面向流派条件艺术风格化将高内容保持、均衡中段迁移与深度绘画重绘统一在同一框架中，在消费级 RTX~3060 上取得 $160.4$--$253.3$\,ms/图（PyTorch B4）端到端推理。All750 与留出集实验表明，一旦 \methodecore{}+A3 锚定轨迹，P-Core 可在中段释放显式内容引导，在提升目标流派特异性（$C=.6304$ 达 $79.63\%$，峰值 BSS $0.6734$）的同时将 P 评估次数减半。下一步工作将探索未见艺术流派的少样本（few-shot）编译，在不重训生成核心的前提下扩展离线风格库。

\bibliographystyle{IEEEtran}
{\renewcommand{\footnotesize}{\fontsize{6.8pt}{7.5pt}\selectfont}\bibliography{refs}}
\end{document}
"""
(ROOT / "paper_zh.tex").write_text(doc, encoding="utf8", newline="\n")
print("wrote paper_zh.tex")
