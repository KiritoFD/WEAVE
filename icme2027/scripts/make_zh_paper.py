"""Build icme2027/paper_zh.tex: polished 6-page Chinese two-column counterpart of paper.tex.
Tables are spliced directly from paper.tex so numbers never drift."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
en = (ROOT / "paper.tex").read_text(encoding="utf8")
tabs = re.findall(r"\\begin\{tabular\}.*?\\end\{tabular\}", en, flags=re.S)
assert len(tabs) == 3, f"Expected 3 tables in paper.tex, got {len(tabs)}"
main_tab, abl_tab, sys_tab = tabs

TR = {
    "Identity source": "原图直通",
    "Target exemplar": "目标范例",
    r"\textbf{Ref.}": r"\textbf{参考图}",
    "Yes": "是",
    "No": "否",
    r"\textbf{Group 1 — Input Filter ($Q_{32}$)}": r"\textbf{第 1 组：输入滤波器 ($Q_{32}$)}",
    r"\textbf{Group 2 — Draft \& A3 (Fixed P, $s=1.00$)}": r"\textbf{第 2 组：草稿与 A3（固定 P，$s=1.00$）}",
    r"\textbf{Group 3 — Capacity \& Specialization}": r"\textbf{第 3 组：容量与混合双核专用化}",
    r"\textbf{Group 4 — Output Filter (Same-Latent Decoder)}": r"\textbf{第 4 组：输出滤波器（同潜变量解码器）}",
    r"\textbf{Notes}": r"\textbf{备注}",
    "Source-locked": "源锁定",
    r"$+40.27\text{pp}$ vs chroma": r"较色度起点 $+40.27$pp",
    r"$+2.13\text{pp}$ vs no A3": r"较无 A3 $+2.13$pp",
    "Source latent / chroma start": "源潜变量 / 色度起点",
    "E draft, no A3": "E 草稿，无 A3",
    r"\textbf{E draft + analytic A3}": r"\textbf{E 草稿 + 解析 A3}",
    "Target draft / wrong P condition": "目标草稿 / 错误 P 条件",
    "Wrong draft / target P condition": "错误草稿 / 目标 P 条件",
    "Smaller 22.3M P": "较小 22.3M P",
    "Shared single flow": "共享单一流",
    r"\textbf{Hybrid E+P}": r"\textbf{混合双核 E+P}",
    "Full SD-VAE / WikiArt-tuned SD-VAE": "完整 SD-VAE / WikiArt 微调 SD-VAE",
    r"\textbf{Pruned \methoddec{} ($3.43\times$ decode)}": r"\textbf{剪枝 \methoddec{}（解码 $3.43\times$）}",
    r"\textbf{At $C=.50$: Top-1}": r"\textbf{$C=.50$ 时 Top-1}",
    "Raw CNX-S3 / PCA-32": "原始 CNX-S3 / PCA-32",
    "Whiten-32 (seeds 1 / 2)": "Whiten-32（种子 1 / 2）",
    r"\textbf{Stiefel $Q_{32}$ (seeds 1 / 2)}": r"\textbf{Stiefel $Q_{32}$（种子 1 / 2）}",
    r"\textbf{Params}": r"\textbf{参数量}",
    r"\textbf{Method}": r"\textbf{方法}",
    r"\textbf{ms/img}$\downarrow$": r"\textbf{ms/图}$\downarrow$",
    r"\textbf{Path}": r"\textbf{部署路径}",
    r"\textbf{Batch}": r"\textbf{批大小}",
    r"\textbf{Quality}": r"\textbf{质量门}",
    "Gates unmet": "未过门限",
    "3060 pruned enc. / 1-branch": "3060 剪枝编码器 / 单分支",
}
# Protect "Notes" before replacing standalone "No"
for tag, placeholder in ((r"\textbf{Notes}", "__NOTES_HDR__"),):
    main_tab, abl_tab, sys_tab = (x.replace(tag, placeholder) for x in (main_tab, abl_tab, sys_tab))
for k, v in TR.items():
    if k == r"\textbf{Notes}":
        continue
    if k in ("Yes", "No"):
        main_tab = re.sub(rf"(?<=&\s){k}(?=\s*&)", v, main_tab)
    else:
        main_tab, abl_tab, sys_tab = (x.replace(k, v) for x in (main_tab, abl_tab, sys_tab))
main_tab, abl_tab, sys_tab = (x.replace("__NOTES_HDR__", TR[r"\textbf{Notes}"]) for x in (main_tab, abl_tab, sys_tab))

header = en[:en.index(r"\begin{abstract}")]
header = header.replace(
    r"\documentclass[10pt,doubleanonymous]{ieeeconf}",
    r"\documentclass[10pt,doubleanonymous]{ieeeconf}" + "\n" + r"\usepackage[UTF8,fontset=windows,linespread=1.10]{ctex}",
)
header = re.sub(r"\\title\{.*?\}\n", lambda _: "\\title{\\method：面向高速艺术风格迁移的混合生成双核架构}\n", header)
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
高质量艺术风格迁移通常需要数秒的迭代扩散推理，而快速前馈模型难以同时兼顾保结构编辑与深度绘画重绘。本文提出 \textbf{\method}（\textbf{H}ybrid \textbf{E}fficiency--Performance \textbf{L}atent \textbf{I}nference with \textbf{O}rthogonalized \textbf{S}tatistics），一种无需测试时参考图的非对称混合双核流架构：将单步能效核（\methodecore{}）专用于轮廓忠实编辑，将多步性能核（\methodpcore{}）专用于深度艺术重绘。除独立执行外，\methodecore{} 还通过零参数解析校准（A3）初始化 \methodpcore{}，以极低计算代价打破轨迹源锁定。在对齐 StyleGallery 的内容水平（$C=0.6304$）时，\method{} 将 All750 目标风格 Top-1 从 $61.20\%$ 提升至 $70.55\%$（$+9.35$\,pp），同时保留其 $97.4\%$ 的 DINO 风格相似度，并将单图推理耗时从 $30.4$\,s 压缩至主流消费级 RTX~3060 上的 \textbf{$61.2/160.9$\,ms}（TensorRT FP16 B4；PyTorch B2/B4 为 $81.2/182.0$\,ms）。受控消融证实了紧凑混合生成的有效机理：匹配内容下 E+P 专用化比更大的 $58.04$M 统一流高 $+22.79$\,pp；固定 \methodpcore{} 权重下 \methodecore{} 草稿播种提升 $+40.27$\,pp；Stiefel 极分解商将 5 类源风格 Gram 探针从 $91.33\%$ 降至 $20.67\%$；剪除 $78.5\%$ 解码器参数在相同潜变量上使 Top-1 最高提升 $+11.07$\,pp，解码提速 $3.43\times$。
\end{abstract}

\begin{figure*}[b]\centering
\includegraphics[width=0.98\textwidth]{figures/fig1_cleave_pareto.pdf}
\caption{\textbf{WikiArt All750 质量--速度前沿（$512\times512$）。}预烘焙 \method{} 推理无需参考图；RTX~3060 上独立 E（$61.2$\,ms TRT / $81.2$\,ms PyTorch）与 E$\to$A3$\to$P（$160.9$\,ms / $182.0$\,ms）覆盖高内容保持至深度重绘：\textbf{(a)} DINO-C 对 DINO-S；\textbf{(b)} DINO-C 对 CSD Top-1（匹配 $C=0.6304$ 时较 StyleGallery 高 $+9.35$\,pp）；\textbf{(c)} 平衡风格迁移分数 BSS 对吞吐率（对数轴；外部基线采用各自报告速度）。}
\label{fig:page1}\end{figure*}

\section{引言}
艺术风格迁移在表现力重绘、几何保持与推理速度之间面临尖锐折中（\cref{fig:page1}）。在线参考扩散编辑器~\cite{chung2024style,gao2024styleshot,he2026stylegallery,seedream2025} 能生成细腻笔触纹理，但依赖测试时参考图及每图 $5$--$30.4$\,s 的重度迭代注意力；快速前馈方法~\cite{deng2022stytr2,hong2023aespa,park2020cut,liu2024samam,galor2026hist2style} 虽在 $0.2$--$3.0$\,s 内完成推理，但 All750 目标 Top-1 止步于 $50.53\%$（StyTr$^2$）或丧失结构保真度。

为何不能直接放大单一快速流模型来弥合差距？受控扩容实验揭示了\textbf{缩放悖论}：将自配对单一潜流从 $3.16$M 扩至 $34.19$M，All750 无条件生成 Top-1 虽由 $36.67\%$ 升至 $49.33\%$，跨风格编辑却停滞不前（$19.87\%\to19.47\%$，源风格预测率反而从 $58.4\%$ 恶化至 $71.2\%$）。即便扩至 $58.04$M，统一共享流在匹配内容 $C=.50$ 下也仅达 $61.06\%$ Top-1，而更紧凑的 $55.67$M 混合双核流可达 $83.85\%$。同理，剪除 $78.5\%$ 解码器参数反而在相同潜变量上使 Top-1 最高提升 $11.07$\,pp。单一管线中的冗余容量保留了错误的信息——被源初始化轨迹、二阶条件协方差与自然图像解码器先验所锁定。

\textbf{不同的编辑区间理应配备不同的生成核心。}为在实时速度下实现扩散级风格化，本文提出 \textbf{\method}（\cref{fig:arch}；生成+解码 $\genDecParams$，常驻总计 $\fullResidentParams$，推理零参考图、零 DINO）：
\begin{enumerate}
\item \textbf{非对称混合双核架构（\methodecore{} 与 \methodpcore{}）：}按互补工作区间拆分生成。轻度保结构编辑（$\lambda\le 0.75$）由 1-NFE \textbf{能效核（\methodecore{}，$11.13$M）}单步直出；强重绘则将 \methodecore{} 草稿经零参数解析校准（\textbf{A3}）初始化剥离全部 $64^2/32^2$ 源跳连的 6 步\textbf{性能核（\methodpcore{}，$44.54$M）}。固定 \methodpcore{} 权重下，\methodecore{} 草稿播种较源色度起点提升 $+40.27$\,pp。
\item \textbf{选择性信息过滤（Stiefel 条件与剪枝 \methoddec{}）：}Stiefel 极分解商在保留空间布局的同时中和中心化特征 Gram 协方差（5 类探针 $91.33\%\to20.67\%$），配合离线画派风格库免除测试期选图；输出端 $10.66$M 通道剪枝解码器（\textbf{\methoddec{}}）抑制自然纹理过度恢复，在相同潜变量上最高提升 $+11.07$\,pp Top-1 并提速 $3.43\times$。
\item \textbf{高速质量--效率前沿：}在 WikiArt All750（$512\times512$）上，\method{} 在匹配内容下领先 StyleGallery $+9.35$\,pp Top-1，同时在消费级 RTX~3060 上仅需 \textbf{$61.2$--$160.9$\,ms}（TensorRT FP16）与 \textbf{$81.2$--$182.0$\,ms}（PyTorch），并干净迁移至中国山水画（\cref{fig:shanshui}）。
\end{enumerate}

\section{相关工作}
\textbf{风格--内容分离。}Gram 优化~\cite{gatys2016image,simonyan2014vgg}、AdaIN~\cite{huang2017arbitrary} 与 WCT~\cite{li2017universal} 利用特征统计量；ArtFlow~\cite{an2021artflow} 解决重复风格化下的内容退化，本文则研究互补的单次编辑源风格残留问题。前馈方法~\cite{deng2022stytr2,hong2023aespa,park2020cut,galor2026hist2style,liu2024samam} 追求高效率，扩散方法~\cite{chung2024style,gao2024styleshot,he2026stylegallery,seedream2025,qwenimage21turbo} 则提供高表现力的参考条件编辑。

\textbf{离线风格知识。}ArtBank~\cite{zhang2024artbank}、LSAST~\cite{zhang2024lsast} 与 SaMST~\cite{liu2024samst} 学习可复用风格表征；本文聚焦于同源信息选择性滤除相耦合的画派级分布编译，而非单参考图匹配。

\textbf{潜空间传输与解码。}流匹配~\cite{lipman2022flow,liu2022rectified} 与潜空间桥~\cite{chadebec2025lbm,kim2024latentsb} 支持高效传输，本文剖析了类 SDEdit 起点~\cite{meng2021sdedit} 中的源锁定效应；既有 VAE 压缩~\cite{sadat2024litevae,lin2023favae,molchanov2019importance} 面向保真重建，本文则揭示解码器先验对风格化潜变量的干预。

\section{方法}
\method{} 将风格迁移构建为非对称混合双核传输系统（\methodecore{}$\to$A3$\to$\methodpcore{}），首尾辅以两道选择性信息滤波器：输入端的协方差中和条件滤波器与输出端的自然先验剪枝解码器。

\begin{figure*}[t]\centering
\includegraphics[width=0.93\textwidth]{figures/fig3_prism_architecture.pdf}
\caption{\textbf{\method{} 混合双核架构。}输入滤波器抑制源风格协方差并离线编译目标统计；混合生成双核对高内容编辑采用独立 1-NFE \methodecore{} 直出，对强重绘经 E$\to$A3$\to$P 路由；输出滤波器以剪枝 \methoddec{} 解码以削弱自然纹理恢复。}
\label{fig:arch}\end{figure*}

给定经冻结 SD-VAE~\cite{rombach2022high} 编码器 $\mathcal{E}$ 映射为 $z_s=\mathcal{E}(x_s)\in\R^{4\times64\times64}$ 的源图 $x_s\in[0,1]^{3\times512\times512}$ 及目标画派 $y_t\in\{1,\dots,5\}$，\method{} 通过 \textbf{\methodecore{}} 单步生成保轮廓编辑，或经 \textbf{\methodecore{}$\to$A3$\to$\methodpcore{}} 生成强笔触重绘，最终由 \textbf{\methoddec{}} 解码（\cref{fig:arch}）。两核各按专属工作区间独立训练，而非共享单一流网络。

\subsection{输入滤波器（条件）：Stiefel 极分解商与风格库}
\textbf{多尺度亮度结构（$C_{64},Y_{16}$）。}取 ITU-R BT.601 灰度亮度 $Y(x)$ 下采样至 $64\times64$，记局部残差 $\Delta_kY=Y_{64}-\mathcal{A}_k(Y_{64})$（$k\in\{5,13\}$），局部对比度归一化定义为
\begin{equation}\mathrm{LCN}_k(Y_{64})=\tfrac13\mathrm{clip}\!\left(\frac{\Delta_kY}{\sqrt{\max(\mathcal{A}_k(\Delta_kY^2),\delta_0)}+\varepsilon_k},-3,3\right),\label{eq:lcn}\end{equation}
（$\delta_0=10^{-8}$），与第 95 百分位 Sobel 梯度图及 RMS Laplacian 图堆叠为供 \methodecore{} 使用的 $C_{64}(x)\in[-1,1]^{4\times64\times64}$，并池化为 $16\times16$ 的 $\mathrm{LCN}_3(Y_{16})$ 供 \methodpcore{} 使用。

\textbf{ConvNeXt-S3 Stiefel 极分解商（$Q_{32}^{\mathrm{cnx}}$）。}在 Stage~3 截断 ImageNet 预训练 ConvNeXt-Tiny~\cite{liu2022convnext}（$\cnxParams$，步长 16 处 $D=384$），在 $256\times256$ 灰度图 $[Y,Y,Y]$ 上提取空间特征 $P_{\mathrm{cnx}}\in\R^{384\times256}$（全程无需 DINOv2）。投影至训练集拟合的主成分基 $W_{32}^{\mathrm{cnx}}\in\R^{384\times32}$ 并做空间中心化，得 $Z=(W_{32}^{\mathrm{cnx}})^\top P_{\mathrm{cnx}}(I_N-\tfrac1N\mathbf1\mathbf1^\top)\in\R^{32\times N}$（$N=256$）。标准 PCA 或对角通道白化仍保留非对角通道相关性，5 类线性 Gram 探针准确率高达 $95.0\%\text{--}95.67\%$。极分解投影~\cite{higham1986polar} 可彻底阻断该二阶协方差通道：

\begin{proposition}[Stiefel 极分解投影与二阶 Gram 中和]
设中心化特征矩阵 $Z\in\R^{32\times N}$（$N=256\ge32$）行满秩 $\mathrm{rank}(Z)=32$，紧 SVD 为 $Z=U\Sigma V^\top$（$U\in O(32)$，$\Sigma\succ0$，$V^\top V=I_{32}$）。则极分解投影
\begin{equation}Q_{32}^{\mathrm{cnx}}(x)=\sqrt N\,UV^\top=(ZZ^\top/N)^{-1/2}Z\label{eq:stiefel-q}\end{equation}
是满足精确零空间均值（$Q_{32}^{\mathrm{cnx}}\mathbf1=\mathbf0$）与精确单位样本 Gram 协方差（$\frac1N Q_{32}^{\mathrm{cnx}}(Q_{32}^{\mathrm{cnx}})^\top=I_{32}$）的、与 $Z$ 的 Frobenius 距离最近的唯一矩阵。
\end{proposition}

我们将该逐样本对称白化特征重排为 $32\times16\times16$；推理部署采用 10 步 Newton--Schulz 迭代（\texttt{NS10}，650 样本上相对精确 FP32 SVD 的 RMSE 仅 $5.12\times10^{-5}$）。该投影使 5 类 Gram 探针由 $91.33\%$ 骤降至接近随机猜测（$20\%$）的 $20.67\%$，同时保留空间构图（空间探针 $76.33\%$）。

\textbf{预烘焙风格库。}目标描述子拼接 27 维 Oklab 统计、6 个 Haar 子带对数能量比及 384 维 RGB ConvNeXt-S3 均值（$f_{417}\in\R^{417}$），由训练画作离线编译为画派级统计库，免除测试期参考图选择。主表检查点在 8 个离线子流派原型间路由；冻结权重审计亦评测了其单一类均值版本。

\subsection{混合生成双核（传输）：源锁定与专用 E$\to$A3$\to$P}
\textbf{歧义条件下的后验集中。}在自配对流~\cite{lipman2022flow} 上执行 SDEdit~\cite{meng2021sdedit} 时，采样由 $z_{\tau_0}=(1-\tau_0)\epsilon+\tau_0z_s$（$z_s\sim\Prob_{y_s}$）出发并在目标条件 $y_t\ne y_s$ 下积分。以有效混合分布 $\tilde{\Prob}_{y_t}=(1-\eta)\Prob_{y_t}+\eta\Prob_{\mathrm{amb}}$ 刻画不完美条件（$\eta\in(0,1)$，$\Prob_{\mathrm{amb}}$ 在 $z_s$ 邻域具有正测度；此为歧义示意模型而非标签丢弃恒等式），其后验均值为
\begin{equation}\hat z_{\tau_0}(y_t)=\frac{\int z\exp\!\Big(-\frac{\norm{z_{\tau_0}-\tau_0z}_2^2}{2(1-\tau_0)^2}\Big)d\tilde{\Prob}_{y_t}(z)}{\int\exp\!\Big(-\frac{\norm{z_{\tau_0}-\tau_0z}_2^2}{2(1-\tau_0)^2}\Big)d\tilde{\Prob}_{y_t}(z)}.\label{eq:posterior-lock}\end{equation}
当 $\tau_0\to1$ 时高斯似然急剧集中于 $z_s$ 邻域；若目标支撑集与之分离，其似然按 $\tau_0^2/(1-\tau_0)^2$ 缩放的平方距离呈指数衰减，哪怕微小的类源残余质量亦会主导后验。这解释了为何须先由 \methodecore{} 将起点推向目标分布再交由 \methodpcore{} 精修（\cref{tab:ablation} 固定 P 干预验证了该机制）。

\textbf{1) 独立高内容 \methodecore{}（$\ecoreParams$，1-NFE）。}面向保结构编辑（$\lambda\in[0,1.0]$，默认高内容区间 $\lambda\le0.75$），\methodecore{} 单步前向直出、无需调用 \methodpcore{}。记 $\operatorname{Align}_C$ 为目标类潜色度对齐，$g(\lambda)=\operatorname{clip}(1-0.8\lambda,0,1)$ 为随强度递增逐步释放源亮度与 $C_{64}$ 的输入门控：
\begin{equation}\begin{aligned}z_0&=z_s+0.35\lambda\big(\operatorname{Align}_C(z_s,y_t)-z_s\big),\\ z_{\mathrm{E}}&=z_0+\lambda\Delta_{\theta_{\mathrm{E}}}\!\left([z_0,gP_Yz_s,gC_{64},0.12\lambda\epsilon],Q_{32}^{\mathrm{cnx}},y_t,\lambda\right).\end{aligned}\label{eq:ecore}\end{equation}
训练包含 $80\%$ 跨画派配对（含高内容/高风格端点与插值强度）及 $20\%$ 同画派恒等配对。令 $z^*$ 表示由预训练 \methodpcore{} 教师在插值编辑强度上离线生成的配对潜变量目标，E 的训练目标结合潜空间回归、解码像素风格/结构损失与渐进投影判别器：
\begin{equation}\begin{aligned}\mathcal{L}_{\mathrm{lat}}&=\mathbb{E}\!\left[w_{\mathrm{L1}}(\lambda)\operatorname{SmoothL1}_{.06}(z_{\mathrm{E}},z^*)\right]+0.20\mathcal{L}_{\mathrm{Haar}}^{\mathrm{LH,HL,HH}},\\ \mathcal{L}_{\mathrm{E}}&=\mathcal{L}_{\mathrm{lat}}+0.38\mathcal{L}_{\mathrm{pix}}+w_{\mathrm{adv}}(t)\mathcal{L}_{\mathrm{adv}}.\end{aligned}\label{eq:e-loss}\end{equation}
潜回归权重随 $\lambda$ 增大而衰减以避免强编辑模糊；解码损失融合特征矩、局部块统计、灰度自相似与源布局 LCN。残差系数确保 $\lambda=0$ 时 $z_{\mathrm{E}}=z_s$，配合源图直通旁路实现精确像素恒等。

\textbf{2) 零参数解析 A3 校准（$0$ 参数）。}路由至 \methodpcore{} 时，\textbf{A3} 按目标类统计矩校准 $z_{\mathrm{E}}$。记亮度轴 $\hat w_Y$，$P_Y=\hat w_Y\hat w_Y^\top$，$P_C=I_4-P_Y$，$G_{4.5}$ 为 $19\times19$ 高斯核：
\begin{equation}\begin{aligned}L_{\mathrm{low}}&=G_{4.5}*(P_Yz_{\mathrm{E}}),\quad L_{\mathrm{high}}=P_Yz_{\mathrm{E}}-L_{\mathrm{low}},\\ z_{\mathrm{A3}}&=L_{\mathrm{high}}+\hat w_Y\mathcal{M}_Y(\hat w_Y^\top L_{\mathrm{low}};y_t)+P_C\mathcal{M}_C(P_Cz_{\mathrm{E}};y_t).\end{aligned}\label{eq:a3}\end{equation}
$\mathcal{M}_Y,\mathcal{M}_C$ 沿亮度轴与各色度通道匹配目标类均值和标准差，保留高频亮度结构；路由得到的子流派原型另行条件化 \methodpcore{}。

\textbf{3) 专用重绘 \methodpcore{}（$\pcoreParams$，名义 6 步 / 28 次 P 评估）。}\methodpcore{} 采用目标画作配对的噪声到数据流匹配训练，并在高 $\tau$ 近数据区施加稀疏风格/端点损失。推理时，\methodpcore{} 不从源锁定的潜变量 $z_s$ 起步，而是在校准调度时刻 $\tau_0(s)\in(0,1)$ 围绕校准草稿 $z_{\mathrm{A3}}$ 按 $z_{\tau_0}=(1-\tau_0)\epsilon+\tau_0 z_{\mathrm{A3}}$ 初始化流轨迹，并以名义 6 步 DPM-2M 积分至 $\tau=1$。网络移除全部 $64^2/32^2$ 源结构跳连，仅在 $16\times16$ 瓶颈层注入 $(Y_{16},\gamma Q_{32}^{\mathrm{cnx}})$，采用四分支解耦 CFG：
\begin{equation}v_{\mathrm{CFG}}=v_{00}+w_c(v_{0c}-v_{00})+w_s(v_{sc}-v_{0c})+w_{sp}(v_{s0}-v_{00}).\label{eq:pcore-cfg}\end{equation}
计入中点首步后，名义 6 步 DPM-2M~\cite{lu2025dpmsolverpp} 执行 \textbf{7 次四分支批量前向}（$28$ 次条件 P 评估 $+1$ 次 E 评估 $=29$ 次总流评估）。独立 E 路径覆盖至 $\lambda=0.75$，E$\to$P 覆盖重叠高风格区间；在共享点 $\lambda=s=0.60$ 处二者输出差异 $\text{RMSE}=0.1935$。

\subsection{输出滤波器（解码）：解码器并非中性渲染器}
完整 SD-VAE 合成滤波器（$49.49$M）会将风格化潜变量拉回自然图像纹理：在四个相同潜变量工作点上，其输出 Haar-HH 高频能量为 \methoddec{} 的 $1.78\text{--}2.03\times$，$s=1.00$ 时 All750 目标 Top-1 仅 $64.00\%$，而 \methoddec{} 达 $75.07\%$（\cref{tab:ablation}）。这表明即便传输轨迹完全固定，解码器先验仍会左右最终风格归属。

Taylor 通道剪枝~\cite{molchanov2019importance} 裁去 $78.5\%$ 解码器参数得到 \textbf{\methoddec{}}（$\decParams$，通道宽度 $[64,128,192,256]$），以 L1+LPIPS 恢复重建能力而不复原冗余自然照片高频。直接在 WikiArt 上全量微调完整解码器在同一点仅达 $68.67\%$ 且过度平滑细节；选择性剪枝达 $75.07\%$，并在独立解码基准上提速 $3.43\times$。

\begin{table*}[t]
\centering\footnotesize\renewcommand{\arraystretch}{0.88}\setlength{\tabcolsep}{4.6pt}
\caption{\textbf{$512\times512$ 下 All750 WikiArt 主对比。}“参考图”表示测试期是否输入参考画作，\method{} 使用离线画派库；参数量含冻结 VAE 编码器与 ConvNeXt-S3。非锚点最佳/次佳分别以粗体/下划线标出（并列共享名次）。$^*$RTX~3060 TensorRT FP16 B4 单图时间（PyTorch B2/B4：$81.2/182.0$\,ms；B1：$111.8/221.4$\,ms），外部方法采用各自报告设置。StyleShot 有效输出 745 张，Seedream 为 720 张。}
\label{tab:main}
""" + main_tab + r"""
\end{table*}

\section{实验}
\subsection{基准分层与评测协议}
在 $512\times512$ 分辨率、五个画派（共 $5{,}000$ 张训练画作，每派 $1{,}000$ 张）上评测：\emph{早期文艺复兴}（ER）、\emph{印象派}（Imp）、\emph{极简主义}（Min）、\emph{洛可可}（Roc）与\emph{浮世绘}（Uki）。冻结 All750 基准将 $150$ 张源图与五个目标画派全配对（600 跨画派 + 150 同画派任务），\Cref{fig:page1,tab:main,tab:ablation} 统一采用该范围。冻结裁判模型计算 \textbf{CSD-ViT-L}~\cite{somepalli2024csd} 5 类目标 Top-1（$T$）、\textbf{DINOv2-small}~\cite{oquab2023dinov2} 对目标范例的风格相似度（$S$）与对源图的内容相似度（$C$）、\textbf{CLIP-S}~\cite{radford2021clip} 及 \textbf{LPIPS}~\cite{zhang2018unreasonable}。同时报告平衡风格迁移分数 $\mathrm{BSS}=-\tfrac{1}{5}\ln\bigl(\tfrac{1}{3}(e^{-5\tilde{C}}+e^{-5\tilde{S}}+e^{-5\tilde{T}})\bigr)$，即在恒等基线（$S_0=0.411641, T_0=0.20$）之上对尺度校准内容 $\tilde{C}=C$、风格增益 $\tilde{S}=(S-S_0)/0.25$（近似观测到的 DINO-S 有效跨度）与特异性增益 $\tilde{T}=(T-T_0)/(1-T_0)$ 求等权软最小值（$\beta=5$）。StyleShot 有效输出为 $745/750$，Seedream~4.5 为 $720/750$，Qwen-Img-2.1T 为全部 $750$。

\subsection{高速混合谱系与外部基线对比}
\Cref{tab:main} 与 \cref{fig:page1} 展示了 All750 质量--速度折中。在消费级 RTX~3060 上，独立 \methodecore{} 的 TensorRT FP16 仅需 $61.2$\,ms（PyTorch $81.2$\,ms）：$\lambda=.50$ 在 $.3478$ LPIPS 下保持 $.8405$ DINO-C；$\lambda=.75$ 达 $55.87\%$ Top-1 与 $.7633$ DINO-C，双双超越 StyTr$^2$（$3{,}040$\,ms）与 Seedream~4.5（$20{,}000$\,ms）；$\lambda=.90$ 达 $64.27\%$ Top-1 与 $.7079$ DINO-C，以 $497\times$ 更低报告耗时在两轴同时超越 StyleGallery（$30{,}400$\,ms）。经 E$\to$A3$\to$P 路由在 TensorRT 上仅需 $160.9$\,ms（PyTorch $182.0$\,ms），$s=1.00$ 达 $74.67\%$ Top-1，$s=1.50$ 达 $92.40\%$（$.6047$ DINO-S）。尤为关键的是，在严格对齐 StyleGallery 内容水平（$C=.6304$）时，插值 \method{} P 取得 \textbf{$70.55\%$ Top-1} 与 \textbf{$.5645$ DINO-S}——以约 \textbf{$189\times$ 更快}的速度实现 \textbf{$+9.35$\,pp Top-1 反超}并保留其 \textbf{$97.4\%$} 的 DINO-S。在综合指标 BSS 上，E$\to$P（$s=1.00$）以 $0.6396$ 居全表第一（StyleGallery 为 $0.5944$）。

\subsection{受控机制消融}
\begin{figure*}[t]\centering
\includegraphics[width=0.88\textwidth]{figures/fig5_qualitative.pdf}
\caption{\textbf{WikiArt 视觉对比。}源图与目标风格范例，以及匹配的洛可可$\to$印象派、早期文艺复兴$\to$浮世绘输出。}
\label{fig:qualitative}\end{figure*}

\begin{figure}[t]\centering
\includegraphics[width=\columnwidth]{figures/fig4_mechanism_contrasts.pdf}
\caption{\textbf{混合双核生成与选择性过滤的核心证据。}(a) E-Core 播种打破轨迹源锁定（固定 P 权重）；(b) 匹配 DINO-C 下混合双核 E+P 优于更大的共享流；(c) 剪枝解码器在同潜变量上避免自然纹理恢复。数值取自\cref{tab:ablation}。}
\label{fig:mechanism}\end{figure}

\begin{table*}[t]
\centering\scriptsize\renewcommand{\arraystretch}{0.90}
\caption{All750 受控 WikiArt 机制消融（各组均采用严格匹配的对照基线）。第 4 组对已保存的同一批潜变量独立重解码，其 \methoddec{} 读数与主表端到端评测为不同导出批次。}
\label{tab:ablation}
""" + abl_tab + r"""
\end{table*}

\Cref{tab:ablation} 汇总四组受控机制实验，每组均固定各自检查点与随机种子对照；\cref{fig:mechanism} 突出展示三组决定性落差，\cref{fig:qualitative} 呈现代表性视觉对比。

\textbf{1) 输入滤波器（$Q_{32}^{\mathrm{cnx}}$）。}在独立源图探针集上，Stiefel $Q_{32}$ 将 5 类 Gram 泄漏由 $91.33\%$ 压至 $20.67\%$；在 All750（$s=1.00$）上，两个 P 训练种子均显著超越普通白化（$+3.47/+5.60$\,pp Top-1）。

\textbf{2) 草稿播种与解析 A3。}固定 P 权重、噪声与 $s=1.00$ 调度，E 草稿将 All750 Top-1 从源色度起点的 $31.73\%$ 大幅拉升至 $72.00\%$，加入解析 A3 进一步达 $74.13\%$；仅替换草稿标签或仅替换 P 标签分别使 Top-1 跌落 $52.27$ 与 $12.80$\,pp，证实两核协同互补。

\textbf{3) 容量缩放与混合双核专用化。}在 Stiefel 条件与相同 3,500 步训练下，将 P 由 $22.29$M 加宽至 $44.54$M 使 $s=1.50$ Top-1 由 $78.93\%$ 升至 $93.07\%$；但在匹配内容 $C=.50$ 时，更大的 $58.04$M 共享单一流仅获 $61.06\%$ Top-1，远逊于 $55.67$M 混合双核 E+P 的 $83.85\%$。

\textbf{4) 输出滤波器（解码器先验）。}在完全相同的风格化潜变量上，$10.66$M \methoddec{} 相比 $49.49$M 原版 SD-VAE 在 $s=.85/1.00/1.50$ 分别提升 $+6.40/+11.07/+7.73$\,pp Top-1 且解码提速 $3.43\times$，并在 $s=1.00$ 处优于全量 WikiArt 微调解码器（$75.07\%$ 对 $68.67\%$）。

\textbf{选择性遗忘审计。}补充材料中的冻结权重减法审计表明，匹配内容下单一类均值风格库比场景路由原型再高 $+2.11$ 至 $+2.49$\,pp Top-1；高重绘强度下移除 P 的结构输入亦可继续提高目标特异性，证明训练后仍可进一步剥离残余源信息。

\begin{figure}[t]\centering
\includegraphics[width=0.80\columnwidth]{figures/fig4_shanshui_comparison.pdf}
\caption{\textbf{中国山水照片迁移。}水墨、浅绛、青绿三类画法对比；照片右下角插图为外部基线使用的参考图，\method{} 仅输入子风格标签。}
\label{fig:shanshui}\end{figure}

\section{泛化与讨论}
\textbf{中国山水照片迁移。}我们针对水墨、浅绛、青绿三类国画重新训练混合双核架构。\Cref{fig:shanshui} 在同一真实风景照片与目标子风格上对比三种参考条件基线：\method{} 仅接收子风格标签，外部基线接收插图范例，展示了云雾峰峦、峡江岩壁与山居林木上的笔墨迁移效果。

\textbf{未见源画家泛化。}在作品不相交的 \emph{Holdout-750} 上，双种子 $s=0.85$ 取得 $65.73/65.47\%$ Top-1（$0.7154/0.7141$ DINO-C）。在包含 $38$ 位未见源画家的 \emph{Artist-Holdout-750} 上，闭集 \method{} 在 $s=0.85$ 与 $1.00$ 分别达 $63.07\%$ 与 $72.13\%$ Top-1（错误目标标签控制仅 $11.33\%$），匹配内容下领先 StyleGallery $+10.24$\,pp（bootstrap 置信区间 $[6.81,13.44]$\,pp），BSS 亦以 $0.6516$ 显著领先 StyleGallery 的 $0.5288$。

\textbf{分布编译与开放参考扩展。}艺术流派本质上是分布而非单幅画作：离线聚合估计跨作品统计均值，避免单张范例带来的色调与母题偏差。独立开放参考原型 \methodone{}（在其余 $131$ 个 WikiArt 画派上训练风格编码器）在未见 Core-5 上取得 $61.20\%$ Top-1；匹配 $C=.6304$ 时为 $55.54\%$ Top-1 与 $.5181$ DINO-S（闭集系统为 $70.55\%$ 与 $.5645$）。面向新画派的少样本分布编译是自然的后续方向。

\section{部署效率与结论}
\begin{table}[t]
\centering\footnotesize\renewcommand{\arraystretch}{0.88}
\caption{RTX~3060 预热常驻 RGB 到 RGB 端到端部署实测。}
\label{tab:system}
""" + sys_tab + r"""
\end{table}

\textbf{硬件部署（\Cref{tab:system}）。}在单张消费级 RTX~3060 上，优化 PyTorch 达 $81.2/182.0$\,ms/图（B2/B4；B1 为 $111.8/221.4$\,ms），通过全部 6 项全基准质量门；通过质量门的 TensorRT FP16 进一步降至 $61.15/160.87$\,ms/图（B4）。编码器剪枝与单分支蒸馏代理均未通过质量门限。

\textbf{结论。}\method{} 以非对称混合双核流（\methodecore{} 负责高效保结构编辑，\methodpcore{} 负责深度重绘）耦合 Stiefel 正交条件与紧凑剪枝解码，在消费级 RTX~3060 上以 $61.2$--$160.9$\,ms（TensorRT FP16；PyTorch $81.2$--$182.0$\,ms）打破源风格泄漏，无需测试期参考图即可推进艺术风格迁移的质量--速度前沿。

\bibliographystyle{IEEEtran}
{\renewcommand{\footnotesize}{\fontsize{7.0pt}{7.9pt}\selectfont}\bibliography{refs}}
\end{document}
"""
(ROOT / "paper_zh.tex").write_text(doc, encoding="utf8", newline="\n")
print("wrote paper_zh.tex")
