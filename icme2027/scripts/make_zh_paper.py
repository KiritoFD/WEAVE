"""Build icme2027/paper_zh.tex: concise Chinese counterpart of paper.tex.
Tables are spliced from paper.tex so numbers cannot drift; prose is rewritten."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
en = (ROOT / "paper.tex").read_text(encoding="utf8")
tabs = re.findall(r"\\begin\{tabular\}.*?\\end\{tabular\}", en, flags=re.S)
main_tab, abl_tab, sys_tab = tabs

TR = {
    "Identity source": "原图直通", "Target exemplar": "目标范例",
    r"\textbf{Group 1 — Conditioning Filter ($Q_{32}$)}": r"\textbf{第 1 组：条件滤波器 ($Q_{32}$)}",
    r"\textbf{Group 2 — Draft \& A3 (Fixed P, $s=1.00$)}": r"\textbf{第 2 组：草稿与 A3（固定 P，$s=1.00$）}",
    r"\textbf{Group 3 — Capacity \& Specialization}": r"\textbf{第 3 组：容量与专用化}",
    r"\textbf{Group 4 — Same-Latent Decoder}": r"\textbf{第 4 组：同潜变量解码器}",
    r"\textbf{Notes}": r"\textbf{备注}", "Source-locked": "源锁定",
    r"$+40.27\text{pp}$ vs chroma": r"较色度起点 $+40.27$pp",
    r"$+2.13\text{pp}$ vs no A3": r"较无 A3 $+2.13$pp",
    "Source latent / chroma start": "源潜变量 / 色度起点", "E draft, no A3": "E 草稿，无 A3",
    r"\textbf{E draft + analytic A3}": r"\textbf{E 草稿 + 解析 A3}",
    "Target draft / wrong P condition": "目标草稿 / 错误 P 条件",
    "Wrong draft / target P condition": "错误草稿 / 目标 P 条件",
    "Smaller 22.3M P": "较小 22.3M P", "Shared single flow": "共享单一流",
    r"\textbf{Specialized E+P}": r"\textbf{专用 E+P}",
    "Full SD-VAE / WikiArt-tuned SD-VAE": "完整 SD-VAE / WikiArt 微调 SD-VAE",
    r"\textbf{Pruned \methoddec{} ($3.43\times$ decode)}": r"\textbf{剪枝 \methoddec{}（解码 $3.43\times$）}",
    r"\textbf{At $C=.50$: Top-1}": r"\textbf{$C=.50$ 时 Top-1}",
    "Raw CNX-S3 / PCA-32": "原始 CNX-S3 / PCA-32", "Whiten-32 (seeds 1 / 2)": "Whiten-32（种子 1/2）",
    r"\textbf{Stiefel $Q_{32}$ (seeds 1 / 2)}": r"\textbf{Stiefel $Q_{32}$（种子 1/2）}",
    r"\textbf{Params}": r"\textbf{参数量}", r"\textbf{Method}": r"\textbf{方法}",
    r"\textbf{Path}": r"\textbf{路径}", r"\textbf{Batch}": r"\textbf{批大小}",
    r"\textbf{Quality}": r"\textbf{质量}", "Qualified": "合格", "Gates unmet": "未达门限",
    "3060 pruned enc. / 1-branch": "3060 剪枝编码器 / 单分支",
}
for k, v in TR.items():
    main_tab, abl_tab, sys_tab = (x.replace(k, v) for x in (main_tab, abl_tab, sys_tab))

header = en[:en.index(r"\begin{abstract}")]
header = header.replace(r"\documentclass[10pt,doubleanonymous]{ieeeconf}", r"\documentclass[10pt,doubleanonymous]{ieeeconf}" + "\n" + r"\usepackage[UTF8,fontset=windows]{ctex}")
header = re.sub(r"\\title\{.*?\}\n", lambda m: "\\title{\\method：面向高速艺术风格迁移的混合生成双核架构}\n", header)
header = header.replace(r"{proposition}{Proposition}", r"{proposition}{命题}")
header = header.replace(r"\usepackage[capitalize,nameinlink]{cleveref}", r"\usepackage[capitalize,nameinlink]{cleveref}" + "\n" + r"\usepackage[hyphens]{url}")
header = header.replace(r"\crefname{equation}{}{}", r"\crefname{equation}{}{}" + "\n" + r"\crefname{figure}{图}{图}\Crefname{figure}{图}{图}\crefname{table}{表}{表}\Crefname{table}{表}{表}\crefname{section}{§}{§}\Crefname{section}{§}{§}\crefname{proposition}{命题}{命题}")
doc = header + r"""\begin{abstract}
高质量艺术风格迁移通常需要数秒的迭代扩散推理，而快速前馈模型难以同时兼顾保结构编辑与深度绘画重绘。我们提出 \textbf{\method}（\textbf{H}ybrid \textbf{E}fficiency--Performance \textbf{L}atent \textbf{I}nference with \textbf{O}rthogonalized \textbf{S}tatistics），一种无需测试时参考图的非对称混合双核流架构：将单步能效核（\methodecore{}）专用于轮廓忠实编辑，将多步性能核（\methodpcore{}）专用于深度艺术重绘。除独立执行外，\methodecore{} 还通过零参数解析校准（$\text{A}_3$）初始化 \methodpcore{}，以极小计算代价打破轨迹源锁定。在 StyleGallery 的内容水平（$C=0.6304$）下，\method{} 将 All750 目标风格 Top-1 从 $61.20\%$ 提升至 $70.55\%$（$+9.35$\,pp），同时保留其 $97.4\%$ 的 DINO 风格相似度，并将推理延迟从 $30.4$\,s 压缩至消费级 RTX~3060 上的 \textbf{$61.2/160.9$\,ms}（TensorRT FP16 B4；PyTorch B2/B4 为 $81.2/182.0$\,ms）。受控消融验证了紧凑混合生成的机理：匹配内容下 E+P 专用化比更大的 $58.04$M 统一流高 $+22.79$\,pp；固定 \methodpcore{} 权重下 \methodecore{} 草稿播种提升 $+40.27$\,pp；Stiefel 极分解商将 5 类源风格 Gram 探针从 $91.33\%$ 降至 $20.67\%$；剪枝 $78.5\%$ 解码器参数在相同潜变量上使 Top-1 最多提升 $+11.07$\,pp，解码提速 $3.43\times$。
\end{abstract}

\begin{figure*}[b]\centering
\includegraphics[width=0.98\textwidth]{figures/fig1_cleave_pareto.pdf}
\caption{\textbf{WikiArt All750 质量--速度前沿（$512\times512$）。}预烘焙的 \method{} 无需测试时参考图；RTX~3060 上独立 E（$61.2$\,ms TRT / $81.2$\,ms PyTorch）与 E$\to$A3$\to$P（$160.9$\,ms / $182.0$\,ms）覆盖高内容保持到强重绘。(a) DINO-C 对 DINO-S；(b) DINO-C 对 CSD Top-1（匹配 $C=0.6304$ 时较 StyleGallery 高 $+9.35$\,pp）；(c) 平衡风格迁移分数 BSS 对吞吐（对数轴）。}
\label{fig:page1}\end{figure*}

\section{引言}
艺术风格迁移在表现力重绘、几何保持与推理速度之间面临陡峭折中（图~\ref{fig:page1}）。在线参考扩散编辑器~\cite{chung2024style,gao2024styleshot,he2026stylegallery,seedream2025} 能生成丰富的笔触纹理，但需要测试时范例与每图 $5$--$30.4$\,s 的迭代注意力；反之，快速前馈方法~\cite{deng2022stytr2,hong2023aespa,park2020cut,liu2024samam,galor2026hist2style} 虽在 $0.2$--$3.0$\,s 运行，但 All750 目标 Top-1 上限仅 $50.53\%$（StyTr$^2$）或丢失结构保真。

为何不能直接放大单一快速流模型来弥合这一差距？受控缩放揭示了一个\textbf{缩放悖论}：将自配对单一流从 $3.16$M 扩到 $34.19$M 参数，无条件生成 Top-1 从 $36.67\%$ 升至 $49.33\%$，而跨风格编辑停滞不前（$19.87\%\to19.47\%$，源风格预测反而从 $58.4\%$ 恶化到 $71.2\%$）。即使扩至 $58.04$M，统一共享流在匹配内容 $C=.50$ 下也仅达 $61.06\%$ Top-1，而更小的 $55.67$M 混合双核流达到 $83.85\%$。同样，去掉 $78.5\%$ 解码器参数反而能在相同潜变量上使 Top-1 最多提升 $11.07$\,pp。单一同构管线中的额外容量保留了错误的信息——锁定在源初始化轨迹、二阶条件协方差与自然图像解码器先验上。

\textbf{不同的编辑区间需要不同的生成核心。}为在实时速度下达到扩散级风格化，我们提出 \textbf{\method}（图~\ref{fig:arch}，生成器+解码器 $66.33$M；常驻 $112.84$M；推理无参考图或 DINOv2）：
\begin{enumerate}
\item \textbf{非对称混合核架构（\methodecore{} 与 \methodpcore{}）：}将生成拆分为互补区间。轻度保结构编辑（$\lambda\le 0.75$）由 1-NFE \textbf{能效核（\methodecore{}，$11.13$M）}直接退出；强重绘则将 \methodecore{} 草稿经零参数解析校准（\textbf{A3}）初始化去掉 $64^2/32^2$ 源跳连的 6 步\textbf{性能核（\methodpcore{}，$44.54$M）}。固定 \methodpcore{} 权重下，\methodecore{} 草稿播种比源色度初始化高 $+40.27$\,pp。
\item \textbf{选择性信息过滤（Stiefel 条件与剪枝 \methoddec{}）：}为在不依赖昂贵迭代精修下阻断源风格泄漏，Stiefel 极分解商中和中心化特征 Gram 协方差（5 类探针 $91.33\%\to20.67\%$）并保留空间布局，配合离线画派风格库；输出端 $10.66$M 通道剪枝解码器（\textbf{\methoddec{}}）抑制自然纹理过度恢复，在相同潜变量上最多 $+11.07$\,pp Top-1 且解码快 $3.43\times$。
\item \textbf{高速质量--效率前沿：}在 WikiArt All750（$512\times512$）上，\method{} 在匹配内容下领先 StyleGallery $+9.35$\,pp Top-1，同时在消费级 RTX~3060 上以 \textbf{$61.2$--$160.9$\,ms}（TensorRT FP16）与 \textbf{$81.2$--$182.0$\,ms}（PyTorch）运行，并可迁移至中国山水画（图~\ref{fig:shanshui}）。
\end{enumerate}

\section{相关工作}
\textbf{风格--内容分离。}Gram 优化~\cite{gatys2016image,simonyan2014vgg}、AdaIN~\cite{huang2017arbitrary}、WCT~\cite{li2017universal} 利用特征统计；ArtFlow~\cite{an2021artflow} 处理重复风格化中的内容损失，我们关注与之互补的问题：单次编辑中残留的源风格。前馈方法~\cite{deng2022stytr2,hong2023aespa,park2020cut,galor2026hist2style,liu2024samam} 兼顾质量与效率，扩散方法~\cite{chung2024style,gao2024styleshot,he2026stylegallery,seedream2025,qwenimage21turbo} 提供表现力强的参考条件编辑。
\textbf{离线风格知识。}ArtBank~\cite{zhang2024artbank}、LSAST~\cite{zhang2024lsast}、SaMST~\cite{liu2024samst} 学习可复用风格表示；我们做的是配合选择性滤除的画派级编译，而非任意参考图匹配。
\textbf{潜变量传输与解码。}流匹配~\cite{lipman2022flow,liu2022rectified} 与潜变量桥~\cite{chadebec2025lbm,kim2024latentsb} 提供高效传输，我们考察 SDEdit 式起点~\cite{meng2021sdedit} 的源锁定；已有 VAE 压缩~\cite{sadat2024litevae,lin2023favae,molchanov2019importance} 面向重建，我们则检验解码器对风格化潜变量的响应。

\section{方法}
\method{} 将风格迁移组织为非对称双核传输系统（\methodecore{}$\to$A3$\to$\methodpcore{}），两端由两个选择性信息滤波器夹持：输入端的协方差中和条件滤波器与输出端的自然先验剪枝解码器。
\begin{figure*}[t]\centering
\includegraphics[width=0.97\textwidth]{figures/fig3_prism_architecture.pdf}
\caption{\textbf{\method{} 混合双核架构。}输入滤波器抑制源风格协方差并离线编译目标统计；混合生成双核对高内容编辑使用独立 1-NFE E-Core，对更强重绘经 E$\to$A3$\to$P 路由；输出滤波器以剪枝 S10B 解码，削弱自然纹理恢复。}
\label{fig:arch}\end{figure*}
源图 $x_s\in[0,1]^{3\times512\times512}$ 经冻结 SD-VAE~\cite{rombach2022high} 编码为 $z_s\in\R^{4\times64\times64}$，目标画派 $y_t\in\{1,\dots,5\}$。\method{} 可由 \textbf{E-Core} 独立输出保轮廓编辑，或由 \textbf{E-Core$\to$A3$\to$P-Core} 输出更强的绘画式合成，最后由 \textbf{S10B} 解码；两核分别针对各自工作区间训练，而非共用一个流。

\subsection{输入滤波器（条件）：Stiefel 极分解商与风格库}
\textbf{多尺度亮度结构（$C_{64},Y_{16}$）。}取 BT.601 灰度 $Y$ 下采样到 $64\times64$，局部残差 $\Delta_kY=Y_{64}-\mathcal A_k(Y_{64})$（$k\in\{5,13\}$），局部对比度归一化为
\begin{equation}\mathrm{LCN}_k(Y_{64})=\tfrac13\mathrm{clip}\!\left(\frac{\Delta_kY}{\sqrt{\max(\mathcal A_k(\Delta_kY^2),\delta_0)}+\varepsilon_k},-3,3\right),\quad\delta_0=10^{-8}.\label{eq:lcn}\end{equation}
它与第 95 百分位 Sobel 图、RMS Laplacian 图堆叠为 E-Core 的 $C_{64}\in[-1,1]^{4\times64\times64}$，池化为 $16\times16$ 的 $\mathrm{LCN}_3(Y_{16})$ 供 P-Core 使用。

\textbf{ConvNeXt-S3 Stiefel 极分解商（$Q_{32}^{\mathrm{cnx}}$）。}在第 3 阶段截断 ImageNet 预训练 ConvNeXt-Tiny~\cite{liu2022convnext}（$12.35$M，步长 16 处 $D=384$），输入 $256\times256$ 灰度 $[Y,Y,Y]$，得到 token $P_{\mathrm{cnx}}\in\R^{384\times256}$，不使用 DINOv2。用训练集主成分基 $W_{32}^{\mathrm{cnx}}\in\R^{384\times32}$ 得到空间中心化坐标 $Z=(W_{32}^{\mathrm{cnx}})^\top P_{\mathrm{cnx}}(I_N-\tfrac1N\mathbf1\mathbf1^\top)\in\R^{32\times N}$（$N=256$）。普通 PCA 或对角白化保留了非对角相关，线性 5 类 Gram 准确率仍达 $95.0\%\text{--}95.67\%$，即仍泄漏源风格。极分解投影~\cite{higham1986polar} 可切断这条二阶通道：
\begin{proposition}[Stiefel 极分解投影与二阶 Gram 中和]
设 $Z\in\R^{32\times N}$（$N\ge32$）行满秩，紧 SVD 为 $Z=U\Sigma V^\top$。则
\begin{equation}Q_{32}^{\mathrm{cnx}}(x)=\sqrt N\,UV^\top=(ZZ^\top/N)^{-1/2}Z\label{eq:stiefel-q}\end{equation}
是满足零空间均值（$Q\mathbf1=\mathbf0$）与单位样本 Gram 协方差（$\frac1NQQ^\top=I_{32}$）的、离 $Z$ 的 Frobenius 距离最近的唯一矩阵。
\end{proposition}
该投影对源条件逐样本做对称白化后重排为 $32\times16\times16$；部署用 10 步 Newton--Schulz 迭代（NS10，相对精确 FP32 SVD 的 RMSE 为 $5.12\times10^{-5}$，650 样本）。Gram 探针 $91.33\%\!\to\!20.67\%$（接近 $20\%$ 随机水平），空间探针仍为 $76.33\%$。

\textbf{预烘焙风格库。}目标描述子由 27 维 Oklab 统计、6 个 Haar 子带对数能量比和 384 维 RGB ConvNeXt-S3 均值拼成（$f_{417}\in\R^{417}$），由训练画作编译成画派级统计，免去测试时选范例。评测检查点在八个离线子流派原型间路由；冻结权重审计另测其类均值。

\subsection{混合生成双核（传输）：源锁定与专用 E$\to$A3$\to$P}
\textbf{歧义下的后验集中。}在自配对流~\cite{lipman2022flow} 上做 SDEdit~\cite{meng2021sdedit}，从 $z_{\tau_0}=(1-\tau_0)\epsilon+\tau_0z_s$ 起步，在 $y_t\ne y_s$ 的条件下积分。用有效混合分布 $\tilde{\Prob}_{y_t}=(1-\eta)\Prob_{y_t}+\eta\Prob_{\mathrm{amb}}$ 刻画条件不完美（$\Prob_{\mathrm{amb}}$ 在 $z_s$ 附近有正质量；这是示意模型，不是标签丢弃导出的恒等式），其后验均值为
\begin{equation}\hat z_{\tau_0}(y_t)=\frac{\int z\exp\!\big(-\frac{\norm{z_{\tau_0}-\tau_0z}_2^2}{2(1-\tau_0)^2}\big)d\tilde{\Prob}_{y_t}(z)}{\int\exp\!\big(-\frac{\norm{z_{\tau_0}-\tau_0z}_2^2}{2(1-\tau_0)^2}\big)d\tilde{\Prob}_{y_t}(z)}.\label{eq:posterior-lock}\end{equation}
$\tau_0\to1$ 时似然越发偏向 $z_s$ 附近；若目标支撑与该邻域分离，其似然按 $\tau_0^2/(1-\tau_0)^2$ 缩放的平方距离指数衰减，残余的类源质量就能主导后验。因此应在 P 精修前先用 E 把起点推向目标分布，表~\ref{tab:ablation} 的固定 P 实验检验了这一点。

\textbf{1) 独立高内容 E-Core（$11.13$M，1-NFE）。}对保结构编辑（$\lambda\in[0,1]$，默认 $\lambda\le0.75$），E-Core 单次前向、不经 P-Core。$\operatorname{Align}_C$ 把潜变量色度移向目标类，$g(\lambda)=\operatorname{clip}(1-0.8\lambda,0,1)$，输入门随 $\lambda$ 增大逐步释放源亮度与 $C_{64}$：
\begin{equation}\begin{aligned}z_0&=z_s+0.35\lambda\big(\operatorname{Align}_C(z_s,y_t)-z_s\big),\\ z_{\mathrm E}&=z_0+\lambda\Delta_{\theta_{\mathrm E}}\!\left([z_0,gP_Yz_s,gC_{64},0.12\lambda\epsilon],Q_{32}^{\mathrm{cnx}},y_t,\lambda\right).\end{aligned}\label{eq:ecore}\end{equation}
训练用 $80\%$ 跨画派配对（高内容、高风格端点及插值强度）和 $20\%$ 同画派恒等配对。令 $z^*$ 为配对潜变量教师目标，E 的目标为潜变量回归、解码后风格与结构项以及逐步加权的投影判别器之和：
\begin{equation}\begin{aligned}\mathcal L_{\rm lat}&=\mathbb E\big[w_{\rm L1}(\lambda)\operatorname{SmoothL1}_{.06}(z_{\rm E},z^*)\big]+0.20\mathcal L_{\rm Haar}^{\rm LH,HL,HH},\\ \mathcal L_{\rm E}&=\mathcal L_{\rm lat}+0.38\mathcal L_{\rm pix}+w_{\rm adv}(t)\mathcal L_{\rm adv}.\end{aligned}\label{eq:e-loss}\end{equation}
潜变量权重随强度上升而下降，避免强编辑被潜变量平均；解码损失包含特征矩、块统计、灰度自相似和源布局 LCN。残差结构保证 $\lambda=0$ 时 $z_{\mathrm E}=z_s$，直接旁路源图则给出精确像素恒等。

\textbf{2) 零参数解析 A3 校准。}路由到 P-Core 时，A3 按类别级目标矩校准 $z_{\mathrm E}$。设亮度轴 $\hat w_Y$，$P_Y=\hat w_Y\hat w_Y^\top$，$P_C=I_4-P_Y$，$G_{4.5}$ 为 $19\times19$ 高斯核：
\begin{equation}\begin{aligned}L_{\rm low}&=G_{4.5}*(P_Yz_{\rm E}),\quad L_{\rm high}=P_Yz_{\rm E}-L_{\rm low},\\ z_{\rm A3}&=L_{\rm high}+\hat w_Y\mathcal M_Y(\hat w_Y^\top L_{\rm low};y_t)+P_C\mathcal M_C(P_Cz_{\rm E};y_t).\end{aligned}\label{eq:a3}\end{equation}
$\mathcal M_Y,\mathcal M_C$ 沿亮度轴和各色度通道匹配目标类的均值与标准差；高频亮度被保留，所路由的子流派向量另作为 P-Core 的条件。

\textbf{3) 专用重绘 P-Core（$44.54$M，名义 6 步 / 28 次 P 评估）。}P-Core 用噪声到数据的流匹配，在目标画作配对上训练，并对高 $\tau$ 近数据样本加稀疏风格/端点损失。它去掉全部 $64^2/32^2$ 源结构跳连，仅在 $16\times16$ 瓶颈注入 $(Y_{16},\gamma Q_{32}^{\mathrm{cnx}})$，并用四分支解耦 CFG：
\begin{equation}v_{\mathrm{CFG}}=v_{00}+w_c(v_{0c}-v_{00})+w_s(v_{sc}-v_{0c})+w_{sp}(v_{s0}-v_{00}).\label{eq:pcore-cfg}\end{equation}
含中点首步时，名义 6 步 DPM-2M~\cite{lu2025dpmsolverpp} 共 \textbf{7 次四分支批量前向}（$28$ 次条件 P 评估 $+1$ 次 E 评估 $=29$ 次流评估）。E 作为独立路径使用到 $\lambda=0.75$，E$\to$P 单独选取，二者工作区间重叠；在共享设置 $\lambda=s=0.60$ 下输出差异 RMSE $=0.1935$。

\subsection{输出滤波器（解码）：解码器不是中性的渲染器}
完整 SD-VAE（$49.49$M）会把风格化潜变量拉回自然纹理：在四个相同潜变量点上，其输出的 Haar-HH 能量是 S10B 的 $1.78\text{--}2.03\times$，$s=1.00$ 时 All750 目标 Top-1 为 $64.00\%$，S10B 为 $75.07\%$（表~\ref{tab:ablation}）。可见传输轨迹固定时，解码器仍会改变风格判定。

Taylor 通道剪枝~\cite{molchanov2019importance} 去掉 $78.5\%$ 的解码器参数，得到 \textbf{S10B}（$10.66$M，宽度 $[64,128,192,256]$）；L1+LPIPS 恢复保留重建能力，但不恢复全部自然高频。直接在 WikiArt 上微调完整解码器在同一点只有 $68.67\%$ 且高频过度平滑，选择性剪枝为 $75.07\%$。\method{} 全部结果使用剪枝解码器，其独立解码也快 $3.43\times$。

\section{实验}
\subsection{基准与评测协议}
在 $512\times512$、五个画派（$5{,}000$ 张训练画作，每画派 $1{,}000$ 张）上评测：早期文艺复兴（ER）、印象派（Imp）、极简主义（Min）、洛可可（Roc）、浮世绘（Uki）。冻结的 All750 基准把 $150$ 张源图与全部五个目标配对（600 个跨画派任务 + 150 个同画派任务），图~\ref{fig:page1}、表~\ref{tab:main}、表~\ref{tab:ablation} 均使用该范围。冻结裁判计算 CSD-ViT-L~\cite{somepalli2024csd} 5 类目标 Top-1（$T$）、DINOv2-small~\cite{oquab2023dinov2} 相对于目标范例的风格相似度（$S$）与相对于源图的内容相似度（$C$）、CLIP-S~\cite{radford2021clip} 与 LPIPS~\cite{zhang2018unreasonable}。同时报告平衡风格迁移分数 $\mathrm{BSS}=-\tfrac{1}{5}\ln\!\big(\tfrac{1}{3}(e^{-5\tilde{C}}+e^{-5\tilde{S}}+e^{-5\tilde{T}})\big)$，即在恒等基线（$S_0=0.411641, T_0=0.20$）之上对尺度校准内容 $\tilde{C}=C$、风格增益 $\tilde{S}=(S-S_0)/0.25$（近似观测到的 DINO-S 跨度）与特异性增益 $\tilde{T}=(T-T_0)/(1-T_0)$ 取等权重软最小值（$\beta=5$）。StyleShot 有 $745/750$ 个有效输出，Seedream~4.5 有 $720/750$，Qwen-Img-2.1T 为 $750$。

\begin{table*}[t]\centering\scriptsize
\caption{\textbf{$512\times512$ 下 All750 WikiArt 对比。}Ref.\ 表示测试时参考图，\method{} 使用离线画派库；参数量含冻结 VAE 编码器与 ConvNeXt-S3。非锚点结果中最佳/次佳分别用粗体/下划线标出，并列共享名次。$^*$ 为 RTX~3060 TensorRT FP16 B4 耗时（PyTorch B2/B4：$81.2/182.0$\,ms；B1：$111.8/221.4$\,ms），其余采用各方法报告设置。}
\label{tab:main}
\resizebox{\textwidth}{!}{%
""" + main_tab + r"""}
\end{table*}

\subsection{高速混合谱系与外部基线对比}
表~\ref{tab:main} 与图~\ref{fig:page1} 展示了 All750 的质量--速度折中。在消费级 RTX~3060 上，独立 \methodecore{} 的 TensorRT FP16 仅需 $61.2$\,ms（PyTorch $81.2$\,ms）：$\lambda=.50$ 在 $.3478$ LPIPS 下保持 $.8405$ DINO-C；$\lambda=.75$ 达 $55.87\%$ Top-1 与 $.7633$ DINO-C，两项均优于 StyTr$^2$（$3{,}040$\,ms）与 Seedream~4.5（$20{,}000$\,ms）；$\lambda=.90$ 达 $64.27\%$ Top-1 与 $.7079$ DINO-C，以 $497\times$ 更低延迟在两轴超越 StyleGallery（$30{,}400$\,ms）。经由 E$\to$A3$\to$P 路由在 TensorRT 上耗时 $160.9$\,ms（PyTorch $182.0$\,ms），$s=1.00$ 时达 $74.67\%$ Top-1，$s=1.50$ 时达 $92.40\%$（$.6047$ DINO-S）。关键在于，在对齐 StyleGallery 内容水平（$C=.6304$）时，插值 \method{} P 达到 \textbf{$70.55\%$ Top-1} 与 \textbf{$.5645$ DINO-S}——以约 \textbf{$189\times$ 更快}的推理速度取得 \textbf{$+9.35$\,pp Top-1 优势}，同时保留其 \textbf{$97.4\%$} 的 DINO-S。在 BSS 上，E$\to$P（$s=1.00$）以 $0.6396$ 居全表第一（StyleGallery 为 $0.5944$）。

\begin{figure*}[t]\centering
\includegraphics[width=0.99\textwidth]{figures/fig5_qualitative.pdf}
\caption{\textbf{WikiArt 视觉对比。}源图、目标风格范例，以及匹配的洛可可$\to$印象派、早期文艺复兴$\to$浮世绘输出（含 Seedream、StyleShot、StyleGallery、Qwen-Img-2.1T、StyleID 与 \method{} E/P）。}
\label{fig:qualitative}\end{figure*}

\subsection{受控机制消融}
表~\ref{tab:ablation} 整理四个受控机制，每组使用各自检查点与种子基线；图~\ref{fig:mechanism} 给出三项关键对比，图~\ref{fig:qualitative} 展示视觉工作范围。
\begin{figure}[t]\centering
\includegraphics[width=\columnwidth]{figures/fig4_mechanism_contrasts.pdf}
\caption{\textbf{为什么混合双核生成与选择性过滤有效。}(a) E-Core 播种打破轨迹源锁定（固定 P 权重）；(b) 匹配 DINO-C 下混合 E+P 核优于更大的共享流；(c) 剪枝解码器在相同潜变量上避免自然纹理恢复。数值来自表~\ref{tab:ablation}。}
\label{fig:mechanism}\end{figure}
\begin{enumerate}
\item \textbf{条件滤波器。}源图探针集上，Stiefel $Q_{32}$ 把 5 类 Gram 泄漏由 $91.33\%$ 降到 $20.67\%$；All750 上 $s=1.00$ 时，两个 P 训练种子的 Top-1 分别比白化高 $+3.47/+5.60$\,pp。
\item \textbf{草稿播种与解析 A3。}固定 P 权重、噪声与 $s=1.00$ 调度，E 草稿使 Top-1 由 $31.73\%$（源色度起点）升到 $72.00\%$，A3 再到 $74.13\%$；仅换草稿标签或仅换 P 标签，Top-1 分别降 $52.27$ 与 $12.80$\,pp，二者作用互补。
\item \textbf{容量、训练时长与双核专用化。}同样 3{,}500 步，P 由 $22.29$M 加宽到 $44.54$M，$s=1.50$ Top-1 由 $78.93\%$ 升到 $93.07\%$；匹配 $C=.50$ 时 $58.04$M 共享流为 $61.06\%$，专用 E+P 为 $83.85\%$。
\item \textbf{解码器先验。}相同风格化潜变量上，$10.66$M S10B 相比 $49.49$M SD-VAE 在 $s=.85/1.00/1.50$ 分别 $+6.40/+11.07/+7.73$\,pp，解码快 $3.43\times$；$s=1.00$ 时也优于完整 WikiArt 微调解码器（$75.07\%$ 对 $68.67\%$）。
\end{enumerate}
\textbf{选择性遗忘的进一步证据。}补充材料的冻结权重减法审计显示，匹配内容下类均值风格库比场景路由原型的 Top-1 高 $+2.11$ 至 $+2.49$\,pp；高重绘强度下剪掉 P 的结构输入还能进一步提升目标特异性。这说明训练后仍能定位可移除的源信息，且不改变主表检查点。

\begin{table*}[t]\centering\scriptsize
\caption{All750 受控 WikiArt 机制实验，每组使用匹配对照。第 4 组单独对存储的潜变量重新解码，其 S10B 读数与主表输出是不同的评测导出。}
\label{tab:ablation}
\resizebox{\textwidth}{!}{%
""" + abl_tab + r"""}
\end{table*}

\section{泛化与讨论}
\begin{figure}[t]\centering
\includegraphics[width=0.98\columnwidth]{figures/fig4_shanshui_comparison.pdf}
\caption{\textbf{中国山水照片迁移。}水墨、浅绛、青绿三种画法的匹配对比；照片插图为三个外部方法所用的参考图，\method{} 只接收子风格标签。}
\label{fig:shanshui}\end{figure}
\textbf{中国山水照片迁移。}我们为水墨、浅绛、青绿重新训练双核设计，图~\ref{fig:shanshui} 在相同源图与子风格上与三种参考条件方法对比，示例涵盖云绕山峰、江峡与山间建筑周围的植被。
\textbf{未见源画家。}在作品互不相交的 Holdout-750 上，两个训练种子 $s=0.85$ 的 Top-1 为 $65.73/65.47\%$（DINO-C $0.7154/0.7141$）。在 Artist-Holdout-750（$38$ 位未见源画家）上，闭集 \method{} 在 $s=0.85$ 为 $63.07\%$，$s=1.00$ 为 $72.13\%$（错误目标标签下 $11.33\%$），匹配内容下领先 StyleGallery $10.24$\,pp（bootstrap 区间 $[6.81,13.44]$\,pp），BSS 为 $0.6516$ 对 $0.5288$。
\textbf{分布编译与开放参考扩展。}一个画派是一个分布而非一幅画；离线聚合估计跨画作均值，不继承某一范例的色调与母题偏差。开放参考原型 \methodone{}（用风格编码器在其余 $131$ 个 WikiArt 画派上训练）在未见 Core-5 任务上达 $61.20\%$ Top-1；匹配 $C=.6304$ 时为 $55.54\%$ Top-1、DINO-S $.5181$，闭集系统为 $70.55\%$ 与 $.5645$。面向新画派的少样本编译是自然的下一步。

\section{效率与结论}
\begin{table}[t]\centering
\caption{RTX~3060 上预热后的 RGB 到 RGB 部署。}
\label{tab:system}
""" + sys_tab + r"""
\end{table}
\textbf{硬件部署（表~\ref{tab:system}）。}RTX~3060 上优化 PyTorch 达到 $81.2/182.0$\,ms 每图（B2/B4；B1 为 $111.8/221.4$\,ms），通过全部六项完整基准质量门；通过质量门的 TRT FP16 达到 $61.15/160.87$\,ms（B4）。编码器剪枝与单分支 CFG 未通过质量验收。

\textbf{结论。}\method{} 通过非对称混合双核流（E-Core 负责高效保结构编辑，P-Core 负责强重绘），并辅以 Stiefel 条件与紧凑解码打破源风格泄漏，在 RTX~3060 上达到 $61.2$--$160.9$\,ms 的 TensorRT FP16 推理速度（PyTorch $81.2$--$182.0$\,ms）。匹配内容的 All750 结果表明，专用化与选择性剪枝在无需测试时参考图下推进了质量--效率前沿。

\bibliographystyle{IEEEtran}
\bibliography{refs}
\end{document}
"""
(ROOT / "paper_zh.tex").write_text(doc, encoding="utf8", newline="\n")
print("wrote paper_zh.tex")
