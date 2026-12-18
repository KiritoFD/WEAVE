# 书法 S4 推理基础设施优化与实测（2026-12-18）

## 范围与结论

对象：CalliVAE C4 双正则 VAE 重训的 S4（100K steps，serving ckpt `runs/calli/calli_c4_serving.pt`），部署在 3090（RTX 3090 24GB，torch 2.7.1+cu126）。

结论（**实测**）：

| 方案 | 单步 UNet | 20 步整段 | 落盘 | 冷启动 | 输出一致 |
|---|---:|---:|---|---:|---|
| T0 PyTorch Eager | 18.1 ms | 900 ms | — | — | 基准 |
| T1 CUDA Graph（整段采样） | — | **183–219 ms** | 否 | capture 4.9 s | bit-exact |
| T1 + VAE decode | — | **212–249 ms** | 否 | capture 4.9 s | bit-exact |
| T2 AOTInductor（UNet package） | **7.29 ms** | 未测整段 | 是（`.pt2`） | **load 0.52 s** | max_diff 0.0045 |
| T3 TensorRT（UNet engine） | **6.86 ms** | **276 ms** | 是（`.engine`） | load 7.6 s | mean_abs 0.003 |
| T4 TensorRT + CUDA Graph | 未测 | 未测 | 部分 | 未测 | 未测 |

- 稳态最快：**T1 CUDA Graph 212 ms/字（约 4.7 字/秒）**，比 eager 快约 4×，且 bit-exact。
- **冷启动最快：T2 AOTInductor，package 加载仅 0.52 s**（编译 51.9 s 离线完成），单步 7.29 ms（2.43× eager），且落盘持久化。
- 落盘次优：**T3 TensorRT 276 ms/字（约 3.6 字/秒）**，engine 持久化，单步 UNet 比 eager 快 2.64×，但整段略慢于 graph（Python 循环仍在，且 fp16 vs bf16 有微小数值差）。
- **显存关键发现：CUDA Graph 峰值 11,418 MiB（比基线 +10.7 GB 私有池），而 AOT 仅 +97 MiB、TRT +0 MiB**。Graph 在服务进程（已加载多模型+参考特征）中频繁 OOM 的根因就是这笔私有池；TRT/AOT 在显存受限时稳定启动，这是 TRT/AOT 的核心价值，而非单纯稳态速度。
- 20 步与 50 步生成质量无实质差异（val ink-SSIM 0.5169 vs 0.5173，LPIPS 0.2375 vs 0.2368），服务默认步数改为 20。50 步 CUDA Graph 因 activation 链过长在 24GB 上 OOM，不可行。

### 峰值显存实测（3090，model+VAE 常驻）

| 后端 | baseline | 加载后 | 推理后 | 额外占用 |
|---|---:|---:|---:|---:|
| CUDA Graph（20 步） | 760 MiB | 11,416 MiB | 11,418 MiB | **+10.7 GB** |
| AOTInductor | 760 MiB | 760 MiB | 857 MiB | +97 MiB |
| TensorRT | 760 MiB | 760 MiB | 760 MiB | 0 |

## 关键工程发现

### 0. CFG 合批（S 级实测）

`forward_with_cfg` 的 CFG≠1 路径把 cond/null 拆成两次串行 forward。改为 `[x;x]` 拼成 B2 一次 forward 再 chunk，20 步 CFG=2 从 2238ms 降到 1129ms（**1.98×**），数值 mean_abs 0.001、max_abs 0.035。实现见 [cfg_batched.py](../../../tools/calligraphy_vae/cfg_batched.py)，已接入 pred50k 服务（CFG>1 时启用，CFG=1 走原路径）。

注意 `app_s4.py` 的 legacy 路径仍有 `float(t_val)` GPU 标量同步（L710-711），但当前 pred50k 服务走 `flow_matching.ddim_sample_loop`（t_batch 已提到循环外），无此问题；legacy 路径的同步仍待修。

### 1. CUDA Graph 缓存 key 的正确写法（bug 根因）

`model.forward_with_cfg` 是 bound method，每次属性访问都会生成新对象：`id(model.forward_with_cfg)` 每次不同。最初用 `id(forward)` 作缓存 key，导致每次请求都重新 capture → 显存耗尽 → 降级 eager，服务里实测 3.8 s/字（graph 实际未生效）。

修复：用 `id(forward.__self__)`（底层模块）作 key，一个模块一个 graph，跨请求复用。修复后服务日志确认 `graph=True`，采样段 CPU 时间接近 0（replay 异步 launch）。

### 2. CUDA Graph 不能跨进程序列化（但常驻进程只需捕获一次）

CUDA Graph 记录 kernel 启动参数、权重/中间张量的显存地址、kernel 依赖与 CUDA context 资源；进程退出后地址失效，不能直接存盘再 replay。正确做法是**常驻服务进程启动时捕获一次，之后所有请求 replay**——服务已这样做（`grep -c "graph captured" frames.log = 1`）。

若要真正跨进程持久化 graph，需要 Foundry（VMM 固定虚拟地址 + kernel 二进制持久化，论文 arXiv:2604.06664）或 NVIDIA Snapshot 这类机制；本项目规模（小模型、单 graph、capture 仅 4.9s）不值得引入。

### 3. TensorRT 的价值在持久化而非冷启动速度

本机 graph capture 仅 4.9s，反而比 TRT engine load 7.6s 快。但 TRT 把编译/调优结果落盘，无运行时 capture；对更大模型或更多 graph 场景（LLM）优势才明显。T3 的整段 276ms 慢于 T1 的 212ms，因 Python 的 20 步循环仍在（每次 launch 一个 TRT engine）且未叠加 graph。

### 4. 拆解：延迟不在单步算子

- eager 单步 UNet 18.1 ms，20 步 ≈ 900 ms（含 VAE decode ~30–70 ms）。
- torch.compile（单步，reduce-overhead）对整段 20 步无收益（1800 ms vs 1786 ms）——瓶颈是 Python 循环与 kernel launch，不是单步算子。
- TensorRT 单步 6.86 ms（2.64×），说明算子层还有空间，但整段收益被 Python 循环吃掉。
- CUDA Graph 一次 CPU 调用调度全部 20 步 kernel，因此最有效。
- 50/100 步 graph capture OOM：graph 需要为每一步的 activation 预留私有显存池，20 步池已占约 12GB，24GB 卡无法容纳更长链。

### 5. 服务端到端延迟的构成

gradio `/render` 端到端约 4 s/字，但纯推理（服务内 `render_char`）graph 命中后采样段 CPU 时间 ~0 ms、整段管线 212–249 ms。剩余时间来自 reference sheet 拼图、poster 生成、gradio 状态更新与客户端往返，**不是模型推理**。

## 实测方法

- 服务进程内预捕获：模型加载后、VAE/参考特征加载前，显存干净时 capture `(cfg=1, steps=20)` 一次；其他配置（cfg≠1、steps≠20、heun 以外）自动 fallback eager。
- bit-exact 验证：graph 输出与 `FlowMatching.ddim_sample_loop` 的 latent 最大绝对差 0.0，VAE decode 后 RGB 最大绝对差 0.0。
- TensorRT：`torch.export.export(strict=False)` 导出固定 shape 的 denoiser（`x[1,4,32,32]` + `t/y_callig/g/y_script`），`torch_tensorrt.dynamo.compile(fp16, workspace=2GB)` 编译，`torch_tensorrt.save` 落盘 `s4_unet.pt2`。
- 精度差：TRT fp16 vs eager bf16，单步 max_diff 0.038；整段 RGB mean_abs 0.003、max_abs 1.77（局部离群）。若需严格一致应统一精度或做逐任务比对。

## 环境与服务状态

- 3090 为腾出显存停掉 qwen 服务（VRAM 23GB→1.2GB）。
- 书法服务 gradio `pred50k` 在 tmux `pred50k`，端口 7862；加载 pred50k(cuda)/110k(cpu)/calli_c4(cuda)，默认模型已切到 `calli_c4`，默认 steps=20、CFG=1。
- cloudflared quick tunnel 曾因 429 限流失效，公网 URL 问题单独处理（见后续记录）。
- 相关实现：[graph_sampler.py](../../../tools/calligraphy_vae/graph_sampler.py)、[bench 脚本见 docs/experiments/callivae/ 的评测记录]。

## 下一轮 Infra 实验矩阵（I0–I7）

基于 S 级优先级（消除同步 / CFG 合批 / inference-only 产物 / TRT-AOT 无 Graph）与实测显存账，规划：

| Arm | 优化内容 | 状态 |
|---|---|---|
| I0 | 当前线上实现（eager + graph 可选） | 已测 baseline |
| I1 | 去除 GPU 标量同步、CFG 合批（B2 一次 forward）、decoder 常驻 | **CFG 合批已实现并实测：CFG=2 时 1.98×（2238→1129ms，mean_abs 0.001）；pred50k 路径无 GPU 标量同步；decoder 未重复加载** |
| I2 | I1 + 条件预计算（STD/embedding/timestep）+ 静态 GPU Buffer | 待做 |
| I3 | I2 + 整段 PyTorch CUDA Graph | 已部分测（+10.7GB 显存，OOM 风险） |
| I4 | I2 + AOTInductor（无 Graph） | 单步已测（7.29ms / load 0.52s / +97MiB），整段待做 |
| I5 | I2 + TensorRT（无 Graph） | 单步已测（6.86ms / load 7.6s / +0MiB），整段 276ms 已测 |
| I6 | I5 + 小粒度 Heun Step Graph（非整段 50 步） | 待做，推荐方向替代整段 graph |
| I7 | TensorRT-RTX + Runtime Cache | 待做 |

I1 的具体源码问题（app_s4.py / pred50k.py）：`float(t_val)` 强制 GPU 标量回读同步；CFG 条件/无条件分支串成两次 forward（应 cat 成 B2 一次）；每字重复 `decoder.load_state_dict()`。这些与模型质量无关，应先于 TRT/AOT 处理。

**回本点**：Graph capture 4.9 s，每字相对 eager 省 ~688 ms → 约 7 字回本（本机实测；远小于一般 LLM 场景的 100 字）。但 Graph 的 +10.7GB 私有池是硬约束——显存不充裕时 TRT/AOT 是唯一稳定选择。

## 最终架构建议

磁盘部署产物（inference-only，不再用含 optimizer/EMA/delta 的训练 ckpt 作服务入口）：

```
deployment/pred50k/
  manifest.json
  inference.safetensors      # EMA + decoder, no optimizer
  velocity_b1.engine / velocity_b2.engine / velocity_b8.engine
  decoder_b1.engine / decoder_b8.engine
  velocity.pt2               # AOTInductor package
  timing.cache
```

统一 inference runtime：静态 GPU buffer + 无 Graph 快速推理（AOT/TRT），可选小粒度 Heun Step Graph；服务器长期在线常驻 engine+graph，本地频繁启动优先 AOT/TRT 无 Graph；B1 逐字、B4/B8 整句、B16/B32 批量生成。

## 未实测项声明

- T2 整段管线（AOT UNet ×20 + VAE decode）延迟未测；AOT 单步 7.29ms 推得整段约 150–250ms，但**未验证**。
- I1 的 CFG 合批 / 条件缓存收益未测。
- TRT-RTX Runtime Cache、Foundry 均未测；当前规模 capture 仅 4.9s，Foundry 收益不足以覆盖适配成本。
- INT8/INT4 量化暂缓（模型本身不大，固定开销更值得优化）。

