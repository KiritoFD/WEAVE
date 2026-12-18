# 书法 S4 推理基础设施优化与实测（2026-12-18）

## 范围与结论

对象：CalliVAE C4 双正则 VAE 重训的 S4（100K steps，serving ckpt `runs/calli/calli_c4_serving.pt`），部署在 3090（RTX 3090 24GB，torch 2.7.1+cu126）。

结论（**实测**）：

| 方案 | 单步 UNet | 20 步整段 | 落盘 | 冷启动 | 输出一致 |
|---|---:|---:|---|---:|---|
| T0 PyTorch Eager | 18.1 ms | 900 ms | — | — | 基准 |
| T1 CUDA Graph（整段采样） | — | **183–219 ms** | 否 | capture 4.9 s | bit-exact |
| T1 + VAE decode | — | **212–249 ms** | 否 | capture 4.9 s | bit-exact |
| T2 AOTInductor | 未测 | 未测 | 是 | 未测 | 未测 |
| T3 TensorRT（UNet engine） | **6.86 ms** | **276 ms** | 是 | load 7.6 s | mean_abs 0.003 |
| T4 TensorRT + CUDA Graph | 未测 | 未测 | 部分 | 未测 | 未测 |

- 稳态最快：**T1 CUDA Graph 212 ms/字（约 4.7 字/秒）**，比 eager 快约 4×，且 bit-exact。
- 落盘最快：**T3 TensorRT 276 ms/字（约 3.6 字/秒）**，engine 持久化，单步 UNet 比 eager 快 2.64×，但整段略慢于 graph（Python 循环仍在，且 fp16 vs bf16 有微小数值差）。
- 20 步与 50 步生成质量无实质差异（val ink-SSIM 0.5169 vs 0.5173，LPIPS 0.2375 vs 0.2368），服务默认步数改为 20。50 步 CUDA Graph 因 activation 链过长在 24GB 上 OOM，不可行。

## 关键工程发现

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
- 相关实现：[graph_sampler.py](../../../../tools/calligraphy_vae/graph_sampler.py)、[bench 脚本见 docs/experiments/callivae/ 的评测记录]。

## 后续建议（未实测，不作为结论）

- T2 AOTInductor：导出整个采样 loop 或 denoiser，落盘 `.pt2`，可能兼顾持久化与接近 graph 的稳态；优先级高、迁移成本低。
- T4 TensorRT + CUDA Graph：把 TRT engine 整段 capture 进 graph，可能超过 T1，需验证。
- Foundry / Persistent Megakernel：面向更大规模或极致性能，当前规模收益不足以覆盖适配成本。
