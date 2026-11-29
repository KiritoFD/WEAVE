# Sparse16 E+R1 对照 P-Core：诚实结论

**结论：E+R1 没有超过 P-Core，一个点都没有。** 最优臂 `P4_EA75_R1` 的 CSD Top-1 与
P-Core `s=0.75` 完全相同（Cross600 均 55.67%），但内容与风格同时更差，被单个 P-Core
点严格支配。本目录的三联图是论文图（`protocol_comparison/plot.py`）的副本，星形点仅作
参考，**不进入联合前沿**；箭头标注的基准是同起点的 E λ=0.75，不是 P-Core。

## 数值（缓存 comparison.json，S10 裁判，750 任务）

### Cross600

| 臂 | DINO-C | DINO-S | Top-1 | vs P-Core 插值（同内容） |
|---|---:|---:|---:|---|
| E λ=0.75（起点） | 0.7204 | 0.4671 | 45.33% | — |
| **EA75+R1（最优）** | 0.6681 | 0.4848 | 55.67% | Top-1 −1.16pp，S −0.034；被 P s=0.75（0.6875 / 0.5101 / 55.67%）严格支配 |
| E75+R1 D12K1 | 0.6749 | 0.4778 | 51.83% | Top-1 −4.59pp，S −0.038 |
| E75+R1 D18K1 | 0.6381 | 0.4814 | 54.17% | Top-1 −5.22pp，S −0.049 |

### All750

| 臂 | Top-1 | vs P-Core 插值（同内容） |
|---|---:|---|
| EA75+R1 | 64.27% | −0.22pp，S −0.027 |
| E75+R1 D12K1 | 61.47% | −2.55pp，S −0.027 |
| E75+R1 D18K1 | 63.07% | −2.76pp，S −0.039 |

两个平面（C–S、C–Top-1）里 E+R1 都不产生新的非支配点：P∪E 联合前沿在加入这些臂前后
完全不变。

## 真正验证了什么（E-Core 内部机制，不是 P-Core 级突破）

- 同起点因果提升：E λ=0.75 加单步 R1，Top-1 45.33%→55.67%（+10.3pp，配对 CI 排除 0），
  代价是内容 C 0.7204→0.6681。终点恰好落在 P-Core 已有曲线上，没有越过它。
- 一步优于多步：固定总剂量时 K1 > K4 > K8。
- 方向控制成立：正目标 > 错标签/随机/反向；E 切向分量偏风格但内容代价高。
- 空间稀疏无独立收益：等位移下 dense ≈ TopK25 ≈ block；Q32 子路由增量为 0。

## 剩余的唯一可能价值

E+R1 是 1-NFE E-Core 加单步 corrector，理论计算量低于 P-Core 的重绘路径；若延迟实测
显著低于 14.3 img/s 的 P-Core 且质量接近，才构成"同质量更快"的前沿点。**该延迟尚未
实测**（state.json 的 elapsed_sec 混入裁判与解码时间，不可直接引用），在此之前不得在
论文或报告里宣称任何 P-Core 之外的收益。

## 复现

```
python -I docs/performance/sparse16_triptych/plot.py --refresh
```

输出 `figures/cross600_triptych.{svg,png}`、`figures/all750_triptych.{svg,png}`。
论文正文引用的 `docs/performance/protocol_comparison/figures/*` 未被修改。
