# 组件接口与唯一权威说明

| 组件 | 当前接口 / 契约 | 权威说明 | 实现和资产 |
|---|---|---|---|
| A0 Encoder | `RGB01 → scaled z_s [B,4,64,64]`；RGB 映射到 `[-1,1]`，posterior mean × `0.18215` | [Encoder](../model/encoder/README.md) | [`src/utils/vae.py`](../../src/utils/vae.py)、生产包中的 `a0_encoder.pt` |
| Q32 / K8 | 灰度 256 px → `Q32 [B,32,16,16]`；目标派和 scene key → 417-D K8 | [Conditioning合同](../system/final/03_SYSTEM_AND_REPRODUCTION.md) | [`src/model/conditioning.py`](../../src/model/conditioning.py)、`convnext_tiny.pth`、`k8_bank.pt` |
| E-Core | scaled `z_s`、C64、Q32、目标、λ、ε → `z_E [B,4,64,64]` | [E-Core权威说明](../system/final/01_E_CORE.md) | [`src/model/e_core.py`](../../src/model/e_core.py)、[`src/model/student.py`](../../src/model/student.py) |
| A3 | `z_E`、目标派 A3 统计 → `z_A3`；无可训练参数 | [P-Core权威说明](../system/final/02_P_CORE.md) | [`exp/v34_frontier/stage_a_startpoint.py`](../../exp/v34_frontier/stage_a_startpoint.py)、`a3_priors.pt` |
| P-Core | `z_t`、tau、Y16、Q32、417-D style、target、gamma/layout → velocity | [P-Core权威说明](../system/final/02_P_CORE.md) | [`exp/v29_biglittle/pcore_model.py`](../../exp/v29_biglittle/pcore_model.py)、`pcore.pt` |
| S10B | scaled latent → RGB01；PQC 在 wrapper 中调用一次 | [S10B权威说明](../system/final/03_SYSTEM_AND_REPRODUCTION.md) | [`src/utils/vae.py`](../../src/utils/vae.py)、`s10b_decoder.pt` |
| Evaluation | 750 task contract；Cross/Same 分开统计，逐任务 provenance 与 source 聚类 bootstrap | [协议](../exp/EVALUATION_PROTOCOL.md) | [`src/eval/measure.py`](../../src/eval/measure.py)、[`src/eval/runner.py`](../../src/eval/runner.py) |

历史 Final 说明有比活跃 `src/` 接口更详细的训练资产血缘、loss 公式和模型细节。按上表链接读取，不要在新文档另抄一份独立 recipe；维护数值时先核对权威原件与具体 run manifest。
