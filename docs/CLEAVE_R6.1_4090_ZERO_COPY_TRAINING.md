# CLEAVE R6.1 4090 Zero-Copy Training

One frozen JSON-driven training matrix is the R6.1 contract. It targets a single 4090, seed 42, random initialization, P effective batch 128 and E effective batch 96. All 18 arms use the same root run and resolved manifest; arm-specific output subdirectories stay isolated. No arm may use a 3060-specific path.

## Run entry

```powershell
python train.py --config configs/training/r6_1_zero_copy.json --plan-only
python train.py --config configs/training/r6_1_zero_copy.json --check
python train.py --config configs/training/r6_1_zero_copy.json
```

The first command should expand the same 18 arms without probing assets or starting CUDA work. The second binds every arm to an available trainer contract and required assets. The final command runs the matrix serially and writes under `runs/r6_1_zero_copy/R6.1_ZeroCopy_4090_seed42/`. Do not start it until R6.1 parser dispatch, all runtime switches, and every trainer field in the JSON are implemented and `--check` resolves all 18 arms. This config file is a contract, not evidence that those code paths are ready.

## Matrix

| Core | Arms | Isolated change | Count |
|---|---|---|---:|
| P | P111 | Y16 baseline on, full-batch denominator; P SWD off | 1 |
| P | P_lr050 | LR curve ×0.5 | 1 |
| P | P_y16_micro | Y16 denominator becomes microbatch-local | 1 |
| P | P_y16_off | Remove Y16 loss | 1 |
| P | P2500 / P5000 | Independent full cosine horizons | 2 |
| E | E111–E000 | Complete Moments × GSS × GAN RGB factorial, Patch-SWD off | 8 |
| E | E000_L0 | E000 with latent LCN also disabled; Huber + Haar remain | 1 |
| E | E2000 / E4000 | Independent full schedules from random step 0 | 2 |
| E | E000_4000 | E000 objective at 4000 steps, compared with E4000 | 1 |
| **Total** |  | **Seed42 random-start training runs** | **18** |

The E bits are in this order: Moments, GSS, GAN. `E000_4000` is the added objective-by-duration interaction, not a continuation. Each run uses one selected six-track EMA set (P requires `fixed_996`; E requires `fixed_994`), for 108 EMA outputs across the matrix. EMA tracks are correlated weights from one training trajectory, not separate independent runs.

The config declares a 960-minute wall-clock budget and estimates about 440 minutes of core training from R5 per-update timings, scaled by effective batch. That is a planning estimate; it is not a measured R6.1 completion time. Eighteen arms × eight full test750 outputs also consume serial GPU evaluation time. The queue must apply one absolute deadline to initialization, training, checkpoint writes and evaluation and preserve unfinished arms as incomplete when the deadline is reached.

## Shared runtime contract

Both cores request `r6_zero_copy=true`, BF16 compute with FP32 master weights, channels-last, fused AdamW and zero-copy GPU-resident data/indexing. Regional compile and CUDA Graph are explicit fields but default off until isolated fixed-shape measurements pass. Loss switches must prevent construction and execution of disabled graphs: E Patch-SWD off is separate from Moments, GSS, LCN, GAN, VGG-D and CNX-D. P Y16 denominator and Y16 loss disable are separate fields.

Training steps must not copy batch tensors or sampled indices H2D/D2H and must not hash data or state per step. Log scalar reads and checkpoint movement occur only at documented measurement/save boundaries. The run manifest records the frozen source version, config, effective arm table, data/asset references, selected EMA tracks, environment and measured timings; full initialization/provenance checks may run once before training, not inside the hot loop.

Within the E factorial, latent LCN is a single objective term on the full effective batch; the RGB critic's LCN coefficient is zero for R6 so RGB-enabled arms do not count it a second time on the pixel subset. E000 keeps Huber + Haar + latent LCN; E000_L0 removes only latent LCN.

## Acceptance gates

Schema validation is not trainer validation. Before the 16-hour run can start, `--plan-only` must report exactly 18 unique IDs, 6 P / 12 E, 21,500 P updates, 35,200 E updates, batch sizes 128/96, seed 42, and 108 selected EMA outputs. `--check` must validate every resolved arm against the actual trainer call signatures and loss switches.

Run CPU config tests first, then one short P and E CUDA smoke and a fixed-step pre-refactor/post-refactor parity comparison. Measure host-to-device and device-to-host bytes during the measured training step window; zero must be observed for the batch/sample path. Measure update latency, end-to-end run stage times, peak allocated/reserved memory, loss and gradient parity. Separately A/B BF16, channels-last, fused AdamW, regional compile and CUDA Graph with fixed shape/seed; do not enable unmeasured combinations by inference. Do not launch the 18-arm matrix until those gates pass.

Current checkpoint: the R6.1 plan resolves and `--check` reports all 18 arms READY on the 4090. Three-step CUDA smoke runs passed for P111 (13.48 GiB peak) and E111 (16.26 GiB peak); one-step E000 and E000_L0 smokes also passed (5.88 GiB peak each). These verify dispatch and representative objective branches only, not useful throughput or model quality. Still outstanding: fixed-step reference parity, measured H2D/D2H byte counters, per-arm loss-switch audit, runtime-option A/B, full 18-arm training, and all test750 evaluations. Use `python -m pytest -q tests/test_r5_json.py` for the local JSON/schema contract.
