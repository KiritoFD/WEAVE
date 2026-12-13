# HELIOS final training recipe

**Status:** current model contract, adopted 2026-12-13. E00 and P11 are both `WARM_START_VERIFIED_CPU` by one-step CPU smokes with full-resume write/reload. CUDA smokes were not run because the available GPUs were occupied by unrelated ShanShui work.

**Scope:** the V35-derived closed-set five-style system with E-Core `E00_pixel4_frozen` and P-Core `P11_dc65_k8`. This is the only current model route. Old V35 C2, P00 and earlier V0–V34 arms are historical and are not alternative production recipes.

**Authority:** adopted checkpoint and paper results are indexed by [`icme2027/ADOPTED_CKPT_AND_RECIPE.md`](../../icme2027/ADOPTED_CKPT_AND_RECIPE.md); current asset locations and verification state are in the [asset manifest](../reproduction/ASSET_MANIFEST.md); build contracts are in [ASSETS_AND_REBUILD.md](ASSETS_AND_REBUILD.md). The paper subtree remains frozen.

## Adopted system

| Core | Adopted identity | Training selection | Use |
|---|---|---|---|
| E-Core | `E00_pixel4_frozen`, 11.13M parameters | 2,800 updates, EMA β=.994; SHA256 `08ee440630b796dc5c8b81f04bcbd461c3f9e5dae0d30b606dbcffef0c79af35` | E-only high-content editing and the draft that initializes P |
| P-Core | `P11_dc65_k8`, 44.54M parameters | 3,500 updates, EMA β=.996, content drop .65; SHA256 `5a175f4e281185fad53d48ea95d824ef2e3a2095a7493fa5472c517e3492e1e0` | Balanced and deep repainting through E→A3→P |
| Decoder | A0 encoder + S10B decoder | Frozen assets; S10 latent scale .18215 and PQC applied exactly once | Common RGB/latent interface |

P00 (`cb7d…`) is a historical comparison weight. It is not the final deep-repaint model. The final P route uses P11 with inference K1 mean, 2B and the adopted I09 schedule. At the paper's measured center point (`s=.90`), P11 reports All750 BSS .6734 and Cross600 target Top-1 84.00%; at `s=1.25`, Top-1 is 92.40% with the corresponding content and perceptual trade-offs in the adopted paper table. E λ=1.00 reports BSS .5820. All750 metrics aggregate the .8 Cross600 and .2 Same150 components before BSS calculation.

## Training contract

E and P have different targets. E predicts a source-to-target-strength draft from the fixed high-content/high-style teacher endpoints. P learns latent flow matching on self-pairs plus Pool C real targets; it is not an image-regression student of E. A3 is a parameter-free inference startpoint transform, not another trained network.

The resolved P11 request is [`P11_dc65_k8_20261212e.json`](../../configs/p_2b_aligned_10h_20261212/P11_dc65_k8_20261212e.json). The remote run receipt confirms seed/run-seed 42, 3,500 updates, batch 64/micro 32, AdamW LR 3e-4, warmup 200, cosine floor 2e-5, Pool C fraction .15, paired RNG, BF16, S10 SWD on the first six stages, K8 training bank, content drop .65 and style-instance probability .75. It ran online-only with trajectory interval 100 and `resume_interval_updates=0`; its configured `shared_init_dir` is seed-42 scratch initialization, not an optimizer resume. The adopted post-hoc EMA checkpoint has SHA256 `5a175f4e281185dc5c8b81ea95d824ef2e3a2095a7493fa5472c517e3492e1e0`. The final request is retained locally; its complete remote resolved manifest and runnable recovery receipt are being verified.

The adopted E00 file is [`runs/bundle_P00/ecore.pt`](../../runs/bundle_P00/ecore.pt), 44,596,946 bytes, SHA256 `08ee440630b796dc5c8b81f04bcbd461c3f9e5dae0d30b606dbcffef0c79af35`, step 2,800, 11,131,268 parameters. It is `posthoc_snapshot_ema` β=.994 formed from 29 online snapshots at 100-update intervals, not an exact per-update EMA. The recovered E request/run manifest remains incomplete. The only found complete E resume is for the separate R5 all-SWD-off arm and does not match adopted E00, so it cannot be used as E00 exact resume.

| Status | Meaning | Current evidence |
|---|---|---|
| `EXACT_RESUME` | Online weights, optimizer/scheduler, RNG, sampler, step and other required mutable state loaded from a matching full-state manifest | Not established for adopted E00 or P11. The R5 E resume belongs to a different all-SWD-off recipe; P11's `resume_interval_updates=0` produced no periodic full-state resume. |
| `WARM_START_VERIFIED_CPU` | Adopted weights initialized a new optimizer/scheduler/seed and completed a CPU update, with new resume saved and reloaded | E00 and P11 both passed isolated one-step graph smokes below. This confirms CPU feasibility, not CUDA performance. |
| `WARM_START_PENDING_SMOKE` | Adopted weights and request assets resolve, but optimizer-update/save/reload is not yet verified | Neither adopted core remains in this state. |
| `BLOCKED` | A required current input or model contract is unavailable | Use only for the affected core or stage. |

Never reconstruct an old optimizer or RNG state from an EMA checkpoint. If a matching full resume is unavailable, warm-start from the adopted weights with new optimizer, scheduler and seed, and keep the smoke output isolated from final assets.

The adopted E00 request is [`configs/helios/e_core_warmstart.json`](../../configs/helios/e_core_warmstart.json). Its parser, local weight SHA and asset check returned `READY`:

```bash
python train.py --config configs/helios/e_core_warmstart.json --check
```

CUDA was occupied by an unrelated ShanShui task, so the full E training graph was exercised for one update on CPU using the preserved isolated request [`configs/helios/e_core_cpu_smoke.json`](../../configs/helios/e_core_cpu_smoke.json):

```bash
python train.py --config configs/helios/e_core_cpu_smoke.json --smoke-steps 1
```

The smoke returned `SMOKE`, completed one E update, and wrote/reloaded `step_000001.pt` with optimizer, RNG and sampler state (144,356,022 bytes, SHA256 `a620473aac6b822a95d571139fdd86715da336fd211a7e552893cdd7fc2f087e`). The exact executed request is ignored under `work/`; [`configs/helios/e_core_cpu_smoke.json`](../../configs/helios/e_core_cpu_smoke.json) is a byte-identical tracked equivalent. The [E smoke receipt](../../configs/helios/e_core_warmstart_cpu_smoke_receipt.json) records the original command, metrics and resume identity. This verifies CPU warm-start feasibility, not CUDA training performance.

The adopted P warm-start request is [`configs/helios/p_core_warmstart.json`](../../configs/helios/p_core_warmstart.json). It retains the P11 full training contract: batch 64/micro 32, 3,500 updates, AdamW, LR 3e-4, warmup 200, cosine floor 2e-5, Pool C .15, paired RNG, S10 SWD on first6, K8 and content drop .65. It initializes from the adopted P11 hash, uses canonical fitted assets and writes periodic full resumes every 100 updates. Its next full training launch must use the declared CUDA device and isolated output path.

The exact CPU smoke request is [`configs/helios/p_core_cpu_smoke.json`](../../configs/helios/p_core_cpu_smoke.json); it retains the same P11 initialization and objective but uses batch 20/micro 4 to satisfy the sampler's .15 Pool C row-count precondition and CPU execution. Its receipt is [`p_core_warmstart_cpu_smoke_receipt.json`](../../configs/helios/p_core_warmstart_cpu_smoke_receipt.json). The adopted P11 model SHA was rechecked at the authorized E: backup. Validate the production request and run the isolated smoke with the authorized backup and pinned evaluation cache:

```powershell
$env:WEAVE_ASSET_ROOT = 'E:\WEAVE_PRIVATE_BACKUP\post_submission_20261213_061100'
$env:WEAVE_EVAL_CACHE_ROOT = 'G:\WEAVE\backups\training_v35_20261209\payload\eval_cache'
python train.py --config configs/helios/p_core_warmstart.json --check
python train.py --config configs/helios/p_core_cpu_smoke.json --smoke-steps 1
```

The production request's `--check` returns `READY` with those roots; neither it nor the smoke request embeds machine-specific paths. The smoke uses three Pool C rows per effective batch and completed one CPU update. It wrote/reloaded the full resume (534,647,989 bytes, SHA256 `b20e8949f9a6839dcde78fbad0e3132c19c82112bdd577816e00378b3adf34c6`, 118 optimizer state entries). Metrics were pseudo-Huber .8605, style .0108, Pixel-SWD 0, gradient norm .20, and 12.219 seconds/update. CUDA smoke and full All750 evaluation remain separate gates; the 4090 stayed reserved for the unrelated ShanShui run. Do not replace P11 with local P00 or older C2 files.

## Current runtime and rebuild boundary

The original local 3060 release is a separately accepted historical deployment package. It contains an earlier V35 E/C2 model and must not be used as a source for current E00/P11 assets. The adopted paper hashes and the runtime path registry are authoritative; a matching filename is not sufficient.

The full training closure includes E00/P11 weights or a valid full resume, E's fixed teacher targets, P's Pool C targets, the ordered WikiArt fit/holdout inputs, A0/S10, fitted luma/Q32/K8/A3 tensors, ConvNeXt/VGG training features, source code and a resolved request. Keep the smallest canonical copy of non-regenerable adopted targets and fitted tensors. Rebuild large per-image latent, structure and feature caches only through the [cache registry and build contract](ASSETS_AND_REBUILD.md). Exact from-scratch reconstruction of missing historical V20/V22 teacher lineage is not implied by a cache smoke test.

Production E/P use fixed Test750 identities for evaluation. Report Cross600 and Same150 separately; same-image tasks remain in the model path. Test750 has been used for development and is not an untouched holdout. The accepted deployment's full-run gates are deployment-specific evidence, not a new All750 evaluation of the adopted P11 checkpoint.

## Historical boundary

V0–V34, old V35 C2/P8, P00 and unselected E/P arms retain their scientific records, source/config references and structured measurements in the [experiment ledger](../exp/EXPERIMENT_LEDGER.md), [negative-results record](../exp/negative-results/NEGATIVE_RESULTS.md), and [normalized data indexes](../exp/data/). Their checkpoints, optimizer states, EMA trajectories, raw outputs and derived caches are retired after the corresponding information and current dependencies have been extracted. Exact old-trajectory resume and byte-identical old output reconstruction are not promised.
