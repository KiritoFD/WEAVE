# HELIOS final training recipe

**Status:** sole current closed-set scratch training contract, adopted 2026-12-14. E00 and P11 checkpoints are for inference and evaluation; both scratch requests initialize model parameters randomly and do not load adopted weights or historical resumes.

## Adopted system

| Core | Inference identity | Architecture/training selection | Primary role |
|---|---|---|---|
| E-Core | `E00_pixel4_frozen`, 11.13M parameters, 2,800 updates, post-hoc snapshot EMA β=.994, SHA256 `08ee440630b796dc5c8b81f04bcbd461c3f9e5dae0d30b606dbcffef0c79af35` | U-Net, high-content one-step edit. The accepted E00 file is an inference checkpoint, not a scratch initializer. | E-only edits and P draft |
| P-Core | `P11_dc65_k8`, 44.54M parameters, 3,500 updates, post-hoc snapshot EMA β=.996, SHA256 `5a175f4e281185fad53d48ea95d824ef2e3a2095a7493fa5472c517e3492e1e0` | AdamW LR 3e-4, batch/micro 64/32, warmup 200, cosine floor 2e-5, K8, content drop .65, style-instance .75, Pool C .15, BF16, paired RNG, post-hoc snapshots every 100 updates. | E→A3→P11 strong repaint |
| Frozen interface | A0 encoder, Q32/K8 fitted conditions, A3 priors, S10B decoder | Frozen inference/training assets; scaled latent `.18215`; S10B's checkpoint-owned PQC is applied once. | RGB/latent and condition contract |

The local recipe starting point is `configs/p_2b_aligned_10h_20261212/P11_dc65_k8_20261212e.json`; it records seed 42 and the listed P11 values. Its `shared_init_dir` was a random step-0 seed-42 initializer, not a pretrained checkpoint. The accepted checkpoint identity is verified, but the complete effective run manifest linking this local `e` request to that checkpoint is unavailable; the scratch JSON is a runnable contract using the candidate's explicit values plus typed-config defaults, not a claim of byte-identical original request recovery. Its new run generates a fresh random initialization and does not reuse that step-0 file. The effective P SWD path runs every second update, admits content examples with `τ∈[.60,.95]`, chooses up to the first six eligible examples under `first6`, then computes 64-dimensional QR projections for channels 64/128/256. These cadence/window values are confirmed from trainer defaults and the scratch request, not independently recovered effective-run fields. At `s=.90`, the adopted P11 result is All750 BSS .6734 and All750 Top-1 84.00% (Cross600 80.67%; Same150 97.33%). At `s=1.25`, All750 Top-1 is 92.40%. For each C/DINO-S/CSD Top-1 metric, aggregate `All750 = .8×Cross600 + .2×Same150`, then compute nonlinear BSS once; never average split-level BSS.

### E00 evidence boundary

E00 is 2,800 updates with a 29-snapshot, 100-update post-hoc EMA β=.994. The available E00 run manifest is incomplete. The frozen paper reports batch size 32 and pixel micro 4. The scratch request therefore uses batch/micro 32/32, pixel micro 4, seed 42, AdamW G/D rates `4.5e-4/2e-4`, warmup 150, cosine floor 8% of peak, EMA .994, pixel weight .38, adversarial weight .05 starting at update 350 with 300-update ramp, and the frozen teacher-pool/condition assets. The 32 batch and pixel micro are the paper's reported contract; seed 42 and micro 32 are explicit new run choices. The original E00 effective microbatch, RNG seed, and complete resolved loss/runtime switches remain unknown. No frozen submission file is modified to hide this provenance gap.

The non-regenerable fixed E supervision is the 7,500-row `pool_V22_clean.pt` endpoint pool. P uses the compact 1,200-row Pool C target tensor. Both cores read the ordered V18 cache and the adopted 93.5 MB fitted Q32/K8/statistics/A3 pack. Public ConvNeXt/VGG weights are fetched by the pinned downloader; private/fixed targets are package assets.

## Random-initialization requests

The two tracked JSON requests are the current CLI contract:

```powershell
python train.py --config configs/helios/e_core_scratch.json --check
python train.py --config configs/helios/p_core_scratch.json --check
```

Both have `scratch=true`, omit `init_from_weights` and `shared_init_dir`, set isolated run names, and write a new run-local random step-0 initializer. The selected post-hoc EMA is rebuilt from the run's step-0 and 100-step online snapshots after a complete training run:

```powershell
python -m src.train.trajectory.posthoc --run-dir runs/helios_scratch/helios_e00_scratch_seed42/e/ecore/helios_e00_scratch_seed42 --output runs/helios_scratch/helios_e00_scratch_seed42/final_ecore_posthoc_994.pt --beta 0.994 --step 2800
python -m src.train.trajectory.posthoc --run-dir runs/helios_scratch/helios_p11_scratch_seed42/p/helios_p11_scratch_seed42 --output runs/helios_scratch/helios_p11_scratch_seed42/final_pcore_posthoc_996.pt --beta 0.996 --step 3500
```

`--check` validates contracts/assets but does not start training. For an actual short graph smoke, use a fresh copy of the request with a unique run identity and `--smoke-steps 1`; do not reuse the formal run name/output. Production training is NVIDIA CUDA only. Short smoke does not establish full-run quality or CUDA performance. Test750 remains a development protocol, not an untouched holdout.

## Inference

Current E-only and E→P11 inference commands, supported discrete strength points, runtime asset manifest, and historical smoke evidence are in [EVALUATION.md](../reproduction/EVALUATION.md). The 3060 C2 deployment is historical and must not be used as an E00/P11 runtime source.

## Historical boundary

Old V35 C2/P00, optimizer/EMA trajectories, exact resume states, and retired V0–V34 binary lineages are not required to train or run the current system. Retain historical scientific conclusions and limits in the experiment ledger; do not treat checkpoint absence as an active blocker.
