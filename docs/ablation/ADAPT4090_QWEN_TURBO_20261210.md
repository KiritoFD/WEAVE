# P2A / R5 Qwen-Image-2.1-Turbo baseline

This dataset-specific report tracks the BF16 Qwen-Image-2.1-Turbo comparison against the completed P2A and R5 adapted models. It is separate from the main training reports and records pending work as pending until files exist and validate.

## Existing local deliverables

The selected WEAVE delivery is already present locally for both datasets:

| Dataset | Images | Resolution / split | P checkpoint | E checkpoint |
|---|---:|---|---|---|
| P2A | 750 PNG | 512×512; Cross600 + Same150 | P step 3500, EMA .996 | E step 2800, EMA .994 |
| R5 | 750 PNG | 512×512; Cross600 + Same150 | P step 3500, EMA .996 | E step 2800, EMA .994 |

Each `selected_P_s125_20261209` directory also contains a 750-row image hash manifest, task/evaluation records, and training status. P/E checkpoint files are about 178 MB and 45 MB. The deliverable uses compressed PNGs and model state files only; it does not include raw source collections. These are weights and comparison outputs, not a self-contained inference package: the P path still depends on the release's CNX and prior assets.

## Qwen checkpoint and runtime

- Model: `/root/Workspace/models/Qwen-Image-2.1-Turbo`, the Turbo BF16 checkpoint, not the older bnb4 configuration.
- Pipeline: `QwenImage21Pipeline`, Diffusers 0.41.0, Transformers 5.20.2, isolated environment `/root/Workspace/WEAVE_ADAPT_R5/.venv_qwen_turbo`.
- Runtime was imported successfully. After connecting the Turbo transformer index to its two verified shards and the compatible shared VAE, a P2A smoke generated both a same-style and cross-style 512×512 PNG. Both images and their task/reference/seed/hash records are saved locally; there is no full-run completion marker for this smoke.
- Both missing Turbo shards are now present and were SHA256-verified against the Turbo repository metadata. Their exact sizes and hashes will be recorded in the generated-run manifest. The regular Qwen-Image-2.1 shards are not substitutes.
- The shared 1.35 GB Qwen-Image-2.1 VAE weight already present locally is linked into the Turbo VAE component directory; its class and config match. The Turbo model-index, scheduler, and transformer remain authoritative. The adapter now records hashes for the shared base encoder/VAE/processor files alongside the Turbo transformer shard hashes.
- Generation uses both source and fixed style-reference PIL images in `image=[source, reference]`, matching the repository's existing Qwen adapter. It uses seed 20261210 + task index, CFG 1.0, KV cache, a 512×512 square output, and the checkpoint's explicit eight-sigma schedule `[1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]`.
- Qwen preserves the aspect ratio of each condition image while resizing it to approximately 512² area. The existing WEAVE scorer resizes the source to a 512×512 square. R5 source geometry can therefore differ between condition encoding and scoring; this is an explicit comparison limitation. P2A source images are square 256×256 before Qwen condition resizing.

## Frozen training references

The reference contract follows the existing StyleGallery and Qwen baseline protocol: one seed-42 reference per target style, selected only from the dataset's actual P-core training subset. The subset is reconstructed from `ccf_pool_cache.pt` using `train.style_slices` offsets and `train.ids`; the entire `curated/train` candidate folder is not assumed to equal the trained subset. Qwen and any later StyleGallery run share the same dataset-specific manifest. Test-bank images are only used for scoring.

CPU audit results:

- P2A references: `Hayao/717.jpg`, `cezanne/00105_flip.jpg`, `monet/00038.jpg`, `photo/2015-08-14 06_13_19.jpg`, `vangogh/00331.jpg`.
- R5 references: `Cubism/pablo-picasso_nude-bust-1907.jpg`, `Expressionism/chaim-soutine_landscape.jpg`, `Pop_Art/allan-d'arcangelo_landscape-i-1965.jpg`, `Romanticism/richard-parkes-bonington_paris-quai-du-louvre-1828.jpg`, `Symbolism/konstantin-somov_fireworks-display-1922.jpg`.
- Both frozen manifests are committed as [`p2a_qwen_train_refs.json`](adapt_baseline_evidence_20261210/p2a_qwen_train_refs.json) and [`r5_qwen_train_refs.json`](adapt_baseline_evidence_20261210/r5_qwen_train_refs.json). Each stores per-reference source path, dimensions, training count, byte SHA256, and decoded RGB pixel SHA256.
- All ten fixed references have zero path, byte-SHA, or RGB-pixel-SHA overlap with their respective Test750 banks.
- R5's 4,400 training images have no path/byte/pixel duplicates against its 150 test sources. P2A's 9,357 training images contain 53 byte- and pixel-identical copies of test sources under different paths. None of the five selected P2A references are among those duplicates. This P2A split limitation must accompany any comparison claim.

## GPU scheduling and stop-state audit

Inference and referee scoring were configured to run under remote `tmux`, serially on the 4090. The separate `WEAVE_24H_20261210` DAG failed before its first score because its artifact verifier looked under a duplicated nested run path; its own status and failure evidence are preserved. Its controller and shared GPU UUID lock exited; the DiT service remains untouched.

At launch, the resumable queue used `src/adapt/ops/qwen_turbo_queue.sh`, with status under `runs/adapt_r5/ops/qwen_refs_20261210/queue.status`; the task journal was flushed after each image. It was configured for P2A generation/scoring before R5 generation/scoring, acquiring the shared 4090 GPU lock per stage. The two smoke outputs were copied into the P2A journal before full generation. This launch design does not establish that those stages completed.

## Completion record

| Dataset | Generated / 750 | Scored / 750 | PNGs recovered locally | Status |
|---|---:|---:|---:|---|
| P2A | 424 | 0 | 2 smoke PNGs | Stopped at `p2a_0423`; 424 remote PNGs are present and unscored; no completion marker |
| R5 | 0 | 0 | 0 | Not started; output directory absent |

Final read-only stop-state verification is recorded in [`qwen_stop_state_20261210.json`](adapt_baseline_evidence_20261210/qwen_stop_state_20261210.json): queue status `FAILED p2a_generate`, timestamp 2026-12-10 09:22:10 +08. The remote journal had 424 unique, consecutive task IDs (`p2a_0000`–`p2a_0423`), 339 Cross and 85 Same tasks over 85 sources; all 424 PNG files existed. Neither `generation.json` nor `eval.json` existed. Qwen tmux and workers were absent; GPU utilization was 0% with 2,619 MiB resident for the preserved DiT service. The checked-in older progress snapshot under `adapt_baseline_evidence_20261210/qwen_queue_progress/` is stale (422 tasks, RUNNING) and must not be used as the final status. `FAILED` alone does not identify a software cause. The hourly automation is disabled. No Qwen quality conclusion follows from these partial, unscored outputs. An inadvertently created remote CPU tar was not fully transferred; SCP was cancelled and an incomplete 54 MB local archive remains, unscored.
