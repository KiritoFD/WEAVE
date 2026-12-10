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

## GPU scheduling and current state

All inference and referee scoring run under remote `tmux`, serially on the 4090. The separate `WEAVE_24H_20261210` DAG failed before its first score because its artifact verifier looked under a duplicated nested run path; its own status and failure evidence are preserved. Its controller and shared GPU UUID lock exited, then two spaced checks showed only the known 2.6 GiB / 0% idle DiT service footprint. The Qwen smoke and queue now own that lock only while using the GPU; the DiT service remains untouched.

The resumable queue lives in `src/adapt/ops/qwen_turbo_queue.sh`, status in `runs/adapt_r5/ops/qwen_refs_20261210/queue.status`, and the task journal is flushed after each image. It runs P2A generation, P2A scoring and packaging, then R5 generation, scoring and packaging, acquiring the shared 4090 GPU lock separately for every stage. Each delivery tar contains only 750 verified 512×512 PNGs, the task journal, `eval.json`, and generation metadata; it excludes raw inputs, model weights, and referee features. The two smoke outputs were copied into the P2A journal before full generation. The completion table is a timestamped snapshot of the last audit, not a live view; the task journal and queue status are authoritative between hourly checks. Generation runs in `adapt4090_delivery:qwen_serial_queue` at about 40 seconds per image. Scoring uses `src.adapt.scoring` and the corresponding frozen Test750 bank.

## Completion record

| Dataset | Generated / 750 | Scored / 750 | PNGs recovered locally | Status |
|---|---:|---:|---:|---|
| P2A | 402 | 0 | 2 smoke PNGs | Generating in tmux; snapshot 2026-12-10 09:12 +08, full queue is resumable |
| R5 | 0 | 0 | 0 | Queued after P2A scoring and packaging |

Update this table only from verified manifests and scorer output. The comparison report and artifacts belong in this dedicated baseline area; the main status and results documents are outside this work's write scope.
