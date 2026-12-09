# LinkedIn draft — WEAVE adaptation results

We completed V35-derived training runs on two new art datasets: R5-WikiArt and P2A-256. Each dataset was evaluated on a fixed 750-task suite: 600 cross-style edits and 150 same-style controls.

The clearest result is a trade-off, not a universal win. On R5-WikiArt, the strongest P-Core setting reached 69.17% CSD Top-1 on Cross600, with 0.3933 DINO-C and 0.6434 LPIPS. On P2A, it reached 98.83% CSD Top-1, with 0.3472 DINO-C and 0.6420 LPIPS. Stronger style recognition came with larger changes to image content.

The E-Core results also differed by dataset: its strongest setting reached 26.50% CSD Top-1 on R5 and 65.17% on P2A. P2A had an imbalanced training cache, and its evaluation used a luminance-conditioning path that differs from the released mainline evaluator. These results therefore describe the tested runs and protocol; they are not a claim of direct comparability with the existing V35 benchmark.

The experiment ran on an RTX 4090. We have verified the training summaries and per-arm Test750 metrics locally. The full image, feature and checkpoint packages are still being recovered, and StyleGallery/Qwen-Image baselines remain future work under a matched task and asset protocol.

The useful lesson is that style strength needs to be reported alongside content preservation. A single classifier score does not describe the whole edit.

Evidence: [R5/P2A results](ADAPT4090_RESULTS_20261209.md) · [R5 Pareto figure](adapt_r5_pareto_20261209.svg) · [P2A Pareto figure](adapt_p2a_pareto_20261209.svg)
