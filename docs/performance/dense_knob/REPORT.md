# Dense E/P Pareto Sweep on the Paper Baseline Figure

Scored 167/167 dense settings: E 76/76, P 91/91. Last ledger update: 2026-11-30T19:10:48.954421+00:00. State: COMPLETE.

The left and middle panels show every scored Cross600 point, separate measured E/P tracks, the per-core non-dominated frontiers, and the joint closed-set envelope. Lines connect observed settings only; no smoothing or interpolation is used. The right panel retains the paper's log-composite-versus-reported-speed view. Dense settings inherit the paper's reported E/P speeds (33.1/14.3 img/s); they were not re-benchmarked during this 4070 sweep.

External baseline coordinates are carried over from the paper figure and its source ledger. Open-reference CLEAVE-One results remain a separate task formulation. Published baseline coverage and speed protocols differ; visual proximity is descriptive, not a paired test or a claim of strict superiority.

Source rows were checked for 750 outputs, 600 Cross600 and 150 Same150 tasks, S10 decoding, and no Same150 bypass.

| Branch | scored | Best log-composite point | DINO-C | DINO-S | Top-1 | LPIPS | Same150 Top-1 |
|---|---:|---|---:|---:|---:|---:|---:|
| E-Core | 76/76 | `E_l090` | 0.6578 | 0.4875 | 55.83% | 0.5189 | 98.67% |
| P-Core | 91/91 | `P_s073` | 0.6997 | 0.5057 | 54.67% | 0.5241 | 97.33% |

| Branch | Highest Cross600 Top-1 point | DINO-C | DINO-S | Top-1 | LPIPS | Same150 Top-1 |
|---|---|---:|---:|---:|---:|---:|
| E-Core | `E_l100` | 0.5673 | 0.5083 | 66.83% | 0.5959 | 98.00% |
| P-Core | `P_s150` | 0.3437 | 0.5927 | 91.00% | 0.7233 | 97.33% |

Files in the measurement archive: `cleave_pareto_dense.svg`, `.html`, and `data.json`. Source point values and frontier membership are kept separate from any reference figure; the comparison-script output is the `.svg` (no inherited raster/PDF or copied paper figure is needed to reproduce the sweep).
