# Internal early-stop analysis artifacts

This directory contains the machine-readable evidence for [EARLY_STOP_INTERNAL_SIGNALS_20261212.md](../../EARLY_STOP_INTERNAL_SIGNALS_20261212.md). Source code lives in `src/eval/analysis/internal_stop/`.

The follow-up P05 module/functional checkpoint diagnostics are reported separately in [INTERNAL_FUNCTIONAL_CHECKPOINT_STUDY_20261212.md](../../INTERNAL_FUNCTIONAL_CHECKPOINT_STUDY_20261212.md); they are not online early-stop labels.

`analysis_manifest.json` hashes the exact input CSV, source code, report, raw tables, remote source identities, and figure outputs used for the final run.

## Files

- `oracle_audit.json`, `oracle_coverage.csv`, `oracle_repeat_scores.csv`: CSV structure, coverage, checkpoint identity, repeat-scoring and metric-recomputation checks.
- `oracle_*.csv/json`: source CSV audit, the selected 56-point E/P quality trajectories, observed future windows, fixed-step regret, tolerance scenarios, EMA comparisons and repeated-score audit.
- `signals_*.csv/json`: hashed remote recipe/log/config/RNG/source snapshot, 36 actual scalar log entries, 14 distinct quality states, synchronous-maturity predictions, completed-other-arm historical leave-whole-arm-out predictions, and actual scalar-grid rule triggers.
- `weights_audit.json`, `weights_inputs.csv`, `weights_dynamics.csv`, `weights_layers.csv`, `weights_summary.json`: SHA/schema checks and CPU online parameter dynamics for the four main arms; no optimizer or GPU work.
- `weights_alias_identity.json`: parameter-by-parameter proof that all eight CSV trajectory aliases are exactly equal to their corresponding online manifest snapshots.
- `single_arm_checkpoint_probe.csv`, `single_arm_checkpoint_probe_audit.json`, `single_arm_ema_pairs.csv`: one CPU summary for each of 68 unique scored single-arm checkpoint files and 38 matched EMA pairs. Joint/fine-sweep rows are excluded because their CSV paths only identify the shared P weight and the E side is ambiguous.
- `signals_predictions_historical.csv`, `signals_model_scores_historical.csv`, `signals_summary_historical.json`: completed-other-arm leave-whole-arm-out replay. The held-out arm uses only features through time t; each fit uses one other completed recipe, fixed ridge alpha 1 and the same held-out rows for comparisons. This is exploratory with shared seed/init, not a validated online stopper.
- `log_inputs/remote_training_inputs.json`: read-only snapshot of remote logs, actual configs/recipes/status/RNG files and the source-code file SHA/size manifest; model checkpoints are not copied.

All image plots are in `docs/performance/figures/internal_stop_20261212/`. The main data sources and analysis results are individually hashed in their audit JSON files. Run-level logs, checkpoint file hashes, source hashes and resource bounds are included in the local snapshots; no large checkpoint weights were copied into this directory.

## Reproduction commands

From the repository root, with Python, NumPy and Matplotlib installed:

```powershell
python -m src.eval.analysis.internal_stop.oracle `
  --csv docs/performance/all_ckpts_metrics_20261211.csv `
  --output docs/performance/data/internal_stop_20261212 `
  --figures docs/performance/figures/internal_stop_20261212
```

The remote CPU steps need the read-only 4090 inputs staged under the same directory layout recorded in `log_inputs/remote_training_inputs.json`. `weights.py`, `single_arm_probe.py`, and `alias_identity.py` each require an explicit local mirror root; `signals.py` can refresh its text-only snapshot from an explicit `--host` and `--remote-root`. The completed unique single-arm probe used `single_arm_checkpoint_probe_command.txt`; do not point an analysis command at an unverified path or claim the offline package contains remote weights.

```powershell
$root = "<local mirror of /root/Workspace/WEAVE/exp/WEAVE_4090_24H_20261210/code>"
python -m src.eval.analysis.internal_stop.weights `
  --runs-root "$root/runs/tuning_24h_seed42" `
  --arms E01_pixel8_attempt4 E06_adv075_frozen P00_b64_frozen P05_pool25_frozen `
  --output docs/performance/data/internal_stop_20261212
python -m src.eval.analysis.internal_stop.single_arm_probe `
  --metrics docs/performance/all_ckpts_metrics_20261211.csv `
  --code-root $root `
  --output docs/performance/data/internal_stop_20261212
```

All measurements in this package ran CPU-only with one or two threads. The report records the effective remote and input identities; rerun outputs should be compared by SHA and scope before replacing them.
