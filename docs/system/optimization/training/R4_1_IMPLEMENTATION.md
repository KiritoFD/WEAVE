# CLEAVE R4.1 4090 runbook

> Historical execution snapshot: RUNNING/PENDING, process IDs and GPU figures below refer to 2026-11-29. They are not current status or instructions to restart the queue. The later verified result is the [2026-11-30 R4.1 report](../../../performance/protocol_comparison/r4_recipe_tuning_20261130/R4_RECIPE_TUNING_20261130.md). This 2026-12-01 documentation pass does not check the remote machine; untracked implementation files await their separate code integration.

A 16-hour, one-GPU serial recipe experiment. Entry points: [system overview](../../README.md), [candidate profile](r4_config.json), [original-control profile](r4_original.json), queue implementation（`exp/r4_recipe_tuning/runtime/queue.py`，本地工作副本，待独立代码整合）. Local refactoring, repository inventory and commit records belong to the [maintenance plan](../../maintenance/PLAN.md), not this experiment runbook.

The full user-requested matrix, phase budgets, arm-name mapping, conditionally omittable controls and currently uncovered rows are tracked in the [R4.1 original-to-runner coverage matrix](../../maintenance/R4_MATRIX.md). Read it with this implementation snapshot; the 16-hour budget is not a claim that every phase or contrast has run.

## Execution snapshot

**Last requested one-shot check: 2026-11-29 at 20:50:59 (Asia/Shanghai)**: the detached `cleave-r4` tmux queue was `RUNNING`, worker PID `1951025`, with 13 arms `DONE`, 1 `RUNNING` and 15 `PENDING`. P/E original controls, all four R1 schedule arms and all six P objective arms (F0–F4/J1) were `DONE`. The active `R3-E-F0` had reached its last lambda-0.75 full evaluation; it was still marked `RUNNING`, so E completion is not claimed. GPU utilization was 86%, with approximately 19.1 GB occupied. This is a timestamped check, not a completion claim or a continuous monitoring service. Later transitions require a new requested check.

**Latest handed-off state: 2026-11-29 21:01 (Asia/Shanghai)**: the detached queue was reported `15 DONE / 1 BLOCKED / 1 RUNNING / 12 PENDING`; `R3-E-StyleRamp` was running. This later snapshot was relayed by the main agent and was not independently rechecked over SSH. It supersedes the earlier 20:50:59 status. See the [full attachment-to-runner coverage audit](../../maintenance/R4_MATRIX.md); neither snapshot proves completion of the attachment's complete 16-hour experiment.

The cumulative deadline is **2026-11-30 10:59:25 (Asia/Shanghai)**. The configured 25-minute reserve starts at **10:34:25**; the queue stops taking new arms at the reserve boundary and trainers check the same limit after completed updates. Evaluation already in progress can still take time. The deadline does not reset after a restart, and downtime counts against it.

## Profiles and switches

- `r4_original.json` evaluates the original P/E checkpoint controls and deployed legacy schedule (`dtau0=-0.05`) under `runs/r4_recipe_tuning_original/`. It does not invoke a training optimizer.
- `r4_config.json` enables the candidate queue under `runs/r4_recipe_tuning/`. Named `switches` omit an experiment or select its original control; inspect `--plan-only` to see the resolved arms and per-arm implementation gates. A switch being enabled does not make a blocked executor available.
- Historical V34/V35/E entry points retain their legacy defaults unless an R4 argument or warm-start is passed. Candidate checkpoints remain per-arm until full test750 review; they do not replace production assets automatically.

New training arms warm-start from the existing EMA weights with a **fresh optimizer**, rather than a historical training optimizer. Resuming an interrupted R4 arm instead restores its saved optimizer, EMA, RNG streams and Tail-SWA state.

From the repository root, inspect either plan without asset/GPU probes or output writes:

```bash
python -m exp.r4_recipe_tuning.runtime.queue --plan-only --config docs/system/optimization/training/r4_config.json
python -m exp.r4_recipe_tuning.runtime.queue --plan-only --config docs/system/optimization/training/r4_original.json
```

## Startup and source freeze

On 2026-11-29 the user authorized starting alongside the existing 1,833 MiB allocation. Startup requires **at least 20,480 MiB free** and **GPU utilization at or below 5%**. Existing CUDA compute PIDs are recorded and left intact; an allocation alone does not veto startup. These are startup checks, so a running training/referee process is expected to exceed 5% utilization and consume free memory.

The launcher verifies source hashes, assets/model contracts, and the GPU thresholds, then refuses a second `cleave-r4` session. Queue state also refuses a duplicate live worker. The R0 diagnostic additionally loads the declared large caches. Missing required assets or incompatible checkpoints block execution; optional raw RGB caches are not fabricated.

**While this queue is running, do not run `sync_4090.ps1`, regenerate or replace the remote manifest, edit remote configs, or overlay runtime files.** The freeze includes this runbook and `docs/system/README.md`, because both belong to the manifest. Local cleanup may proceed independently. To deploy a changed recipe/source after the current run, create a new output directory; existing queue resume requires unchanged config and manifest hashes.

For a future run, sync only after the source/config is frozen and the existing experiment worker has finished:

```powershell
pwsh -File exp/r4_recipe_tuning/sync_4090.ps1
```

The sync script overlays changed manifest-listed source/config/test/document files, checks their hashes, and does not upload caches/weights, delete remote files, or launch GPU work.

On the 4090, use the verified environment explicitly; the system `python` is not the experiment environment:

```bash
cd /root/Workspace/WEAVE
/opt/conda/envs/cu121/bin/python -m exp.r4_recipe_tuning.runtime.queue --preflight --config docs/system/optimization/training/r4_config.json
bash exp/r4_recipe_tuning/run_4090.sh --config docs/system/optimization/training/r4_config.json
```

The launcher runs the queue inside detached tmux and sets the offline model/cache environment. Launch only when preflight reports `ready: true`; do not terminate unrelated GPU processes to pass it.

## Inspecting progress

Run read-only commands in the existing remote checkout:

```bash
cd /root/Workspace/WEAVE
tmux list-sessions
tmux attach -t cleave-r4
# Detach with Ctrl-b, then d. Closing SSH does not stop this tmux worker.
tail -n 25 runs/r4_recipe_tuning/logs/queue.log
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader
/opt/conda/envs/cu121/bin/python -c 'import collections,json,pathlib; s=json.loads(pathlib.Path("runs/r4_recipe_tuning/queue_state.json").read_text()); print(s["status"], "pid", s.get("worker_pid")); print(dict(collections.Counter(v["status"] for v in s["arms"].values()))); print([(k,v["status"]) for k,v in s["arms"].items() if v["status"] not in ("DONE","PENDING")])'
```

| Evidence under the configured `output_dir` | Meaning |
|---|---|
| `queue_state.json` | Worker PID, cumulative deadline, per-arm status/result, stop/error information; use its compact summary instead of dumping the asset manifest |
| `logs/queue.log` | Training updates, losses, throughput, evaluation output and failures |
| `<arm>/pcore/<name>/train_progress.json` | P checkpoint-boundary progress, rather than a per-step heartbeat; E progress is currently reported in `queue.log` |
| `<arm>/pcore/<name>/*resume*.pt` | P durable training state, saved every 200 updates; retains two numbered snapshots in addition to its resume file |
| `<arm>/ecore/<name>/resume.pt` | E durable training state, overwritten atomically every 200 updates; no numbered E snapshot retention is implemented |
| `*/evaluation/measured/*/eval.json` and `inference/measured/*/eval.json` | Task-level formal scores, counts and rows |
| `REPORT.json` / `REPORT.md` | Written when queue execution exits, including partial/failed exits; not a live heartbeat or a substitute for raw per-arm results |

Estimate training ETA from completed updates and recent throughput; model/cache startup, checkpoint I/O and full evaluation add overhead. Prefer checking around that ETA rather than frequent GPU polling. A high Top-1 at lower DINO-C alone does not establish a better Pareto frontier or an improvement over P-Core.

The independent status tool（`exp/r4_monitoring/status.py`，本地工作副本，待独立代码整合） and result exporter（`exp/r4_monitoring/report.py`，本地工作副本，待独立代码整合） use only the Python standard library. They do not import trainers, allocate GPU memory, or change queue state/config/manifest. They are for a requested one-shot check; do not schedule repeated polling. Deploy only their new `exp/r4_monitoring/` package if needed; do not run the experiment sync script during this run. From the repository root:

```bash
python -m exp.r4_monitoring.status --run-dir runs/r4_recipe_tuning
python -m exp.r4_monitoring.status --run-dir runs/r4_recipe_tuning --json
python -m exp.r4_monitoring.report --run-dir runs/r4_recipe_tuning --verify-rows
```

The exporter includes R1 `points` as well as P/E `levels`, checks formal counts, canonical task IDs and Cross/Same labels, preserves all metrics in JSON (`--json`), and lists incomplete/blocked arms explicitly. `--verify-rows` opens each evidence file and checks its 750 rows against `eval_protocol/tasks_750.json`. The current queue's built-in `REPORT` omits R1 schedule `points`; use this exporter and original task-level evidence for a complete account. Both commands print to stdout by default. The exporter accepts `--output <new-path>` for a new snapshot and refuses to overwrite existing evidence. Local snapshots of the remote run must include the referenced `evaluation/measured/` and `inference/measured/` files for row verification.

The queue remains detached in `cleave-r4`; no separate polling observer is running. Do not create one by default. When a status check is requested, run the one-shot `status` command and inspect the existing queue log. For a later full snapshot, archive `queue_state.json`, `plan.json` and the referenced `evaluation/measured/` and `inference/measured/` files, then run `report --verify-rows` locally.

### Figure freeze until tuning finishes

**User decision, 2026-11-29:** do not modify or regenerate figures during tuning. Finish the complete tuning account first, explicitly recording failed/blocked/unrun arms, then choose the best verified candidates from the complete results and update a separate copy of the paper's All750 triptych. Interim selection is not final selection. The one-shot status and report commands do not invoke plotting.

After the tuning queue has reached a terminal state and the full final report has been reviewed, the independent overlay tool（`exp/r4_monitoring/plot.py`，本地工作副本，待独立代码整合） is available:

```bash
python -m exp.r4_monitoring.plot --run-dir runs/r4_recipe_tuning_monitoring --output docs/performance/protocol_comparison/r4_recipe_tuning_next/figures --max-points 6
```

The output directory must be new/empty. This reuses the paper renderer and original curves, verifies canonical task identities, and recomputes **All750** directly from all 750 rows. The candidate set must come from the terminal report; selection is exploratory on the same test set. Original paper files are hash-checked and left unchanged. New R4 points appear only in the quality panels because R4 RGB-to-RGB throughput has not been measured. Training update speed is not inference throughput. Do not run this command during tuning.

An earlier 19:44 draft copy was removed after the instruction to defer all plotting until tuning is complete. No R4 figure currently exists. This runbook documents the future final-copy command; do not run it during this tuning run.

## Stopping and resuming

For an intentional safe stop, read the live worker PID from `queue_state.json`, verify its command, then send **that queue worker** `SIGTERM` (or `SIGINT`). Its handler requests a stop; training finishes the current update and writes resume state. Let the worker exit. Do not use `kill -9` or kill tmux to request a checkpoint. Generation/evaluation may finish its current call before the queue returns.

After a stopped worker is confirmed dead and GPU startup thresholds pass, rerun the same launcher command with the **same config, manifest and output directory**. There is no separate `--resume` flag. Completed arms are skipped, and interrupted training loads the arm-local resume checkpoint. A stale `RUNNING` state with a dead PID can be recovered; an existing live worker is rejected. If an empty old tmux session remains, close it only after checking its worker has ended.

A config or manifest mismatch is an integrity failure, not a reason to delete state or bypass the check. A changed experiment needs a new output directory.

## Implementation and evidence gates

| Component | Implementation/evidence status |
|---|---|
| E/P original controls; R1 legacy/lambda/tau0/both | Implemented; `DONE` in the 21:01 handed-off snapshot |
| P objectives F0–F4/J1 | All six `DONE` in that snapshot; use their task-level results for comparisons, not training loss alone |
| R3-E-F0 / Cap / F6b-S / StyleRamp | F0 and Cap `DONE`, F6b-S `BLOCKED`, StyleRamp `RUNNING` in that snapshot |
| R4/R5 optimizers | LR/Burn0/Beta arms were still pending; these are a limited pilot matrix, not the attachment's protected three-hour-per-core search |
| `R4-P-Mu-Rel1` / `R5-E-Mu-Rel1` | Placeholder (`implemented=false`); no registered calibration-and-training executor in this frozen queue |
| `R6-winner-extension` / `R6-joint-eval` | Placeholder (`implemented=false`); no registered executor |
| `R1-A3-hard` / `R1-A3-shrunk` | Excluded from this profile (`p_a3_router=false`) and not implemented. Original CUDA KMeans35 membership labels are absent, cached 417D inputs are fp16, and CPU reconstruction fails stored prototype identity checks. Do not replace membership with nearest-prototype labels |
| `R3-E-F6b-S` | Queue entry is an enabled placeholder (`implemented=false`), so it will become `BLOCKED` if reached. The original S arm changes only the style feature target; Haar stays at its original target. Therefore missing endpoint-Haar implementation is **not** a prerequisite for S. The required gate is real mode3/endpoint/alpha mapping plus endpoint feature-loss and gradient parity with the original objective. Haar RMS is a separate H/SH extension and must not be conflated with S |
| `R4-P-Mu-Rel1` / `R5-E-Mu-Rel1` | Enabled placeholders, not executable registered arms. Optimizer/calibration helpers exist; before counting these as tested, implement a recipe-matched shadow calibration/training executor and produce separate P/E `eta_ref` evidence. Never guess a relative LR |
| Raw RGB teacher targets | Off in the candidate profile; mapped caches with task/pair IDs, RGB range and provenance are required before enabling |
| `R6-winner-extension` / `R6-joint-eval` | Plan entries only (`implemented=false`); no registered executors. Winner checkpoints and implementation/validation are still required. Waiting for a winner alone does not unblock them |

State starts with `PENDING` entries; a known unsupported enabled arm becomes `BLOCKED` only when the queue reaches it. Excluded arms are absent from the resolved plan. `PARTIAL_BLOCKED`, `DEADLINE_RESERVE`, `STOP_REQUESTED` and `FAILED` are not successful completion of the full plan.

Every accepted quality point requires 750 rows split into 600 cross-style and 150 same-style tasks, decoded through S10 with no Same150 bypass. Preserve failed, blocked and unfinished arms in the final account.
