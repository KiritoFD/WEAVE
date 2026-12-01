import csv
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("G:/WEAVE")
DATA = ROOT / "docs/1130clean/data"
TMP = ROOT / "tmp/1130clean"

EVIDENCE = json.loads((TMP / "weave_evidence.json").read_text(encoding="utf-8"))
RECORDS = EVIDENCE["json_records"]
FILES = {entry["path"]: entry for entry in EVIDENCE["binary_files"]}


def metric(record_path, level=None):
    record = RECORDS[record_path]
    if level is not None:
        record = record[level]
    return {
        key: record[key]
        for key in (
            "csd_top1",
            "dino_c",
            "dino_s",
            "same150_top1",
            "style_affinity",
            "lpips",
        )
        if key in record
    }


def candidate(
    path,
    experiment,
    trajectory,
    step,
    retain,
    reason,
    metric_on_candidate=None,
    metric_sources=None,
):
    source = FILES[path]
    return {
        "path": path,
        "bytes": source["bytes"],
        "allocated": source["allocated"],
        "mtime": source["mtime"],
        "inode": source["inode"],
        "nlink": source["nlink"],
        "experiment": experiment,
        "trajectory": trajectory,
        "snapshot_step": step,
        "why": reason,
        "retain": retain,
        "metric_on_candidate": metric_on_candidate or {},
        "metric_sources": metric_sources or [],
    }


delete = []

# V22: only the continuous T4S 300-3600 snapshot lineage. Keep the measured
# best window and terminal overfit point; the other snapshots have no retained
# evaluation evidence of their own.
v22_keep = (
    "runs/v22/tmatrix/slf_T4Ssnap1200.pt;"
    "runs/v22/tmatrix/slf_T4Ssnap1500.pt;"
    "runs/v22/tmatrix/slf_T4Ssnap3600.pt"
)
for step in (300, 600, 900, 1800, 2100, 2400, 2700, 3000, 3300):
    delete.append(
        candidate(
            f"runs/v22/tmatrix/slf_T4Ssnap{step}.pt",
            "V22",
            "T4S continuous duration",
            step,
            v22_keep,
            "Unmeasured intermediate of one T4S lineage; measured 1200/1500 peak and 3600 terminal are retained.",
            {},
            ["docs/1130clean/01_WEAVE_experiment_archaeology.md"],
        )
    )

# V27 unified EMA lineage: all four previews and the s4000 results exist.
v27_unified_keep = (
    "runs/v27_mainline/prism1_unified/ema_s4000.pt;"
    "runs/v27_mainline/prism1_unified/resume.pt;"
    "runs/v27_mainline/prism1_unified/pairs.pt;"
    "runs/v27_mainline/prism1_unified/preview_s*.json;"
    "runs/v27_mainline/prism1_unified/results_s4000.json"
)
for step in (1000, 2000, 3000):
    delete.append(
        candidate(
            f"runs/v27_mainline/prism1_unified/ema_s{step}.pt",
            "V27",
            "prism1_unified EMA",
            step,
            v27_unified_keep,
            "Earlier EMA of the same student lineage; s4000 terminal/resume and every preview JSON are retained.",
            metric(
                f"runs/v27_mainline/prism1_unified/preview_s{step}.json",
                "l100",
            ),
            [f"runs/v27_mainline/prism1_unified/preview_s{step}.json"],
        )
    )

v27_v1 = metric("runs/v27_mainline/measured/P2_Rollout_Glob_s1000/summary_arm.json", "cross600")
delete.append(
    candidate(
        "runs/v27_mainline/P2_Rollout_Glob_s1000.pt",
        "V27",
        "v1 P2_Rollout_Glob",
        1000,
        "runs/v27_mainline/P2_Rollout_Glob_s500.pt;runs/v27_mainline/measured/P2_Rollout_Glob_s500/**",
        "The s500 checkpoint is the measured winner; the s1000 metrics remain in measured records.",
        v27_v1,
        ["runs/v27_mainline/measured/P2_Rollout_Glob_s1000/summary_arm.json"],
    )
)

for step in (500, 1000):
    delete.append(
        candidate(
            f"runs/v27_mainline/v2_P2_Rollout_Glob_s{step}.pt",
            "V27",
            "v2 P2_Rollout_Glob",
            step,
            "runs/v27_mainline/v2_P2_Rollout_Glob_s1500.pt;runs/v27_mainline/measured/v2_P2_Rollout_Glob_s*_*/**",
            "The s1500 endpoint is the best measured v2 rollout point; earlier step metrics are retained.",
            metric(
                f"runs/v27_mainline/measured/v2_P2_Rollout_Glob_s{step}/summary_arm.json",
                "cross600",
            ),
            [f"runs/v27_mainline/measured/v2_P2_Rollout_Glob_s{step}/summary_arm.json"],
        )
    )

# V28: completed student lineages. Retain final, resume, latest EMA and the
# result/config evidence; drop only earlier EMA checkpoints.
by_dir = defaultdict(list)
for path in FILES:
    if path.startswith("runs/v28_unified/students/") and path.endswith(".pt"):
        by_dir[path.rsplit("/", 1)[0]].append(path)

for directory, paths in sorted(by_dir.items()):
    names = {path.rsplit("/", 1)[-1] for path in paths}
    finals = sorted(name for name in names if name.endswith("_final.pt"))
    ema_names = sorted(
        (name for name in names if re.fullmatch(r"ema_s\d+\.pt", name)),
        key=lambda name: int(re.search(r"ema_s(\d+)", name).group(1)),
    )
    if not finals or "resume.pt" not in names or not ema_names:
        continue
    latest_ema = ema_names[-1]
    retained = ";".join([f"{directory}/{finals[0]}", f"{directory}/resume.pt", f"{directory}/{latest_ema}"])
    for name in ema_names[:-1]:
        delete.append(
            candidate(
                f"{directory}/{name}",
                "V28",
                directory.rsplit("/", 1)[-1],
                int(re.search(r"ema_s(\d+)", name).group(1)),
                retained,
                "Completed lineage has final/resume/results; only the latest EMA is retained.",
                {},
                [f"{directory}/results.json"],
            )
        )

# V29: preserve the selected best s3500 and, where measured as a terminal
# comparison, s5000. The earlier snapshots have no unique role.
v29_specs = {
    "P1_CleanQ32_K8": (1500, 2500),
    "P2_CrossDebias_PoolC": (1500, 2500),
    "P2b_CrossDebias_NormU": (2000,),
    "P3_HighT_EndpointSWD": (2000,),
    "P4_ContinuousAbstract": (2000,),
}
for arm, steps in v29_specs.items():
    keep_steps = (4000,) if arm in {"P1_CleanQ32_K8", "P2_CrossDebias_PoolC"} else (3500, 5000)
    retained = ";".join(
        f"runs/v29_biglittle/pcore/{arm}/{arm}_s{step}.pt" for step in keep_steps
    )
    report = RECORDS[f"runs/v29_biglittle/pcore/{arm}/arm_report.json"]
    for step in steps:
        candidate_metric = report["snapshots"][f"s{step}"]["s100"]
        delete.append(
            candidate(
                f"runs/v29_biglittle/pcore/{arm}/{arm}_s{step}.pt",
                "V29",
                arm,
                step,
                retained,
                "Early snapshot in one arm; selected best and measured terminal checkpoints are retained.",
                candidate_metric,
                [f"runs/v29_biglittle/pcore/{arm}/arm_report.json"],
            )
        )

# V33: each arm has a single evaluated terminal s3500 checkpoint. Earlier
# snapshots have no per-step evaluation record.
for arm in (
    "p1/P1_Q0_zero_pad",
    "p1/P1_Q1_q64_plus",
    "p1/P1_Q2_partial_whiten",
    "p2/P2_S0_upsample16",
    "p2/P2_S1_hi32",
    "p2/P2_S2_hi32_pert30",
):
    arm_name = arm.rsplit("/", 1)[-1]
    retained = (
        f"runs/v33_semantic_control/{arm}/{arm_name}_s3500.pt;"
        f"runs/v33_semantic_control/{arm}/arm_report.json"
    )
    for step in (500, 1000, 1500, 2000, 2500, 3000):
        delete.append(
            candidate(
                f"runs/v33_semantic_control/{arm}/{arm_name}_s{step}.pt",
                "V33",
                arm_name,
                step,
                retained,
                "Unevaluated early snapshot; the evaluated s3500 terminal and arm_report are retained.",
                {},
                [f"runs/v33_semantic_control/{arm}/arm_report.json"],
            )
        )

delete.sort(key=lambda row: row["path"])

groups = defaultdict(lambda: {"count": 0, "allocated": 0})
for row in delete:
    groups[row["experiment"]]["count"] += 1
    groups[row["experiment"]]["allocated"] += row["allocated"]

plan = {
    "created": EVIDENCE["created"],
    "updated": datetime.now(timezone.utc).isoformat(),
    "status": "PROPOSED_ONLY_NOT_EXECUTED",
    "scope": "Exact same-lineage intermediate checkpoints only. Cache, raw, measured, pools, holdout, calibration and active R4 assets are excluded.",
    "hashing_used": False,
    "delete_file_count": len(delete),
    "delete_logical_bytes": sum(row["bytes"] for row in delete),
    "delete_allocated_bytes": sum(row["allocated"] for row in delete),
    "groups": dict(sorted(groups.items())),
    "delete": delete,
    "protected_roots": [
        "runs/r4_recipe_tuning/**",
        "runs/r4_day_*/**",
        "runs/**/cache/**",
        "runs/**/latents/**",
        "runs/**/pools/**",
        "runs/**/raw/**",
        "runs/**/measured/**",
        "runs/**/holdout/**",
        "runs/**/calib/**",
        "runs/**/pairs.pt",
        "runs/**/resume.pt",
        "all different-arm weights",
        "all selected final/peak/terminal checkpoints",
    ],
    "execution": {
        "script": "docs/1130clean/scripts/preview_cleanup.py",
        "default_mode": "PREVIEW_ONLY",
        "confirmation_token": "DELETE_1130_CLEANUP",
        "checks": [
            "path is a regular file under /root/Workspace/WEAVE",
            "inode matches",
            "mtime matches within 0.01 s",
            "logical size matches",
            "allocated blocks match",
            "hard link count matches",
            "no protected path or suffix",
        ],
        "on_any_mismatch": "abort the entire batch before deleting",
    },
}
(DATA / "checkpoint_cleanup_plan.json").write_text(
    json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)

with (DATA / "checkpoint_cleanup_log.csv").open("w", newline="", encoding="utf-8-sig") as handle:
    writer = csv.writer(handle)
    writer.writerow(
        [
            "action",
            "experiment",
            "trajectory",
            "snapshot_step",
            "path",
            "logical_bytes",
            "allocated_bytes",
            "inode",
            "mtime_unix",
            "retained",
            "metric_on_candidate",
            "metric_sources",
            "reason",
        ]
    )
    for row in delete:
        writer.writerow(
            [
                "PROPOSED_DELETE",
                row["experiment"],
                row["trajectory"],
                row["snapshot_step"],
                row["path"],
                row["bytes"],
                row["allocated"],
                row["inode"],
                row["mtime"],
                row["retain"],
                json.dumps(row["metric_on_candidate"], ensure_ascii=False, sort_keys=True),
                ";".join(row["metric_sources"]),
                row["why"],
            ]
        )

summary = {
    "created": EVIDENCE["created"],
    "status": plan["status"],
    "delete_candidates": len(delete),
    "delete_logical_bytes": plan["delete_logical_bytes"],
    "delete_allocated_bytes": plan["delete_allocated_bytes"],
    "delete_allocated_gib": round(plan["delete_allocated_bytes"] / 2**30, 3),
    "groups": plan["groups"],
    "caches_deleted": 0,
    "files_deleted": 0,
}
(DATA / "summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(summary, ensure_ascii=False, indent=2))
