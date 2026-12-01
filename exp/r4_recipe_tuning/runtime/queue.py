"""Fail-closed single-GPU serial queue and status machine."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
import signal
import subprocess
import time
import traceback
from pathlib import Path

import torch

from exp.r4_recipe_tuning.checkpoint import atomic_json
from exp.r4_recipe_tuning.config import RunConfig
from exp.r4_recipe_tuning.runtime.assets import inspect_assets
from src.utils.runtime import REPO


ARM_PLAN = (
    {"id": "R0-preflight", "kind": "diagnostic", "required": True, "implemented": True},
    {"id": "R0-P-original", "kind": "baseline_p", "required": True, "implemented": True},
    {"id": "R0-E-original", "kind": "baseline_e", "required": True, "implemented": True},
    {"id": "R1-schedule-legacy", "kind": "frozen_eval", "required": True, "implemented": True, "variant": "legacy"},
    {"id": "R1-schedule-lambda", "kind": "frozen_eval", "required": True, "implemented": True, "variant": "continuous_lambda"},
    {"id": "R1-schedule-tau0", "kind": "frozen_eval", "required": True, "implemented": True, "variant": "continuous_tau0"},
    {"id": "R1-schedule-both", "kind": "frozen_eval", "required": True, "implemented": True, "variant": "continuous_both"},
    {"id": "R1-A3-hard", "kind": "frozen_eval", "required": True, "implemented": False, "variant": "a3_hard", "block_reason": "BLOCKED: original K8 build used CUDA KMeans35 RNG; cached bank has no canonical labels and stores normalized 417D inputs only in fp16; CPU reconstruction failed sub_raw417/sub_scene identity checks on multiple clusters, and the full-precision feature cache is unavailable. Per plan, do not infer/relabel clusters by nearest prototype."},
    {"id": "R1-A3-shrunk", "kind": "frozen_eval", "required": True, "implemented": False, "variant": "a3_shrunk", "block_reason": "BLOCKED: original K8 build used CUDA KMeans35 RNG; cached bank has no canonical labels and stores normalized 417D inputs only in fp16; CPU reconstruction failed sub_raw417/sub_scene identity checks on multiple clusters, and the full-precision feature cache is unavailable. Per plan, do not infer/relabel clusters by nearest prototype."},
    {"id": "R2-P-F0", "kind": "p_train", "required": True, "implemented": True, "updates": 600, "lr": 1.5e-5, "burn": 25, "swd_policy": "first6", "jacobian_power": 0.0, "y_full": False, "schedule": "legacy"},
    {"id": "R2-P-F1", "kind": "p_train", "required": True, "implemented": True, "updates": 600, "lr": 1.5e-5, "burn": 25, "swd_policy": "first6", "jacobian_power": 0.0, "y_full": True},
    {"id": "R2-P-F2", "kind": "p_train", "required": True, "implemented": True, "updates": 600, "lr": 1.5e-5, "burn": 25, "swd_policy": "random6", "jacobian_power": 0.0, "y_full": True},
    {"id": "R2-P-F3", "kind": "p_train", "required": True, "implemented": True, "updates": 600, "lr": 1.5e-5, "burn": 25, "swd_policy": "stratified6", "jacobian_power": 0.0, "y_full": True},
    {"id": "R2-P-F4", "kind": "p_train", "required": True, "implemented": True, "updates": 600, "lr": 1.5e-5, "burn": 25, "swd_policy": "stratified6", "jacobian_power": 0.0, "y_full": True, "pool_mode": "skip_pool"},
    {"id": "R2-P-J1", "kind": "p_train", "required": True, "implemented": True, "updates": 500, "lr": 1.5e-5, "burn": 25, "swd_policy": "stratified6", "jacobian_power": 0.5, "y_full": True},
    {"id": "R3-E-F0", "kind": "e_train", "required": True, "implemented": True, "updates": 500, "style_target": "interpolated"},
    {"id": "R3-E-Cap", "kind": "e_train", "required": True, "implemented": True, "updates": 500, "style_target": "interpolated", "pixel_cap_ratio": 0.35},
    {"id": "R3-E-F6b-S", "kind": "e_train", "required": True, "implemented": False, "updates": 500, "style_target": "endpoint_barycenter", "block_reason": "endpoint-Haar and endpoint-feature gradient parity not yet validated on the E objective"},
    {"id": "R3-E-StyleRamp", "kind": "e_train", "required": True, "implemented": True, "updates": 500, "style_target": "interpolated", "mid_loss_type": "style_ramp"},
    {"id": "R4-P-LR-low", "kind": "p_optimizer", "required": True, "implemented": True, "updates": 600, "lr": 5e-6, "burn": 25, "swd_policy": "stratified6", "jacobian_power": 0.5, "y_full": True},
    {"id": "R4-P-LR-high", "kind": "p_optimizer", "required": True, "implemented": True, "updates": 600, "lr": 3e-5, "burn": 25, "swd_policy": "stratified6", "jacobian_power": 0.5, "y_full": True},
    {"id": "R4-P-Burn0", "kind": "p_optimizer", "required": True, "implemented": True, "burn": 0},
    {"id": "R4-P-Beta", "kind": "p_optimizer", "required": True, "implemented": True, "betas": [0.5, 0.99]},
    {"id": "R4-P-Mu-Rel1", "kind": "p_muon", "required": True, "implemented": False, "optimizer": "muon_adamw", "block_reason": "requires recipe-matched P shadow calibration artifact"},
    {"id": "R5-E-LR-low", "kind": "e_optimizer", "required": True, "implemented": True, "lr": 1e-5},
    {"id": "R5-E-LR-high", "kind": "e_optimizer", "required": True, "implemented": True, "lr": 1e-4},
    {"id": "R5-E-Burn0", "kind": "e_optimizer", "required": True, "implemented": True, "burn": 0},
    {"id": "R5-E-Beta", "kind": "e_optimizer", "required": True, "implemented": True, "betas": [0.0, 0.99]},
    {"id": "R5-E-Mu-Rel1", "kind": "e_muon", "required": True, "implemented": False, "optimizer": "muon_adamw", "block_reason": "requires recipe-matched E shadow calibration artifact"},
    {"id": "R6-winner-extension", "kind": "extend", "required": False, "implemented": False, "block_reason": "depends on verified R4/R5 winner checkpoint"},
    {"id": "R6-joint-eval", "kind": "joint_eval", "required": True, "implemented": False, "block_reason": "requires verified E/P winner assets"},
)


def build_arm_plan(config: RunConfig) -> tuple[dict, ...]:
    """Resolve opt-in experiments without changing historical trainer defaults."""
    if config.profile == "original":
        return tuple(dict(item) for item in ARM_PLAN if item["id"] in {"R0-preflight", "R0-P-original", "R0-E-original", "R1-schedule-legacy"})
    enabled = config.switches
    result = []
    for source in ARM_PLAN:
        arm = dict(source)
        arm_id = arm["id"]
        if arm_id.startswith("R1-schedule-") and arm_id != "R1-schedule-legacy" and not enabled.get("continuous_schedule", False):
            continue
        if arm["kind"] == "frozen_eval" and arm.get("variant", "").startswith("a3_") and not enabled.get("p_a3_router", False):
            continue
        if arm_id == "R2-P-F1" and not enabled.get("p_full_batch_y16", False):
            continue
        if arm_id in {"R2-P-F2", "R2-P-F3"} and not enabled.get("p_swd_sampling", False):
            continue
        if arm_id == "R2-P-J1" and not enabled.get("p_endpoint_jacobian", False):
            continue
        if arm_id == "R3-E-F6b-S" and not enabled.get("e_endpoint_barycenter", False):
            continue
        if arm["kind"] in {"p_train", "p_optimizer", "p_muon"} and not enabled.get("p_warmstart_training", False):
            continue
        if arm["kind"] in {"e_train", "e_optimizer", "e_muon"} and not enabled.get("e_warmstart_training", False):
            continue
        if arm["kind"] in {"p_optimizer", "e_optimizer", "p_muon", "e_muon"} and not enabled.get("optimizer_tuning", False):
            continue
        if arm_id in {"R4-P-Mu-Rel1", "R5-E-Mu-Rel1"} and not enabled.get("muon", False):
            continue
        if arm_id == "R3-E-Cap" and not enabled.get("e_pixel_gradient_cap", False):
            continue
        if arm_id == "R3-E-StyleRamp" and not enabled.get("e_mid_lambda_weight", False):
            continue
        if not enabled.get("zero_lr_burn_in", False):
            arm["burn"] = 0
        if not enabled.get("tail_swa", False):
            arm["tail_swa"] = False
        if arm["kind"] in {"p_train", "p_optimizer", "p_muon"} and arm_id != "R2-P-F0" and not enabled.get("p_full_batch_y16", False):
            arm["y_full"] = False
        if not enabled.get("p_swd_sampling", False) and arm["kind"] in {"p_train", "p_optimizer", "p_muon"}:
            arm["swd_policy"] = "first6"
        if not enabled.get("p_endpoint_jacobian", False):
            arm["jacobian_power"] = 0.0
        if not enabled.get("e_endpoint_barycenter", False):
            arm["style_target"] = "interpolated"
        if not enabled.get("e_pixel_gradient_cap", False):
            arm["pixel_cap_ratio"] = 0.0
        result.append(arm)
    return tuple(result)


class QueueInterrupted(RuntimeError):
    pass


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _source_hash(root: Path = REPO) -> str | None:
    from exp.r4_recipe_tuning.checkpoint import sha256_file
    path = root / "exp/r4_recipe_tuning/continuation/manifests/source_manifest.json"
    return sha256_file(path) if path.exists() else None


def _gpu_snapshot(device: str) -> dict:
    if not torch.cuda.is_available():
        return {"available": False, "reason": "torch.cuda.is_available() is false"}
    index = int(device.split(":", 1)[1]) if ":" in device else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    return {"available": True, "name": props.name, "total_bytes": props.total_memory,
            "allocated_bytes": torch.cuda.memory_allocated(index),
            "reserved_bytes": torch.cuda.memory_reserved(index)}


def _gpu_processes(index: str) -> list[dict]:
    """List processes attached to the selected GPU; CPU-only work is allowed."""
    try:
        text = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader,nounits", "-i", index],
            text=True, stderr=subprocess.STDOUT, timeout=10)
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        return [{"error": str(exc)}]
    rows = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",", 2)]
        if len(fields) == 3 and fields[0]:
            rows.append({"pid": fields[0], "name": fields[1], "used_memory_mib": fields[2]})
    return rows


def _write_plan_preview(config: RunConfig, out: Path, arm_plan: tuple[dict, ...]) -> None:
    rows = [{"id": arm["id"], "kind": arm["kind"], "implemented": arm.get("implemented", False),
             "reason": arm.get("block_reason"), "updates": arm.get("updates"), "lr": arm.get("lr"),
             "burn": arm.get("burn"), "betas": arm.get("betas"), "switches": config.switches}
            for arm in arm_plan]
    atomic_json(out / "plan.json", {"profile": config.profile, "switches": config.switches,
                                    "wall_hours": config.wall_hours,
                                    "deadline_policy": "cumulative wall-clock across queue restarts",
                                    "arms": rows})


def audit(config: RunConfig, root: Path = REPO) -> dict:
    assets = inspect_assets(config, root=root, load_large_caches=False)
    processes = _gpu_processes(config.device.split(":")[-1])
    gpu = {"available": torch.cuda.is_available()}
    try:
        smi = subprocess.check_output([
            "nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.free,memory.total",
            "--format=csv,noheader,nounits", "-i", config.device.split(":")[-1],
        ], text=True, stderr=subprocess.STDOUT, timeout=10).strip()
        util, used, free, total = [int(v.strip()) for v in smi.split(",")[:4]]
        gpu["nvidia_smi"] = {"utilization_pct": util, "memory_used_mib": used,
                              "memory_free_mib": free, "memory_total_mib": total}
        gpu["launch_policy"] = {"min_free_mib": config.gpu_min_free_mib,
                                 "max_utilization_pct": config.gpu_max_utilization_pct,
                                 "existing_processes": "record_only"}
        gpu["free_for_experiment"] = (gpu["available"] and free >= config.gpu_min_free_mib
                                       and util <= config.gpu_max_utilization_pct)
    except Exception as exc:
        gpu["nvidia_smi_error"] = str(exc)
        gpu["free_for_experiment"] = False
    return {"assets": assets, "gpu": gpu, "gpu_processes": processes,
            "ready": assets.get("ready", False) and gpu.get("free_for_experiment", False)}


def _paired_bootstrap(rows_a: list[dict], rows_b: list[dict], seed: int, reps: int = 2000) -> dict:
    from src.eval.metrics import paired_cluster_ci

    if len(rows_a) != 750 or len(rows_b) != 750:
        raise ValueError("paired comparison requires two full test750 row sets")
    return paired_cluster_ci(rows_a, rows_b, n_boot=reps, seed=seed, cross_only=False)


def _run_p_arm(config: RunConfig, arm: dict, root: Path, out: Path, state: dict) -> dict:
    from src.train.core.p_core import train_pcore_v34
    from exp.r4_recipe_tuning.checkpoint import atomic_json

    arm_root = out / arm["id"].replace("/", "_")
    run_name = arm["id"].replace("-", "_")
    updates = int(arm.get("updates", config.p_updates))
    lr = float(arm.get("lr", config.p_lr))
    warm_path = config.assets.resolve(root)["pcore"]
    checkpoint = arm_root / "pcore" / run_name / f"{run_name}_final.pt"
    if not checkpoint.exists():
        train_pcore_v34(
            run_name, checkpoint.parent, base_dim=208, cond_dim=384, style_mode="k8", use_adapter=False,
            analytic_mode="A0", updates=updates, lr=lr, batch_size=config.p_batch,
            seed_offset=config.seed,
            r4_enabled=True, r4_warmstart_ckpt=warm_path, r4_swd_policy=arm.get("swd_policy", "first6"),
            r4_swd_jacobian_power=float(arm.get("jacobian_power", 0.0)),
            r4_y16_full_batch=bool(arm.get("y_full", True)), r4_y_mode=arm.get("pool_mode", "src"),
            r4_checkpoint_interval=config.checkpoint_interval_steps,
            r4_burn_steps=int(arm.get("burn", config.burn_steps)),
            r4_warmup_steps=config.warmup_steps,
            r4_micro=config.p_micro,
            r4_lr=lr,
            r4_betas=tuple(arm.get("betas", config.p_betas)),
            r4_weight_decay=config.p_weight_decay,
            r4_ema_decay=config.p_ema_decay,
            r4_optimizer=arm.get("optimizer", config.p_optimizer),
            r4_enable_burn_in=bool(config.switches.get("zero_lr_burn_in", False) and int(arm.get("burn", config.burn_steps)) > 0),
            r4_enable_tail_swa=bool(config.switches.get("tail_swa", False) and arm.get("tail_swa", True)),
            r4_muon_relative_lr=arm.get("muon_relative_lr"),
            r4_muon_calibration=arm.get("muon_calibration"),
            r4_retain_resume_count=config.retain_resume_count,
            r4_should_stop=lambda: time.time() >= state["deadline_unix"] - config.safety_reserve_min * 60 or bool(state.get("stop_requested")),
            device=config.device,
        )
    if not checkpoint.exists():
        raise FileNotFoundError(f"P final checkpoint missing: {checkpoint}")
    from exp.r4_recipe_tuning.runtime.evaluation import evaluate_p
    eval_root = arm_root / "evaluation"
    result = evaluate_p(config, eval_root, run_name, checkpoint,
                        schedule_variant=arm.get("schedule", "legacy"))
    result["paired_source_bootstrap_95ci_all750"] = {
        "s060_minus_s085": _paired_bootstrap(
            json.loads((eval_root / "measured" / f"{run_name}_s060" / "eval.json").read_text())["rows"],
            json.loads((eval_root / "measured" / f"{run_name}_s085" / "eval.json").read_text())["rows"], config.seed),
        "s085_minus_s125": _paired_bootstrap(
            json.loads((eval_root / "measured" / f"{run_name}_s085" / "eval.json").read_text())["rows"],
            json.loads((eval_root / "measured" / f"{run_name}_s125" / "eval.json").read_text())["rows"], config.seed + 1),
    }
    atomic_json(arm_root / "result.json", result)
    return result


def _run_e_arm(config: RunConfig, arm: dict, root: Path, out: Path, state: dict) -> dict:
    from src.train.core.e_core import train_ecore_nodino
    from exp.r4_recipe_tuning.runtime.evaluation import evaluate_e

    arm_root = out / arm["id"]
    name = arm["id"].replace("-", "_")
    checkpoint = arm_root / "ecore" / name / f"{name}_final.pt"
    if not checkpoint.exists():
        recipe = {
            "lr": float(arm.get("lr", config.e_lr)),
            "betas": tuple(arm.get("betas", config.e_betas)),
            "weight_decay": float(arm.get("weight_decay", config.e_weight_decay)),
            "ema_decay": config.e_ema_decay,
            "warmup_steps": config.warmup_steps,
            "burn_steps": int(arm.get("burn", config.burn_steps)),
            "grad_clip": config.grad_clip_e,
            "optimizer": arm.get("optimizer", config.e_optimizer),
            "muon_relative_lr": arm.get("muon_relative_lr"),
            "muon_calibration_path": arm.get("muon_calibration_path"),
            "eff_batch": config.e_batch,
            "micro": config.e_micro,
            "pixel_micro": int(arm.get("pixel_count", config.e_pixel_micro)),
            "input_domain": arm.get("input_domain", "rec"),
            "raw_condition_cache": str(config.assets.resolve(root).get("raw_condition_cache", "")),
            "raw_pixel_cache": str(config.assets.resolve(root).get("raw_pixel_cache", "")),
            "raw_pixel_target": bool(arm.get("raw_pixel_target", False) and config.switches.get("e_raw_pixel_target", False)),
            "style_target": arm.get("style_target", "interpolated"),
            "mid_loss_type": arm.get("mid_loss_type", "original"),
            "pixel_cap_ratio": float(arm.get("pixel_cap_ratio", 0.0)),
            "tail_swa": bool(config.switches.get("tail_swa", False) and arm.get("tail_swa", True)),
            "tail_stride": 10,
        }
        train_ecore_nodino(
            name, updates=int(arm.get("updates", config.e_updates)),
            eff_batch=config.e_batch, micro=config.e_micro,
            pixel_micro=int(arm.get("pixel_count", config.e_pixel_micro)),
            lr_g=float(arm.get("lr", config.e_lr)),
            r4_warmstart_ckpt=config.assets.resolve(root)["ecore"],
            r4_output_root=arm_root, r4_recipe=recipe,
            r4_eval_levels=config.eval_levels_e, r4_evaluate=False,
            r4_should_stop=lambda: time.time() >= state["deadline_unix"] - config.safety_reserve_min * 60 or bool(state.get("stop_requested")),
            device=config.device,
        )
    if not checkpoint.exists():
        raise FileNotFoundError(f"E final checkpoint missing: {checkpoint}")
    result = evaluate_e(config, arm_root / "evaluation", name, checkpoint)
    atomic_json(arm_root / "result.json", result)
    return result


def _write_report(config: RunConfig, out: Path, state: dict) -> None:
    arms = state.get("arms", {})
    rows = []
    for arm_id, entry in arms.items():
        result = entry.get("result", {})
        for point in result.get("levels", []):
            metrics = point["metrics"]
            rows.append({"arm": arm_id, "level": point["level"], "dino_c": metrics["dino_c"],
                         "dino_s": metrics["dino_s"], "csd_top1": metrics["csd_top1"],
                         "lpips": metrics["lpips"], "same150_top1": metrics["same150_top1"],
                         "status": entry["status"]})
        for point in result.get("full750_levels", []):
            metrics = point["summary"]
            rows.append({"arm": arm_id, "level": point["arm"], "dino_c": metrics["dino_c"],
                         "dino_s": metrics["dino_s"], "csd_top1": metrics["csd_top1"],
                         "lpips": metrics["lpips"], "same150_top1": metrics["same150_top1"],
                         "status": entry["status"]})
    report = {"status": state.get("status"), "completed_arms": sum(v["status"] == "DONE" for v in arms.values()),
              "blocked_arms": {k: v.get("reason") for k, v in arms.items() if v["status"] == "BLOCKED"},
              "failed_arms": {k: v.get("error") for k, v in arms.items() if v["status"] == "FAILED"},
              "protocol": {"n_total": 750, "cross600": 600, "same150": 150, "decoder": "S10"},
              "rows": rows}
    atomic_json(out / "REPORT.json", report)
    lines = ["# CLEAVE R4.1 Recipe Tuning", "",
             f"Queue status: {report['status']}; completed arms: {report['completed_arms']}",
             "Every listed quality row must come from a verified full test750 (Cross600+Same150).", "",
             "| Arm | Level | DINO-C | DINO-S | CSD Top-1 | LPIPS | Same150 Top-1 | Status |",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        lines.append(f"| {r['arm']} | {r['level']} | {r['dino_c']:.4f} | {r['dino_s']:.4f} | {r['csd_top1']*100:.2f}% | {r['lpips']:.4f} | {r['same150_top1']*100:.1f}% | {r['status']} |")
    lines += ["", "## Blocked or incomplete arms", ""]
    for arm_id, reason in report["blocked_arms"].items():
        lines.append(f"- `{arm_id}`: {reason}")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_config(path: Path) -> RunConfig:
    return RunConfig.read(path)


def run_queue(config: RunConfig, *, root: Path = REPO, plan_only: bool = False) -> dict:
    config.validate()
    arm_plan = build_arm_plan(config)
    if plan_only:
        return {"profile": config.profile, "switches": config.switches,
                "arm_plan": arm_plan,
                "scope": "original frozen baseline" if config.profile == "original" else "R4 candidate experiment"}
    out = root / config.output_dir
    out.mkdir(parents=True, exist_ok=True)
    _write_plan_preview(config, out, arm_plan)
    audit_result = audit(config, root=root)
    atomic_json(out / "preflight.json", audit_result)
    if not audit_result["ready"]:
        raise RuntimeError("R4.1 blocked: assets or exclusive GPU preflight failed; see preflight.json")
    state_path = out / "queue_state.json"
    config_hash = hashlib.sha256(json.dumps(asdict(config), sort_keys=True).encode("utf-8")).hexdigest()
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("status") == "RUNNING" and _pid_is_alive(int(state.get("worker_pid", 0))):
            raise RuntimeError("R4.1 queue state is already RUNNING; refusing duplicate worker")
        if state.get("config_sha256") != config_hash:
            raise RuntimeError("R4.1 config changed since queue creation; start a new output_dir to preserve resume integrity")
        if state.get("source_manifest_sha256") != _source_hash(root):
            raise RuntimeError("R4.1 source manifest changed since queue creation; use a new output_dir")
        for arm in arm_plan:
            state["arms"].setdefault(arm["id"], {"status": "PENDING"})
    else:
        state = {"status": "PENDING", "started_unix": time.time(), "deadline_unix": time.time() + config.wall_hours * 3600,
                 "config_sha256": config_hash,
                 "source_manifest_sha256": _source_hash(root),
                 "asset_manifest": audit_result["assets"],
                 "arms": {item["id"]: {"status": "PENDING"} for item in arm_plan}}
    if state.get("status") == "RUNNING" and not _pid_is_alive(int(state.get("worker_pid", 0))):
        state["status"] = "STOPPED_STALE_WORKER"
        state["stale_worker_recovered_unix"] = time.time()
    if not audit_result["ready"]:
        raise RuntimeError("R4.1 blocked: assets or exclusive GPU preflight failed; see preflight.json")
    state["status"] = "RUNNING"
    state["worker_pid"] = os.getpid()
    state["stop_requested"] = False
    atomic_json(state_path, state)
    stop_requested = False

    def request_stop(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        state["stop_signal"] = int(signum)
        state["stop_requested"] = True
        atomic_json(state_path, state)

    old_int, old_term = signal.signal(signal.SIGINT, request_stop), signal.signal(signal.SIGTERM, request_stop)
    try:
        for arm in arm_plan:
            if time.time() >= state["deadline_unix"] - config.safety_reserve_min * 60:
                state["status"] = "DEADLINE_RESERVE"
                break
            if stop_requested:
                state["status"] = "STOP_REQUESTED"
                break
            entry = state["arms"][arm["id"]]
            if entry.get("status") == "DONE":
                continue
            if not arm.get("implemented"):
                entry["status"] = "BLOCKED"
                entry["reason"] = arm.get("block_reason", "trainer_not_registered")
                entry["changed_unix"] = time.time()
                atomic_json(state_path, state)
                continue
            entry["status"] = "RUNNING"
            entry["changed_unix"] = time.time()
            atomic_json(state_path, state)
            try:
                if arm["kind"] == "diagnostic":
                    (out / "diagnostics").mkdir(parents=True, exist_ok=True)
                    result = inspect_assets(config, root=root, load_large_caches=True)
                    atomic_json(out / "diagnostics" / "asset_manifest.json", result)
                    if result["blocking"]:
                        raise RuntimeError("required cache load failed")
                elif arm["kind"] == "baseline_p":
                    from exp.r4_recipe_tuning.runtime.evaluation import evaluate_p
                    result = evaluate_p(config, out / arm["id"] / "evaluation", "R0_P_original",
                                        config.assets.resolve(root)["pcore"])
                elif arm["kind"] == "baseline_e":
                    from exp.r4_recipe_tuning.runtime.evaluation import evaluate_e
                    result = evaluate_e(config, out / arm["id"] / "evaluation", "R0_E_original",
                                        config.assets.resolve(root)["ecore"])
                elif arm["kind"] == "frozen_eval":
                    from exp.r4_recipe_tuning.runtime.inference import evaluate_schedule_variant
                    result = evaluate_schedule_variant(config, root=root, device=config.device, variant=arm["variant"])
                elif arm["kind"] in {"p_train", "p_optimizer", "p_muon"}:
                    result = _run_p_arm(config, arm, root, out, state)
                elif arm["kind"] in {"e_train", "e_optimizer", "e_muon"}:
                    result = _run_e_arm(config, arm, root, out, state)
                else:
                    raise NotImplementedError(f"no executor for {arm['kind']}")
                entry.update({"status": "DONE", "result": result, "changed_unix": time.time()})
                atomic_json(state_path, state)
            except InterruptedError as exc:
                entry.update({"status": "PENDING", "reason": str(exc), "changed_unix": time.time()})
                state["status"] = "STOP_REQUESTED"
                atomic_json(state_path, state)
                break
            except Exception as exc:
                entry.update({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}", "changed_unix": time.time()})
                state.update({"status": "FAILED", "error": entry["error"], "traceback": traceback.format_exc()})
                atomic_json(state_path, state)
                raise
            if time.time() >= state["deadline_unix"] - config.safety_reserve_min * 60:
                state["status"] = "DEADLINE_RESERVE"
                atomic_json(state_path, state)
                break
        else:
            state["status"] = "DONE" if all(v["status"] in {"DONE", "SKIPPED"} for v in state["arms"].values()) else "PARTIAL_BLOCKED"
    except Exception as exc:
        state["status"] = "FAILED" if not isinstance(exc, QueueInterrupted) else "STOP_REQUESTED"
        state["error"] = f"{type(exc).__name__}: {exc}"
        state["traceback"] = traceback.format_exc()
        raise
    finally:
        if all(state["arms"].get(arm["id"], {}).get("status") in {"DONE", "SKIPPED"} for arm in arm_plan):
            state["status"] = "DONE"
        state["updated_unix"] = time.time()
        atomic_json(state_path, state)
        _write_report(config, out, state)
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
    return state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("docs/system/optimization/training/r4_config.json"))
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--profile", choices=("original", "r4_candidate"))
    parser.add_argument("--root", type=Path, default=REPO)
    args = parser.parse_args()
    config = _read_config(args.config)
    if args.profile is not None:
        from dataclasses import replace
        output_dir = config.output_dir
        if output_dir in {"runs/r4_recipe_tuning", "runs/r4_recipe_tuning_original"}:
            output_dir = "runs/r4_recipe_tuning_original" if args.profile == "original" else "runs/r4_recipe_tuning"
        config = replace(config, profile=args.profile, output_dir=output_dir)
    if args.preflight:
        print(json.dumps(audit(config, args.root), indent=2, ensure_ascii=False))
        return
    result = run_queue(config, root=args.root, plan_only=args.plan_only)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
