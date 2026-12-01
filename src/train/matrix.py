"""Expand strict JSON-first R5 matrices into independent per-arm requests."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from src.train.config import TrainingRequest


def _merge(base: dict, override: dict) -> dict:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def resolve_matrix(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict) or payload.get("kind") != "r5_matrix":
        raise ValueError("matrix kind must be 'r5_matrix'")
    allowed = {"kind", "schema_version", "run_name", "output_dir", "device", "seed", "resume_run_name", "init_dir",
               "evaluate", "defaults", "evaluation", "shared_init_dir", "shared_init_provenance", "arms"}
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"unknown matrix fields: {sorted(unknown)}")
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported matrix schema_version")
    if not isinstance(payload.get("arms"), list) or not payload["arms"]:
        raise ValueError("matrix arms must be a nonempty list")
    defaults = payload.get("defaults", {})
    if not isinstance(defaults, dict) or set(defaults) - {"p", "e", "assets"}:
        raise ValueError("matrix defaults accepts only p, e and assets")
    for name in ("p", "e", "assets"):
        if name in defaults and not isinstance(defaults[name], dict):
            raise TypeError(f"matrix defaults.{name} must be an object")
    evaluation = payload.get("evaluation", {})
    if not isinstance(evaluation, dict):
        raise TypeError("matrix evaluation must be an object")
    if evaluation and (evaluation.get("protocol") != "test750" or evaluation.get("same_bypass") is not False):
        raise ValueError("R5 supports only full test750 evaluation with Same bypass disabled")
    weights = evaluation.get("weights", {})
    levels = evaluation.get("levels", {})
    if set(weights) - {"P", "E"} or set(levels) - {"P", "E"}:
        raise ValueError("evaluation weights/levels keys must be P or E")
    root_name = payload.get("run_name")
    output_dir = payload.get("output_dir", "runs/r5_scratch_search")
    resume_run_name = payload.get("resume_run_name")
    if resume_run_name is not None and (not isinstance(resume_run_name, str)
                                        or not resume_run_name or any(c in resume_run_name for c in "/\\")):
        raise ValueError("resume_run_name must be a path-safe R5 run name")
    if not isinstance(root_name, str) or not root_name or any(c in root_name for c in "/\\"):
        raise ValueError("matrix run_name must be a safe nonempty name")
    if not isinstance(output_dir, str) or not output_dir:
        raise ValueError("matrix output_dir must be a nonempty relative path")
    shared_init_dir = payload.get("shared_init_dir")
    if shared_init_dir is not None and (not isinstance(shared_init_dir, str) or not shared_init_dir):
        raise TypeError("shared_init_dir must be a nonempty repository-relative path")
    init_dir = payload.get("init_dir")
    if init_dir is not None and (not isinstance(init_dir, str) or not init_dir):
        raise TypeError("init_dir must be a nonempty repository-relative path")
    shared_init_dir = init_dir or shared_init_dir
    shared_init_provenance = payload.get("shared_init_provenance")
    if shared_init_provenance is not None and (
            not isinstance(shared_init_provenance, dict)
            or any(not isinstance(key, str) or not isinstance(value, str)
                   for key, value in shared_init_provenance.items())):
        raise TypeError("shared_init_provenance must map strings to strings")

    arms_raw = payload["arms"]
    ids = [arm.get("id") if isinstance(arm, dict) else None for arm in arms_raw]
    if any(not isinstance(name, str) or not name or any(c in name for c in "/\\") for name in ids):
        raise ValueError("every arm needs a path-safe id")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate arm IDs; IDs must be unique")
    by_id = {arm["id"]: arm for arm in arms_raw}
    resolved: dict[str, dict] = {}
    visiting: set[str] = set()
    arm_fields = {"id", "core", "config", "extends", "enabled", "skip_reason", "depends_on", "notes"}

    def expand(arm_id: str) -> dict:
        if arm_id in resolved:
            return resolved[arm_id]
        if arm_id in visiting:
            raise ValueError(f"matrix extends cycle includes {arm_id}")
        arm = by_id[arm_id]
        if not isinstance(arm, dict):
            raise TypeError("each matrix arm must be an object")
        unknown_arm = set(arm) - arm_fields
        if unknown_arm:
            raise ValueError(f"unknown arm fields in {arm_id}: {sorted(unknown_arm)}")
        core = arm.get("core")
        if core not in {"P", "E"}:
            raise ValueError(f"arm {arm_id} core must be P or E")
        if not isinstance(arm.get("config", {}), dict):
            raise TypeError(f"arm {arm_id} config must be an object")
        visiting.add(arm_id)
        base = deepcopy(defaults.get(core.lower(), {}))
        parent_id = arm.get("extends")
        if parent_id:
            if parent_id not in by_id:
                raise ValueError(f"arm {arm_id} extends unknown arm {parent_id}")
            parent = by_id[parent_id]
            if parent.get("core") != core:
                raise ValueError(f"arm {arm_id} cannot extend a different core")
            base.update(expand(parent_id))
        config = _merge(base, arm.get("config", {}))
        resolved[arm_id] = config
        visiting.remove(arm_id)
        return config

    plan_arms = []
    for arm in arms_raw:
        arm_id, core = arm["id"], arm.get("core")
        config = expand(arm_id)
        enabled = arm.get("enabled", True)
        skip_reason = arm.get("skip_reason", "")
        if not isinstance(enabled, bool) or (not enabled and (not isinstance(skip_reason, str) or not skip_reason)):
            raise ValueError(f"disabled arm {arm_id} requires a skip_reason")
        if isinstance(arm.get("depends_on", []), str) or not isinstance(arm.get("depends_on", []), list):
            raise TypeError(f"arm {arm_id} depends_on must be a list")
        for dependency in arm.get("depends_on", []):
            if dependency not in by_id:
                raise ValueError(f"arm {arm_id} depends on unknown arm {dependency}")
        arm_run_name = arm_id
        arm_output_dir = str(Path(output_dir) / root_name / "arms")
        if enabled and resume_run_name is not None:
            arm_run_name = arm_id
            arm_output_dir = str(Path(output_dir) / resume_run_name / "arms")
        if enabled and shared_init_dir:
            arm_output_dir = str(Path(output_dir) / root_name / "arms")
        request_payload = {
            "run_name": arm_run_name, "cores": [core], "device": payload.get("device", "cuda:0"),
            "output_dir": arm_output_dir, "evaluate": payload.get("evaluate", True),
            "smoke_steps": 0, "schema_version": 1, "scratch": True, "seed": payload.get("seed", 42),
            "eval_weights": weights.get(core, []), "eval_levels": levels.get(core, []),
            "provenance": {},
            "shared_init_dir": shared_init_dir or payload.get("shared_init_dir"),
            "shared_init_provenance": shared_init_provenance,
            "p": config if core == "P" else {}, "e": config if core == "E" else {},
            "assets": defaults.get("assets", {}),
        }
        request = TrainingRequest.from_dict(request_payload)
        plan_arms.append({"id": arm_id, "core": core, "enabled": enabled,
                          "skip_reason": skip_reason, "depends_on": list(arm.get("depends_on", [])),
                          "extends": arm.get("extends"), "notes": arm.get("notes", ""),
                          "request": request.to_dict()})
    return {"kind": "r5_resolved_plan", "schema_version": 1, "run_name": root_name,
            "output_dir": output_dir, "seed": payload.get("seed", 42), "evaluation": deepcopy(evaluation),
            "resume_run_name": resume_run_name,
            "arms": plan_arms}


def load_matrix(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    return resolve_matrix(payload)
