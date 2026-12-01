"""Command-line execution for a single training request or a serial R5 matrix."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import traceback

from src.train.args import build_parser
from src.train.config import TrainingRequest
from src.train.matrix import load_matrix
from src.train.train import execute_request, request_sha256, trainer_call


def _atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    temp.replace(path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_manifest(root: Path) -> dict:
    files = [root / "train.py", root / "paths.py"]
    files.extend(sorted((root / "src/train").rglob("*.py")))
    files.extend(sorted((root / "src/model").rglob("*.py")))
    files.extend(sorted((root / "exp/v18").glob("*.py")))
    files.extend([root / "exp/v19/fiber_duality.py", root / "exp/v20/submode_patchswd.py",
                  root / "exp/v27_mainline/rollout_refine.py", root / "src/utils/protocol.py"])
    files.extend(sorted((root / "exp/v27_single").glob("*.py")))
    files.extend(sorted((root / "exp/v28_unified").glob("*.py")))
    files.extend(sorted((root / "exp/v29_biglittle").glob("*.py")))
    files.extend(sorted((root / "exp/v32_nodino").glob("*.py")))
    files.extend(sorted((root / "exp/v34_frontier").glob("*.py")))
    files.extend(sorted((root / "exp/v35_final").glob("*.py")))
    files = sorted({path for path in files if path.is_file()})
    rows = {path.relative_to(root).as_posix(): _sha256_file(path) for path in files}
    aggregate = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"sha256": aggregate, "files": rows}


def _hash_assets(asset_summary: dict) -> dict:
    result = {}
    for name, row in asset_summary.get("files", {}).items():
        path = Path(row["path"])
        result[name] = _sha256_file(path)
    return result


def load_request(path: Path) -> tuple[TrainingRequest, dict]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    return TrainingRequest.from_dict(payload), payload


def validate_assets(request: TrainingRequest, root: Path) -> dict:
    assets = request.assets.resolve(root)
    fixed_required = {"ccf_pool", "cnx_stiefel"}
    passed_required = set()
    if "E" in request.cores:
        fixed_required.add("e_pool")
        if request.scratch and request.evaluate:
            fixed_required.add("test750_struct")
        # The E pixel bridge and discriminator always use these frozen features;
        # Patch-SWD-off must not silently remove their assets or loss terms.
        passed_required |= {"convnext", "vgg16", "s10"}
        if request.evaluate:
            passed_required.add("s10")
    if "P" in request.cores:
        passed_required.add("pool_c")
        fixed_required.add("cnx_bank")
        if not request.p.disable_s10_swd:
            passed_required |= {"convnext", "vgg16", "s10"}
        if request.evaluate:
            fixed_required.add("test750_struct")
            passed_required.add("eval_ecore_checkpoint")
            passed_required.add("s10")
    fixed = {
        "ccf_pool": "runs/v18/cache/ccf_pool_cache.pt", "cnx_stiefel": "runs/v32_nodino/cache/cnx_stiefel_cache.pt",
        "cnx_bank": "runs/v32_nodino/cache/k8_cnx417_bank.pt",
        "test750_struct": "runs/v18/cache/test750_struct_cache.pt",
        "e_pool": "runs/v28_unified/pools/pool_V22_clean.pt",
    }
    resolved = {key: root / relative for key, relative in fixed.items() if key in fixed_required}
    resolved.update({key: assets[key] for key in passed_required})
    missing = [str(resolved[key]) for key in sorted(resolved) if not resolved[key].is_file()]
    if missing:
        raise FileNotFoundError("missing training assets: " + ", ".join(missing))
    import torch
    schemas = {}
    for key, fields in (("e_pool", {"src", "tid", "same", "hiC", "hiS"}),
                        ("pool_c", {"real_idx", "tid", "y_64", "z_real"})):
        if key not in resolved:
            continue
        pool = torch.load(resolved[key], map_location="cpu", weights_only=False, mmap=True)
        if not fields.issubset(pool):
            raise ValueError(f"{key} lacks fields {sorted(fields - set(pool))}")
        if len({len(pool[name]) for name in fields}) != 1:
            raise ValueError(f"{key} tensor row counts disagree")
        schemas[key] = {"rows": len(pool["tid"]), "fields": sorted(fields)}
    return {"files": {key: {"path": str(path), "bytes": path.stat().st_size}
                      for key, path in sorted(resolved.items())}, "pools": schemas}


def validate_contract(request: TrainingRequest, root: Path, run_root: Path) -> dict:
    from src.train.core.p_core import train_pcore_v35
    from src.train.core.e_core import train_ecore_nodino
    contracts = {}
    for core in request.cores:
        function, args, kwargs = trainer_call(request, core, root, run_root)
        import inspect
        inspect.signature(function).bind(*args, **kwargs)
        contracts[core] = {"trainer": f"{function.__module__}.{function.__name__}",
                           "initialization": "random_step0" if request.scratch else "V35 original recipe",
                           "options": {key: str(value) if isinstance(value, Path) else value
                                       for key, value in kwargs.items()}}
    return contracts


def _inside(root: Path, output_dir: str, run_name: str) -> Path:
    run_root = (root / output_dir / run_name).resolve()
    if root.resolve() not in run_root.parents:
        raise ValueError("output_dir must resolve inside the repository")
    return run_root


def _run_single(request: TrainingRequest, raw: dict, root: Path, *, check: bool,
                smoke_steps: int | None = None, verified_provenance: dict | None = None) -> dict:
    if smoke_steps is not None:
        smoke_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        request = TrainingRequest.from_dict({**request.to_dict(), "smoke_steps": smoke_steps,
                                             "output_dir": str(Path(request.output_dir) / f"smoke_{smoke_steps}step_{smoke_tag}")})
    run_root = _inside(root, request.output_dir, request.run_name)
    if request.scratch and not request.smoke_steps and not verified_provenance:
        asset_summary = validate_assets(request, root)
        provenance = {"source_sha256": _source_manifest(root)["sha256"],
                      "assets_sha256": hashlib.sha256(json.dumps(_hash_assets(asset_summary), sort_keys=True).encode()).hexdigest()}
        request = TrainingRequest.from_dict({**request.to_dict(), "provenance": provenance})
    digest = request_sha256(request)
    summary = {"config_sha256": digest, "run_dir": str(run_root), "request": request.to_dict(),
               "assets": validate_assets(request, root),
               "trainers": validate_contract(request, root, run_root)}
    if check:
        print(json.dumps({"status": "READY", **summary}, indent=2, ensure_ascii=False, default=str))
        return summary
    run_root.mkdir(parents=True, exist_ok=True)
    lock = run_root / ".training.lock"
    with lock.open("x", encoding="utf-8"):
        pass
    status_path = run_root / "status.json"
    try:
        prior = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
        if prior.get("status") == "DONE":
            if prior.get("config_sha256") != digest:
                raise ValueError("completed run has a different recipe hash")
            return prior
        if prior and prior.get("config_sha256") != digest:
            raise ValueError("run is resumable only with its original request JSON")
        _atomic_json(run_root / "config/input.json", raw)
        _atomic_json(run_root / "config/effective.json", summary)
        state = {**prior, "status": "RUNNING", "config_sha256": digest,
                 "started_utc": prior.get("started_utc", datetime.now(timezone.utc).isoformat()),
                 "cores": prior.get("cores", {})}
        state.pop("traceback", None)
        _atomic_json(status_path, state)
        def update(core, value):
            state["cores"][core] = value
            _atomic_json(status_path, state)
        try:
            result = execute_request(request, root=root, run_root=run_root, on_core_update=update)
        except Exception:
            state.update(status="FAILED", traceback=traceback.format_exc())
            _atomic_json(status_path, state)
            raise
        statuses = [row["status"] for row in result.values()]
        state.update(status="DONE" if statuses and all(item == "DONE" for item in statuses)
                     else ("SMOKE" if "SMOKE" in statuses else "TRAINED"),
                     completed_utc=datetime.now(timezone.utc).isoformat(), cores=result)
        _atomic_json(status_path, state)
        print(json.dumps(state, indent=2, ensure_ascii=False, default=str))
        return state
    finally:
        lock.unlink(missing_ok=True)


def _run_matrix(plan: dict, root: Path, *, check: bool, only: list[str] | None,
                smoke_steps: int | None) -> dict:
    arms = plan["arms"]
    unknown = set(only or ()) - {arm["id"] for arm in arms}
    if unknown:
        raise ValueError(f"unknown arm IDs selected: {sorted(unknown)}")
    if only:
        selected = set(only)
        arms = [arm for arm in arms if arm["id"] in selected]
    active_output = (str(Path(plan["output_dir"]) / plan["resume_run_name"])
                     if plan.get("resume_run_name") else plan["output_dir"])
    plan_dir = _inside(root, active_output, plan["run_name"])
    _atomic_json(plan_dir / "resolved_plan.json", {**plan, "selected": [a["id"] for a in arms]})
    state_path = plan_dir / "queue_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"arms": {}}
    state.setdefault("arms", {})
    if not check:
        plan_lock = plan_dir / ".matrix.lock"
        plan_dir.mkdir(parents=True, exist_ok=True)
        with plan_lock.open("x", encoding="utf-8"):
            pass
        _atomic_json(plan_dir / "run_checkpoint.json", {
            "matrix": plan["run_name"], "started_utc": datetime.now(timezone.utc).isoformat(),
            "task": "R5 seed42 scratch matrix on RTX 4090", "selected_arms": [arm["id"] for arm in arms],
            "next": "Inspect queue_state.json and each arm train_progress.json; resume same JSON after interruption.",
        })
    else:
        plan_lock = None
    failures = []
    source_manifest = None
    cached_asset_hashes = {}
    smoke_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") if smoke_steps is not None else None
    try:
        for arm in arms:
            arm_id = arm["id"]
            if not arm["enabled"]:
                state["arms"][arm_id] = {"status": "SKIPPED", "reason": arm["skip_reason"]}
                continue
            if arm["depends_on"]:
                unavailable = [dep for dep in arm["depends_on"]
                               if state["arms"].get(dep, {}).get("status") not in {"DONE", "TRAINED"}]
                if unavailable:
                    state["arms"][arm_id] = {"status": "BLOCKED", "reason": f"dependencies incomplete: {unavailable}"}
                    continue
            request = TrainingRequest.from_dict(arm["request"])
            if smoke_steps is not None:
                request = TrainingRequest.from_dict({**request.to_dict(), "smoke_steps": smoke_steps,
                                                     "output_dir": str(Path(request.output_dir) / f"smoke_{smoke_steps}step_{smoke_tag}")})
            run_root = _inside(root, request.output_dir, request.run_name)
            if request.scratch and not request.smoke_steps:
                asset_summary = validate_assets(request, root)
                if source_manifest is None:
                    source_manifest = _source_manifest(root)
                asset_hashes = {}
                for name, row in asset_summary.get("files", {}).items():
                    path = Path(row["path"])
                    cache_key = str(path.resolve())
                    if cache_key not in cached_asset_hashes:
                        cached_asset_hashes[cache_key] = _sha256_file(path)
                    asset_hashes[name] = cached_asset_hashes[cache_key]
                provenance = {"source_sha256": source_manifest["sha256"],
                              "assets_sha256": hashlib.sha256(json.dumps(asset_hashes, sort_keys=True).encode()).hexdigest()}
                request = TrainingRequest.from_dict({**request.to_dict(), "provenance": provenance})
            digest = request_sha256(request)
            prior = state["arms"].get(arm_id, {})
            if plan.get("init_dir"):
                prior = {}
            if plan.get("resume_run_name") and prior.get("status") not in {"DONE", "TRAINED"}:
                prior = {}
            if prior.get("status") in {"DONE", "TRAINED", "SKIPPED"} and smoke_steps is None and not check:
                if prior.get("config_sha256") not in (None, digest):
                    raise ValueError(f"arm {arm_id} prior state recipe hash mismatch")
                continue
            try:
                checked = {"config_sha256": digest, "run_dir": str(run_root), "request": request.to_dict(),
                           "assets": validate_assets(request, root),
                           "trainers": validate_contract(request, root, run_root)}
                if check:
                    print(f"READY {arm_id} {checked['config_sha256']} {run_root}")
                    state["arms"][arm_id] = {"status": "READY", "config_sha256": digest, "run_dir": str(run_root)}
                    continue
                if request.scratch and not request.smoke_steps:
                    _atomic_json(run_root / "source_manifest.json", source_manifest)
                    _atomic_json(run_root / "asset_manifest.json", asset_hashes)
                    _atomic_json(run_root / "recipe.json", {"request": request.to_dict(),
                                                              "source_sha256": source_manifest["sha256"],
                                                              "assets_sha256": asset_hashes})
                result = _run_single(request, arm, root, check=False, verified_provenance=request.provenance)
                core_result = result["cores"][request.cores[0]]
                state["arms"][arm_id] = {"status": result["status"], "config_sha256": digest,
                                         "run_dir": str(run_root), "result": core_result}
            except Exception as exc:
                state["arms"][arm_id] = {"status": "FAILED", "config_sha256": digest,
                                         "error": f"{type(exc).__name__}: {exc}"}
                failures.append(arm_id)
                _atomic_json(state_path, state)
                break
            _atomic_json(state_path, state)
        if failures:
            raise RuntimeError(f"R5 matrix stopped after failed arm(s): {failures}")
        counts = {}
        for item in state["arms"].values():
            counts[item["status"]] = counts.get(item["status"], 0) + 1
        planned_count = sum(1 for arm in plan["arms"] if arm["enabled"])
        finished = sum(counts.get(key, 0) for key in ("DONE", "TRAINED", "SMOKE", "SKIPPED", "BLOCKED"))
        overall = "READY" if check else ("COMPLETE" if finished >= len(plan["arms"]) else "PARTIAL")
        summary = {"status": overall, "matrix": plan["run_name"], "counts": counts, "state": str(state_path)}
        if not check:
            _atomic_json(state_path, {**state, "status": overall, "counts": counts})
            checkpoint = {"matrix": plan["run_name"], "updated_utc": datetime.now(timezone.utc).isoformat(),
                          "status": overall, "counts": counts, "selected_arms": [arm["id"] for arm in arms],
                          "next": ("Review train_progress/metrics and continue pending formal evaluations."
                                   if overall != "COMPLETE" else "Generate R5 results report and Pareto figures.")}
            _atomic_json(plan_dir / "run_checkpoint.json", checkpoint)
        print(json.dumps(summary, indent=2))
        return summary
    finally:
        if plan_lock is not None:
            plan_lock.unlink(missing_ok=True)


def run(args=None) -> dict:
    options = build_parser().parse_args(args)
    root = Path(__file__).resolve().parents[2]
    payload = json.loads(options.config.read_text(encoding="utf-8-sig"))
    if payload.get("kind") == "r5_matrix":
        plan = load_matrix(options.config)
        if options.plan_only:
            _atomic_json(_inside(root, plan["output_dir"], plan["run_name"]) / "resolved_plan.json", plan)
            print(json.dumps(plan, indent=2, ensure_ascii=False))
            return plan
        return _run_matrix(plan, root, check=options.check, only=options.only, smoke_steps=options.smoke_steps)
    if options.plan_only or options.only:
        raise ValueError("--plan-only/--only require a matrix JSON")
    request = TrainingRequest.from_dict(payload)
    if options.only:
        raise ValueError("--only requires a matrix JSON")
    return _run_single(request, payload, root, check=options.check, smoke_steps=options.smoke_steps)


def main() -> None:
    run()


if __name__ == "__main__":
    main()
