"""Command-line execution for a single training request or a serial R5 matrix."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import traceback
import time

from src.train.args import build_parser
from src.train.config import TrainingRequest
from src.train.matrix import load_matrix
from src.train.train import execute_request, request_sha256, trainer_call


def _atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    temp.replace(path)


def _is_r6_request(request: TrainingRequest) -> bool:
    return request.scratch and any((request.p.r6_zero_copy if core == "P" else request.e.r6_zero_copy)
                                   for core in request.cores)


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
    return {"files": [path.relative_to(root).as_posix() for path in files]}


def _hash_assets(asset_summary: dict) -> dict:
    return {name: row["path"] for name, row in asset_summary.get("files", {}).items()}


def load_request(path: Path) -> tuple[TrainingRequest, dict]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    return TrainingRequest.from_dict(payload), payload


def validate_assets(request: TrainingRequest, root: Path) -> dict:
    assets = request.assets.resolve(root)
    if _is_r6_request(request):
        fixed = {"ccf_pool": root / "runs/v18/cache/ccf_pool_cache.pt",
                 "cnx_stiefel": root / "runs/v32_nodino/cache/cnx_stiefel_cache.pt",
                 "cnx_bank": root / "runs/v32_nodino/cache/k8_cnx417_bank.pt",
                 "test750_struct": root / "runs/v18/cache/test750_struct_cache.pt",
                 "e_pool": root / "runs/v28_unified/pools/pool_V22_clean.pt"}
        needed = {"ccf_pool", "cnx_stiefel"}
        if "P" in request.cores:
            needed |= {"pool_c", "cnx_bank"}
            if request.evaluate:
                needed.add("eval_ecore_checkpoint")
        if "E" in request.cores:
            needed.add("e_pool")
            e = request.e
            if (not e.disable_moment_matching or not e.disable_gss or e.include_vgg_discriminator
                    or (e.include_gan_discriminator and e.include_vgg_discriminator)):
                needed.add("vgg16")
            if e.include_cnx_discriminator and e.include_gan_discriminator:
                needed.add("convnext")
            if request.evaluate:
                needed |= {"s10", "test750_struct"}
        if "P" in request.cores and request.evaluate:
            needed |= {"s10", "test750_struct"}
        runtime_assets = {key: str(assets[key]) for key in ("pool_c", "convnext", "vgg16", "s10",
                                                              "eval_ecore_checkpoint") if key in needed}
        runtime_loads = {**{key: str(fixed[key]) for key in needed if key in fixed}, **runtime_assets}
        missing = [f"{name}: {path}" for name, path in runtime_loads.items() if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError("missing R6 runtime assets: " + ", ".join(missing))
        return {"files": {key: {"path": value} for key, value in runtime_assets.items()},
                "runtime_loads": runtime_loads}
    fixed_required = {"ccf_pool"}
    passed_required = set()
    if "E" in request.cores:
        fixed_required.add("e_pool")
        fixed_required.add("final_cnx" if request.e.canonical_assets else "cnx_stiefel")
        if request.scratch and request.evaluate:
            fixed_required.add("test750_struct")
        # The E pixel bridge and discriminator always use these frozen features;
        # Patch-SWD-off must not silently remove their assets or loss terms.
        passed_required |= {"convnext", "vgg16", "s10"}
        if request.evaluate:
            passed_required.add("s10")
    if "P" in request.cores:
        if request.p.source32_adapter:
            passed_required.add("source32_cache")
        if round(request.p.batch_size * request.p.pool_c_fraction) and not request.p.source32_adapter:
            passed_required.add("pool_c")
        if request.p.canonical_assets:
            fixed_required.add("final_cnx")
        else:
            fixed_required.update(("cnx_stiefel", "cnx_bank"))
        if not request.p.disable_s10_swd:
            passed_required |= {"convnext", "vgg16", "s10"}
        if request.evaluate:
            fixed_required.add("test750_struct")
            passed_required.add("eval_ecore_checkpoint")
            passed_required.add("s10")
    custom_e_pool = ((Path(request.e.teacher_pool_path) if Path(request.e.teacher_pool_path).is_absolute()
                      else root / request.e.teacher_pool_path) if request.e.teacher_pool_path else
                     root / "runs/v28_unified/pools/pool_V22_clean.pt")
    fixed = {
        "ccf_pool": "runs/v18/cache/ccf_pool_cache.pt", "cnx_stiefel": "runs/v32_nodino/cache/cnx_stiefel_cache.pt",
        "cnx_bank": "runs/v32_nodino/cache/k8_cnx417_bank.pt",
        "final_cnx": "runs/v35_final/cache/final_cnx_assets.pt",
        "test750_struct": "runs/v18/cache/test750_struct_cache.pt",
        "e_pool": custom_e_pool,
    }
    resolved = {key: (path if isinstance(path, Path) and path.is_absolute() else root / path)
                for key, path in fixed.items() if key in fixed_required}
    resolved.update({key: assets[key] for key in passed_required})
    missing = [str(resolved[key]) for key in sorted(resolved) if not resolved[key].is_file()]
    if missing:
        raise FileNotFoundError("missing training assets: " + ", ".join(missing))
    import torch
    schemas = {}
    for key, fields in (("e_pool", {"src", "tid", "same", "hiC", "hiS"}),
                        ("pool_c", {"real_idx", "tid", "z_real"})):
        if key not in resolved:
            continue
        pool = torch.load(resolved[key], map_location="cpu", weights_only=False, mmap=True)
        compact_pool_c = key == "pool_c" and "schema_version" in pool
        if compact_pool_c:
            if pool["schema_version"] != 1:
                raise ValueError(f"unsupported Pool C schema version: {pool['schema_version']}")
            fields |= {"y16"}
            if (pool["y16"].shape[1:] != (1, 16, 16) or pool["y16"].dtype != torch.float16
                    or pool["z_real"].shape[1:] != (4, 64, 64) or pool["z_real"].dtype != torch.float16
                    or pool["real_idx"].dtype != torch.int64 or pool["tid"].dtype != torch.int64):
                raise ValueError("Pool C schema v1 tensor shapes differ from P11 contract")
        elif key == "pool_c":
            fields |= {"y_64"}
        if not fields.issubset(pool):
            raise ValueError(f"{key} lacks fields {sorted(fields - set(pool))}")
        if len({len(pool[name]) for name in fields}) != 1:
            raise ValueError(f"{key} tensor row counts disagree")
        schemas[key] = {"rows": len(pool["tid"]), "fields": sorted(fields)}
    return {"files": {key: {"path": str(path), "bytes": path.stat().st_size}
                      for key, path in sorted(resolved.items())}, "pools": schemas}


def validate_contract(request: TrainingRequest, root: Path, run_root: Path, *, should_stop=None) -> dict:
    from src.train.core.p_core import train_pcore_v35
    from src.train.core.e_core import train_ecore_nodino
    contracts = {}
    for core in request.cores:
        function, args, kwargs = trainer_call(request, core, root, run_root, should_stop=should_stop)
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
                smoke_steps: int | None = None, verified_provenance: dict | None = None,
                should_stop=None, resume: bool = False, stop_after_step: int | None = None,
                resume_slot: str = "latest") -> dict:
    if smoke_steps is not None:
        smoke_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        request = TrainingRequest.from_dict({**request.to_dict(), "smoke_steps": smoke_steps,
                                             "output_dir": str(Path(request.output_dir) / f"smoke_{smoke_steps}step_{smoke_tag}"),
                                             "evaluate": False})
    run_root = _inside(root, request.output_dir, request.run_name)
    if stop_after_step is not None:
        if stop_after_step <= 0 or stop_after_step >= (request.e if request.cores[0] == "E" else request.p).updates:
            raise ValueError("stop-after-step must be inside the declared full horizon")
        from src.train.trajectory import load_resume

        resume_dir = (run_root / "e" / "ecore" / request.run_name if request.cores[0] == "E"
                      else run_root / "p" / request.run_name)
        should_stop = lambda: ((resume_dir / "resume" / "manifest.json").is_file()
                               and load_resume(resume_dir, resume_slot)[0]["step"] >= stop_after_step)
    r6 = _is_r6_request(request)
    if request.scratch and not request.smoke_steps and not verified_provenance and not r6:
        asset_summary = validate_assets(request, root)
        provenance = {"source_files": json.dumps(_source_manifest(root)["files"]),
                      "assets": json.dumps(_hash_assets(asset_summary), sort_keys=True)}
        request = TrainingRequest.from_dict({**request.to_dict(), "provenance": provenance})
    if resume:
        for core in request.cores:
            resume_dir = (run_root / "e" / "ecore" / request.run_name if core == "E"
                          else run_root / "p" / request.run_name)
            frozen_path = resume_dir / "resume_request.json"
            frozen = json.loads(frozen_path.read_text())
            config = asdict(request.e if core == "E" else request.p)
            for key in ("online_only", "trajectory_interval", "resume_interval_updates"):
                config.pop(key)
            if (frozen["run_name"] != request.run_name or frozen["cores"] != [core]
                    or frozen["seed"] != request.seed or frozen[core.lower()] != config):
                raise ValueError("resume request differs from the frozen original arm config")
    digest = None if r6 else request_sha256(request)
    summary = {"run_dir": str(run_root), "request": request.to_dict(),
               "assets": ({"configured": request.assets.__dict__} if r6 else validate_assets(request, root)),
               "trainers": validate_contract(request, root, run_root, should_stop=should_stop)}
    if digest is not None:
        summary["config_sha256"] = digest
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
        if prior.get("status") in {"FAILED", "FAILED_INTERRUPTED"} or resume:
            from src.train.trajectory import load_resume

            for core in request.cores:
                resume_dir = (run_root / "e" / "ecore" / request.run_name if core == "E"
                              else run_root / "p" / request.run_name)
                saved, _ = load_resume(resume_dir, resume_slot)
                frozen_recipe = json.loads((resume_dir / "recipe.json").read_text())
                if (saved["core"] != core or saved["recipe"] != frozen_recipe
                        or saved["run_seed"] != (request.e.run_seed if core == "E" else request.seed)):
                    raise FileExistsError(f"failed attempt has no matching full resume: {run_root}")
            if prior.get("status") in {"FAILED", "FAILED_INTERRUPTED"}:
                resume = True
        if prior.get("status") == "DONE":
            if (prior.get("request") != request.to_dict()) if r6 else (prior.get("config_sha256") != digest):
                raise ValueError("completed run has a different recipe")
            return prior
        if prior and ((prior.get("request") != request.to_dict()) if r6 else (prior.get("config_sha256") != digest)):
            raise ValueError("run is resumable only with its original request JSON")
        _atomic_json(run_root / "config/input.json", raw)
        _atomic_json(run_root / "config/effective.json", summary)
        state = {**prior, "status": "RUNNING", **({} if digest is None else {"config_sha256": digest}),
                 "request": request.to_dict(),
                 "started_utc": prior.get("started_utc", datetime.now(timezone.utc).isoformat()),
                 "cores": prior.get("cores", {})}
        state.pop("traceback", None)
        _atomic_json(status_path, state)
        def update(core, value):
            state["cores"][core] = value
            _atomic_json(status_path, state)
        try:
            result = execute_request(request, root=root, run_root=run_root, on_core_update=update,
                                     should_stop=should_stop, resume_slot=resume_slot)
        except InterruptedError as exc:
            state.update(status="FAILED_INTERRUPTED", interruption=str(exc), cores=state["cores"])
            _atomic_json(status_path, state)
            raise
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
    smoke_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") if smoke_steps is not None else None
    active_output = (str(Path(plan["output_dir"]) / plan["resume_run_name"])
                     if plan.get("resume_run_name") else plan["output_dir"])
    if smoke_steps is not None:
        active_output = str(Path(active_output) / f"smoke_{smoke_steps}step_{smoke_tag}")
    plan_dir = _inside(root, active_output, plan["run_name"])
    _atomic_json(plan_dir / "resolved_plan.json", {**plan, "selected": [a["id"] for a in arms]})
    state_path = plan_dir / "queue_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"arms": {}}
    state.setdefault("arms", {})
    if smoke_steps is not None:
        state = {"arms": {}}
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
    cached_asset_manifest = None
    r6_matrix = plan.get("kind") == "r6_1_resolved_plan"
    deadline = time.monotonic() + plan["execution_budget_minutes"] * 60 if r6_matrix and not check else None
    should_stop = (lambda: time.monotonic() >= deadline) if deadline is not None else None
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
                                                     "output_dir": str(Path(request.output_dir) / f"smoke_{smoke_steps}step_{smoke_tag}"),
                                                     "evaluate": False})
            run_root = _inside(root, request.output_dir, request.run_name)
            r6 = _is_r6_request(request)
            if should_stop is not None and should_stop():
                state["arms"][arm_id] = {"status": "PENDING", "reason": "execution budget exhausted"}
                break
            if request.scratch and not request.smoke_steps and not r6:
                asset_summary = validate_assets(request, root)
                if source_manifest is None:
                    source_manifest = _source_manifest(root)
                asset_hashes = {}
                for name, row in asset_summary.get("files", {}).items():
                    path = Path(row["path"])
                    asset_hashes[name] = str(path)
                provenance = {"source_files": json.dumps(source_manifest["files"]),
                              "assets": json.dumps(asset_hashes, sort_keys=True)}
                request = TrainingRequest.from_dict({**request.to_dict(), "provenance": provenance})
            digest = None if r6 else request_sha256(request)
            prior = state["arms"].get(arm_id, {})
            if plan.get("init_dir"):
                prior = {}
            if plan.get("resume_run_name") and prior.get("status") not in {"DONE", "TRAINED"}:
                prior = {}
            if prior.get("status") in {"DONE", "TRAINED", "SKIPPED"} and smoke_steps is None and not check:
                same_recipe = prior.get("request") == request.to_dict() if r6 else prior.get("config_sha256") in (None, digest)
                if not same_recipe:
                    raise ValueError(f"arm {arm_id} prior state recipe mismatch")
                continue
            try:
                checked = {"run_dir": str(run_root), "request": request.to_dict(),
                           "assets": ({"configured": request.assets.__dict__} if r6 else validate_assets(request, root)),
                           "trainers": validate_contract(request, root, run_root, should_stop=should_stop)}
                if digest is not None:
                    checked["config_sha256"] = digest
                if check:
                    print(f"READY {arm_id} {run_root}")
                    state["arms"][arm_id] = {"status": "READY", **({} if digest is None else {"config_sha256": digest}),
                                              "run_dir": str(run_root), "request": request.to_dict()}
                    continue
                if request.scratch and not request.smoke_steps and not r6:
                    _atomic_json(run_root / "source_manifest.json", source_manifest)
                    _atomic_json(run_root / "asset_manifest.json", asset_hashes)
                    _atomic_json(run_root / "recipe.json", {"request": request.to_dict(),
                                                              "source_files": source_manifest["files"],
                                                              "assets": asset_hashes})
                elif r6 and request.scratch and not request.smoke_steps:
                    if cached_asset_manifest is None:
                        cached_asset_manifest = {"configured": request.assets.__dict__}
                    _atomic_json(run_root / "recipe.json", {"request": request.to_dict(),
                                                              "assets": cached_asset_manifest,
                                                              "integrity_hashes": "disabled by R6 zero-copy contract"})
                result = _run_single(request, arm, root, check=False,
                                     verified_provenance=request.provenance,
                                     should_stop=should_stop)
                core_result = result["cores"][request.cores[0]]
                state["arms"][arm_id] = {"status": result["status"], **({} if digest is None else {"config_sha256": digest}),
                                         "request": request.to_dict(),
                                         "run_dir": str(run_root), "result": core_result}
                if should_stop is not None and should_stop():
                    for pending in arms[arms.index(arm) + 1:]:
                        if pending["enabled"] and state["arms"].get(pending["id"], {}).get("status") not in {"DONE", "TRAINED"}:
                            state["arms"][pending["id"]] = {"status": "PENDING", "reason": "execution budget exhausted"}
                    _atomic_json(state_path, state)
                    break
            except Exception as exc:
                interrupted = isinstance(exc, InterruptedError)
                state["arms"][arm_id] = {"status": "PENDING" if interrupted else "FAILED",
                                         **({} if digest is None else {"config_sha256": digest}),
                                         "error": f"{type(exc).__name__}: {exc}"}
                if not interrupted:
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
    if options.smoke_run_name:
        if options.smoke_steps is None:
            raise ValueError("--smoke-run-name requires --smoke-steps")
        payload["run_name"] = options.smoke_run_name
        payload["evaluate"] = False
    if payload.get("kind") in {"r5_matrix", "r6_1_matrix"}:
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
    return _run_single(request, payload, root, check=options.check, smoke_steps=options.smoke_steps,
                       resume=options.resume, stop_after_step=options.stop_after_step,
                       resume_slot=options.resume_slot)


def main() -> None:
    run()


if __name__ == "__main__":
    main()
