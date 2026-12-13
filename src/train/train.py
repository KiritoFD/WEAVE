"""Invoke the pinned V35 trainers using an explicit JSON scratch contract."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import hashlib
import json

from src.train.config import TrainingRequest

P_EMA_SPECS = tuple({"name": f"fixed_{int(beta * 1000):03d}", "kind": "fixed", "beta": beta}
                    for beta in (.990, .994, .996, .998, .999)) + (
    {"name": "ramp_998", "kind": "ramp", "beta": .998},
    {"name": "ramp_999", "kind": "ramp", "beta": .999})
E_EMA_SPECS = tuple({"name": f"fixed_{int(beta * 1000):03d}", "kind": "fixed", "beta": beta}
                    for beta in (.990, .992, .994, .996, .998)) + (
    {"name": "ramp_998", "kind": "ramp", "beta": .998},)


def _recipe(request: TrainingRequest, core: str, root: Path) -> dict:
    config = asdict(request.p if core == "P" else request.e)
    config["posthoc_beta"] = float(config["posthoc_beta"])
    config.pop("online_only")
    config.pop("trajectory_interval")
    config.pop("resume_interval_updates")
    warmstart_path = config.pop("init_from_weights")
    warmstart_sha256 = config.pop("init_from_weights_sha256")
    if warmstart_path is not None:
        config["initialization"] = "external_ema_warmstart"
        config["warmstart_source_sha256"] = warmstart_sha256
    config["seed"] = request.seed
    config["optimizer"] = config.pop("optimizer", "adamw")
    config["muon_scale"] = float(config.pop("muon_scale", 1.0))
    config["muon_momentum"] = float(config.pop("muon_momentum", 0.95))
    config["muon_ns_steps"] = int(config.pop("muon_ns_steps", 5))
    config["muon_mode"] = config.pop("muon_mode", "relative_rms")
    config["muon_weight_decay_mode"] = config.pop("muon_weight_decay_mode", "adamw_matched")
    calibration_path = config.pop("muon_calibration_path", None)
    if calibration_path is not None:
        config["muon_calibration_path"] = str(calibration_path)
    config["muon_control_arm"] = config.pop("muon_control_arm", "P00" if core == "P" else "E00")
    config["muon_control_lr"] = config.pop("muon_control_lr", None)
    if core == "E":
        config["run_seed"] = int(request.seed)
        config["fused_adamw"] = True
        config.pop("fused_adamw")
        config.update(eff_batch=config.pop("batch_size"), adv_weight=config.pop("adversarial_weight"),
                      adv_start=config.pop("adversarial_start"), adv_ramp=config.pop("adversarial_ramp"))
        config["pixel_sampling"] = "stratified" if config.pop("pixel_stratified") else "random"
        config.pop("updates", None)
        config.pop("checkpoint_interval", None)
        config.pop("seed_offset", None)
        if config["teacher_pool_path"]:
            config["cache_root"] = str(root.resolve())
        for key in ("teacher_pool_path", "priors_path"):
            if config[key]:
                path = Path(config[key])
                config[key] = str((root / path).resolve()) if not path.is_absolute() else str(path)
        if config["teacher_pool_path"] and not config["teacher_pool_sha256"]:
            config["teacher_pool_sha256"] = hashlib.sha256(
                Path(config["teacher_pool_path"]).read_bytes()).hexdigest()
    else:
        config["run_seed"] = int(request.p.run_seed if request.p.run_seed is not None else request.seed)
        config["canonical_assets"] = bool(request.p.canonical_assets)
        config["fused_adamw"] = True
        for key in ("disable_y16", "y16_input", "q32_input", "source32_adapter", "source32_input", "archive_checkpoints", "compute_dtype", "channels_last", "fused_adamw", "init_from_weights", "init_from_weights_sha256",
                    "compile_mode", "cuda_graph", "r6_zero_copy", "ema_weights"):
            config.pop(key, None)
        config.pop("updates", None)
        config.pop("checkpoint_interval", None)
        config.pop("seed_offset", None)
        config.pop("disable_s10_swd", None)
        config["pool_c_fraction"] = float(request.p.pool_c_fraction)
        if config["pool_c_fraction"] == 0:
            config["cache_root"] = str(root.resolve())
    return config


def _selected_ema_specs(names: tuple[str, ...], core: str) -> tuple[dict, ...]:
    source = P_EMA_SPECS if core == "P" else E_EMA_SPECS
    if not names:
        return source
    selected = {spec["name"]: spec for spec in source}
    specs = tuple(selected[name] for name in names)
    base = "fixed_996" if core == "P" else "fixed_994"
    if base not in names:
        raise ValueError(f"{core} EMA selection must retain {base}")
    return specs


def trainer_call(request: TrainingRequest, core: str, root: Path, run_root: Path, *, should_stop=None,
                 resume_slot: str = "latest"):
    request.validate()
    assets = request.assets.resolve(root)
    if request.scratch:
        init_root = run_root
        configured_init_dir = request.shared_init_dir
        init_dir = ((root / configured_init_dir).resolve() if configured_init_dir else init_root / "init")
        if (request.e if core == "E" else request.p).init_from_weights is not None:
            init_dir = run_root / "init_from_weights" / core.lower()
        # Pure32 smoke reads the baseline step0 but writes only its isolated run.
        if request.smoke_steps and not (core == "P" and request.p.source32_adapter):
            init_dir = run_root / "init_smoke"
        if root.resolve() not in init_dir.parents:
            raise ValueError("shared_init_dir must stay inside the repository")
        init_dir.mkdir(parents=True, exist_ok=True)
        init_path = init_dir / f"{core}_step0.pt"
        # E core owns an extra `ecore/` directory below output_root; match the
        # exact train_ecore_nodino run_dir used by its atomic scratch resume.
        resume_dir = (run_root / "e" / "ecore" / request.run_name
                      if core == "E" else run_root / "p" / request.run_name)
        # Prefer the immutable final full-state checkpoint; otherwise discover
        # the core-specific periodic resume before the historical generic name.
        resume_path = next((path for path in (resume_dir / ("resume_final.pt" if core == "E"
                                                             else f"{request.run_name}_final_resume.pt"),
                                               resume_dir / ("resume.pt" if core == "E"
                                                              else f"{request.run_name}_resume.pt"),
                                               resume_dir / "resume.pt")
                            if path.is_file() and path.stat().st_size > 0), resume_dir / "resume.pt")
        if core == "P" and request.p.archive_checkpoints and resume_path.is_file():
            raise ValueError("numbered EMA checkpoint runs start fresh; choose a new run name")
        recipe = _recipe(request, core, root)
        if core == "P":
            from src.train.core.p_core import train_pcore_v35
            cfg = asdict(request.p)
            if cfg["r6_zero_copy"] and request.seed != 42:
                raise ValueError("R6 P matrix requires shared seed 42")
            kwargs = {key: cfg[key] for key in (
                "updates", "lr", "batch_size", "micro", "betas", "weight_decay", "ema_decay",
                "warmup_steps", "min_lr", "grad_clip", "seed_offset", "checkpoint_interval",
                "disable_s10_swd")}
            kwargs.update(drop_content_prob=cfg["drop_content_prob"],
                          drop_content_t_slope=cfg.get("drop_content_t_slope", 0.0),
                          swd_cond_mode=cfg.get("swd_cond_mode", "content_only"),
                          style_instance_prob=cfg["style_instance_prob"],
                          style_bank_mode=cfg["style_bank_mode"])
            if cfg["run_seed"] is not None:
                kwargs["r4_seed"] = int(cfg["run_seed"])
                kwargs["r4_paired_rng"] = bool(cfg["paired_rng"])
            if cfg["init_from_weights"] is not None:
                import paths
                warmstart = Path(paths.resolve_config_path(cfg["init_from_weights"]))
                actual_sha256 = hashlib.sha256(warmstart.read_bytes()).hexdigest()
                if actual_sha256 != cfg["init_from_weights_sha256"]:
                    raise ValueError(f"P warm-start SHA mismatch: {warmstart}")
                kwargs.update(r5_warmstart_path=warmstart,
                              r5_warmstart_sha256=actual_sha256)
            kwargs.update(pool_c_path=assets["pool_c"], pool_c_fraction=cfg["pool_c_fraction"], r5_recipe=recipe,
                          r5_ema_specs=() if cfg["online_only"] else _selected_ema_specs(cfg["ema_weights"], "P"),
                          r5_init_path=init_path,
                          r5_resume_from=resume_path if resume_path.is_file() else None,
                          r5_resume_slot=resume_slot,
                          r5_checkpoint_interval=cfg["checkpoint_interval"],
                          r5_should_stop=should_stop,
                          r7_online_only=cfg["online_only"],
                          r7_trajectory_interval=cfg["trajectory_interval"],
                          resume_interval_updates=cfg["resume_interval_updates"],
                          r6_zero_copy=cfg["r6_zero_copy"], disable_y16=cfg["disable_y16"],
                          r6_compute_dtype=cfg["compute_dtype"], r6_channels_last=cfg["channels_last"],
                          r6_fused_adamw=cfg["fused_adamw"], r6_compile_mode=cfg["compile_mode"],
                          r6_cuda_graph=cfg["cuda_graph"], r6_archive_checkpoints=cfg["archive_checkpoints"],
                          provenance=request.provenance,
                          shared_init_provenance=request.shared_init_provenance,
                          y16_input=cfg["y16_input"], q32_input=cfg["q32_input"],
                          source32_adapter=cfg["source32_adapter"], source32_input=cfg["source32_input"],
                          source32_cache_path=assets["source32_cache"] if cfg["source32_adapter"] else None,
                          smoke_steps=request.smoke_steps,
                          device=request.device, r5_muon_calibration=None,
                          r5_muon_control_lr=cfg["muon_control_lr"],
                          r5_muon_control_arm=cfg["muon_control_arm"],
                          r5_muon_scale=cfg["muon_scale"])
            if not cfg["disable_s10_swd"]:
                kwargs.update(convnext_path=assets["convnext"], vgg16_path=assets["vgg16"], s10_path=assets["s10"])
            return train_pcore_v35, (request.run_name, run_root / "p" / request.run_name), kwargs

        from src.train.core.e_core import train_ecore_nodino
        cfg = asdict(request.e)
        if cfg["r6_zero_copy"]:
            from src.train.core.e_core import SEED_V32
            if request.seed != 42:
                raise ValueError("R6 E matrix requires shared seed 42")
            recipe["seed"] = SEED_V32 + cfg["seed_offset"]
        resume_dir = run_root / "e" / "ecore" / request.run_name
        resume_path = next((path for path in (resume_dir / "resume_final.pt", resume_dir / "resume.pt")
                            if path.is_file() and path.stat().st_size > 0), resume_dir / "resume.pt")
        kwargs = {"updates": cfg["updates"], "eff_batch": cfg["batch_size"], "micro": cfg["micro"],
                  "pixel_micro": cfg["pixel_micro"], "lr_g": cfg["lr"], "lr_d": cfg["discriminator_lr"],
                  "adam_betas": tuple(cfg["betas"]), "discriminator_betas": tuple(cfg["discriminator_betas"]),
                  "weight_decay": cfg["weight_decay"], "discriminator_weight_decay": cfg["discriminator_weight_decay"],
                  "ema_decay": cfg["ema_decay"], "warmup_steps": cfg["warmup_steps"],
                  "min_lr_ratio": cfg["min_lr_ratio"], "grad_clip": cfg["grad_clip"],
                  "discriminator_grad_clip": cfg["discriminator_grad_clip"], "pixel_weight": cfg["pixel_weight"],
                  "adversarial_weight": cfg["adversarial_weight"], "adversarial_start": cfg["adversarial_start"],
                  "adversarial_ramp": cfg["adversarial_ramp"], "seed_offset": cfg["seed_offset"],
                  "device": request.device, "output_root": run_root / "e", "r4_evaluate": False,
                  "convnext_path": assets["convnext"], "vgg16_path": assets["vgg16"], "s10_path": assets["s10"],
                  "r5_recipe": recipe, "r5_ema_specs": () if cfg["online_only"] else _selected_ema_specs(cfg["ema_weights"], "E"),
                  "r5_init_path": init_path,
                  "r5_resume_from": resume_path if resume_path.is_file() else None,
                  "r5_resume_slot": resume_slot,
                  "r5_checkpoint_interval": cfg["checkpoint_interval"], "r5_provenance": request.provenance,
                  "r5_should_stop": should_stop,
                  "r7_online_only": cfg["online_only"],
                  "r7_trajectory_interval": cfg["trajectory_interval"],
                  "resume_interval_updates": cfg["resume_interval_updates"],
                  "r5_muon_calibration": None,
                  "r5_muon_scale": cfg["muon_scale"],
                  "r5_muon_control_lr": cfg["muon_control_lr"],
                  "r5_muon_control_arm": cfg["muon_control_arm"],
                  "smoke_steps": request.smoke_steps, "r6_zero_copy": cfg["r6_zero_copy"],
                  "compute_dtype": cfg["compute_dtype"], "channels_last": cfg["channels_last"],
                  "fused_adamw": cfg["fused_adamw"]}
        if cfg["init_from_weights"] is not None:
            import paths
            warmstart = Path(paths.resolve_config_path(cfg["init_from_weights"]))
            actual_sha256 = hashlib.sha256(warmstart.read_bytes()).hexdigest()
            if actual_sha256 != cfg["init_from_weights_sha256"]:
                raise ValueError(f"E warm-start SHA mismatch: {warmstart}")
            kwargs.update(r5_init_from_weights=warmstart,
                          r5_init_from_weights_sha256=actual_sha256)
        return train_ecore_nodino, (request.run_name,), kwargs

    if core == "P":
        from src.train.core.p_core import train_pcore_v35
        cfg = asdict(request.p)
        kwargs = {key: cfg[key] for key in (
            "updates", "lr", "batch_size", "micro", "betas", "weight_decay", "ema_decay",
            "warmup_steps", "min_lr", "grad_clip", "seed_offset", "checkpoint_interval",
            "disable_s10_swd")}
        kwargs.update(pool_c_path=assets["pool_c"], smoke_steps=request.smoke_steps, device=request.device)
        return train_pcore_v35, (request.run_name, run_root / "p" / request.run_name), kwargs
    from src.train.core.e_core import train_ecore_nodino
    cfg = asdict(request.e)
    kwargs = {"updates": cfg["updates"], "eff_batch": cfg["batch_size"], "micro": cfg["micro"],
              "pixel_micro": cfg["pixel_micro"], "lr_g": cfg["lr"], "lr_d": cfg["discriminator_lr"],
              "adam_betas": tuple(cfg["betas"]), "discriminator_betas": tuple(cfg["discriminator_betas"]),
              "weight_decay": cfg["weight_decay"], "discriminator_weight_decay": cfg["discriminator_weight_decay"],
              "ema_decay": cfg["ema_decay"], "warmup_steps": cfg["warmup_steps"],
              "min_lr_ratio": cfg["min_lr_ratio"], "grad_clip": cfg["grad_clip"],
              "discriminator_grad_clip": cfg["discriminator_grad_clip"], "pixel_weight": cfg["pixel_weight"],
              "adversarial_weight": cfg["adversarial_weight"], "adversarial_start": cfg["adversarial_start"],
              "adversarial_ramp": cfg["adversarial_ramp"], "seed_offset": cfg["seed_offset"],
              "device": request.device, "output_root": run_root / "e", "r4_evaluate": False,
              "convnext_path": assets["convnext"], "vgg16_path": assets["vgg16"], "s10_path": assets["s10"]}
    return train_ecore_nodino, (request.run_name,), kwargs


def execute_request(request: TrainingRequest, *, root: Path, run_root: Path, on_core_update=None,
                    should_stop=None, resume_slot: str = "latest") -> dict:
    request.validate()
    results = {}
    for core in request.cores:
        if should_stop is not None and should_stop():
            raise InterruptedError("R6 execution deadline reached before trainer/evaluation stage")
        function, args, kwargs = trainer_call(request, core, root, run_root, should_stop=should_stop,
                                              resume_slot=resume_slot)
        if on_core_update:
            on_core_update(core, {"status": "RUNNING"})
        result = function(*args, **kwargs)
        if request.scratch and request.smoke_steps:
            results[core] = {"status": "SMOKE", **result}
            if on_core_update:
                on_core_update(core, results[core])
            continue
        checkpoint = result.get("ckpt", result.get("checkpoint"))
        if request.scratch:
            online_only = (request.e if core == "E" else request.p).online_only
            checkpoint = (run_root / "e" / "ecore" / request.run_name / ("online.pt" if online_only else "fixed_994.pt") if core == "E"
                          else run_root / "p" / request.run_name / "online.pt" if online_only else
                          run_root / "p" / request.run_name / "fixed_996.pt"
                          if request.p.archive_checkpoints else run_root / "p" / request.run_name / "online.pt")
        if not checkpoint or not Path(checkpoint).is_file():
            raise FileNotFoundError(f"{core} trainer did not produce its expected checkpoint: {checkpoint}")
        result["ckpt"] = str(checkpoint)
        if request.scratch and online_only:
            effective = (run_root / "e" / "ecore" / request.run_name / "status.json"
                         if core == "E" else run_root / "status.json")
            if not effective.is_file():
                effective.parent.mkdir(parents=True, exist_ok=True)
                effective.write_text(json.dumps({"status": "TRAINED", "request": request.to_dict()},
                                                indent=2) + "\n", encoding="utf-8")
            else:
                payload = json.loads(effective.read_text(encoding="utf-8"))
                payload.update(status="TRAINED", request=request.to_dict())
                effective.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if request.evaluate:
            levels = request.eval_levels or ((.60, 1.0, 1.5) if core == "P" else (.50, .75, 1.0))
            weights = request.eval_weights or (("fixed_996", "ramp_998") if core == "P" else ("fixed_994", "fixed_996"))
            quality = {}
            eval_root = run_root / "evaluation" / core.lower()
            if core == "E" and not online_only:
                from src.model.student import build_student_model
                from src.train.core.assets import load_r5_test750_q32, load_cache
                from src.train.core.evaluation.e_core import evaluate_ecore_nodino
                cached_test = load_cache("runs/v18/cache/test750_struct_cache.pt", mmap=True)
                eval_q32 = load_r5_test750_q32(canonical_assets=request.e.canonical_assets)
            if should_stop is not None and should_stop():
                results[core] = {"status": "TRAINED", **result}
                if on_core_update:
                    on_core_update(core, results[core])
                continue
            for weight in weights:
                if should_stop is not None and should_stop():
                    results[core] = {"status": "TRAINED", **result,
                                     "quality": quality, "evaluation_pending": list(weights)[len(quality):]}
                    if on_core_update:
                        on_core_update(core, results[core])
                    return {**results, **{later: {"status": "PENDING"} for later in request.cores
                                          if later not in results}}
                weight_path = ((run_root / "e" / "ecore" / request.run_name / f"{weight}.pt")
                               if request.scratch and core == "E" else
                               run_root / "p" / request.run_name / f"{weight}.pt"
                               if request.scratch else Path(checkpoint))
                if not weight_path.is_file():
                    raise FileNotFoundError(f"evaluation weight is missing: {weight_path}")
                if core == "P":
                    from exp.r4_recipe_tuning.config import RunConfig
                    from exp.r4_recipe_tuning.runtime.evaluation import evaluate_p
                    eval_config = RunConfig(device=request.device, eval_levels_p=tuple(levels), output_dir=str(run_root))
                    quality[weight] = evaluate_p(eval_config, run_root / "evaluation" / "p", f"{request.run_name}_{weight}",
                        weight_path, ecore_checkpoint=request.assets.resolve(root)["eval_ecore_checkpoint"],
                        s10_path=request.assets.resolve(root)["s10"])
                else:
                    import torch
                    saved = torch.load(weight_path, map_location="cpu", weights_only=False)
                    model = build_student_model(saved.get("arch", "unet"),
                                                saved["raw_stats"].shape[-1], device=request.device).eval().requires_grad_(False)
                    model.load_state_dict(saved["ema"], strict=True)
                    quality[weight] = evaluate_ecore_nodino(
                        model, saved["raw_stats"].to(request.device).float(),
                        {key: value.to(request.device).float() for key, value in saved["priors"].items()},
                        cached_test, eval_q32, tag=f"{request.run_name}_{weight}",
                        levels=tuple(levels), output_root=eval_root, device=request.device,
                        s10_path=request.assets.resolve(root)["s10"])
                    del model, saved
            result["quality"] = quality
        status = "DONE" if request.evaluate else ("TRAINED" if request.scratch else "DONE")
        results[core] = {**result, "status": status}
        if on_core_update:
            on_core_update(core, results[core])
    return results


def request_sha256(request: TrainingRequest) -> str:
    packed = json.dumps(request.to_dict(), sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(packed).hexdigest()
