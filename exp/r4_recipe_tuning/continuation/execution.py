"""Execution adapters for independent R4/R5 warm-starts and exact R6 resume.

The owning runner controls scheduling, gates, locks and the original deadline.
Imports of trainers/referees are deferred so planning and contract tests are CPU-only.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import gc
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from src.train.core.checkpoint import atomic_json, sha256_file
from exp.r4_recipe_tuning.config import RunConfig
from exp.r4_recipe_tuning.continuation.matrix import Candidate


P_FULL_LEVELS = (.50, .60, .65, .72, .75, .85, 1.00, 1.25, 1.50)
E_FULL_LEVELS = (.40, .50, .55, .60, .65, .70, .75, 1.00)
P_ALIASES = {"jacobian_power": "swd_jacobian_power", "y_full": "y16_full_batch",
             "pool_mode": "y_mode", "burn": "burn_steps", "end_ratio": "schedule_end_ratio"}
E_ALIASES = {"pixel_count": "pixel_micro", "burn": "burn_steps", "end_ratio": "schedule_end_ratio"}
E_ABLATION_ALIASES = {"teacher_fraction": "teacher_pair_fraction",
                      "pair_fraction": "teacher_pair_fraction", "pair_seed": "teacher_pair_seed"}
P_FIELDS = {"swd_policy", "swd_jacobian_power", "y16_full_batch", "y_mode", "optimizer", "lr",
            "betas", "weight_decay", "burn_steps", "warmup_steps", "warmup_mode", "ema_decay",
            "batch_size", "micro", "seed_offset", "tail_swa", "muon_relative_lr", "muon_calibration",
            "muon_mode", "muon_scale", "schedule", "schedule_steps", "schedule_end_ratio",
            "cosine_dose_match",
            "parameter_groups", "tail_start_after"}
P_ABLATION_FIELDS = {"time_sampling_mode", "time_high_fraction", "swd_period", "swd_sample_micro",
                     "swd_min_tau", "pixel_cap_ratio", "swd_rotate_groups", "pool_c_fraction",
                     "pool_synthetic_q_cache", "pool_synthetic_q_fraction", "coarse_noise_power"}
REGISTER_FIELDS = {"updates", "max_updates", "steps", "lr_scale", "beta1", "beta2"}
PROVENANCE_FIELDS = {"arm", "arm_id", "objective", "checkpoint", "final_resume", "recipe_sha256",
                     "warmstart_sha256", "initial_state", "source_arm", "selected_from"}


def _sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     default=str).encode("utf-8")).hexdigest()


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _aliases(recipe: dict, aliases: dict) -> dict:
    # Apply candidate aliases before merging so an override replaces inherited
    # canonical values instead of leaving two contradictory names.
    return {aliases.get(key, key): value for key, value in recipe.items()}


class ExecutionMixin:
    """Requires config, output_dir, parent_run, repo_root and _remaining()."""

    def _check_execution_budget(self) -> None:
        if self._remaining() <= 0 or getattr(self, "stop_requested", False):
            raise InterruptedError("original R4 cumulative deadline/reserve reached")

    def _execution_path(self, value: str | Path, *, root: Path | None = None) -> Path:
        """Resolve persisted cross-machine evidence without inventing an asset."""
        path = Path(value)
        candidates = [path, self.repo_root / path]
        if root is not None:
            candidates.append(root / path)
        text = str(value).replace("\\", "/")
        for base in (self.output_dir, self.parent_run):
            marker = base.name + "/"
            if marker in text:
                candidates.append(base / text.split(marker, 1)[1])
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(f"execution evidence/asset not found: {value}")

    def _original_checkpoint(self, core: str) -> Path:
        key = {"P": "pcore", "E": "ecore"}[core]
        return self._execution_path(self.config.assets.resolve(self.repo_root)[key])

    def _evaluation_config(self, *, full: bool = False) -> RunConfig:
        config = self.config
        if full:
            config = replace(config, eval_levels_p=P_FULL_LEVELS, eval_levels_e=E_FULL_LEVELS)
        # AssetPaths.resolve normally uses REPO; adapters that load paths directly
        # must also receive correctly rooted assets on the execution machine.
        assets = replace(config.assets, **{key: str(path) for key, path in
                                         config.assets.resolve(self.repo_root).items()})
        return replace(config, assets=assets)

    def _selected_execution_recipe(self, candidate: Candidate, state: dict) -> dict:
        selected = state.get("stage_bases", {}).get(candidate.stage,
                    state.get("selected_recipes", {}).get(candidate.core))
        if selected is None and candidate.stage not in {"objective-selection", "p-objectives", "e-objectives"}:
            raise ValueError(f"{candidate.arm_id} requires result-selected {candidate.core} recipe")
        if selected is not None and not isinstance(selected, dict):
            raise TypeError("selected_recipes must contain explicit recipe dictionaries")
        selected = dict(selected or {})
        if isinstance(selected.get("recipe"), dict):
            selected = dict(selected["recipe"])
        aliases = P_ALIASES if candidate.core == "P" else E_ALIASES
        selected = _aliases(selected, aliases)
        recipe = selected | _aliases(dict(candidate.recipe), aliases)
        if candidate.recipe.get("schedule") == "cosine":
            recipe["cosine_dose_match"] = True
        if "lr_scale" in recipe:
            base_lr = self.config.p_lr if candidate.core == "P" else self.config.e_lr
            recipe["lr"] = float(selected.get("lr", base_lr)) * float(recipe.pop("lr_scale"))
        if recipe.pop("beta1", None) == "winner":
            betas = list(recipe.get("betas", self.config.e_betas))
            betas[0] = selected.get("betas", self.config.e_betas)[0]
            recipe["betas"] = betas
        beta2 = recipe.pop("beta2", None)
        if beta2 is not None:
            default_betas = self.config.p_betas if candidate.core == "P" else self.config.e_betas
            betas = list(recipe.get("betas", default_betas))
            betas[1] = float(beta2)
            recipe["betas"] = betas
        preserved_controls={"teacher_pair_fraction","teacher_pair_seed","time_sampling_mode",
                            "time_high_fraction","swd_period","swd_sample_micro",
                            "swd_min_tau","pixel_cap_ratio","swd_rotate_groups","pool_c_fraction",
                            "pool_synthetic_q_cache","pool_synthetic_q_fraction","coarse_noise_power"}
        for field in (REGISTER_FIELDS | PROVENANCE_FIELDS) - preserved_controls:
            recipe.pop(field, None)
        return recipe

    def _execution_updates(self, candidate: Candidate, state: dict) -> int:
        if candidate.arm_id.endswith("Mu-Cal"):
            return 20
        if candidate.stage in {"p-extend", "e-extend", "objective-selection", "p-objectives", "e-objectives"}:
            updates = candidate.updates
        else:
            updates = state.get("stage_updates", {}).get(candidate.stage,
                getattr(self, "p_updates" if candidate.core == "P" else "e_updates",
                        self.config.p_updates if candidate.core == "P" else self.config.e_updates))
        if int(updates) <= 0:
            raise ValueError("training arm needs a positive matched update budget")
        return int(updates)

    def _p_recipe(self, recipe: dict, updates: int) -> dict:
        cfg = self.config
        values = {"swd_policy": "first6", "swd_jacobian_power": 0.0, "y16_full_batch": False,
                  "y_mode": "src", "optimizer": "adamw", "lr": cfg.p_lr, "betas": list(cfg.p_betas),
                  "weight_decay": cfg.p_weight_decay, "burn_steps": cfg.burn_steps,
                  "warmup_steps": cfg.warmup_steps, "warmup_mode": "linear", "ema_decay": cfg.p_ema_decay,
                  "batch_size": getattr(self, "p_batch", cfg.p_batch), "micro": getattr(self, "p_micro", cfg.p_micro),
                  "seed_offset": cfg.seed, "tail_swa": cfg.enable_tail_swa, "muon_relative_lr": None,
                  "muon_calibration": None, "muon_mode": "relative_rms", "muon_scale": 1.0,
                  "schedule": "constant", "schedule_steps": updates, "schedule_end_ratio": .1,
                  "cosine_dose_match": False,
                  "time_sampling_mode":"uniform","time_high_fraction":.8,"swd_period":2,
                  "swd_sample_micro":None,"swd_min_tau":.60,"pixel_cap_ratio":.25,
                  "swd_rotate_groups":False,"pool_c_fraction":.15,
                  "pool_synthetic_q_cache":None,"pool_synthetic_q_fraction":0.,"coarse_noise_power":2.,
                  "parameter_groups": None, "tail_start_after": updates // 2}
        recipe = _aliases(recipe, P_ALIASES)
        unknown = set(recipe) - P_FIELDS - P_ABLATION_FIELDS - REGISTER_FIELDS - PROVENANCE_FIELDS
        if unknown:
            raise NotImplementedError(f"P trainer has no implemented controls for {sorted(unknown)}")
        values.update({key: value for key, value in recipe.items() if key in P_FIELDS})
        for key in P_ABLATION_FIELDS:
            if key in recipe:
                values[key] = recipe[key]
        if values["schedule"] == "legacy":
            raise ValueError("legacy is an inference schedule; P training schedule must be constant/cosine")
        values["betas"] = list(values["betas"])
        if values["micro"] <= 0 or values["batch_size"] % values["micro"]:
            raise ValueError("P batch_size must be divisible by positive micro")
        if cfg.grad_clip_p != 1.0:
            raise NotImplementedError("P trainer fixes global grad_clip=1.0; config must record that actual value")
        return values

    def _e_recipe(self, objective: dict, recipe: dict | None = None, updates: int = 500) -> dict:
        from src.train.core.e_core import R4_E_DEFAULTS
        from src.train.core.checkpoint import sha256_file

        cfg = self.config
        values = dict(R4_E_DEFAULTS)
        values.update({"lr": cfg.e_lr, "betas": list(cfg.e_betas), "weight_decay": cfg.e_weight_decay,
                       "ema_decay": cfg.e_ema_decay, "eff_batch": getattr(self, "e_batch", cfg.e_batch),
                       "micro": getattr(self, "e_micro", cfg.e_micro), "pixel_micro": cfg.e_pixel_micro,
                       "burn_steps": cfg.burn_steps, "warmup_steps": cfg.warmup_steps,
                       "grad_clip": cfg.grad_clip_e, "tail_swa": cfg.enable_tail_swa,
                       "schedule_steps": updates, "tail_start_after": updates // 2})
        merged = (_aliases(dict(objective), E_ALIASES | E_ABLATION_ALIASES) |
                  _aliases(dict(recipe or {}), E_ALIASES | E_ABLATION_ALIASES))
        unknown = set(merged) - set(values) - REGISTER_FIELDS - PROVENANCE_FIELDS
        if unknown:
            raise NotImplementedError(f"E trainer has no implemented controls for {sorted(unknown)}")
        values.update({key: value for key, value in merged.items() if key in values})
        values["betas"] = list(values["betas"])
        assets = cfg.assets.resolve(self.repo_root)
        if values["input_domain"] != "rec" and not values.get("raw_condition_cache"):
            values["raw_condition_cache"] = str(assets["raw_condition_cache"])
        if values["raw_pixel_target"] and not values.get("raw_pixel_cache"):
            values["raw_pixel_cache"] = str(assets["raw_pixel_cache"])
        values["teacher_pool_path"] = str(assets["e_pool"])
        values["teacher_pool_sha256"] = sha256_file(assets["e_pool"])
        values["warmstart_ckpt"] = str(self._original_checkpoint("E"))
        for field in ("raw_condition_cache", "raw_pixel_cache", "muon_calibration_path"):
            if values.get(field):
                values[field] = str(self._execution_path(values[field]))
        return values

    def _resume_execution(self, candidate: Candidate, state: dict) -> tuple[Path, dict, int]:
        """Only extension inherits optimizer, RNG, EMA and TailSWA from a winner."""
        import torch

        winner = state.get("winners", {}).get(candidate.core)
        if not isinstance(winner, dict) or not winner.get("final_resume"):
            raise ValueError(f"{candidate.arm_id} requires winner.final_resume, not an EMA-only checkpoint")
        resume_path = self._execution_path(winner["final_resume"])
        resume = torch.load(resume_path, map_location="cpu", weights_only=False, mmap=True)
        required = ({"model", "ema", "opt", "rng_state", "r4_recipe"} if candidate.core == "P" else
                    {"ema", "optimizer", "sampler_rng", "rng_state", "recipe"})
        if not required.issubset(resume) or (candidate.core == "E" and not ({"online", "model"} & set(resume))):
            raise ValueError("winner resume lacks full training state")
        base = self._original_checkpoint(candidate.core)
        if resume.get("init_sha256") != sha256_file(base):
            raise ValueError("winner was not independently initialized from the configured original EMA")
        previous_steps = int(resume["step"])
        total = (min(int(candidate.recipe["max_updates"]), previous_steps + candidate.updates)
                 if "max_updates" in candidate.recipe else candidate.updates)
        if total <= previous_steps:
            raise ValueError("extension is already at its declared maximum update count")
        recipe = dict(resume["r4_recipe" if candidate.core == "P" else "recipe"])
        recipe.setdefault("muon_mode", "relative_rms")
        recipe.setdefault("muon_scale", 1.0)
        recipe.setdefault("cosine_dose_match", False)
        del resume
        return resume_path, recipe, total

    def _calibration_record(self, core: str, state: dict) -> tuple[Path, dict]:
        calibrations = state.get("calibrations", {})
        value = calibrations.get(core) or calibrations.get("R4-P-Mu-Cal" if core == "P" else "R5-E-Mu-Cal")
        if isinstance(value, str):
            path = self._execution_path(value)
        elif isinstance(value, dict) and (value.get("calibration_path") or value.get("path")):
            path = self._execution_path(value.get("calibration_path") or value["path"])
        else:
            arm_id = "R4-P-Mu-Cal" if core == "P" else "R5-E-Mu-Cal"
            entry = state.get("arms", {}).get(arm_id, {})
            result = entry.get("result", {})
            path = self._execution_path(result.get("calibration_path") or self.output_dir / arm_id / "calibration.json")
        calibration = _json(path)
        artifact = self._execution_path(path.with_suffix(".pt"))
        if calibration.get("artifact_sha256") != sha256_file(artifact):
            raise ValueError("Muon shadow calibration artifact hash mismatch")
        import torch
        shadow = torch.load(artifact, map_location="cpu", weights_only=False)
        for key in ("eta_ref", "eta_global", "steps", "burn_steps", "init_sha256", "recipe",
                    "matrix_parameter_names", "layer_update_rms_medians", "full_objective"):
            if _sha(shadow.get(key)) != _sha(calibration.get(key)):
                raise ValueError(f"Muon calibration JSON disagrees with its measured shadow artifact: {key}")
        for field in ("eta_ref", "eta_global"):
            rate = float(calibration.get(field, 0))
            if not math.isfinite(rate) or rate <= 1e-7:
                raise ValueError(f"Muon calibration lacks a measured positive {field}")
        if (not calibration.get("full_objective") or int(calibration.get("steps", 0)) != 20
                or not calibration.get("matrix_parameter_names") or not calibration.get("layer_update_rms_medians")):
            raise ValueError("Muon calibration does not establish a full-objective 20-update shadow")
        return path, calibration

    @staticmethod
    def _calibration_signature(core: str, recipe: dict) -> str:
        fields = ({"swd_policy", "swd_jacobian_power", "y16_full_batch", "y_mode", "lr", "betas",
                   "weight_decay", "burn_steps", "batch_size", "micro", "seed_offset", "parameter_groups",
                   "time_sampling_mode", "time_high_fraction", "swd_period", "swd_sample_micro",
                   "swd_min_tau", "pixel_cap_ratio", "swd_rotate_groups", "pool_c_fraction",
                   "pool_synthetic_q_cache", "pool_synthetic_q_fraction", "coarse_noise_power"}
                  if core == "P" else
                  {"lr", "betas", "weight_decay", "burn_steps", "eff_batch", "micro", "pixel_micro",
                   "grad_clip", "input_domain", "raw_condition_cache", "raw_pixel_cache", "raw_pixel_target",
                   "style_target", "haar_target", "mid_loss_type", "pixel_cap_ratio", "adv_weight",
                   "raw_seed", "parameter_groups", "teacher_pair_fraction", "teacher_pair_seed"})
        return _sha({key: recipe.get(key) for key in sorted(fields)})

    def _apply_muon(self, candidate: Candidate, recipe: dict, state: dict) -> dict:
        path, calibration = self._calibration_record(candidate.core, state)
        if calibration.get("init_sha256") != sha256_file(self._original_checkpoint(candidate.core)):
            raise ValueError("Muon calibration uses a different EMA initialization")
        if calibration.get("objective_recipe_sha256") != self._calibration_signature(candidate.core, recipe):
            raise ValueError("Muon calibration does not match selected objective, groups, batch, LR/betas or burn")
        mode = "matched_shape" if candidate.arm_id.endswith("Mu-Std") else "relative_rms"
        scale = candidate.recipe.get("muon_scale", 1.0)
        scale = 1.0 if scale == "matched_global" else float(scale)
        values = dict(recipe)
        values.update({"optimizer": "muon_adamw", "muon_mode": mode, "muon_scale": scale,
                       "muon_relative_lr": float(calibration["eta_global" if mode == "matched_shape" else "eta_ref"]) * scale})
        values["muon_calibration" if candidate.core == "P" else "muon_calibration_path"] = (
            calibration if candidate.core == "P" else str(path))
        return values

    def execute(self, candidate: Candidate, state: dict) -> dict:
        self._check_execution_budget()
        if candidate.gate == "implementation_required":
            raise NotImplementedError(f"candidate executor is not implemented: {candidate.arm_id}")
        if candidate.stage == "joint-eval":
            return self.joint_eval(candidate, state)
        if candidate.stage in {"teacher-probe", "teacher-full"}:
            raise NotImplementedError("teacher rebuilding requires an audited pair mapping and a registered executor")
        if candidate.core not in {"P", "E"}:
            raise NotImplementedError(f"unsupported execution core: {candidate.core}")
        run_dir = self.output_dir / candidate.arm_id
        recipe = self._selected_execution_recipe(candidate, state)
        if candidate.arm_id.endswith("Mu-Cal"):
            return self.calibrate_muon(candidate, state, recipe=recipe, run_dir=run_dir)
        train = self.train_p if candidate.core == "P" else self.train_e
        return train(candidate, state, recipe=recipe, run_dir=run_dir)

    def _write_execution_config(self, candidate: Candidate, run_dir: Path, recipe: dict, updates: int,
                                base: Path, resume: Path | None) -> dict:
        payload = {"candidate": candidate.to_dict(), "core": candidate.core, "recipe": recipe, "updates": updates,
                   "base_checkpoint": str(base), "init_sha256": sha256_file(base),
                   "resume_from": str(resume) if resume else None,
                   "resume_from_sha256": sha256_file(resume) if resume else None,
                   "warmstart_from_ema": resume is None, "optimizer_reset": resume is None,
                   "run_config_sha256": _sha(asdict(self.config))}
        digest = _sha(payload)
        path = run_dir / "execution_config.json"
        if path.exists() and _json(path).get("config_sha256") != digest:
            raise ValueError(f"execution configuration changed for an existing arm: {candidate.arm_id}")
        payload["config_sha256"] = digest
        atomic_json(path, payload)
        return payload

    def _prepare_execution(self, candidate: Candidate, state: dict, recipe: dict, run_dir: Path,
                           *, calibrating: bool = False) -> tuple[dict, int, Path, Path | None, dict]:
        self._check_execution_budget()
        updates = self._execution_updates(candidate, state)
        base = self._original_checkpoint(candidate.core)
        resume = None
        if candidate.stage in {"p-extend", "e-extend"}:
            resume, recipe, updates = self._resume_execution(candidate, state)
        else:
            recipe = self._p_recipe(recipe, updates) if candidate.core == "P" else self._e_recipe(recipe, updates=updates)
            recipe["schedule_steps"] = updates
            recipe["tail_start_after"] = updates // 2
            if candidate.stage.endswith("muon") and not calibrating and recipe["optimizer"] == "muon_adamw":
                recipe = self._apply_muon(candidate, recipe, state)
            if calibrating:
                # AdamW is the shared full-objective reference shadow, not a
                # Muon training run and not a train-loss proxy for quality.
                recipe.update({"optimizer": "adamw", "muon_relative_lr": None,
                               "muon_mode": "relative_rms", "muon_scale": 1.0})
                recipe["muon_calibration" if candidate.core == "P" else "muon_calibration_path"] = None
        run_dir.mkdir(parents=True, exist_ok=True)
        config = self._write_execution_config(candidate, run_dir, recipe, updates, base, resume)
        return recipe, updates, base, resume, config

    def _recover_training_result(self, core: str, name: str, checkpoint: Path, report: Path) -> dict | None:
        """A finished checkpoint is never retrained because a JSON write was interrupted."""
        import torch

        if not checkpoint.exists():
            return None
        if report.exists():
            return _json(report)
        directory = checkpoint.parent
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
        training = {"arm": name, "ckpt": str(checkpoint), "cfg": saved.get("cfg"),
                    "train_min": saved.get("train_min"), "peak_vram_gb": saved.get("peak_vram_gb"),
                    "recovered_finished_checkpoint": True}
        if core == "P":
            training.update({"resume": str(directory / f"{name}_final_resume.pt"),
                             "online": str(directory / f"{name}_online.pt"),
                             "tail_swa": str(directory / f"{name}_tailswa.pt")
                             if (directory / f"{name}_tailswa.pt").exists() else None})
        else:
            training.update({"final_resume": str(directory / f"{name}_full_state.pt"),
                             "online_weight_ckpt": str(directory / f"{name}_online.pt"),
                             "tail_swa_ckpt": str(directory / f"{name}_tail_swa.pt")
                             if (directory / f"{name}_tail_swa.pt").exists() else None})
            if saved.get("pair_selection") is not None:
                training["pair_selection"] = saved["pair_selection"]
        del saved
        atomic_json(report, training)
        return training

    def train_p(self, candidate: Candidate, state: dict, *, recipe: dict | None = None,
                run_dir: Path | None = None, calibrating: bool = False) -> dict:
        from src.train.core.p_core import train_pcore_v34

        run_dir = run_dir or self.output_dir / candidate.arm_id
        recipe = recipe if recipe is not None else self._selected_execution_recipe(candidate, state)
        recipe, updates, base, resume, execution = self._prepare_execution(candidate, state, recipe, run_dir,
                                                                         calibrating=calibrating)
        if calibrating and (run_dir / "calibration.json").exists():
            return self._finish_calibration(candidate, state, run_dir, recipe,
                                            _json(run_dir / "calibration.json"), execution)
        name = candidate.arm_id.replace("-", "_")
        train_dir = run_dir / "pcore" / name
        checkpoint = train_dir / f"{name}_final.pt"
        report = run_dir / "training_result.json"
        training = self._recover_training_result("P", name, checkpoint, report) if not calibrating else None
        if training is None:
            training = train_pcore_v34(
                name, train_dir, base_dim=208, cond_dim=384, style_mode="k8", use_adapter=False,
                analytic_mode="A0", updates=updates, lr=float(recipe["lr"]), batch_size=int(recipe["batch_size"]),
                seed_offset=int(recipe["seed_offset"]), r4_enabled=True, r4_warmstart_ckpt=base,
                r4_swd_policy=recipe["swd_policy"], r4_swd_jacobian_power=float(recipe["swd_jacobian_power"]),
                r4_y16_full_batch=bool(recipe["y16_full_batch"]), r4_y_mode=recipe["y_mode"],
                r4_checkpoint_interval=self.config.checkpoint_interval_steps,
                r4_retain_resume_count=self.config.retain_resume_count,
                r4_output_root=run_dir,
                r4_burn_steps=int(recipe["burn_steps"]), r4_warmup_steps=int(recipe["warmup_steps"]),
                r4_warmup_mode=recipe["warmup_mode"], r4_micro=int(recipe["micro"]),
                r4_lr=float(recipe["lr"]), r4_betas=tuple(recipe["betas"]),
                r4_weight_decay=float(recipe["weight_decay"]), r4_ema_decay=float(recipe["ema_decay"]),
                r4_optimizer=recipe["optimizer"], r4_enable_burn_in=int(recipe["burn_steps"]) > 0,
                r4_enable_tail_swa=bool(recipe["tail_swa"]), r4_muon_relative_lr=recipe["muon_relative_lr"],
                r4_muon_calibration=recipe["muon_calibration"], r4_muon_mode=recipe["muon_mode"],
                r4_muon_scale=float(recipe["muon_scale"]), r4_schedule=recipe["schedule"],
                r4_schedule_steps=int(recipe["schedule_steps"]),
                r4_schedule_end_ratio=float(recipe["schedule_end_ratio"]),
                r4_cosine_dose_match=bool(recipe["cosine_dose_match"]),
                r4_time_sampling_mode=recipe.get("time_sampling_mode", "uniform"),
                r4_time_high_fraction=float(recipe.get("time_high_fraction", .8)),
                r4_swd_period=int(recipe.get("swd_period", 2)),
                r4_swd_sample_micro=recipe.get("swd_sample_micro"),
                r4_swd_min_tau=float(recipe.get("swd_min_tau", .60)),
                r4_pixel_cap_ratio=float(recipe.get("pixel_cap_ratio", .25)),
                r4_swd_rotate_groups=bool(recipe.get("swd_rotate_groups",False)),
                r4_pool_c_fraction=float(recipe.get("pool_c_fraction",.15)),
                r4_pool_synthetic_q_cache=recipe.get("pool_synthetic_q_cache"),
                r4_pool_synthetic_q_fraction=float(recipe.get("pool_synthetic_q_fraction",0.)),
                r4_coarse_noise_power=float(recipe.get("coarse_noise_power",2.)),
                r4_parameter_groups=recipe["parameter_groups"], r4_tail_start_after=recipe["tail_start_after"],
                r4_resume_from=resume, r4_calibration_only=calibrating,
                r4_calibration_path=run_dir / "calibration.json" if calibrating else None,
                r4_should_stop=lambda: self._remaining() <= 0 or getattr(self, "stop_requested", False), device=self.config.device)
            if not calibrating:
                atomic_json(report, training)
        if calibrating:
            return self._finish_calibration(candidate, state, run_dir, recipe, training, execution)
        return self._finish_training(candidate, state, run_dir, recipe, updates, base, training, execution,
                                     {"ema": training.get("ckpt", checkpoint),
                                      "online": training.get("online"), "tail_swa": training.get("tail_swa")},
                                     training.get("resume") or training.get("final_resume"))

    def train_e(self, candidate: Candidate, state: dict, *, recipe: dict | None = None,
                run_dir: Path | None = None, calibrating: bool = False) -> dict:
        from src.train.core.e_core import train_ecore_nodino, validate_r4_e_recipe

        run_dir = run_dir or self.output_dir / candidate.arm_id
        recipe = recipe if recipe is not None else self._selected_execution_recipe(candidate, state)
        recipe, updates, base, resume, execution = self._prepare_execution(candidate, state, recipe, run_dir,
                                                                         calibrating=calibrating)
        if calibrating and (run_dir / "calibration.json").exists():
            return self._finish_calibration(candidate, state, run_dir, recipe,
                                            _json(run_dir / "calibration.json"), execution)
        recipe = validate_r4_e_recipe(recipe)
        name = candidate.arm_id.replace("-", "_")
        checkpoint = run_dir / "ecore" / name / f"{name}_final.pt"
        report = run_dir / "training_result.json"
        training = self._recover_training_result("E", name, checkpoint, report) if not calibrating else None
        if training is None:
            training = train_ecore_nodino(
                name, updates=updates, eff_batch=int(recipe["eff_batch"]), micro=int(recipe["micro"]),
                pixel_micro=int(recipe["pixel_micro"]), lr_g=float(recipe["lr"]),
                r4_warmstart_ckpt=base, r4_output_root=run_dir, r4_recipe=recipe,
                r4_eval_levels=self.config.eval_levels_e, r4_evaluate=False,
                r4_checkpoint_interval=self.config.checkpoint_interval_steps,
                r4_enable_burn_in=int(recipe["burn_steps"]) > 0, r4_resume_from=resume,
                r4_calibration_only=calibrating, r4_calibration_path=run_dir / "calibration.json" if calibrating else None,
                r4_calibration_init_ckpt=base if calibrating else None,
                r4_should_stop=lambda: self._remaining() <= 0 or getattr(self, "stop_requested", False), device=self.config.device)
            if not calibrating:
                atomic_json(report, training)
        if calibrating:
            return self._finish_calibration(candidate, state, run_dir, recipe, training, execution)
        return self._finish_training(candidate, state, run_dir, recipe, updates, base, training, execution,
                                     {"ema": training.get("ckpt", checkpoint),
                                      "online": training.get("online_weight_ckpt"),
                                      "tail_swa": training.get("tail_swa_ckpt")},
                                     training.get("final_resume") or training.get("online_ckpt"))

    def _finish_calibration(self, candidate: Candidate, state: dict, run_dir: Path, recipe: dict,
                            training: dict, execution: dict) -> dict:
        path = self._execution_path(run_dir / "calibration.json")
        calibration = _json(path)
        if (calibration.get("init_sha256") != execution["init_sha256"] or
                self._calibration_signature(candidate.core, calibration.get("recipe", {})) !=
                self._calibration_signature(candidate.core, recipe)):
            raise ValueError("measured shadow did not use the declared original initialization/full-objective recipe")
        prior_artifact_sha = calibration.get("artifact_sha256")
        artifact_sha = sha256_file(path.with_suffix(".pt"))
        if prior_artifact_sha and prior_artifact_sha != artifact_sha:
            raise ValueError("measured shadow artifact changed before completion")
        calibration.update({"artifact_sha256": artifact_sha,
                            "objective_recipe_sha256": self._calibration_signature(candidate.core, recipe),
                            "calibration_path": str(path), "execution_config_sha256": execution["config_sha256"]})
        atomic_json(path, calibration)
        state.setdefault("calibrations", {})[candidate.core] = {
            "calibration_path": str(path), "calibration_json_sha256": sha256_file(path),
            "artifact_sha256": calibration["artifact_sha256"]}
        # Validate actual traces and both measured scales before making the arm
        # available to downstream Muon runs. No quality result is fabricated.
        self._calibration_record(candidate.core, state)
        result = {"arm": candidate.arm_id, "calibration": calibration, "calibration_path": str(path),
                  "calibration_json_sha256": sha256_file(path), "config": execution,
                  "config_sha256": execution["config_sha256"], "recipe": recipe,
                  "training": training, "quality_evaluated": False}
        atomic_json(run_dir / "result.json", result)
        gc.collect()
        return result

    def calibrate_muon(self, candidate: Candidate, state: dict, *, recipe: dict | None = None,
                       run_dir: Path | None = None) -> dict:
        if not candidate.arm_id.endswith("Mu-Cal"):
            raise ValueError("calibration executor requires an explicit Mu-Cal candidate")
        train = self.train_p if candidate.core == "P" else self.train_e
        return train(candidate, state, recipe=recipe, run_dir=run_dir, calibrating=True)

    def _finish_training(self, candidate: Candidate, state: dict, run_dir: Path, recipe: dict,
                          updates: int, base: Path, training: dict, execution: dict,
                          checkpoints: dict, resume_value: str | None) -> dict:
        if not resume_value:
            raise ValueError("trainer did not return a full final resume state")
        resume = self._execution_path(resume_value)
        import torch
        saved_resume = torch.load(resume, map_location="cpu", weights_only=False, mmap=True)
        actual_recipe = dict(saved_resume.get("r4_recipe" if candidate.core == "P" else "recipe") or {})
        actual_recipe.setdefault("muon_mode", "relative_rms")
        actual_recipe.setdefault("muon_scale", 1.0)
        actual_recipe.setdefault("cosine_dose_match", False)
        expected_recipe = dict(recipe)
        for field in PROVENANCE_FIELDS:
            actual_recipe.pop(field, None)
            expected_recipe.pop(field, None)
        if (int(saved_resume.get("step", -1)) != updates or saved_resume.get("init_sha256") != execution["init_sha256"]
                or _sha(actual_recipe) != _sha(expected_recipe)):
            raise ValueError("finished training state does not match the declared init, recipe and update count")
        del saved_resume
        if not checkpoints.get("online"):
            raise ValueError("trainer did not return the same-trajectory online evaluation checkpoint")
        if recipe.get("tail_swa") and not checkpoints.get("tail_swa"):
            raise ValueError("configured TailSWA yielded no checkpoint; refusing incomplete weight comparison")
        weights = {}
        for weight_type, value in checkpoints.items():
            if value:
                checkpoint = self._execution_path(value)
                if weight_type == "ema":
                    weights[weight_type] = self.evaluate_weights(
                        candidate.core, checkpoint, run_dir / "evaluation" / weight_type,
                        candidate.arm_id.replace("-", "_") + "_" + weight_type, state=state,
                        full=candidate.stage.endswith("extend"))
                else:
                    weights[weight_type] = {"checkpoint": str(checkpoint),
                        "checkpoint_sha256": sha256_file(checkpoint), "quality_evaluated": False}
        ema = weights["ema"]
        result = {**training, **ema, "arm": candidate.arm_id, "weights": weights,
                  "checkpoint": ema["checkpoint"], "final_resume": str(resume),
                  "resume_sha256": sha256_file(resume), "base_checkpoint": str(base),
                  "init_sha256": execution["init_sha256"], "recipe": recipe, "recipe_sha256": _sha(recipe),
                  "config": execution, "config_sha256": execution["config_sha256"],
                  "updates": updates, "warmstart_from_ema": execution["warmstart_from_ema"],
                  "optimizer_reset": execution["optimizer_reset"], "quality_evaluated": True}
        if candidate.core == "E" and training.get("pair_selection") is not None:
            result["pair_selection"] = training["pair_selection"]
        atomic_json(run_dir / "result.json", result)
        gc.collect()
        return result

    def _inference_execution_contract(self, state: dict, *, full: bool) -> dict:
        contract = dict(state.get("inference_contract", {}))
        unknown = set(contract) - {"schedule_variant", "A3", "reason"}
        if unknown:
            raise NotImplementedError(f"evaluation adapter has no controls for {sorted(unknown)}")
        if contract.get("A3", "class") != "class":
            raise NotImplementedError("evaluation adapter supports only the existing class A3 startpoint")
        config = self._evaluation_config(full=full)
        contract.update({"schedule_variant": contract.get("schedule_variant", "legacy"),
                         "eval_levels_p": list(config.eval_levels_p), "eval_levels_e": list(config.eval_levels_e),
                         "decoder": "S10", "same_bypass": False, "task_scope": "test750", "seed": "EVAL_SEED",
                         "device": config.device, "config_sha256": _sha(asdict(config))})
        return contract

    def evaluate_weights(self, core: str, checkpoint: Path | dict, eval_root: Path, tag: str | dict, *,
                         state: dict | None = None, full: bool = False,
                         ecore_checkpoint: Path | None = None) -> dict:
        if isinstance(checkpoint, dict):
            state = tag if isinstance(tag, dict) else (state or {})
            weights = checkpoint.get("weights")
            if not weights:
                raise ValueError("trajectory result lacks same-trajectory EMA/online/tail evaluation evidence")
            for weight_type, weighted in list(weights.items()):
                weight_path = self._execution_path(weighted["checkpoint"])
                if weighted.get("checkpoint_sha256") != sha256_file(weight_path):
                    raise ValueError("same-trajectory evaluation checkpoint changed after scoring")
                if not weighted.get("levels"):
                    weighted = self.evaluate_weights(
                        core, weight_path, eval_root / weight_type,
                        str(checkpoint.get("arm", "trajectory")).replace("-", "_") + "_" + weight_type,
                        state=state, full=full)
                    weights[weight_type] = weighted
                weighted["quality_rows"] = self._read_candidate_rows(weighted, core=core)
            return weights
        from src.train.evaluation import evaluate_e, evaluate_p

        self._check_execution_budget()
        state = state or {}
        checkpoint = self._execution_path(checkpoint)
        contract = self._inference_execution_contract(state, full=full)
        if core == "P":
            ecore_checkpoint = self._execution_path(ecore_checkpoint or self._original_checkpoint("E"))
        evidence = {"checkpoint_sha256": sha256_file(checkpoint), "inference_contract": contract,
                    "ecore_checkpoint_sha256": sha256_file(ecore_checkpoint) if ecore_checkpoint else None}
        evidence["protocol_sha256"] = _sha(evidence)
        report = eval_root / "weight_result.json"
        stamp = eval_root / "protocol.json"
        if stamp.exists() and _json(stamp) != evidence:
            raise ValueError("existing evaluation cache belongs to different weights/inference protocol")
        atomic_json(stamp, evidence)
        if report.exists() and _json(report).get("protocol_sha256") != evidence["protocol_sha256"]:
            raise ValueError("existing quality report belongs to different weights/inference protocol")
        if report.exists() and _json(report).get("protocol_sha256") == evidence["protocol_sha256"]:
            result = _json(report)
        else:
            config = self._evaluation_config(full=full)
            if core == "P":
                result = evaluate_p(config, eval_root, tag, checkpoint, ecore_checkpoint=ecore_checkpoint,
                                    schedule_variant=contract["schedule_variant"])
            elif core == "E":
                result = evaluate_e(config, eval_root, tag, checkpoint)
            else:
                raise ValueError(f"unknown evaluation core: {core}")
            result.update(evidence)
        result["quality_rows"] = self._read_candidate_rows(result, core=core)
        result["quality_evidence_paths"] = [point["evaluation_path"] for point in result["levels"]]
        atomic_json(report, result)
        return result

    def _read_candidate_rows(self, result: dict | Candidate, core: str | dict | None = None) -> dict[str, list[dict]]:
        if isinstance(result, Candidate):
            candidate, result = result, core
            core = candidate.core if candidate.core in {"P", "E"} else None
            if not isinstance(result, dict):
                raise TypeError("candidate rows require an execution result dictionary")
        rows_by_level = {}
        identity = None
        for point in result.get("levels", result.get("points", [])):
            if tuple(point.get("counts", ())) != (750, 600, 150):
                raise ValueError("quality selection requires complete 750/600/150 evidence")
            path = self._execution_path(point["evaluation_path"])
            evidence_sha = sha256_file(path)
            if point.get("evaluation_sha256") and point["evaluation_sha256"] != evidence_sha:
                raise ValueError("per-task quality evidence hash changed")
            point["evaluation_sha256"] = evidence_sha
            evaluation = _json(path)
            rows = evaluation.get("rows", [])
            if tuple(evaluation.get(k) for k in ("n_total", "n_cross", "n_same")) != (750, 600, 150):
                raise ValueError(f"incomplete formal evaluation: {path}")
            ids = {row.get("task_id") for row in rows}
            if len(rows) != 750 or len(ids) != 750 or None in ids:
                raise ValueError(f"duplicate/missing canonical task identity: {path}")
            if sum(bool(row["is_cross"]) for row in rows) != 600:
                raise ValueError(f"incorrect Cross600/Same150 row partition: {path}")
            for row in rows:
                for metric in ("dino_c", "dino_s", "lpips", "target_top1"):
                    value = row.get(metric, row.get("top1") if metric == "target_top1" else None)
                    if value is None or not math.isfinite(float(value)):
                        raise ValueError(f"missing/nonfinite paired quality metric {metric}: {path}")
                if "src_stem" not in row:
                    raise ValueError(f"missing source identity for paired quality: {path}")
            if len({row["src_stem"] for row in rows}) != 150:
                raise ValueError(f"test750 must contain the canonical 150 source clusters: {path}")
            current = {row["task_id"]: (row["src_stem"], row["is_cross"]) for row in rows}
            if identity is not None and current != identity:
                raise ValueError("evaluation strengths do not share one task/source/split identity contract")
            identity = current
            label = point["level"]
            if label in rows_by_level:
                raise ValueError(f"duplicate evaluation level: {label}")
            rows_by_level[label] = rows
        if not rows_by_level:
            raise ValueError("quality evaluation has no full-test750 levels")
        if core is not None:
            required = {"P": {"s060", "s085", "s125"}, "E": {"l050", "l060", "l075"}}[core]
            if not required.issubset(rows_by_level):
                raise ValueError("candidate is missing its fixed paired-quality strength grid")
            return {level: rows_by_level[level] for level in sorted(required)}
        return rows_by_level

    def joint_eval(self, candidate: Candidate, state: dict) -> dict:
        pair = candidate.arm_id.rsplit("-", 1)[-1]
        if pair not in {"B00", "B10", "B01", "B11"}:
            raise ValueError("joint executor requires an explicit B00/B10/B01/B11 candidate")
        ecore, pcore = self._original_checkpoint("E"), self._original_checkpoint("P")
        for core, use_winner in (("E", pair[1] == "1"), ("P", pair[2] == "1")):
            if use_winner:
                winner = state.get("winners", {}).get(core)
                if not isinstance(winner, dict) or not winner.get("checkpoint"):
                    raise ValueError(f"{pair} requires a concrete selected {core} winner checkpoint")
                path = self._execution_path(winner["checkpoint"])
                if core == "E":
                    ecore = path
                else:
                    pcore = path
        run_dir = self.output_dir / candidate.arm_id
        result = self.evaluate_weights("P", pcore, run_dir / "evaluation", candidate.arm_id.replace("-", "_"),
                                       state=state, full=True, ecore_checkpoint=ecore)
        result.update({"arm": candidate.arm_id, "pair": pair, "ecore_checkpoint": str(ecore),
                       "pcore_checkpoint": str(pcore), "quality_evaluated": True})
        atomic_json(run_dir / "result.json", result)
        return result

    # Compatibility for the runner draft. Public methods remain the canonical API.
    def _execute(self, candidate: Candidate, state: dict) -> dict:
        return self.execute(candidate, state)

    def _train_p(self, candidate, objective, recipe, run_dir, state):
        return self.train_p(candidate, state, recipe=_aliases(objective.get("recipe", objective), P_ALIASES)
                            | _aliases(recipe, P_ALIASES), run_dir=run_dir)

    def _train_e(self, candidate, objective, recipe, run_dir, state):
        return self.train_e(candidate, state, recipe=_aliases(objective.get("recipe", objective), E_ALIASES)
                            | _aliases(recipe, E_ALIASES), run_dir=run_dir)

    def _calibrate_muon(self, candidate, objective=None, recipe=None, run_dir=None, state=None):
        state = state if state is not None else getattr(self, "state", None)
        if state is None:
            raise ValueError("calibration requires the runner's persistent state")
        return self.calibrate_muon(candidate, state, recipe=recipe, run_dir=run_dir)
