"""Small CPU-only contract tests; never start a trainer or a referee."""
from dataclasses import replace
import inspect
import json

import pytest
import torch

from exp.r4_recipe_tuning.checkpoint import atomic_json, sha256_file
from exp.r4_recipe_tuning.config import AssetPaths, RunConfig
from exp.r4_recipe_tuning.continuation.execution import ExecutionMixin
from exp.r4_recipe_tuning.continuation.matrix import Candidate, candidate_index


class Harness(ExecutionMixin):
    def __init__(self, tmp_path):
        self.repo_root = tmp_path
        self.output_dir = tmp_path / "continuation"
        self.parent_run = tmp_path / "parent"
        pool = tmp_path / "runs/v28_unified/pools/pool_V22_clean.pt"
        pool.parent.mkdir(parents=True, exist_ok=True)
        pool.write_bytes(b"teacher-pool-fixture")
        assets = AssetPaths(ecore="original_e.pt", pcore="original_p.pt", e_pool=str(pool))
        self.config = replace(RunConfig(), device="cpu", assets=assets)
        self.p_updates, self.e_updates = 600, 500
        self.remaining = 10000
        self.queue_root = tmp_path / "docs/system/optimization/training"
        self.queue_root.mkdir(parents=True, exist_ok=True)
        (self.queue_root / "r4_config.json").write_text(json.dumps({"wall_hours": 16}), encoding="utf-8")
        for key in ("original_e.pt", "original_p.pt"):
            torch.save({"ema": {"w": torch.ones(1)}}, tmp_path / key)

    def _remaining(self):
        return self.remaining


@pytest.fixture
def runner(tmp_path):
    return Harness(tmp_path)


def test_new_arms_share_original_ema_and_same_group_updates(runner):
    state = {"selected_recipes": {"P": {"swd_policy": "stratified6", "y_full": True,
                                       "jacobian_power": .5, "lr": 1.5e-5}},
             "winners": {"P": {"checkpoint": "r2_trained.pt"}}}
    budgets = []
    for arm in ("R4-P-O0", "R4-P-O1", "R4-P-O3"):
        candidate = candidate_index()[arm]
        recipe = runner._selected_execution_recipe(candidate, state)
        recipe, updates, base, resume, _ = runner._prepare_execution(
            candidate, state, recipe, runner.output_dir / arm)
        assert base == runner.repo_root / "original_p.pt"
        assert resume is None
        assert recipe["swd_jacobian_power"] == .5 and recipe["y16_full_batch"]
        budgets.append(updates)
    assert budgets == [600, 600, 600]
    candidate = candidate_index()["R4-P-O1"]
    assert runner._selected_execution_recipe(candidate, state)["lr"] == 5e-6


def test_teacher_pair_ablation_is_declared_in_the_e_recipe(runner):
    from exp.v32_nodino.train_ecore_nodino import validate_r4_e_recipe

    state = {"selected_recipes": {"E": {"style_target": "interpolated"}}}
    budgets = []
    for arm, fraction in (("R3-E-Pair50", .5), ("R3-E-Pair25", .25), ("R3-E-Pair10", .1)):
        candidate = candidate_index()[arm]
        recipe = runner._selected_execution_recipe(candidate, state)
        resolved = runner._e_recipe({}, recipe=recipe, updates=500)
        assert resolved["teacher_pair_fraction"] == fraction
        assert resolved["teacher_pair_seed"] == 20261130
        assert validate_r4_e_recipe(resolved)["teacher_pair_fraction"] == fraction
        budgets.append(runner._execution_updates(candidate, state))
    assert budgets == [500, 500, 500]


@pytest.mark.parametrize("core", ("P", "E"))
def test_extension_uses_full_winner_state_and_preserves_schedule(runner, core):
    candidate = candidate_index()[f"R6-{core}-extend"]
    recipe = (runner._p_recipe({"schedule": "cosine"}, 500) if core == "P" else
              runner._e_recipe({"schedule": "cosine"}, updates=500))
    resume = {"model": {"w": torch.ones(1)}, "ema": {"w": torch.ones(1)}, "step": 500,
              "rng_state": {}, "init_sha256": sha256_file(runner._original_checkpoint(core)),
              "tail_swa": {"count": 25}}
    if core == "P":
        resume.update({"r4_recipe": recipe, "opt": {"moment": .75}})
    else:
        resume.update({"recipe": recipe, "optimizer": {"moment": .75}, "sampler_rng": torch.zeros(2)})
    path = runner.repo_root / f"{core}_winner_resume.pt"
    torch.save(resume, path)
    state = {"winners": {core: {"final_resume": str(path), "checkpoint": "selected_tail.pt"}}}
    resolved_path, resolved, total = runner._resume_execution(candidate, state)
    expected = min(candidate.recipe["max_updates"], 500 + candidate.updates) if "max_updates" in candidate.recipe else candidate.updates
    assert resolved_path == path and total == expected
    assert resolved["schedule_steps"] == 500 and resolved["tail_start_after"] == 250
    assert resolved["schedule"] == "cosine"
    state["winners"][core].pop("final_resume")
    with pytest.raises(ValueError, match="EMA-only"):
        runner._resume_execution(candidate, state)


@pytest.mark.parametrize("core", ("P", "E"))
def test_muon_modes_use_measured_rates_and_reject_recipe_drift(runner, core):
    candidate = candidate_index()["R4-P-Mu-Std" if core == "P" else "R5-E-Mu-Std"]
    recipe = runner._p_recipe({}, 600) if core == "P" else runner._e_recipe({}, updates=500)
    path = runner.repo_root / f"{core}_calibration.json"
    artifact = path.with_suffix(".pt")
    calibration = {"eta_ref": .001, "eta_global": .002, "steps": 20, "full_objective": True,
                   "matrix_parameter_names": ["body.weight"], "layer_update_rms_medians": {"body.weight": .001},
                   "init_sha256": sha256_file(runner._original_checkpoint(core)),
                   "objective_recipe_sha256": runner._calibration_signature(core, recipe)}
    torch.save(calibration, artifact)
    calibration["artifact_sha256"] = sha256_file(artifact)
    atomic_json(path, calibration)
    state = {"calibrations": {core: {"calibration_path": str(path)}}}
    std = runner._apply_muon(candidate, recipe, state)
    assert std["muon_mode"] == "matched_shape" and std["muon_relative_lr"] == .002
    rel_candidate = replace(candidate, arm_id=candidate.arm_id.replace("Std", "Rel05"), recipe={"muon_scale": .5})
    rel = runner._apply_muon(rel_candidate, recipe, state)
    assert rel["muon_mode"] == "relative_rms" and rel["muon_relative_lr"] == .0005
    if core == "E":
        from exp.v32_nodino.train_ecore_nodino import validate_r4_e_recipe
        assert validate_r4_e_recipe(std)["muon_mode"] == "matched_shape"
        assert validate_r4_e_recipe(rel)["muon_relative_lr"] == .0005
    with pytest.raises(ValueError, match="does not match"):
        runner._apply_muon(candidate, recipe | {"lr": 9e-5}, state)


def test_muon_adamw_control_stays_adamw_and_beta2_inherits_beta1(runner):
    state = {"selected_recipes": {"P": {}, "E": {"betas": [.85, .99]}},
             "stage_updates": {"p-muon": 400}}
    candidate = candidate_index()["R4-P-Mu-AdamW"]
    recipe, updates, _, _, _ = runner._prepare_execution(candidate, state,
        runner._selected_execution_recipe(candidate, state), runner.output_dir / candidate.arm_id)
    assert recipe["optimizer"] == "adamw" and updates == 400
    candidate = replace(candidate, core="E", recipe={"beta2": .995})
    assert runner._selected_execution_recipe(candidate, state)["betas"] == [.85, .995]


def test_trainer_calls_bind_real_signatures_without_starting_gpu(runner, monkeypatch):
    import exp.v34_frontier.train_common as p
    import exp.v32_nodino.train_ecore_nodino as e

    captured = {}
    def stub(core, real):
        signature = inspect.signature(real)
        def call(*args, **kwargs):
            signature.bind(*args, **kwargs)
            captured[core] = kwargs
            return {}
        return call
    monkeypatch.setattr(p, "train_pcore_v34", stub("P", p.train_pcore_v34))
    monkeypatch.setattr(e, "train_ecore_nodino", stub("E", e.train_ecore_nodino))
    monkeypatch.setattr(runner, "_finish_training", lambda *args: {})
    state = {"selected_recipes": {"P": {}, "E": {}}}
    runner.execute(candidate_index()["R4-P-O1"], state)
    runner.execute(candidate_index()["R5-E-O1"], state)
    assert captured["P"]["r4_warmstart_ckpt"] == runner.repo_root / "original_p.pt"
    assert captured["E"]["r4_warmstart_ckpt"] == runner.repo_root / "original_e.pt"
    assert captured["P"]["r4_resume_from"] is captured["E"]["r4_resume_from"] is None
    assert captured["P"]["device"] == captured["E"]["device"] == "cpu"
    assert captured["P"]["analytic_mode"] == "A0"
    assert captured["E"]["r4_recipe"]["warmup_steps"] == 50


def test_joint_pair_mapping_shares_one_inference_contract(runner, monkeypatch):
    winners = {}
    for core in ("E", "P"):
        path = runner.repo_root / f"winner_{core}.pt"
        torch.save({"ema": {}}, path)
        winners[core] = {"checkpoint": str(path)}
    state = {"winners": winners, "inference_contract": {"schedule_variant": "continuous_both"}}
    pairs = {}
    def evaluate(core, checkpoint, eval_root, tag, **kwargs):
        pairs[tag[-3:]] = (checkpoint.name, kwargs["ecore_checkpoint"].name)
        assert kwargs["full"] and kwargs["state"] is state
        return {"inference_contract": runner._inference_execution_contract(state, full=True)}
    monkeypatch.setattr(runner, "evaluate_weights", evaluate)
    results = [runner.joint_eval(candidate_index()[f"R6-joint-{pair}"], state)
               for pair in ("B00", "B10", "B01", "B11")]
    assert pairs == {"B00": ("original_p.pt", "original_e.pt"), "B10": ("original_p.pt", "winner_E.pt"),
                     "B01": ("winner_P.pt", "original_e.pt"), "B11": ("winner_P.pt", "winner_E.pt")}
    assert all(result["inference_contract"] == results[0]["inference_contract"] for result in results)


def test_quality_rejects_duplicate_tasks_and_deadline_blocks_work(runner):
    path = runner.repo_root / "eval.json"
    rows = [{"task_id": i, "is_cross": i < 600, "src_stem": str(i % 150),
             "dino_c": .7, "dino_s": .5, "lpips": .5, "top1": 1} for i in range(750)]
    result = {"levels": [{"level": "s060", "counts": [750, 600, 150], "evaluation_path": str(path)}]}
    atomic_json(path, {"n_total": 750, "n_cross": 600, "n_same": 150, "rows": rows})
    assert len(runner._read_candidate_rows(result)["s060"]) == 750
    rows[1]["task_id"] = 0
    atomic_json(path, {"n_total": 750, "n_cross": 600, "n_same": 150, "rows": rows})
    result["levels"][0].pop("evaluation_sha256")
    with pytest.raises(ValueError, match="duplicate"):
        runner._read_candidate_rows(result)
    runner.remaining = 0
    with pytest.raises(InterruptedError, match="original R4"):
        runner.execute(candidate_index()["R4-P-O1"], {})
