"""R4.1 staged candidate register, with the proposal IDs and matched budgets.

Rows are candidate definitions, never evidence of execution. Conditional rows
need a recorded diagnostic, while unfinished engineering is reported separately.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from typing import Any

@dataclass(frozen=True)
class Candidate:
    arm_id: str
    stage: str
    core: str
    objective: str
    updates: int
    recipe: dict[str, Any] = field(default_factory=dict)
    existing_arm: str | None = None
    priority: str = "core"
    condition: str | None = None
    gate: str = "full750"
    def to_dict(self):
        return asdict(self)

def _c(arm_id, stage, core, objective, updates, recipe=None, *, existing=None,
       priority="core", condition=None, gate="full750"):
    return Candidate(arm_id, stage, core, objective, updates, recipe or {}, existing,
                     priority, condition, gate)

STAGE_BUDGETS = {"p-objectives": 60*60, "e-objectives": 90*60,
                 "p-optimization": 3*3600, "e-optimization": 3*3600,
                 "final": 3*3600}
STAGES = ("p-objectives", "e-objectives", "p-lr", "p-burn-beta", "p-schedule",
          "p-groups", "p-muon", "p-time", "p-average", "e-lr", "e-burn-beta",
          "e-schedule", "e-groups", "e-muon", "e-average", "p-extend", "e-extend",
          "joint-eval", "teacher-probe", "teacher-full")

def budget_group(stage):
    if stage in {"p-objectives", "e-objectives"}: return stage
    if stage in {"p-extend", "e-extend", "joint-eval", "teacher-probe", "teacher-full"}: return "final"
    return "p-optimization" if stage.startswith("p-") else "e-optimization"

MATRIX = (
    *(_c(f"R2-P-F{i}", "p-objectives", "P", f"existing_p_objective_{i}", 600,
         existing=f"R2-P-F{i}", priority="reuse") for i in range(5)),
    _c("R2-P-J0", "p-objectives", "P", "same500_jacobian_control", 500,
       {"y_full": True, "swd_policy": "stratified6", "jacobian_power": 0.0}),
    _c("R2-P-J1", "p-objectives", "P", "same500_jacobian_half", 500,
       {"y_full": True, "swd_policy": "stratified6", "jacobian_power": .5}, existing="R2-P-J1", priority="reuse"),
    _c("R2-P-J2", "p-objectives", "P", "same500_jacobian_full", 500,
       {"y_full": True, "swd_policy": "stratified6", "jacobian_power": 1.0},
       priority="core"),
    _c("R2-P-F5", "p-objectives", "P", "real_pool_y16", 600,
       {"y_full": True, "swd_policy": "stratified6", "pool_mode": "real"},
       priority="conditional", condition="pool_y_conflict"),
    _c("R2-P-F6", "p-objectives", "P", "synthetic_pool_q32", 600,
       priority="conditional", condition="synthetic_q_parity", gate="implementation_required"),
    _c("R2-P-F7", "p-objectives", "P", "coarse_noise_linear", 600,
       priority="conditional", condition="coarse_noise_supported", gate="implementation_required"),
    _c("R3-E-F0", "e-objectives", "E", "legacy_no_gan", 500, existing="R3-E-F0", priority="reuse"),
    _c("R3-E-Cap", "e-objectives", "E", "pixel_cap035", 500, {"pixel_cap_ratio": .35}, existing="R3-E-Cap", priority="reuse"),
    _c("R3-E-StyleRamp", "e-objectives", "E", "style_ramp", 500, {"mid_loss_type": "style_ramp"}, existing="R3-E-StyleRamp", priority="reuse"),
    _c("R3-E-F6b-S", "e-objectives", "E", "sampled_style_original_haar", 500,
       {"style_target": "endpoint_sampled", "haar_target": "original"}, gate="endpoint_feature_parity"),
    _c("R3-E-F6b-D", "e-objectives", "E", "deterministic_style_original_haar", 500,
       {"style_target": "endpoint_barycenter", "haar_target": "original"}, gate="endpoint_feature_parity"),
    _c("R3-E-F6b-H", "e-objectives", "E", "haar_barycenter", 500,
       {"style_target": "interpolated", "haar_target": "barycenter"}, priority="conditional", condition="haar_deficit"),
    _c("R3-E-F6b-SH", "e-objectives", "E", "style_and_haar_barycenter", 500,
       {"style_target": "endpoint_sampled", "haar_target": "barycenter"}, priority="conditional", condition="s_h_positive"),
    _c("R3-E-F6b-R", "e-objectives", "E", "independent_huber_relax", 500, {"mid_loss_type": "huber_relax"}),
    _c("R3-E-Pair50", "e-objectives", "E", "teacher_pair_ablation_50pct", 500,
       {"teacher_pair_fraction": .5, "teacher_pair_seed": 20261130}),
    _c("R3-E-Pair25", "e-objectives", "E", "teacher_pair_ablation_25pct", 500,
       {"teacher_pair_fraction": .25, "teacher_pair_seed": 20261130}),
    _c("R3-E-Pair10", "e-objectives", "E", "teacher_pair_ablation_10pct", 500,
       {"teacher_pair_fraction": .1, "teacher_pair_seed": 20261130}),
    _c("R3-E-F1", "e-objectives", "E", "raw50_same_teacher", 500, {"input_domain": "raw50"}, priority="conditional", condition="raw_domain_gap"),
    _c("R3-E-F2", "e-objectives", "E", "raw100_same_teacher", 500, {"input_domain": "raw100"}, priority="conditional", condition="raw50_positive"),
    _c("R3-E-F4", "e-objectives", "E", "pixel8", 500, {"pixel_micro": 8}, priority="conditional", condition="pixel_count_supported"),
    _c("R3-E-F7", "e-objectives", "E", "lcn_relax", 500, {"mid_loss_type": "lcn_relax"}, priority="conditional", condition="lcn_conflict"),

    _c("R4-P-O0", "p-lr", "P", "lr15e6_control", 600, {"lr": 1.5e-5, "betas": [.9,.99]}),
    _c("R4-P-O1", "p-lr", "P", "lr5e6", 600, {"lr": 5e-6, "betas": [.9,.99]}),
    _c("R4-P-O2", "p-lr", "P", "lr3e5", 600, {"lr": 3e-5, "betas": [.9,.99]}),
    _c("R4-P-O3", "p-lr", "P", "lr6e5", 600, {"lr": 6e-5, "betas": [.9,.99]}, priority="conditional", condition="p_under_moves"),
    _c("R4-P-Burn25", "p-burn-beta", "P", "selected_lr_matched_control", 600, {"burn_steps": 25, "betas": [.9,.99]}),
    _c("R4-P-Burn0", "p-burn-beta", "P", "same_recipe_burn0", 600, {"burn_steps": 0, "betas": [.9,.99]}),
    _c("R4-P-O4", "p-burn-beta", "P", "beta085_099", 600, {"betas": [.85,.99]}),
    _c("R4-P-O5", "p-burn-beta", "P", "beta095_099", 600, {"betas": [.95,.99]}, priority="conditional", condition="p_momentum_supported"),
    _c("R4-P-O6", "p-burn-beta", "P", "beta090_0995", 600, {"betas": [.9,.995]}),
    _c("R4-P-Cosine", "p-schedule", "P", "dose_matched_cosine", 600, {"schedule": "cosine", "schedule_end_ratio": .1}),
    _c("R4-P-G0", "p-groups", "P", "uniform_group_control", 600, {"parameter_groups": None}),
    _c("R4-P-G1", "p-groups", "P", "body_first", 600, {"parameter_groups": {"body":1.5,"condition":.5,"io_norm":.5}}),
    _c("R4-P-G2", "p-groups", "P", "body_first_stronger", 600, {"parameter_groups": {"body":2.,"condition":.5,"io_norm":.5}}, priority="conditional", condition="p_group_under_moves"),
    _c("R4-P-G3", "p-groups", "P", "condition_first", 600, {"parameter_groups": {"body":1.,"condition":2.,"io_norm":.5}}, priority="conditional", condition="p_condition_weak"),
    _c("R4-P-Mu-Cal", "p-muon", "P", "full_objective_shadow20", 20, {"burn_steps":25,"parameter_groups":None}, gate="calibration"),
    _c("R4-P-Mu-AdamW", "p-muon", "P", "same400_adamw_control", 400, {"optimizer":"adamw", "parameter_groups":None}),
    _c("R4-P-Mu-Rel1", "p-muon", "P", "relative_rms_muon", 400, {"optimizer":"muon_adamw", "muon_scale":1.,"muon_mode":"relative_rms", "parameter_groups":None}),
    _c("R4-P-Mu-Std", "p-muon", "P", "matched_global_muon", 400, {"optimizer":"muon_adamw", "muon_scale":1.,"muon_mode":"matched_shape", "parameter_groups":None}),
    _c("R4-P-Mu-Rel05", "p-muon", "P", "muon_half", 400, {"optimizer":"muon_adamw","muon_scale":.5}, priority="conditional", condition="p_muon_over_moves"),
    _c("R4-P-T1", "p-time", "P", "biased_time_high80", 400,
       {"time_sampling_mode":"high80", "time_high_fraction":.8}),
    _c("R4-P-T2", "p-time", "P", "biased_time_tail20", 400,
       {"time_sampling_mode":"high_tail20"}),
    _c("R4-P-T3", "p-time", "P", "swd_every_fourth", 400,
       {"swd_period":4, "swd_sample_micro":8}),
    _c("R4-P-T4", "p-time", "P", "swd_each_step_half_batch", 400,
       {"swd_period":1, "swd_sample_micro":3}),
    _c("R4-P-T5", "p-time", "P", "swd_tau_floor65", 400,
       {"swd_min_tau":.65}),
    _c("R4-P-T6", "p-time", "P", "aux_gradient_cap035", 400,
       {"pixel_cap_ratio":.35}),
    _c("R4-P-Weights", "p-average", "P", "top_two_online_ema_swa", 0, gate="weight_evaluation"),

    _c("R5-E-O0", "e-lr", "E", "lr3e5_control", 500, {"lr":3e-5,"betas":[.5,.99]}),
    _c("R5-E-O1", "e-lr", "E", "lr1e5", 500, {"lr":1e-5,"betas":[.5,.99]}),
    _c("R5-E-O2", "e-lr", "E", "lr6e5", 500, {"lr":6e-5,"betas":[.5,.99]}),
    _c("R5-E-LR-upper", "e-lr", "E", "conditional_lr1e4", 300, {"lr":1e-4,"betas":[.5,.99]}, priority="conditional", condition="e_under_moves"),
    _c("R5-E-Burn25", "e-burn-beta", "E", "same_recipe_burn25_control", 500, {"burn_steps":25,"betas":[.5,.99]}),
    _c("R5-E-Burn0", "e-burn-beta", "E", "same_recipe_burn0", 500, {"burn_steps":0,"betas":[.5,.99]}),
    _c("R5-E-O3", "e-burn-beta", "E", "beta085_099", 500, {"betas":[.85,.99]}),
    _c("R5-E-O4", "e-burn-beta", "E", "beta090_099", 500, {"betas":[.9,.99]}, priority="conditional", condition="e_momentum_supported"),
    _c("R5-E-O5", "e-burn-beta", "E", "winner_beta1_0995", 500, {"beta2":.995}, priority="conditional", condition="e_beta2_supported"),
    _c("R5-E-Cosine", "e-schedule", "E", "dose_matched_cosine", 500, {"schedule":"cosine", "schedule_end_ratio":.1}),
    _c("R5-E-G0", "e-groups", "E", "uniform_control", 500, {"parameter_groups":None}),
    _c("R5-E-G1", "e-groups", "E", "body_first", 500, {"parameter_groups":{"body":1.5,"condition":.5,"io_norm":.5}}),
    _c("R5-E-G3", "e-groups", "E", "condition_first", 500, {"parameter_groups":{"body":1.,"condition":2.,"io_norm":.5}}, priority="conditional", condition="e_condition_weak"),
    _c("R5-E-Mu-Cal", "e-muon", "E", "full_objective_shadow20", 20, {"burn_steps":25,"parameter_groups":None}, gate="calibration"),
    _c("R5-E-Mu-AdamW", "e-muon", "E", "same400_adamw_control", 400, {"optimizer":"adamw", "parameter_groups":None}),
    _c("R5-E-Mu-Rel1", "e-muon", "E", "relative_rms_muon", 400, {"optimizer":"muon_adamw","muon_scale":1.,"muon_mode":"relative_rms", "parameter_groups":None}),
    _c("R5-E-Mu-Std", "e-muon", "E", "matched_global_muon", 400, {"optimizer":"muon_adamw","muon_scale":1.,"muon_mode":"matched_shape", "parameter_groups":None}),
    _c("R5-E-Weights", "e-average", "E", "top_two_online_ema_swa", 0, gate="weight_evaluation"),
    _c("R6-P-extend", "p-extend", "P", "exact_winner_resume_to1200", 1200, gate="extension"),
    _c("R6-E-extend", "e-extend", "E", "exact_winner_resume_to1000", 1000, gate="extension"),
    *(_c(f"R6-joint-{cell}", "joint-eval", "system", cell, 0, gate="joint") for cell in ("B00","B10","B01","B11")),
    _c("R6-teacher-probe", "teacher-probe", "E/P", "train300_ceiling_probe", 0, {"pairs_per_target":60}, priority="conditional", condition="teacher_asset_identity", gate="implementation_required"),
    _c("R6-teacher-full", "teacher-full", "E", "new7500_teacher_control", 500, priority="conditional", condition="teacher_ceiling_positive", gate="implementation_required"),
)

def candidate_index():
    index = {row.arm_id: row for row in MATRIX}
    if len(index) != len(MATRIX): raise ValueError("duplicate candidate IDs")
    return index

def partition_by_stage():
    return {stage:tuple(c for c in MATRIX if c.stage == stage) for stage in STAGES}
