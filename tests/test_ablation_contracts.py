"""CPU contracts for the planned checkpoint ablation matrices."""
import pytest
import torch

from src.eval.ablation.interventions import analytic_draft, build_k_banks, choose_prototype, mean_prototype
from src.eval.ablation.matrix import build_matrix
from src.eval.ablation.analysis import factorial_bootstrap
from src.eval.ablation.runner import (contract_hash, matched_content_bootstrap,
                                      phase_arms, prepare_output_contract, smoke_arms)
from src.eval.ablation.output import AblationPNGWriter
from src.utils.runtime import read_json, save_json
from src.utils.raw_io import PNGWriter


def test_phase_a_matrix_is_unique_and_covers_the_explicit_families():
    arms = build_matrix()
    assert len({arm.name for arm in arms}) == len(arms)
    assert {arm.family for arm in arms} == {"baseline", "A1", "A2", "A3", "A4", "A5"}
    assert {arm.knob for arm in arms if arm.family in {"A2", "A4"}} == {.60, .85, 1., 1.25, 1.5}
    assert {arm.target for arm in arms if arm.family == "A5"} == {"wrong_p", "wrong_draft"}


def test_phase_a_anchors_and_source_full_a3_are_explicit():
    families = set("A1 A2 A3 A4 A5".split())
    arms = phase_arms(families)
    by_name = {arm["name"]: arm for arm in arms}
    assert by_name["a1_source_a0_s100"]["anchor"] == "a1_source_a0_s100"
    assert by_name["a1_e_a0_s100"]["anchor"] == "a1_e_a0_s100"
    assert by_name["a1_source_a3_s100"]["anchor"] == "a1_source_a0_s100"
    assert by_name["a1_e_a3_s100"]["anchor"] == "a1_e_a0_s100"
    assert by_name["a1_e_only_a0_l090"]["anchor"] == "a1_e_only_a0_l090"
    assert by_name["a1_e_only_a3_l090"]["anchor"] == "a1_e_only_a0_l090"
    assert by_name["a2_k1_s100"]["anchor"] == "a2_k8_s100"
    assert by_name["a2_random_s100"]["anchor"] == "base_p_s100"
    assert len([arm for arm in arms if arm["family"] == "A5"]) == 12
    assert contract_hash({"x": 1}) == contract_hash({"x": 1})


def test_smoke_matrix_contains_each_family_and_every_baseline_anchor():
    arms = smoke_arms(set("A1 A2 A3 A4 A5".split()))
    names = {arm["name"] for arm in arms}
    assert all(arm["anchor"] in names for arm in arms if arm.get("anchor"))
    assert {arm["family"] for arm in arms} == {"baseline", "A1", "A2", "A3", "A4", "A5"}
    assert len([arm for arm in arms if arm["family"] != "baseline"]) > 5


def test_output_contract_refuses_nonempty_unowned_directory_and_digest_drift(tmp_path):
    orphan = tmp_path / "orphan"
    orphan.mkdir()
    (orphan / "untracked.txt").write_text("preserve", encoding="utf-8")
    with pytest.raises(FileExistsError):
        prepare_output_contract(orphan, {"seed": 1})
    owned = tmp_path / "owned"
    manifest, data = prepare_output_contract(owned, {"seed": 1})
    assert data["contract_sha256"] == contract_hash({"seed": 1})
    assert manifest.is_file()
    save_json(owned / "A1_summary.json", {"arms": {}})
    resumed_manifest, resumed = prepare_output_contract(owned, {"seed": 1})
    assert resumed_manifest == manifest and resumed == data
    with pytest.raises(ValueError):
        prepare_output_contract(owned, {"seed": 2})


def test_full_luma_removes_high_frequency_luma_while_a3_keeps_it():
    torch.manual_seed(31)
    p_y = torch.diag(torch.tensor([1., 0., 0., 0.]))
    priors = {
        "P_Y": p_y,
        "P_C": torch.eye(4) - p_y,
        "u_y": torch.tensor([1., 0., 0., 0.]),
        "mu_low_1d": torch.zeros(5, 1, 1, 1),
        "std_low_1d": torch.ones(5, 1, 1, 1),
        "mu_c": torch.zeros(5, 4, 1, 1),
        "std_c": torch.ones(5, 4, 1, 1),
    }
    z = torch.randn(2, 4, 64, 64)
    tid = torch.tensor([0, 1])
    a3 = analytic_draft(z, tid, priors, "A3")
    full_luma = analytic_draft(z, tid, priors, "full_luma")
    assert torch.allclose(a3[:, 1:], full_luma[:, 1:])
    assert not torch.allclose(a3[:, :1], full_luma[:, :1])


def test_prototype_route_and_component_masks_change_only_the_declared_channels():
    g16 = torch.randn(2, 384, 16, 16)
    bank = {"sub_scene": torch.randn(5, 8, 6144), "sub_raw417": torch.randn(5, 8, 417)}
    tid, random = torch.tensor([1, 3]), torch.tensor([4, 2])
    routed, matched_k = choose_prototype(g16, tid, bank, random, "matched", "none")
    scrambled, random_k = choose_prototype(g16, tid, bank, random, "random", "no_haar")
    assert routed.shape == (2, 417) and matched_k.shape == random_k.shape == (2,)
    assert torch.equal(random_k, random)
    assert torch.equal(scrambled[:, 27:33], torch.zeros(2, 6))
    assert not torch.equal(routed, scrambled)


def test_k_bank_sweep_is_deterministic_and_preserves_each_declared_k():
    torch.manual_seed(113)
    norm = torch.randn(40, 417, dtype=torch.float16)
    scene = torch.randn(40, 384, 16, 16, dtype=torch.float16)
    cores = [torch.arange(style * 8, (style + 1) * 8) for style in range(5)]
    first = build_k_banks(norm, scene, cores, (1, 2, 4, 8, 16), seed=77, iters=3)
    second = build_k_banks(norm, scene, cores, (1, 2, 4, 8, 16), seed=77, iters=3)
    assert set(first) == {1, 2, 4, 8, 16}
    for k in first:
        assert first[k]["sub_raw417"].shape == (5, k, 417)
        assert first[k]["sub_scene"].shape == (5, k, 6144)
        assert torch.equal(first[k]["sub_raw417"], second[k]["sub_raw417"])


def test_k1_mean_bank_mask_applies_to_the_selected_style_descriptor():
    g = torch.empty(1, 384, 16, 16)
    tid = torch.tensor([2])
    bank = {"sub_raw417": torch.ones(5, 1, 417), "sub_scene": torch.ones(5, 1, 6144)}
    assert torch.equal(mean_prototype(g, tid, bank, "no_haar")[:, 27:33], torch.zeros(1, 6))
    assert torch.equal(mean_prototype(g, tid, bank, "no_cnx")[:, 33:], torch.zeros(1, 384))


def test_interrupted_png_arm_resumes_task_prefix_only_with_matching_arm_contract(tmp_path):
    tasks = [{"task_id": f"task_{index}"} for index in range(3)]
    png_root = tmp_path / "png"
    png_root.mkdir()
    arms = tmp_path / "arms"
    arms.mkdir()
    save_json(arms / "arm.json", {"contract_sha256": "contract"})
    legacy = PNGWriter("arm", png_root, expected_tasks=0)
    legacy.append(["task_0"], torch.full((1, 3, 8, 8), .25))
    legacy.finish(experiment_contract_sha256="contract")
    arm = png_root / "arm"
    (arm / "meta.json").unlink()
    # Recover an orphan prefix only when its arm contract matches.
    writer = AblationPNGWriter("arm", png_root, tasks, kind="ablation_A1",
                               contract_sha256="contract", metadata={}, resume_unmanifested=True,
                               resume_generated=True)
    assert writer.n == 0 and writer.incomplete_without_meta
    writer.append(["task_0"], torch.full((1, 3, 8, 8), .25))
    resumed = AblationPNGWriter("arm", png_root, tasks, kind="ablation_A1",
                                contract_sha256="contract", metadata={}, resume_generated=True)
    assert resumed.n == 1 and not resumed.incomplete_without_meta
    resumed.append(["task_1", "task_2"], torch.full((2, 3, 8, 8), .5))
    assert resumed.n == 3 and not resumed.incomplete_without_meta
    assert resumed.finish() == arm
    meta = read_json(arm / "meta.json")
    assert meta["complete"] and meta["n_written"] == 3
    assert len(meta["batches"]) == 2


def test_unmanifested_pngs_without_matching_contract_are_rejected(tmp_path):
    tasks = [{"task_id": "task_0"}, {"task_id": "task_1"}]
    png_root = tmp_path / "png"
    png_root.mkdir()
    legacy = PNGWriter("arm", png_root, expected_tasks=0)
    legacy.append(["task_0"], torch.zeros(1, 3, 8, 8))
    legacy.append(["task_1"], torch.ones(1, 3, 8, 8))
    legacy.finish()
    (png_root / "arm" / "meta.json").unlink()
    with pytest.raises(FileExistsError, match="unowned"):
        AblationPNGWriter("arm", png_root, tasks, kind="ablation_A1",
                          contract_sha256="contract", metadata={})


def test_a4_matched_content_bootstrap_resamples_source_clusters(tmp_path):
    grid = (.60, .85, 1., 1.25, 1.50)
    arms = []
    for family, names in (("baseline", [f"base_p_s{round(x * 100):03d}" for x in grid]),
                          ("A4", [f"a4_no_q32_s{round(x * 100):03d}" for x in grid])):
        for name, level in zip(names, grid):
            arms.append({"name": name, "family": family, "knob": level})
            content_shift = 0.0 if family == "baseline" else -.08
            rows = []
            for index in range(750):
                source = index // 5
                cross = index % 5 < 4
                rows.append({
                    "task_id": f"task_{index:03d}", "src_stem": f"source_{source:03d}",
                    "is_cross": cross, "dino_c": .75 - .36 * (level - .60) + content_shift,
                    "dino_s": .4 + .1 * level + .01 * (family == "A4"),
                    "target_top1": int(cross and (index % 2 == 0)) + .02 * (family == "A4"),
                    "lpips": .6 - .1 * level + .01 * (family == "A4"),
                })
            save_json(tmp_path / "measured" / name / "eval.json", {"rows": rows})
    result = matched_content_bootstrap(tmp_path, arms, n_boot=100)
    at_c61 = result["targets"]["C=0.61"]["arms"]["a4_no_q32"]
    assert at_c61["status"] == "ok"
    assert at_c61["valid_bootstraps"] == 100
    assert abs(at_c61["estimate"]["target_top1"] - 2.) < 1e-6
    assert at_c61["ci95"]["target_top1"] == [2.0, 2.0]


def test_a5_factorial_bootstrap_reports_cross_and_same_source_effects(tmp_path):
    effects = {"a5_correct": (0., 0.), "a5_wrong_p": (-.10, -.20),
               "a5_wrong_draft": (-.05, -.10), "a5_wrong_both": (-.15, -.30)}
    for name, (cross_effect, same_effect) in effects.items():
        rows = []
        for index in range(750):
            cross = index % 5 < 4
            rows.append({"task_id": f"task_{index:03d}", "src_stem": f"source_{index // 5:03d}",
                         "is_cross": cross, "target_top1": .2 + (cross_effect if cross else same_effect),
                         "dino_c": .5, "dino_s": .5, "lpips": .5, "target_margin": .1})
        save_json(tmp_path / "measured" / f"{name}_s100" / "eval.json", {"rows": rows})
    result = factorial_bootstrap(tmp_path, 1.0, n_boot=100, seed=41)
    assert abs(result["scopes"]["cross600"]["target_top1"]["wrong_p"]["delta"] + 10.0) < 1e-10
    assert abs(result["scopes"]["cross600"]["target_top1"]["wrong_draft"]["delta"] + 5.0) < 1e-10
    assert abs(result["scopes"]["cross600"]["target_top1"]["interaction"]["delta"]) < 1e-10
    assert abs(result["scopes"]["same150"]["target_top1"]["wrong_p"]["delta"] + 20.0) < 1e-10
