"""Small CPU contracts for R4 source identity and teacher diagnostics."""
from pathlib import Path

import torch

from exp.r4_recipe_tuning.continuation.runtime.assets import (
    STYLES, E_TRAIN, P_TRAIN, E_EVAL, P_EVAL, _arm_requirements, _pair_audit,
    basis_sha256, build_train_rgb_map, validate_raw_conditions,
)
from exp.r4_recipe_tuning.continuation.runtime.diagnostics import band_audit, select_pairs


def test_rgb_mapping_does_not_use_other_dataset_with_same_filename(tmp_path: Path):
    style = STYLES[0]
    directory = tmp_path / "datasets/distinct5_512/train" / style
    directory.mkdir(parents=True)
    (directory / "painting.jpg").write_bytes(b"inventory does not decode")
    rows, report = build_train_rgb_map(["d5__painting", "wikiart__painting"], torch.tensor([0, 0]), tmp_path)
    assert rows[0] and rows[1] is None
    assert report["missing_count"] == 1


def test_raw_conditions_reject_reordered_ids_changed_basis_and_float_gray_contract():
    ids, basis = ["a", "b"], torch.eye(384, 32)
    cache = {"ids": ids, "basis_sha256": basis_sha256(basis),
             "c64": torch.zeros(2, 4, 64, 64).half(), "q32": torch.zeros(2, 32, 16, 16).half(),
             "preprocessing": {"gray_cache_dtype": "float16"}}
    assert not validate_raw_conditions(cache, ids, basis)["schema_errors"]
    assert validate_raw_conditions(cache, ids[::-1], basis)["status"] == "invalid"
    assert validate_raw_conditions(cache, ids, basis + .01)["status"] == "invalid"
    cache["preprocessing"]["gray_cache_dtype"] = "float32"
    assert validate_raw_conditions(cache, ids, basis)["status"] == "invalid"


def test_pair_audit_detects_duplicate_target_even_when_source_has_five_rows():
    train = {"ids": ["a"], "sid": torch.tensor([0])}
    pairs = {"src": torch.zeros(5, dtype=torch.long), "tid": torch.tensor([0, 1, 2, 3, 3]),
             "same": torch.tensor([True, False, False, False, False]),
             "hiC": torch.zeros(5, 4, 4, 4), "hiS": torch.zeros(5, 4, 4, 4)}
    report = _pair_audit(train, pairs)
    assert not report["targets_five_per_source"]


def test_p_e_assets_and_style_haar_gate_are_independent():
    assets = {key: {"exists": True, "status": "cpu_readable"} for key in set((*P_TRAIN, *E_TRAIN, *E_EVAL, *P_EVAL))}
    arms = _arm_requirements(assets, {}, {"identity_status": "unproven"})
    s_arm = arms["R3/R5-E-F6b-S/D"]
    assert s_arm["availability"] == "present" and not s_arm["endpoint_haar_parity_required"]
    assert "e_pool" not in P_TRAIN and "pool_c" not in E_TRAIN
    assert "s10" not in arms["raw-condition-builder"]["required"]
    assert not arms["R1-A3-hard/shrunk"]["ordinary_training_affected"]


def test_balanced_unique_pairs_and_antiphase_haar_energy():
    pairs = {"tid": torch.arange(5).repeat_interleave(80), "same": torch.zeros(400, dtype=torch.bool)}
    rows = select_pairs(pairs, 300, 12)
    assert len(rows.unique()) == 300
    assert torch.equal(torch.bincount(pairs["tid"][rows]), torch.full((5,), 60))
    a = torch.randn(3, 4, 16, 16, generator=torch.Generator().manual_seed(1))
    stats = band_audit(a, -a, torch.full((3,), .5))
    for value in stats.values():
        assert max(value["mix_energy_per_channel"]) == 0
        assert abs(value["deficit_fraction_mean"] - 1) < 1e-6
        assert value["identity_max_abs_error"] < 1e-6


def test_raw_builder_uses_real_rgb_loader_old_c64_and_fp16_q32_boundary_without_s10(tmp_path, monkeypatch):
    from PIL import Image
    from exp.r4_recipe_tuning.config import RunConfig
    from exp.r4_recipe_tuning.continuation.runtime.assets import build_raw_condition_cache, cpu_load
    from exp.v18.structure import rgb_to_structure_64 as old_c64
    from exp.v28_unified.data_map import load_rgb_512_tensor
    import exp.v32_nodino.cnx_layout as cnx

    torch.set_num_threads(2)
    cfg = RunConfig()
    config_path = tmp_path / "docs/system/optimization/training/r4_config.json"
    config_path.parent.mkdir(parents=True)
    cfg.write(config_path)
    paths = cfg.assets.resolve(tmp_path)
    image_path = tmp_path / "datasets/distinct5_512/train" / STYLES[0] / "sample.png"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (512, 512), (140, 30, 90)).save(image_path)
    for key in ("ccf_pool", "cnx_stiefel"):
        paths[key].parent.mkdir(parents=True, exist_ok=True)
    torch.save({"train": {"ids": ["d5__sample"], "sid": torch.tensor([0])}}, paths["ccf_pool"])
    torch.save({"W_stiefel_cnx": torch.eye(384, 32)}, paths["cnx_stiefel"])
    weights = tmp_path / "offline.pth"
    weights.write_bytes(b"fake extractor only; no network or backbone initialization")
    monkeypatch.setattr("exp.r4_recipe_tuning.continuation.runtime.assets._offline_weight", lambda *args: weights)

    class FakeExtractor(torch.nn.Module):
        def __init__(self, device):
            super().__init__()
        def extract_gray_layout(self, rgb):
            return torch.randn(len(rgb), 384, 16, 16, generator=torch.Generator().manual_seed(5))
    monkeypatch.setattr(cnx, "ConvNeXtTinyStage3Extractor", FakeExtractor)
    real_q32 = cnx.extract_cnx_q32
    observed = []
    def checked_projection(gray, basis):
        observed.append(gray.dtype)
        return real_q32(gray, basis)
    monkeypatch.setattr(cnx, "extract_cnx_q32", checked_projection)
    output = tmp_path / "raw.pt"
    result = build_raw_condition_cache(tmp_path, output, device="cpu", batch_size=1)
    cache = cpu_load(output)
    assert not paths["s10"].exists() and not result["s10_used"]
    assert observed == [torch.float16]
    assert torch.equal(cache["c64"], old_c64(load_rgb_512_tensor([image_path])).half())
    assert cache["ids"] == ["d5__sample"]
