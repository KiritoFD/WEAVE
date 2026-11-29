"""F1 repair contracts on synthetic original files; no downloaded weights/GPU."""
import copy
import json
from types import SimpleNamespace

import pytest
import torch

from exp.paper_evidence import lpips_repair as repair


@pytest.fixture
def original_f1(tmp_path):
    records, tasks, rows = [], [], []
    for source in range(150):
        artist = f"artist-{source % 38}"
        record = dict(path=f"I:\\data\\source_{source}.jpg", artist=artist,
                      art_slug=artist, style="Symbolism")
        records.append(record)
        stem = f"art_ho_{source:03d}__{artist}__source_{source}"
        for target, style in enumerate(repair.STYLES):
            task_id = f"f1_{source * 5 + target:04d}"
            tasks.append(dict(task_id=task_id, source_pos=source, source_stem=stem,
                              source_artist=artist, source_style="Symbolism", source_style_id=5,
                              target_style_id=target, target_style=style))
            rows.append(dict(task_id=task_id, src_stem=stem, src_artist=artist,
                             src_style="Symbolism", src_style_id=5, tgt_style_id=target,
                             tgt_style=style, is_cross=True, pred_class=target,
                             style_scores_5=[0.] * 5, clip_scores_5=[0.] * 5,
                             csd_scores_5=[0.] * 5, dino_c=.7, dino_s=.5,
                             lpips=900., target_top1=1, target_margin=.1, dT=.2))
    audit = {**repair.COUNTS, "unique_source_movements": ["Symbolism"],
             **{key: 0 for key in ("overlap_train4400_artists", "overlap_v36_seen_artists",
                                    "overlap_test750_artists", "overlap_refs_artists", "overlap_pids")}}
    # Expanded tensors keep fixture files tiny while preserving the full pixel contract.
    pixel = torch.zeros((1, 3, 512, 512), dtype=torch.uint8)
    spec = dict(audit=audit, selected_records=records, tasks=tasks,
                src_u8=pixel.expand(150, -1, -1, -1))
    spec_path = tmp_path / repair.SPEC_NAME
    torch.save(spec, spec_path)
    arm = "F1_synthetic"
    raw = tmp_path / "raw" / arm
    measured = tmp_path / "measured" / arm
    raw.mkdir(parents=True)
    measured.mkdir(parents=True)
    ids = [task["task_id"] for task in tasks]
    torch.save(dict(ids=ids, rgb_u8=pixel.expand(750, -1, -1, -1)), raw / "batch_00000.pt")
    meta = dict(kind="f1_artist_holdout", arm=arm, n_tasks=750, decoder="S10",
                batches=[dict(offset=0, file="batch_00000.pt", ids=ids)])
    repair.write(raw / "meta.json", meta)
    evaluation = dict(n_total=750, n_cross=750, n_same=0, rows=list(reversed(rows)),
                      original_extra={"must": "survive"})
    repair.write(measured / "eval.json", evaluation)
    return tmp_path, arm, spec_path, spec, meta, evaluation


def test_complete_cpu_preflight_has_no_lpips_or_cuda_initialization(original_f1, monkeypatch, capsys):
    import sys
    base, arm, _, _, _, _ = original_f1

    def forbidden(*args, **kwargs):
        raise AssertionError("Dry-run must not initialize LPIPS or CUDA")

    monkeypatch.setitem(sys.modules, "lpips", SimpleNamespace(LPIPS=forbidden))
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    assert repair.main(["--base", str(base), "--arm", arm, "--dry-run"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["arms"][arm]["n_tasks"] == 750
    assert report["arms"][arm]["n_artists"] == 38
    assert not (base / "measured" / arm / repair.OUTPUT_NAME).exists()


def test_frozen_selection_and_raw_task_set_are_strict(original_f1):
    base, arm, spec_path, spec, meta, _ = original_f1
    duplicate = copy.deepcopy(spec)
    duplicate["tasks"][-1] = duplicate["tasks"][0]
    torch.save(duplicate, spec_path)
    with pytest.raises(ValueError, match="Duplicate/invalid"):
        repair.validate_spec(spec_path)
    torch.save(spec, spec_path)
    frozen = repair.validate_spec(spec_path)
    meta["batches"][0]["ids"][-1] = meta["batches"][0]["ids"][0]
    repair.write(base / "raw" / arm / "meta.json", meta)
    with pytest.raises(ValueError, match="duplicate raw task"):
        repair.preflight_arm(frozen, base, arm)


def test_lpips_replacement_preserves_original_order_and_every_other_field(original_f1):
    _, _, _, spec, _, original = original_f1
    before = copy.deepcopy(original)
    values = {row["task_id"]: .123 for row in original["rows"]}
    updated = repair.replace_lpips(original, values)
    assert original == before
    assert updated["original_extra"] == original["original_extra"]
    for old, new in zip(original["rows"], updated["rows"]):
        assert new["lpips"] == .123
        assert {k: v for k, v in new.items() if k != "lpips"} == {k: v for k, v in old.items() if k != "lpips"}
    tasks = {task["task_id"]: task for task in spec["tasks"]}
    repair._validate_eval(updated, tasks, "synthetic repaired eval")
    with_legacy_summary = {**updated, "summary": {"cross750": {"lpips": 900.}}}
    with pytest.raises(ValueError, match="legacy LPIPS summary fields outside rows"):
        repair._validate_eval(with_legacy_summary, tasks, "legacy eval")
    values.pop(next(iter(values)))
    with pytest.raises(ValueError, match="exact eval ID set"):
        repair.replace_lpips(original, values)


def test_changed_original_inputs_block_result_commit(original_f1):
    base, arm, spec_path, _, meta, _ = original_f1
    frozen = repair.validate_spec(spec_path)
    inputs = repair.preflight_arm(frozen, base, arm)
    repair._verify_unchanged(inputs.manifest)
    meta["after_preflight"] = "changed"
    repair.write(base / "raw" / arm / "meta.json", meta)
    with pytest.raises(ValueError, match="Input changed during LPIPS repair"):
        repair._verify_unchanged(inputs.manifest)
    assert not inputs.eval_path.with_name(repair.OUTPUT_NAME).exists()


def test_lpips_rejects_rgb255_floats_before_model_call():
    def forbidden(*args):
        raise AssertionError("Invalid ranges must fail before the model call")

    with pytest.raises(ValueError, match=r"outside \[0,1\]"):
        repair._lpips_values(forbidden, torch.full((1, 3, 2, 2), 128.),
                             torch.zeros((1, 3, 2, 2)), "cpu")


def test_missing_spec_does_not_create_substitute_assets(tmp_path, capsys):
    assert repair.main(["--base", str(tmp_path), "--dry-run"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert "no resampling is allowed" in report["errors"]["preflight_or_model"]
    assert not list(tmp_path.iterdir())
