"""Export completed SWD ablation evaluations without generating images or running referees."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluation(root, arm, measured, raw):
    source = root / measured / arm / "eval.json"
    saved = read_json(source)
    rows = saved["rows"]
    assert (saved["n_total"], saved["n_cross"], saved["n_same"]) == (750, 600, 150)
    assert len(rows) == len({row["task_id"] for row in rows}) == 750
    summary_path = source.with_name("summary_arm.json")
    if not summary_path.exists():
        summary_path = source.with_name("summary_v34.json")
    summary = read_json(summary_path)
    meta = read_json(root / raw / arm / "meta.json")
    cross = summary["cross600"]
    same = summary["same150"]
    point = {
        "arm": arm, "knob": arm.rsplit("_", 1)[-1],
        "dc": cross["dino_c"], "ds": cross["dino_s"],
        "t1": 100 * cross["csd_top1"], "lpips": cross["lpips"],
        "clip_s": cross["clip_s"], "margin": cross["csd_margin"],
        "same": 100 * same["csd_top1"], "same_dc": same["dino_c"],
        "per_target": summary["per_target_cross120"],
        "counts": [750, 600, 150], "source": str(source.relative_to(root)),
        "source_sha256": sha256(source), "meta": {key: meta.get(key) for key in (
            "n_tasks", "decoder", "wrong_draft", "wrong_pcore", "startpoint_mode",
            "q_mode", "schedule", "alpha_y", "alpha_c", "steps")},
    }
    return point, rows


def paired_difference(no_rows, on_rows, seed=20261201):
    on_map = {row["task_id"]: row for row in on_rows if row["is_cross"]}
    pairs = [(row, on_map[row["task_id"]]) for row in no_rows if row["is_cross"]]
    sources = sorted({row["src_stem"] for row, _ in pairs})
    assert len(pairs) == 600 and len(sources) == 150
    groups = {source: [] for source in sources}
    for no_row, on_row in pairs:
        assert no_row["src_style_id"] == on_row["src_style_id"]
        assert no_row["tgt_style_id"] == on_row["tgt_style_id"]
        groups[no_row["src_stem"]].append([
            no_row["dino_c"] - on_row["dino_c"],
            no_row["dino_s"] - on_row["dino_s"],
            100 * (no_row["target_top1"] - on_row["target_top1"]),
            no_row["lpips"] - on_row["lpips"],
        ])
    assert {len(group) for group in groups.values()} == {4}
    differences = np.asarray([groups[source] for source in sources]).mean(axis=1)
    generator = np.random.default_rng(seed)
    samples = differences[generator.integers(0, 150, (5000, 150))].mean(axis=1)
    bounds = np.quantile(samples, [.025, .975], axis=0)
    return {key: {"mean": float(differences[:, index].mean()),
                  "ci95": bounds[:, index].tolist()}
            for index, key in enumerate(("dc", "ds", "t1_pp", "lpips"))}


def main():
    root = Path(sys.argv[1]).resolve()
    destination = Path(sys.argv[2])
    no_measured = "runs/training/v35_p_swd_off/p/measured"
    no_raw = "runs/training/v35_p_swd_off/p/raw"
    base_measured = "runs/v35_final/measured"
    base_raw = "runs/v35_final/raw"
    knobs = ("s060", "s085", "s100", "s125", "s150")
    no_swd, on_swd, comparisons = [], [], []
    for knob in knobs:
        no_point, no_rows = evaluation(root, "v35_p_swd_off_" + knob, no_measured, no_raw)
        on_point, on_rows = evaluation(root, "P8_CLEAVE_Final_" + knob, base_measured, base_raw)
        assert no_point["meta"] == on_point["meta"], knob
        no_swd.append(no_point)
        on_swd.append(on_point)
        comparisons.append({"knob": knob, "meta_equal": True,
                            "differences_no_minus_on": paired_difference(no_rows, on_rows)})
    report = read_json(root / "runs/v35_final/p9_paper_audit_report.json")
    handoff = report["p9a_high_content_and_handoff"]
    baseline_all = []
    for knob, metrics in handoff["pcore_full_levels"].items():
        if "wrong" in knob or knob == "tau0":
            continue
        point, _ = evaluation(root, metrics["arm"], base_measured, base_raw)
        point["knob"] = knob
        baseline_all.append(point)
    ecore = []
    for knob, metrics in handoff["ecore_a0_sweep"].items():
        if knob == "l000" or "wrong" in knob:
            continue
        point, _ = evaluation(root, metrics["arm"], base_measured, base_raw)
        point["knob"] = knob
        ecore.append(point)
    wrong, _ = evaluation(root, "v35_p_swd_off_s085_wrong", no_measured, no_raw)
    import torch
    costs = {}
    checkpoint_paths = {
        "no_swd": "runs/training/v35_p_swd_off/p/v35_p_swd_off/v35_p_swd_off_final.pt",
        "swd_on_historical_c2": "runs/v34_frontier/stage_c/C2_44m_q32/C2_44m_q32_final.pt",
        "swd_on_historical_p4": "runs/v35_final/p4/P4_R0_stiefel_seed2/P4_R0_stiefel_seed2_final.pt",
    }
    for label, relative in checkpoint_paths.items():
        checkpoint = torch.load(root / relative, map_location="cpu", weights_only=False, mmap=True)
        costs[label] = {key: checkpoint.get(key) for key in ("step", "train_min", "peak_vram_gb", "cfg")}
        costs[label]["micro"] = 32 if label == "swd_on_historical_c2" else 64
        costs[label]["source"] = relative
        del checkpoint
    output = {
        "schema": "cleave_swd_ablation_v1", "dataset": "test750_cross600",
        "evaluated_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "protocol": "S10; frozen P8 schedule; paired 150 sources x 4 cross targets",
        "bootstrap": {"unit": "source", "sources": 150, "resamples": 5000, "seed": 20261201},
        "p_no_swd": no_swd, "p_swd_on": baseline_all, "p_swd_on_matched": on_swd,
        "e_original": ecore, "paired": comparisons, "wrong_control": wrong,
        "training_cost": costs,
        "limitations": ["One No-SWD training run; historical SWD-on baseline.",
                        "Training time and peak memory were recorded by different runs/code revisions.",
                        "No E-Core No-SWD experiment and no independent No-SWD holdout evaluation."]}
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"destination": str(destination), "P_no_swd": len(no_swd),
                      "P_swd_on": len(baseline_all), "E_original": len(ecore)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
