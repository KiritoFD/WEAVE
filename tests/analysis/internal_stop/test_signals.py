import csv

from src.eval.analysis.internal_stop.signals import historical_predictions, held_out_predictions, quality_targets


def test_training_labels_are_mature_at_held_out_decision_only():
    features = []
    targets = []
    for arm, offset in (("E01_pixel8_attempt4", 0.0), ("E06_adv075_frozen", 10.0)):
        for step in (1, 2, 3, 4, 5):
            features.append({"arm": arm, "step": step, "component": "E", "training_progress": step / 4,
                             "lr_ratio": 1 - step / 5, "main_loss_improvement_400": 0.1 * step,
                             "multi_loss_abs_slope": 0.2 * step, "grad_norm_cv": 0.3 * step})
            if step < 5:
                targets.append({"arm": arm, "component": "E", "weight_type": "online", "step": step,
                                "target": "next_observed", "horizon": 1, "target_end_step": step + 1,
                                "future_delta_bss": offset + step})
    predictions, _ = held_out_predictions(features, targets)
    valid = [row for row in predictions if row["arm"] == "E01_pixel8_attempt4" and row["step"] == 4
             and row["model"] == "step+main_loss_improvement_400"]
    assert len(valid) == 1
    assert valid[0]["latest_training_label_end"] <= valid[0]["step"]
    original = valid[0]["prediction"]

    for row in targets:
        if row["arm"] == "E06_adv075_frozen" and row["target_end_step"] == 5:
            row["future_delta_bss"] = -100000
    altered, _ = held_out_predictions(features, targets)
    altered_valid = [row for row in altered if row["arm"] == "E01_pixel8_attempt4" and row["step"] == 4
                     and row["model"] == "step+main_loss_improvement_400"]
    assert altered_valid[0]["prediction"] == original


def test_future_window_with_no_exact_horizon_stays_unknown(tmp_path):
    path = tmp_path / "future.csv"
    fields = ["arm", "component", "weight_type", "knob", "step", "horizon", "observed_future_count",
              "latest_observed_step_in_window", "exact_horizon_observed", "beyond_final_observed_step",
              "sampled_future_max_delta_bss", "exact_horizon_delta_bss", "best_remaining_observed_delta_bss",
              "label_status"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow({"arm": "E01_pixel8_attempt4", "component": "E", "weight_type": "online", "knob": "l100",
                         "step": 2500, "horizon": 400, "observed_future_count": 1,
                         "latest_observed_step_in_window": 2800, "exact_horizon_observed": "False",
                         "beyond_final_observed_step": "True", "sampled_future_max_delta_bss": 0.01,
                         "exact_horizon_delta_bss": "", "best_remaining_observed_delta_bss": 0.01,
                         "label_status": "sampled_within_window_only"})
    targets = quality_targets([], path)
    assert targets == []


def test_historical_other_arm_future_is_available_but_held_out_future_is_not():
    features, targets = [], []
    for arm, offset in (("E01_pixel8_attempt4", 0.0), ("E06_adv075_frozen", 10.0)):
        for step in (1, 2, 3):
            features.append({"arm": arm, "step": step, "component": "E", "training_progress": step / 3,
                             "lr_ratio": 1 - step / 4, "main_loss_improvement_400": step ** 2 / 10,
                             "multi_loss_abs_slope": step / 10, "grad_norm_cv": step / 7})
            if step < 3:
                targets.append({"arm": arm, "component": "E", "weight_type": "online", "step": step,
                                "target": "next_observed", "horizon": 1, "target_end_step": step + 1,
                                "future_delta_bss": offset + step})

    def first_prediction(values, labels):
        predictions, scores = historical_predictions(values, labels)
        row = next(row for row in predictions if row["arm"] == "E01_pixel8_attempt4" and row["step"] == 1
                   and row["model"] == "step+main_loss_improvement_400")
        return row, scores

    original, scores = first_prediction(features, targets)
    assert original["latest_training_label_end"] == 3
    assert original["latest_training_label_end"] > original["held_out_feature_step"]
    assert original["n_train_states"] == 2 and original["n_train_arms"] == 1
    assert all(row["n_eligible_heldout_states"] == 4 for row in scores)

    for row in features:
        if row["arm"] == "E01_pixel8_attempt4" and row["step"] > 1:
            row["main_loss_improvement_400"] = -100000
            row["training_progress"] = 100000
    for row in targets:
        if row["arm"] == "E01_pixel8_attempt4":
            row["future_delta_bss"] = -100000
    changed_held_out, _ = first_prediction(features, targets)
    assert changed_held_out["prediction"] == original["prediction"]

    for row in targets:
        if row["arm"] == "E06_adv075_frozen" and row["target_end_step"] == 3:
            row["future_delta_bss"] += 5
    changed_history, _ = first_prediction(features, targets)
    assert changed_history["prediction"] != original["prediction"]


def test_historical_baseline_mae_uses_exact_candidate_rows():
    features, targets = [], []
    for arm, offset in (("P00_b64_frozen", 0.0), ("P05_pool25_frozen", 0.3)):
        for step in (1, 2, 3, 4):
            row = {"arm": arm, "step": step, "component": "P", "training_progress": step / 4,
                   "lr_ratio": 1 - step / 5, "main_loss_improvement_400": step ** 2 / 10}
            if arm == "P00_b64_frozen" and step == 1:
                row.pop("main_loss_improvement_400")
            features.append(row)
            if step < 4:
                targets.append({"arm": arm, "component": "P", "weight_type": "online", "step": step,
                                "target": "next_observed", "horizon": 1, "target_end_step": step + 1,
                                "future_delta_bss": offset + step / 10})
    predictions, scores = historical_predictions(features, targets)
    candidate = next(row for row in scores if row["model"] == "step+main_loss_improvement_400")
    assert candidate["n_eligible_heldout_states"] == 2
    keys = {(row["arm"], row["step"], row["target_end_step"]) for row in predictions
            if row["model"] == "step+main_loss_improvement_400"}
    step_errors = [row["abs_error"] for row in predictions if row["model"] == "step"
                   and (row["arm"], row["step"], row["target_end_step"]) in keys]
    assert candidate["step_mae_same_rows"] == sum(step_errors) / len(step_errors)
