import math
import csv
from pathlib import Path

from docs.performance.build_metrics import PERF, final_performance_rows, merge_final_rows


def test_final_rows_keep_cross600_columns_and_all750_bss_in_source():
    rows = final_performance_rows()
    by_arm = {row["arm"]: row for row in rows}
    p11 = by_arm["HELIOS E00+P11 K1 2B s0.90"]
    e00 = by_arm["HELIOS E00 E-only l100"]

    assert len(rows) == 12
    assert p11["protocol"] == "q2a_oracle_cross600"
    assert p11["n_cross"] == 600
    assert math.isclose(p11["dino_c"], 0.5290892059604327)
    assert math.isclose(p11["dino_s"], 0.5743559580296278)
    assert math.isclose(p11["target_top1"], 0.8066666666666666)
    assert math.isclose(p11["same_top1"], 0.9733333333333334)
    assert "P-Core SHA256=5a175f4e281185fad53d48ea95d824ef2e3a2095a7493fa5472c517e3492e1e0" in p11["eval_source"]
    assert "all750_bss" not in p11

    assert e00["protocol"] == "q2a_oracle_cross600"
    assert e00["n_cross"] == 600
    assert math.isclose(e00["dino_c"], 0.573874)
    assert "E00 SHA256=08ee440630b796dc5c8b81f04bcbd461c3f9e5dae0d30b606dbcffef0c79af35" in e00["eval_source"]


def test_additive_final_merge_preserves_all_531_legacy_rows():
    path = PERF / "metrics.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))
    previous = [row for row in all_rows if not row["group"].startswith("HELIOS-")]
    final_rows = final_performance_rows()
    merged = merge_final_rows(previous, final_rows)

    merged_keys = [(row["arm"], row["protocol"]) for row in merged]
    previous_keys = [(row["arm"], row["protocol"]) for row in previous]
    assert len(previous) == 531
    assert len(set(previous_keys)) == 531
    assert merged[:531] == previous
    assert merged_keys[:531] == previous_keys
    assert len(merged) == 543
    assert len(merged[531:]) == 12
    assert sum(row["group"] == "HELIOS-E00" for row in merged[531:]) == 4
    assert sum(row["group"] == "HELIOS-P11" for row in merged[531:]) == 8
    assert all("P00" not in row["arm"] for row in final_rows)
    assert all(row["protocol"] == "q2a_oracle_cross600" for row in final_rows)
