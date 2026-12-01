import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exp.paper_evidence.finalize_r3 import (
    BASE,
    _canonical_tasks,
    _verified_speed,
    _verify_b3_summary,
    _verify_deployment,
)
from docs.performance.plot_cleave_pareto import collect_triptych_data

_, task_map = _canonical_tasks()
for level, folder in (
    ("s085", BASE / "s1/capacity_factorial"),
    ("s100", BASE / "s1/capacity_factorial/s100"),
):
    report = json.loads((folder / "capacity_anchor_factorial.json").read_text())
    _verify_b3_summary(report, level, task_map)
    print("B3 PASS", level)

for mode, tag, knob in (("e", "e_l075", .75), ("p", "p_s072", .72)):
    report = json.loads((BASE / "s3" / f"deploy_{mode}_{tag}.json").read_text())
    contract, _ = _verify_deployment(report, mode, tag, task_map)
    print("DEPLOY PASS", mode, report["gate"])
    for variant in ("optimized", "a0trt"):
        speed = json.loads((BASE / f"s3/speed/{variant}_{tag}_b4.json").read_text())
        checked = _verified_speed(speed, contract, mode, variant, knob)
        assert checked is not None
        print("SPEED PASS", mode, variant, round(checked["ips"], 3))

triptych = collect_triptych_data()
print("PARETO COUNTS", len(triptych["ours_pcore"]), len(triptych["ours_ecore"]))
points = json.loads((Path(__file__).resolve().parents[1] / "docs/performance/data/r3_evidence_points.json").read_text())["points"]
print("R3 PARETO POINTS", len(points))
for point in points:
    print(point["label"], point["n_total"], point["n_cross"])
