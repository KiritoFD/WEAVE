"""Enumerate all phase-A comparisons from docs/ablation/plan.md."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Arm:
    name: str
    family: str
    kind: str = "p"
    knob: float = 1.0
    start: str = "e"
    analytic: str = "A3"
    routing: str = "matched"
    mask: str = "none"
    e_variant: str = "full"
    p_condition: str = "full"
    cfg: str = "4b"
    phi: bool = True
    target: str = "correct"

    def to_dict(self) -> dict:
        return asdict(self)


def build_matrix() -> list[Arm]:
    arms = []
    for level in (.60, .85, 1.00, 1.25, 1.50):
        tag = f"s{round(level * 100):03d}"
        arms.append(Arm(f"full_{tag}", "baseline", knob=level))
    for start in ("source", "e"):
        for mode in ("A0", "A1", "A2", "A3", "full_luma"):
            for level in (.85, 1.00, 1.50):
                arms.append(Arm(f"a1_{start}_{mode.lower()}_s{round(level * 100):03d}",
                                "A1", knob=level, start=start, analytic=mode))
    arms.extend((Arm("a1_e_only_a0_l090", "A1", kind="e", knob=.90, analytic="A0"),
                 Arm("a1_e_only_a3_l090", "A1", kind="e", knob=.90, analytic="A3")))
    for routing in ("random", "anti"):
        for level in (.60, .85, 1.00, 1.25, 1.50):
            arms.append(Arm(f"a2_{routing}_s{round(level * 100):03d}", "A2", knob=level,
                            routing=routing))
    for k in (1, 2, 4, 8, 16):
        for level in (.60, .85, 1.00, 1.25, 1.50):
            arms.append(Arm(f"a2_k{k}_s{round(level * 100):03d}", "A2", knob=level,
                            routing="matched", mask=f"k{k}"))
    for mask in ("no_oklab", "no_haar", "no_cnx", "only_cnx"):
        for level in (.60, .85, 1.00, 1.25, 1.50):
            arms.append(Arm(f"a2_{mask}_s{round(level * 100):03d}", "A2", knob=level, mask=mask))
    for variant in ("full", "gate_locked", "gate_off", "no_route", "no_chroma", "no_noise"):
        for level in (.50, .75, .90, 1.00):
            arms.append(Arm(f"a3_{variant}_l{round(level * 100):03d}", "A3", kind="e", knob=level,
                            analytic="A0", e_variant=variant))
        if variant != "full":
            arms.append(Arm(f"a3_{variant}_p_s100", "A3", e_variant=variant))
    for condition in ("no_q32", "no_y16", "no_struct"):
        for level in (.60, .85, 1.00, 1.25, 1.50):
            arms.append(Arm(f"a4_{condition}_s{round(level * 100):03d}", "A4", knob=level,
                            p_condition=condition))
    for level in (.60, .85, 1.00, 1.25, 1.50):
        arms.append(Arm(f"a4_k1_mean_s{round(level * 100):03d}", "A4", knob=level,
                        routing="mean"))
    for cfg in ("1b", "2b_joint", "3b_nowsp", "no_phi"):
        for level in (.60, .85, 1.00, 1.25, 1.50):
            arms.append(Arm(f"a4_{cfg}_s{round(level * 100):03d}", "A4", knob=level,
                            cfg="4b" if cfg == "no_phi" else cfg, phi=cfg != "no_phi"))
    for target in ("wrong_p", "wrong_draft"):
        for level in (.85, 1.00, 1.50):
            arms.append(Arm(f"a5_{target}_s{round(level * 100):03d}", "A5", knob=level, target=target))
    if len({arm.name for arm in arms}) != len(arms):
        raise ValueError("duplicate ablation arm names")
    return arms
