"""Observed R6.1 P checkpoint trajectories under frozen Test750."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from math import isclose, isfinite
import re

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from src.eval.pareto import composite_dino_lse, frontier_indices


C, S, Q, TOP1, LPIPS, SAME_C, SAME_TOP1 = (
    "cross600_dino_c", "cross600_dino_s", "cross600_composite_dino_lse", "cross600_target_top1",
    "cross600_lpips", "same150_dino_c", "same150_target_top1",
)
COUNTS = ("n_total", "n_cross", "n_same")
METRICS = (C, S, Q, TOP1, LPIPS, SAME_C, SAME_TOP1)
KNOBS = {0.85: ("o", "-"), 1.0: ("^", "--")}
RUNS = {
    ("P111", 3500, 256): ("P111 dense · h3500 / m256", "#0f766e"),
    ("P2500", 2500, 128): ("P2500 formal · h2500 / m128", "#2563eb"),
    ("P111", 3500, 128): ("P111 formal · h3500 / m128", "#b45309"),
    ("P5000", 5000, 128): ("P5000 formal · h5000 / m128", "#7e22ce"),
}


def _observed_points(curve: dict, formal_points: list[dict]) -> tuple[list[dict], int, int]:
    protocol = curve["protocol"]
    expected = {"name": "v35_frozen_test750", "seed": 20261185, "decoder": "S10", "same_bypass": False,
                "steps": 6, "solver": "dpm2m", "startpoint": "ecore_a3", "alpha": [1.0, 1.0],
                "tasks_sha256": "8b578c2bc421f954fba2d76c64ed763d1a91c01522c29181d88f1231b83bbb12"}
    if any(protocol[k] != value for k, value in expected.items()):
        raise ValueError("R6.1 checkpoint curve requires the frozen V35 Test750 evaluator protocol")
    formal_by_sha = {p["eval_sha256"]: p for p in formal_points}
    checkpoints, seen, points = set(), set(), []
    reused = 0
    for checkpoint in curve["checkpoints"]:
        checkpoint_id = checkpoint["id"]
        arm, horizon, micro = run = tuple(checkpoint[k] for k in ("arm", "horizon", "micro"))
        step = checkpoint["step"]
        ema = checkpoint["ema"]
        if (run not in RUNS or not 0 < step <= horizon or checkpoint["batch_size"] != 256
                or ema != "fixed_996" or checkpoint_id != f"{arm}_h{horizon}_b256_m{micro}_step{step}_fixed996"
                or checkpoint_id in checkpoints):
            raise ValueError(f"unexpected or duplicate R6.1 checkpoint: {checkpoint_id}")
        checkpoints.add(checkpoint_id)
        strengths = set()
        for point in checkpoint["points"]:
            sha, strength = point["eval_sha256"], point["strength"]
            if (not re.fullmatch(r"[0-9a-f]{64}", sha) or sha in seen or strength in strengths
                    or tuple(point[k] for k in COUNTS) != (750, 600, 150)
                    or ("wrong_target" in point and point["wrong_target"] is not False)):
                raise ValueError(f"invalid, incomplete or duplicate R6.1 checkpoint evaluation: {checkpoint_id} / {strength}")
            if (not all(isfinite(point[k]) for k in METRICS)
                    or not all(0 <= point[k] <= 1 for k in (TOP1, SAME_TOP1))
                    or not isclose(point[Q], composite_dino_lse(point[C], point[S]), abs_tol=1e-10, rel_tol=0)):
                raise ValueError(f"invalid R6.1 checkpoint metrics: {checkpoint_id} / {strength}")
            seen.add(sha)
            strengths.add(strength)
            reuse = sha in formal_by_sha
            if point["reused_formal"] is not reuse:
                raise ValueError(f"R6.1 checkpoint reuse flag disagrees with formal eval SHA: {sha}")
            if reuse:
                ref = formal_by_sha[sha]
                if (micro != 128 or step != horizon or strength not in (0.6, 1.0, 1.5)
                        or ref["wrong_target"] or (arm, ema, step, strength) != tuple(
                            ref[k] for k in ("arm", "ema", "step", "level"))
                        or any(not isclose(point[k], ref[k], abs_tol=1e-10, rel_tol=0) for k in METRICS)):
                    raise ValueError(f"R6.1 checkpoint reference does not match its formal evaluation: {sha}")
                reused += 1
            elif strength not in KNOBS:
                raise ValueError(f"unexpected strength for a newly measured R6.1 checkpoint: {strength}")
            if strength in KNOBS:
                points.append({**point, "run": run, "step": step, "ema": ema})
    return points, len(seen) - reused, reused


def build_curve(curve: dict, formal_points: list[dict], snapshot: dict | None = None) -> tuple[Figure, dict[str, str], str]:
    """Return the figure, point tooltips keyed by artist gid, and snapshot caption."""
    points, new, reused = _observed_points(curve, formal_points)
    snapshot = curve["snapshot"] if snapshot is None else snapshot
    planned_new, planned_reuses = snapshot["planned_new"], snapshot["planned_reuses"]
    if new > planned_new or reused > planned_reuses:
        raise ValueError("R6.1 checkpoint snapshot contains more evaluations than planned")
    if not re.fullmatch(r"[0-9a-f]{64}", snapshot["source_ledger_sha256"]):
        raise ValueError("R6.1 checkpoint ledger source SHA-256 is invalid")
    timestamp = datetime.fromisoformat(snapshot["captured_utc"]).isoformat(sep=" ", timespec="minutes")
    status = "Partial snapshot" if (new, reused) != (planned_new, planned_reuses) else "Complete snapshot"
    progress = f"{status} · {new}/{planned_new} new · {reused}/{planned_reuses} matrix reuses · {timestamp}"
    series = defaultdict(list)
    for index, point in enumerate(points):
        series[point["run"], point["strength"]].append(index)
    for indices in series.values():
        indices.sort(key=lambda index: points[index]["step"])

    fig = Figure(figsize=(12.2, 4.35), facecolor="white")
    axes = fig.subplots(1, 3)
    descriptions = ((C, S, "DINO-C vs DINO-S", "DINO-S ↑"),
                    (C, TOP1, "DINO-C vs CSD Top-1", "CSD Top-1 ↑"),
                    ("step", Q, "Composite vs training step", "DINO composite Q ↑"))
    titles = {}
    for axis, (ax, (x, y, title, ylabel)) in enumerate(zip(axes, descriptions)):
        if x == C:
            coordinates = [(p[x], p[y]) for p in points if not p["reused_formal"]]
            front = frontier_indices(coordinates)
            if front:
                ax.plot(*zip(*(coordinates[i] for i in front)), color="#111827", ls=":", lw=1.5, zorder=2)
        for (run, strength), indices in series.items():
            _, color = RUNS[run]
            marker, line = KNOBS[strength]
            ax.plot(*zip(*((points[i][x], points[i][y]) for i in indices)), color=color, ls=line, lw=1.2, alpha=0.85)
            for i in indices:
                p = points[i]
                ref = p["reused_formal"]
                gid = f"r61p-curve-{axis}-{i}"
                ax.plot(p[x], p[y], ls="none", marker=marker, ms=5, color=color,
                        markerfacecolor="white" if ref else color, zorder=4, gid=gid)
                titles[gid] = (
                    f"{RUNS[run][0]} · step {p['step']} · batch 256 · {p['ema']} · s={strength:.2f}"
                    f" | {'Reused matrix reference' if ref else 'New evaluation'}"
                    f" | C={p[C]:.5f} | S={p[S]:.5f} | Top-1={p[TOP1]:.2%} | Q={p[Q]:.5f}"
                    f" | LPIPS={p[LPIPS]:.5f} | Same150 Top-1={p[SAME_TOP1]:.2%} | eval SHA256={p['eval_sha256']}"
                )
        ax.set(xlabel="DINO-C ↑" if x == C else "Training step", ylabel=ylabel, title=title)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[2].xaxis.set_major_locator(MaxNLocator(6, integer=True))
    handles = [Line2D([], [], color=color, lw=2, label=label) for run, (label, color) in RUNS.items()
               if any(point["run"] == run for point in points)]
    handles += [Line2D([], [], color="#475569", ls=line, marker=marker, ms=5, label=f"s={strength:.2f}")
                for strength, (marker, line) in KNOBS.items() if any(p["strength"] == strength for p in points)]
    if any(p["reused_formal"] for p in points):
        handles.append(Line2D([], [], color="#475569", ls="none", marker="^", markerfacecolor="white",
                              ms=5, label="Reused s=1.00 reference"))
    if new:
        handles.append(Line2D([], [], color="#111827", ls=":", label="New-only Pareto frontier"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.055), ncol=4, frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.07, right=0.982, top=0.76, bottom=0.22, wspace=0.34)
    fig.suptitle("R6.1 P checkpoint curve · Cross600", y=0.965, fontweight="bold")
    fig.text(0.5, 0.865, f"{progress} · ledger {snapshot['source_ledger_sha256'][:12]}",
             ha="center", fontsize=9)
    fig.text(0.5, 0.028, "Lines connect measured steps only within the same run and strength. h = horizon; m = microbatch.",
             ha="center", fontsize=8, color="#475569")
    caption = (
        f"{progress}. Fixed_996, batch 256; closed-set frozen Test750, A3 → P → S10, nominal six DPM++ 2M steps. "
        "Coordinates summarize Cross600; Same150 ran without bypass and is not an independent holdout. "
        "The micro256 dense run and micro128 cosine horizons are separate trajectories. Only measured s=0.85 and "
        "s=1.00 are plotted; hollow s=1.00 is a reference already counted in the formal matrix. "
        "Dotted frontiers use new correct-target evaluations only. Q is the negative log-sum-exp of Cross600 DINO means. "
        f"Source ledger SHA256={snapshot['source_ledger_sha256']}; "
        f"worker={snapshot.get('worker_observed', 'not recorded')}; "
        f"worker PID={snapshot.get('worker_pid', 'not recorded')}; "
        f"tmux observed={snapshot.get('tmux_observed', 'not recorded')}; "
        f"recorded exit code={snapshot.get('exit_code', 'not recorded')}."
    )
    return fig, titles, caption
