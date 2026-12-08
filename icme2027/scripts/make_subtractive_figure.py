"""Recompute All750 source-paired effects and draw the paper's subtractive audit."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/ablation/data"
OUT = ROOT / "icme2027/figures/fig4_subtractive_all750"
GRID = (.60, .85, 1.00, 1.25, 1.50)
TARGETS = (.50, .55, .61)
METRICS = ("dino_c", "dino_s", "target_top1", "lpips")
ARMS = (
    ("a4_1b", "1B", "#b73029"),
    ("a4_2b_joint", "2B", "#df8527"),
    ("a4_3b_nowsp", "3B", "#b69b24"),
    ("a4_k1_mean", "K1 mean", "#087e6e"),
    ("a4_no_phi", r"$\phi$ off", "#3575a0"),
    ("a4_no_q32", "Q32 off", "#7256a8"),
    ("a4_no_struct", "Struct. off", "#169ab1"),
    ("a4_no_y16", "Y16 off", "#6c7a89"),
)


def source_means(path):
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    assert len(rows) == len({r["task_id"] for r in rows}) == 750
    groups = {}
    for row in rows:
        groups.setdefault(row["src_stem"], []).append(row)
    assert len(groups) == 150 and all(len(group) == 5 for group in groups.values())
    values = np.array([[np.mean([r[m] for r in groups[s]]) for m in METRICS]
                       for s in sorted(groups)])
    values[:, 2] *= 100
    return values, sorted(groups), [r["task_id"] for r in rows]


def interpolate(curves, target):
    content = curves[..., 0]
    diffs = np.diff(content, axis=1)
    monotone = np.all(diffs > 0, axis=1) | np.all(diffs < 0, axis=1)
    hits = ((target >= np.minimum(content[:, :-1], content[:, 1:]))
            & (target <= np.maximum(content[:, :-1], content[:, 1:])))
    valid = monotone & hits.any(axis=1)
    interval = hits.argmax(axis=1)
    indices = np.arange(len(curves))
    left, right = curves[indices, interval], curves[indices, interval + 1]
    weight = (target - left[:, 0]) / (right[:, 0] - left[:, 0])
    return left[:, 1:] * (1 - weight[:, None]) + right[:, 1:] * weight[:, None], valid


def compute():
    rng = np.random.default_rng(20261207)
    picks = rng.integers(0, 150, (2000, 150))
    weights = np.stack([np.bincount(row, minlength=150) for row in picks]) / 150
    names = ("base_p", *(arm[0] for arm in ARMS))
    curves = []
    sources = []
    reference = source_means(DATA / "measured/base_p_s060/eval.json")
    for name in names:
        curve = []
        for level in GRID:
            path = DATA / f"measured/{name}_s{round(level * 100):03d}/eval.json"
            values, source_ids, task_ids = source_means(path)
            assert source_ids == reference[1] and task_ids == reference[2]
            curve.append(values)
            sources.append(path.relative_to(ROOT).as_posix())
        curves.append(curve)
    curves = np.asarray(curves)
    points = curves.mean(axis=2)
    draws = np.moveaxis(np.tensordot(weights, curves, axes=(1, 2)), 0, 1)
    matched = {}
    for target in TARGETS:
        base, base_valid = interpolate(points[:1], target)
        assert base_valid[0]
        base_draws, base_draw_valid = interpolate(draws[0], target)
        arms = {}
        for index, (name, _, _) in enumerate(ARMS, 1):
            point, valid_point = interpolate(points[index:index + 1], target)
            effect, valid_draws = interpolate(draws[index], target)
            valid = base_draw_valid & valid_draws
            assert valid_point[0] and valid.sum() >= 1900, (name, target, valid.sum())
            delta = effect[valid] - base_draws[valid]
            arms[name] = {"estimate": dict(zip(METRICS[1:], (point[0] - base[0]).tolist())),
                          "ci95": dict(zip(METRICS[1:], np.percentile(delta, [2.5, 97.5], axis=0).T.tolist())),
                          "valid_bootstraps": int(valid.sum())}
        matched[f"C={target:.2f}"] = {"baseline": dict(zip(METRICS[1:], base[0].tolist())), "arms": arms}
    training = []
    for seed in (42, 43):
        folder = DATA / f"trained/b1_seed{seed}_batch32/measured"
        for suffix in ("e_l050", "e_l075", "e_l090", "e_l100", "p_s100"):
            base_path = folder / f"B1_full_seed{seed}_online_online_{suffix}/eval.json"
            base, source_ids, task_ids = source_means(base_path)
            sources.append(base_path.relative_to(ROOT).as_posix())
            for variant in ("nogan", "swd_off"):
                path = folder / f"B1_{variant}_seed{seed}_online_online_{suffix}/eval.json"
                arm, arm_sources, arm_tasks = source_means(path)
                assert arm_sources == source_ids and arm_tasks == task_ids
                delta = arm - base
                training.append({"seed": seed, "variant": variant, "point": suffix,
                                 "estimate": dict(zip(METRICS, delta.mean(axis=0).tolist())),
                                 "ci95": dict(zip(METRICS, np.percentile(weights @ delta, [2.5, 97.5], axis=0).T.tolist()))})
                sources.append(path.relative_to(ROOT).as_posix())
    return {"scope": "All750", "n_tasks": 750, "n_source_clusters": 150,
            "n_boot": 2000, "bootstrap_seed": 20261207, "grid": GRID,
            "matched_content": matched, "training": training, "eval_sources": sources}


def plot(data):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "axes.labelsize": 12, "xtick.labelsize": 10.5,
                         "ytick.labelsize": 10.5, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 1.72))
    fig.subplots_adjust(left=.085, right=.99, bottom=.28, top=.63, wspace=.35)
    left, right = axes
    for index, (name, label, color) in enumerate(ARMS):
        rows = [data["matched_content"][f"C={target:.2f}"]["arms"][name] for target in TARGETS]
        ys = np.array([row["estimate"]["target_top1"] for row in rows])
        limits = np.array([row["ci95"]["target_top1"] for row in rows])
        left.errorbar(np.arange(3) + (index - 3.5) * .072, ys,
                      yerr=[ys - limits[:, 0], limits[:, 1] - ys], fmt="o",
                      color=color, markersize=4.7, capsize=2.3, linewidth=1.35, label=label)
    left.set_xticks(range(3), [f"{x:.2f}" for x in TARGETS])
    left.set_xlabel("Matched DINO-C")
    left.set_ylabel(r"$\Delta$ Top-1 (pp)")
    left.legend(ncol=4, fontsize=9.5, loc="lower center", bbox_to_anchor=(.48, 1.04),
                columnspacing=.55, handletextpad=.22, borderpad=0, handlelength=.95)
    for row in data["training"]:
        color = "#b73029" if row["variant"] == "nogan" else "#087e6e"
        marker = "o" if row["seed"] == 42 else "s"
        x, y = row["estimate"]["dino_c"], row["estimate"]["target_top1"]
        xlo, xhi = row["ci95"]["dino_c"]
        ylo, yhi = row["ci95"]["target_top1"]
        right.errorbar(x, y, xerr=[[x - xlo], [xhi - x]], yerr=[[y - ylo], [yhi - y]],
                       fmt=marker, color=color, markersize=5, capsize=1.8, linewidth=.95, alpha=.83)
    right.axvline(0, color="#25313c", linewidth=.9)
    right.set_xlabel(r"$\Delta$ DINO-C")
    right.set_ylabel(r"$\Delta$ Top-1 (pp)")
    handles = [Line2D([], [], color="#b73029", marker="o", linestyle="none", label="GAN off"),
               Line2D([], [], color="#087e6e", marker="o", linestyle="none", label="SWD off"),
               Line2D([], [], color="#555555", marker="o", linestyle="none", label="Seed 42"),
               Line2D([], [], color="#555555", marker="s", linestyle="none", label="Seed 43")]
    right.legend(handles=handles, ncol=2, fontsize=9.5, loc="lower center", bbox_to_anchor=(.5, 1.04),
                 columnspacing=.7, handletextpad=.25, borderpad=0, handlelength=1)
    for axis in axes:
        axis.axhline(0, color="#25313c", linewidth=1)
        axis.grid(axis="y", alpha=.22)
        axis.spines[["top", "right"]].set_visible(False)
    fig.text(.10, .995, "(a) Matched content", fontsize=12, va="top")
    fig.text(.58, .995, "(b) E training", fontsize=12, va="top")
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    results = compute()
    OUT.with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    plot(results)
    print(f"All750: {len(results['eval_sources'])} full-task records, 150 clusters, 2000 paired draws")
