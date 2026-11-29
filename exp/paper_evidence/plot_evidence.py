"""Render CPU-only R3 evidence diagnostics from preserved JSON summaries.

Run ``python -m exp.paper_evidence.plot_evidence`` from the repository root.
No scores, missing metrics, bootstrap draws, or operating points are regenerated.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/CLEAVE_PAPER_REVIEW_R3/evidence"
OUTPUT = ROOT / "docs/performance/figures/r3_evidence_diagnostics"
COLORS = {"P": "#d16b25", "E": "#16847d", "V36": "#7357a6",
          "SG": "#4b5966", "identity": "#192b39", "reconstruction": "#4076a9"}


def read(name):
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))


def errors(mean, ci):
    """Use the stored interval endpoints directly, preserving asymmetry."""
    return np.asarray([[float(mean) - float(ci[0])],
                       [float(ci[1]) - float(mean)]])


def decorate(ax, title, subtitle):
    ax.set_title(title, loc="left", fontweight="bold", fontsize=12, pad=27)
    ax.text(0, 1.025, subtitle, transform=ax.transAxes, va="bottom",
            fontsize=9, color="#4b5966")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#dce3e8", alpha=.7, linewidth=.6)
    ax.set_axisbelow(True)


def s1_panel(ax, evidence, metric, title, scale, xlabel):
    decorate(ax, title, "Cross600 development set; adjacent measured brackets only")
    ax.axvline(0, color="#84919a", lw=1, ls="--")
    for index, branch in enumerate(evidence["branches"]):
        m = branch["metrics"][metric]
        if m["delta_mean"] is None or m["ci95"] is None:
            continue
        mean = float(m["delta_mean"]) * scale
        ci = np.asarray(m["ci95"], dtype=float) * scale
        ax.errorbar(mean, 1 - index, xerr=errors(mean, ci), fmt="o",
                    color=COLORS[branch["branch"]], capsize=5, elinewidth=2,
                    markersize=8)
        suffix = " pp" if scale == 100 else ""
        ax.text(.98, .91 - index * .48,
                f"{mean:+.3f}{suffix}  [{ci[0]:+.3f}, {ci[1]:+.3f}]",
                transform=ax.transAxes, ha="right", fontsize=9)
    ax.set_yticks([1, 0], ["P-Core", "E-Core"])
    ax.set_ylim(-.55, 1.65)
    ax.set_xlabel(xlabel)
    if metric == "dino_s":
        ax.set_xlim(-.083, .005)
    else:
        ax.set_xlim(-1, 15)
    ax.text(.02, .035,
            f"SG content anchor C = {evidence['anchor']['mean']:.4f}; "
            "2,000/2,000 valid draws\n"
            "P: s .85–1.00; E: λ .90–1.00; no extrapolation",
            transform=ax.transAxes, fontsize=8.6, va="bottom", color="#4b5966")


def same150_panel(ax, evidence):
    decorate(ax, "C  Same150 content and reconstruction fidelity",
             "Development set; marginal 95% intervals, not a joint confidence region")
    complete = {name: row for name, row in evidence["arms"].items()
                if all(metric in row["metrics"] for metric in ("dino_c", "lpips"))}
    for name, row in complete.items():
        metrics = row["metrics"]
        x, y = metrics["dino_c"], metrics["lpips"]
        if name.startswith(("P8_", "S3_")):
            family = "E" if "_E_" in name else "P"
            marker = "x" if "A0TRT" in name else ("s" if family == "E" else "o")
        elif name.startswith("V36_"):
            family, marker = "V36", "^"
        elif name == "StyleGallery":
            family, marker = "SG", "D"
        else:
            family, marker = name, "*" if name == "identity" else "P"
        ax.errorbar(x["mean"], y["mean"], xerr=errors(x["mean"], x["ci95"]),
                    yerr=errors(y["mean"], y["ci95"]), fmt=marker,
                    color=COLORS[family], capsize=2.5, elinewidth=.9,
                    markersize=9 if marker == "*" else 6, alpha=.9, zorder=3)
    labels = {
        "P8_CLEAVE_Final_s085": ("P s .85", (-5, -24)),
        "P8_CLEAVE_Final_s100": ("P s 1.00", (8, -20)),
        "S3_optimized_E_l075": ("E λ .75\nopt / A0-TRT", (-88, -10)),
        "S3_optimized_P_s072": ("P s .72\nopt / A0-TRT", (12, -25)),
        "StyleGallery": ("StyleGallery", (-68, -14)),
        "V36_Matched_One_35": ("τ .35", (-15, 13)),
        "V36_Matched_One_50": ("τ .50", (-12, 15)),
        "V36_Matched_One_65": ("τ .65", (-7, 17)),
        "V36_Matched_One_80": ("τ .80", (8, 12)),
        "identity": ("Identity", (-56, 7)),
        "reconstruction": ("A0→S10 reconstruction", (-140, -22)),
    }
    for name, (label, offset) in labels.items():
        if name not in complete:
            continue
        m = complete[name]["metrics"]
        ax.annotate(label, (m["dino_c"]["mean"], m["lpips"]["mean"]),
                    xytext=offset, textcoords="offset points", fontsize=8.3,
                    color="#253340", arrowprops={"arrowstyle": "-", "lw": .5,
                                                  "color": "#a2adb6"})
    ax.set(xlabel="DINO-C ↑", ylabel="LPIPS ↓", xlim=(.55, 1.025), ylim=(-.035, .75))
    handles = [Line2D([], [], color=COLORS[f], marker=m, linestyle="none", label=label)
               for f, m, label in [("P", "o", "P-Core"), ("E", "s", "E-Core"),
                                   ("V36", "^", "V36"), ("SG", "D", "SG")]]
    ax.legend(handles=handles, frameon=False, fontsize=8, ncol=4,
              loc="upper right", bbox_to_anchor=(1, .855),
              handletextpad=.3, columnspacing=.8)
    ax.text(.02, .975,
            f"{len(complete)}/{len(evidence['arms'])} arms have both metrics; "
            f"{len(evidence['arms']) - len(complete)} lack LPIPS\n"
            "All complete arms shown; missing metrics are not imputed",
            transform=ax.transAxes, fontsize=8.3, va="top", color="#4b5966")


def b2_panel(ax, evidence):
    part = evidence["splits"]["Cross600"]
    decorate(ax, "D  B2 instance sensitivity at equal content",
             "Cross600; V36 and SG share the original reference image")
    ax.axvline(0, color="#84919a", lw=1, ls="--")
    items = [("inst_dino_s", "Instance DINO ↑"), ("inst_csd", "Instance CSD ↑"),
             ("dino_s", "Bank DINO-S ↑"), ("lpips", "LPIPS ↓")]
    for i, (metric, _) in enumerate(items):
        m = part["metrics"][metric]
        mean, ci = m["delta_point"], m["ci95"]
        ax.errorbar(mean, 3 - i, xerr=errors(mean, ci), fmt="o", capsize=5,
                    color=COLORS["V36"], elinewidth=2, markersize=7)
        ax.text(.98, .93 - i * .17,
                f"{mean:+.3f}  [{ci[0]:+.3f}, {ci[1]:+.3f}]",
                transform=ax.transAxes, ha="right", fontsize=8.8)
    ax.set_yticks([3, 2, 1, 0], [label for _, label in items])
    ax.set(xlim=(-.133, .009), ylim=(-1.1, 3.8), xlabel="Difference: V36 − StyleGallery")
    ax.text(.02, .035,
            f"SG anchor C = {part['point']['baseline']['dino_c']:.4f}; "
            f"{part['valid_draws']:,}/2,000 valid draws\n"
            "One adjacent τ bracket [.35, .50]; shared C weight for all metrics",
            transform=ax.transAxes, fontsize=8.5, color="#4b5966")


def encoder_panel(ax, evidence, metric, title, ylabel):
    decorate(ax, title, "Cross600; historical summary intervals, 150 complete source pairs")
    ax.axhline(0, color="#84919a", lw=1, ls="--")
    labels, tick_positions = [], []
    x_by_branch = {"e": [0, 1], "p": [3, 4, 5, 6]}
    for branch in ("e", "p"):
        rows = [r for r in evidence["rows"] if r["arm"].startswith(branch + "_")]
        positions = x_by_branch[branch][:len(rows)]
        values = [r[f"cross_delta_{metric}"] for r in rows]
        color = COLORS[branch.upper()]
        ax.plot(positions, values, color=color, lw=1.1, alpha=.7)
        for x, row, value in zip(positions, rows, values):
            ax.errorbar(x, value, yerr=errors(value, row[f"cross_delta_{metric}_ci"]),
                        color=color, fmt="s" if branch == "e" else "o",
                        capsize=4, elinewidth=1.5, markersize=6)
            labels.append(f"{branch.upper()} "
                          f"{'λ' if branch == 'e' else 's'} {int(row['arm'].split('_')[1][1:]) / 100:.2f}")
            tick_positions.append(x)
    ax.axvline(2, color="#b4bec6", lw=.8, ls=":")
    ax.set_xticks(tick_positions, labels)
    ax.set_xlim(-.5, 6.5)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax.set_xlabel("Measured operating point (E and P paths remain separate)")
    ax.text(.02, .04 if metric == "dino_c" else .95,
            "Δ = enc20 − A0; 95% paired intervals from the original report\n"
            "Six archived operating points; no new per-task inference",
            transform=ax.transAxes, fontsize=8.4,
            va="bottom" if metric == "dino_c" else "top", color="#4b5966")
    if metric == "dino_c":
        ax.set_ylim(-.014, .0015)
    else:
        ax.set_ylim(-.0007, .0158)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelsize": 10, "axes.edgecolor": "#89959e",
                         "text.color": "#253340", "axes.labelcolor": "#253340",
                         "xtick.color": "#4b5966", "ytick.color": "#4b5966",
                         "svg.fonttype": "none", "savefig.facecolor": "white"})
    s1 = read("a2_matched_content_drawwise_existing.json")
    same = read("a3_same150_all_local_formal_arms.json")
    b2 = read("b2_equal_content_instance.json")
    enc = read("encoder_sensitivity_existing.json")
    fig, axes = plt.subplots(3, 2, figsize=(15.0, 15.2))
    fig.subplots_adjust(left=.095, right=.97, top=.90, bottom=.13, hspace=.51, wspace=.38)
    fig.suptitle("R3 evidence diagnostics", x=.095, y=.975, ha="left",
                 fontsize=21, fontweight="bold")
    fig.text(.095, .945,
             "Frozen development test750: Cross600 for comparisons, Same150 for fidelity. "
             "These are descriptive results, not Artist-Holdout.", fontsize=10.5)
    s1_panel(axes[0, 0], s1, "dino_s", "A  S1 equal-content Bank DINO-S", 1,
             "Difference: CLEAVE − StyleGallery (DINO-S ↑)")
    s1_panel(axes[0, 1], s1, "target_top1", "B  S1 equal-content target recognition", 100,
             "Difference: CLEAVE − StyleGallery (Top-1, pp ↑)")
    same150_panel(axes[1, 0], same)
    b2_panel(axes[1, 1], b2)
    encoder_panel(axes[2, 0], enc, "dino_c", "E  enc20 content response by operating point",
                  "Δ DINO-C (higher is better)")
    encoder_panel(axes[2, 1], enc, "lpips", "F  enc20 perceptual change by operating point",
                  "Δ LPIPS (lower is better)")
    fig.text(.095, .033,
             "A–D: source-cluster bootstrap, 2,000 draws, 95% percentile intervals. "
             "A–B report bootstrap means; D reports the observed interpolated difference.\n"
             "C: all arms with observed C and LPIPS; missing metrics are omitted. "
             "E–F: historical paired summary CIs, not recalculated task-level estimates.\n"
             "Equal-content values use adjacent measured brackets; interpolation does not create a generated operating point.",
             fontsize=9, color="#4b5966", linespacing=1.5)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("svg", "png"):
        path = OUTPUT.with_suffix("." + extension)
        fig.savefig(path, dpi=190)
        print(path.relative_to(ROOT).as_posix(), flush=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
