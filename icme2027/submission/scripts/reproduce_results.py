"""Reproduce aggregate scores, paired intervals and strength curves from the supplied CSVs."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
SPLITS = ("All750", "Cross600", "Same150")
METRICS = ("dino_c", "dino_s", "csd_top1_pct", "clip_s", "lpips")
N_BOOT = 10_000
SEED = 42


def read_csv(file):
    with (DATA / file).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def bss(content, style, top1_pct):
    normalized = np.array([content, (style - .411641) / .25, (top1_pct - 20) / 80])
    return -np.log(np.exp(-5 * normalized).mean()) / 5


def read_results():
    results = {}
    for row in read_csv("evaluation_results.csv"):
        key = (row["method"], row["strength"], row["split"])
        values = np.array([float(row[m]) for m in METRICS])
        np.testing.assert_allclose(bss(*values[:3]), float(row["bss"]), atol=1e-10, rtol=0)
        results[key] = values

    for (method, strength, split), values in results.items():
        if split not in ("All750", "Holdout750"):
            continue
        prefix = "Holdout" if split == "Holdout750" else ""
        cross = results[method, strength, prefix + "Cross600"]
        same = results[method, strength, prefix + "Same150"]
        np.testing.assert_allclose(.8 * cross + .2 * same, values, atol=1e-10, rtol=0)
    print(f"Verified {len(results)} split-level scores and their BSS values.")
    return results


def match(batch):
    """Each draw contains the StyleGallery anchor followed by P in ascending strength."""
    anchors = np.round(batch[:, 0, 0], 4)
    offsets = batch[:, 1:, 0] - anchors[:, None]
    brackets = offsets[:, :-1] * offsets[:, 1:] <= 0
    valid = np.flatnonzero(brackets.any(axis=1))
    first = brackets[valid].argmax(axis=1) + 1
    a, b = batch[valid, first], batch[valid, first + 1]
    width = b[:, 0] - a[:, 0]
    # If both endpoints match, take the lower strength.
    w = np.divide(anchors[valid] - a[:, 0], width, out=np.zeros_like(width), where=width != 0)
    return a + w[:, None] * (b - a), valid


def paired_matches(results):
    paired = {}
    for r in read_csv("paired_sources.csv"):
        key = (int(r["source_index"]), r["method"], r["strength"], r["split"])
        paired[key] = [float(r[m]) for m in METRICS[:3]]

    # Use the same source counts for all models, strengths and both splits.
    draws = np.random.default_rng(SEED).integers(0, 150, size=(N_BOOT, 150))
    counts = np.zeros_like(draws)
    np.add.at(counts, (np.arange(N_BOOT)[:, None], draws), 1)
    strengths = sorted(s for m, s, split in results if m == "HELIOS-P" and split == "All750")
    curves = [("StyleGallery", "")] + [("HELIOS-P", s) for s in strengths]
    matched = {}
    for split in SPLITS[:2]:
        sources = np.array([[paired[i, m, s, split] for m, s in curves] for i in range(150)])
        mean = sources.mean(axis=0)
        np.testing.assert_allclose(mean, [results[m, s, split][:3] for m, s in curves],
                                   atol=1e-10, rtol=0)
        [point], _ = match(mean[None])
        matched[split] = point
        boot = (counts @ sources.reshape(150, -1) / 150).reshape(N_BOOT, len(curves), 3)
        estimates, valid = match(boot)
        differences = estimates - boot[valid, 0]
        lo, hi = np.percentile(differences, [2.5, 97.5], axis=0)
        print(f"{split} at C={point[0]:.4f}: S={point[1]:.4f}, Top-1={point[2]:.2f}%, "
              f"BSS={bss(*point):.4f}. Excluded {N_BOOT - len(valid)} unmatched draws.")
        for j, metric, digits in [(2, "Top-1 (pp)", 2), (1, "DINO-S", 5)]:
            delta = point[j] - mean[0, j]
            print(f"  HELIOS minus StyleGallery, {metric} {delta:+.{digits}f}, "
                  f"95% CI [{lo[j]:+.{digits}f}, {hi[j]:+.{digits}f}]")
    return matched


def check_perceptual():
    rows = read_csv("perceptual_evaluation.csv")
    draws = np.random.default_rng(SEED).integers(0, 30, size=(N_BOOT, 30))
    for summary in (r for r in rows if r["record_type"] == "summary"):
        split, axis = summary["split"], summary["axis"]
        tasks = [r for r in rows if r["record_type"] == "task" and r["axis"] == axis
                 and (split == "All150" or r["split"] == split)]
        tasks.sort(key=lambda r: int(r["source_index"]))
        scores = np.array([[float(r[m]) for m in ("hist2style", "stylegallery", "helios")]
                           for r in tasks]).reshape(30, -1, 3).mean(axis=1)
        hist, sg, helios = scores.T
        for name, values in [("hist2style", hist), ("stylegallery", sg), ("helios", helios),
                             ("helios_minus_hist", helios - hist), ("helios_minus_sg", helios - sg)]:
            lo, hi = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
            reference = [float(summary[name + suffix]) for suffix in ("", "_lo", "_hi")]
            np.testing.assert_allclose([values.mean(), lo, hi], reference, atol=1e-6, rtol=0)
            if "minus" in name:
                print(f"VLM {split} {axis}, {name} {values.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")


def plot_curves(results, matched):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex="col")
    for col, split in enumerate(SPLITS):
        axes[0, col].set_title(split, fontweight="bold", pad=10)
        axes[1, col].set_xlabel("DINO-C")
        for j, metric in enumerate(("DINO-S", "CSD Top-1 (%)"), start=1):
            ax = axes[j - 1, col]
            if col == 0:
                ax.set_ylabel(metric)
            for model, color, symbol in [("HELIOS-E", "#127e83", "o"), ("HELIOS-P", "#b94831", "s")]:
                # Connect samples by strength to retain non-monotonic segments.
                samples = np.array([results[k] for k in sorted(results)
                                    if k[0] == model and k[2] == split])
                ax.plot(samples[:, 0], samples[:, j], marker=symbol, color=color,
                        markersize=5, lw=1.7, label=model)
            for model, symbol in [("StyleGallery", "D"), ("Hist2Style", "^")]:
                values = results[model, "", split]
                ax.scatter(values[0], values[j], marker=symbol, color="#32415a", label=model)
            if split in matched:
                anchor = matched[split]
                ax.axvline(anchor[0], lw=.8, color="#777777", ls="--")
                ax.scatter(anchor[0], anchor[j], marker="o", s=85, color="#eda128",
                           edgecolor="white", linewidth=1, label="Matched HELIOS-P", zorder=5)
            ax.margins(.09, .13)
            ax.grid(alpha=.20)
            ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .94), w_pad=2)
    fig.savefig("operating_curves.pdf")
    plt.close(fig)


if __name__ == "__main__":
    table = read_results()
    matches = paired_matches(table)
    check_perceptual()
    plot_curves(table, matches)
