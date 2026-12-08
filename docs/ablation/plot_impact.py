"""Plot accepted A4 effects against the same 4B baseline at matched content."""

import json
from pathlib import Path

import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "data/A4_summary.json").read_text(encoding="utf-8"))
matched = data["paired_vs_anchor"]["matched_content"]["targets"]
arms = [
    ("a4_1b", "1B", "#c0392b"),
    ("a4_2b_joint", "2B", "#d97721"),
    ("a4_3b_nowsp", "3B", "#bd9a17"),
    ("a4_k1_mean", "K1 mean", "#087e6e"),
    ("a4_no_phi", "no phi", "#3575a0"),
    ("a4_no_q32", "Q32 off", "#7256a8"),
    ("a4_no_struct", "Q32/Y16/flags off", "#169ab1"),
    ("a4_no_y16", "Y16 off", "#6c7a89"),
]
fig, ax = plt.subplots(figsize=(9.4, 5.5), layout="constrained")
for index, (key, label, color) in enumerate(arms):
    xs, ys, lows, highs = [], [], [], []
    for content in (0.50, 0.55, 0.61):
        row = matched[f"C={content:.2f}"]["arms"][key]
        assert row["status"] == "ok" and row["valid_bootstraps"] == 2000
        y = row["estimate"]["target_top1"]
        lo, hi = row["ci95"]["target_top1"]
        xs.append(content + (index - 3.5) * 0.0009)
        ys.append(y)
        lows.append(y - lo)
        highs.append(hi - y)
    ax.errorbar(xs, ys, yerr=[lows, highs], fmt="o", color=color,
                capsize=2, markersize=5, label=label, linewidth=1)
ax.axhline(0, color="#25313c", linewidth=1)
ax.set_xticks((0.50, 0.55, 0.61))
ax.set_xticklabels(("0.50", "0.55", "0.61"))
ax.set_xlabel("Matched DINO-C (same content level)")
ax.set_ylabel("Cross600 CSD Top-1 change vs 4B (pp)")
ax.set_title("A4 frozen-checkpoint ablations | 150 source clusters, 2,000 bootstrap draws")
ax.grid(axis="y", alpha=0.25)
ax.legend(ncol=4, fontsize=8, loc="lower right")
out = HERE / "figures/impact_matched_content"
fig.savefig(out.with_suffix(".png"), dpi=180)
fig.savefig(out.with_suffix(".svg"))

fig, ax = plt.subplots(figsize=(8.8, 5.7), layout="constrained")
for name, label, color in (("disable_gan_with_swd", "GAN off", "#c0392b"),
                           ("disable_swd_with_gan", "SWD off", "#087e6e")):
    for seed, marker in ((42, "o"), (43, "s")):
        source = HERE / f"data/trained/b1_seed{seed}_batch32/factorial.json"
        effects = json.loads(source.read_text(encoding="utf-8"))
        for suffix in ("e_l050", "e_l075", "e_l090", "e_l100", "p_s100"):
            effect = effects[f"online_{suffix}"]["scopes"]["cross600"][name]
            x = effect["dino_c"]["delta"]
            y = effect["target_top1"]["delta"]
            ax.scatter(x, y, color=color, marker=marker, s=62,
                       label=f"{label}, seed {seed}" if suffix == "e_l050" else None)
            if suffix in ("e_l090", "e_l100", "p_s100"):
                ax.annotate(suffix.replace("e_l", "E ").replace("p_s", "P "),
                            (x, y), xytext=(4, 3), textcoords="offset points", fontsize=7)
ax.axhline(0, color="#25313c", linewidth=1)
ax.axvline(0, color="#25313c", linewidth=1)
ax.set_xlabel("Change in DINO-C vs full (positive = more content)")
ax.set_ylabel("Cross600 CSD Top-1 change vs full (pp)")
ax.set_title("B1 online E training | matched arm within seed, batch32")
ax.grid(alpha=0.25)
ax.legend(fontsize=8, loc="lower left")
out = HERE / "figures/impact_b1_training"
fig.savefig(out.with_suffix(".png"), dpi=180)
fig.savefig(out.with_suffix(".svg"))
