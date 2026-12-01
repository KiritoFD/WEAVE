"""Copy the paper's three-panel Pareto design and overlay the measured dense sweep."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

from docs.performance.plot_cleave_pareto import _collect_v36_reports
from exp.v32_nodino.plot_v32_pareto import EXTERNAL_BASELINES
from src.eval.pareto import frontier_indices, is_public_literature

COLORS = {"E": "#0d9488", "P": "#059669"}


def front(rows, x, y):
    return [rows[i] for i in frontier_indices([(p[x], p[y]) for p in rows])]


def composite(p):
    return math.log(p["dc"]) + 0.5 * (math.log(p["ds"]) + math.log(p["t1"] / 100))


def baselines():
    rows = []
    aliases = {"AesPA-Net": "AesPA", "Qwen-Img-2.1T": "Qwen-Img-2.1T"}
    for label, dc, ds, t1, sec, tier in EXTERNAL_BASELINES:
        name = label.split(" (")[0]
        rows.append(dict(name=name, dc=dc, ds=ds, t1=t1, ips=1 / sec, tier=tier,
                         literature=is_public_literature(aliases.get(name, name))))
    ledger = list(csv.DictReader((ROOT / "docs/performance/metrics.csv").open(encoding="utf-8-sig")))
    for name in ("AdaIN", "SaMST"):
        p = next(p for p in ledger if p["arm"] == name and p["protocol"] == "q2a_oracle_cross600")
        rows.append(dict(name=name, dc=float(p["dino_c"]), ds=float(p["dino_s"]),
                         t1=float(p["target_top1"]) * 100,
                         ips=1000 / float(p["ms_per_img"]) if p.get("ms_per_img") else None,
                         tier="light", literature=True))
    for p in rows:
        p["comp"] = composite(p)
    return rows


def render(source: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads(source.read_text(encoding="utf-8"))
    rows = []
    for p in data["points"]:
        assert p["n_total"] == 750 and p["same_bypass"] is False and p["decoder"] == "S10"
        assert p["scopes"]["cross600"]["n"] == 600 and p["scopes"]["same150"]["n"] == 150
        r = {"arm": p["arm"], "core": p["core"], "value": p["value"],
             **p["scopes"]["cross600"], "same": p["scopes"]["same150"]["t1"],
             "ips": 33.1 if p["core"] == "E" else 14.3}
        r["comp"] = composite(r)
        rows.append(r)
    assert len({p["arm"] for p in rows}) == len(rows)
    ext = baselines()
    one = _collect_v36_reports()["i2"]
    for p in one:
        p["comp"] = composite(p)
    counts = {c: sum(p["core"] == c for p in rows) for c in COLORS}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "svg.fonttype": "none", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    halo = [pe.withStroke(linewidth=2.5, foreground="white")]
    tips = []

    def label(ax, name, xy, offset, color="#0f172a", align="left", bold=False):
        ax.annotate(name, xy, xytext=offset, textcoords="offset points", ha=align,
                    fontsize=7, color=color, fontweight="bold" if bold else "normal",
                    path_effects=halo, zorder=20)

    offsets = {"StyleGallery": (6, 4), "StyleShot": (5, -6), "StyleID": (5, 3),
               "AesPA-Net": (-6, 8), "StyTr2": (-5, -12), "Seedream 4.5": (-6, -12),
               "Qwen-Img-2.1T": (-5, 8), "SaMAM": (-5, 7), "CUT": (5, -8),
               "Hist2Style": (-5, -9)}
    selected = {"E_l068", "E_l090", "P_s065", "P_s075", "P_s100", "P_s125", "P_s150"}
    for j, (ax, x, y) in enumerate(zip(axes, ("dc", "dc", "ips"), ("ds", "t1", "comp"))):
        literature = [p for p in ext if p["literature"] and p[x] is not None]
        fp = front(literature, x, y)
        artist, = ax.plot([p[x] for p in fp], [p[y] for p in fp], "--", color="#64748b", lw=1.6)
        artist.set_gid(f"external-front-{j}")
        for p in ext:
            if p[x] is None or (j == 2 and p["name"] in ("SaMST", "AdaIN")):
                continue
            commercial = not p["literature"]
            color = "#d97706" if commercial else "#7c3aed" if p["tier"] == "heavy" else "#0284c7"
            marker = "D" if commercial else "*" if p["name"] == "StyleGallery" else "^" if p["tier"] == "heavy" else "s"
            ax.scatter(p[x], p[y], marker=marker, s=125 if marker == "*" else 42,
                       c=color, edgecolors="#334155", linewidths=.6, zorder=8)
            if p["name"] in offsets:
                offset = (5, 4) if j == 2 else offsets[p["name"]]
                if j == 1 and p["name"] == "StyleGallery":
                    offset = (-8, -8)
                label(ax, p["name"].replace("Qwen-Img-2.1T", "Qwen-2.1T"), (p[x], p[y]), offset,
                      color, "right" if offset[0] < 0 else "left", p["name"] == "StyleGallery")
        for core, color in COLORS.items():
            pts = sorted((p for p in rows if p["core"] == core), key=lambda p: p["value"])
            raw = ax.scatter([p[x] for p in pts], [p[y] for p in pts], s=10, c=color, alpha=.28, zorder=4)
            raw.set_gid(f"raw-{core}-{j}")
            f = front(pts, x, y) if j < 2 else pts
            line, = ax.plot([p[x] for p in f], [p[y] for p in f], color=color, lw=2,
                           marker="o" if core == "P" else "D", markersize=2.3, zorder=9)
            line.set_gid(f"front-{core}-{j}")
            for p in pts:
                tips.append((ax, p[x], p[y], f"{p['arm']} | C={p['dc']:.4f}, S={p['ds']:.4f}, Top1={p['t1']:.2f}%, LPIPS={p['lpips']:.4f}, Same150={p['same']:.2f}%"))
                if p["arm"] in selected and j < 2:
                    shift = (-5, -11) if p["arm"] in ("E_l090", "P_s100") else (5, 8)
                    if p["arm"] == "P_s125":
                        shift = (5, -13)
                    label(ax, f"{core} {p['value']:.2f}", (p[x], p[y]), shift, color,
                          "right" if shift[0] < 0 else "left", True)
            if j == 2:
                best = max(pts, key=lambda p: p["comp"])
                label(ax, f"{core} {best['value']:.2f} ({best['comp']:.2f})", (best[x], best[y]),
                      (-5, 8) if core == "P" else (-5, -12), color, "right", True)
        envelope = front(rows, x, y)
        line, = ax.plot([p[x] for p in envelope], [p[y] for p in envelope], "--", color="#064e3b", lw=1.8, zorder=12)
        line.set_gid(f"envelope-{j}")
        ax.plot([p[x] for p in one], [p[y] for p in one], "-.", marker="v", c="#d97706", lw=1.4, ms=5, zorder=7)
        ax.grid(True, ls=":", alpha=.35)
        ax.tick_params(labelsize=8)
    for ax in axes[:2]:
        ax.set_xlim(.10, .95)
        ax.set_xlabel("DINO-C (Content Preservation) ↑", fontweight="bold")
    axes[0].set(ylim=(.24, .625), ylabel="DINO-S (Style Similarity) ↑", title="(a) Content vs. Style Similarity")
    axes[1].set(ylim=(-3, 100), ylabel="CSD Top-1 Accuracy (%) ↑", title="(b) Content vs. Style Specificity")
    for ax, floor, text in ((axes[0], .3633, "IDT floor (0.363)"), (axes[1], .5, "IDT floor (0.5%)")):
        ax.axhline(floor, ls="--", lw=1, c="#ef4444", alpha=.7)
        label(ax, text, (.13, floor), (0, 5), "#b91c1c")
    axes[2].set_xscale("log")
    axes[2].set(xlim=(.022, 80), ylim=(-2.65, -.88),
                xlabel="Reported warm RGB→RGB speed (img/s, log) ↑",
                ylabel="ln(C) + ½[ln(S) + ln(Top-1 / 100)] ↑",
                title="(c) Speed vs. Balanced Composite")
    handles = [Line2D([], [], c=COLORS["E"], marker="D", ms=4, label=f"E-Core: {counts['E']}/76 dense points"),
               Line2D([], [], c=COLORS["P"], marker="o", ms=4, label=f"E→A3→P: {counts['P']}/91 dense points"),
               Line2D([], [], c="#064e3b", ls="--", label="Closed-set E∪P envelope"),
               Line2D([], [], c="#d97706", ls="-.", marker="v", label="CLEAVE-One (open reference; paper points)"),
               Line2D([], [], c="#7c3aed", marker="^", ls="", label="Heavy research baselines"),
               Line2D([], [], c="#0284c7", marker="s", ls="", label="Lightweight research baselines"),
               Line2D([], [], c="#d97706", marker="D", ls="", label="Commercial / foundation references"),
               Line2D([], [], c="#64748b", ls="--", label="External literature frontier")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .92), ncol=4, fontsize=8,
               frameon=True, edgecolor="#cbd5e1")
    fig.suptitle(f"Cross600 — Dense E/P Pareto Envelope and Paper Baselines ({len(rows)}/167 scored points)",
                 y=.99, fontsize=13, fontweight="bold")
    fig.text(.5, .025, "All measured points shown; lines join non-dominated observations (no smoothing). "
             "Speed axis reuses paper measurements: E/P 33.1/14.3 img/s @4090; not this 4070 sweep's throughput.",
             ha="center", fontsize=7.6, color="#475569")
    fig.subplots_adjust(left=.055, right=.985, bottom=.16, top=.72, wspace=.28)
    stem = out / "cleave_pareto_dense"
    fig.savefig(stem.with_suffix(".svg"))
    # Native SVG hover targets preserve vector output and identify every measured knob.
    ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", ns)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    tree = ET.parse(stem.with_suffix(".svg"))
    svg = tree.getroot()
    scale = 72 / fig.dpi
    for ax, x, y, tip in tips:
        px, py = ax.transData.transform((x, y))
        circle = ET.SubElement(svg, f"{{{ns}}}circle", cx=str(px * scale),
                               cy=str(fig.get_figheight() * 72 - py * scale), r="3", fill="transparent")
        ET.SubElement(circle, f"{{{ns}}}title").text = tip
    tree.write(stem.with_suffix(".svg"), encoding="utf-8", xml_declaration=True)
    svg_text = ET.tostring(svg, encoding="unicode")
    html = """<!doctype html><html><meta charset="utf-8"><style>
    body{margin:0}svg{width:100%;height:auto}button{background:var(--secondary);color:var(--foreground);border:1px solid var(--border);border-radius:var(--radius);padding:6px 12px;cursor:pointer}
    </style><body><button onclick="document.querySelectorAll('[id^=raw-]').forEach(x=>x.style.display=x.style.display==='none'?'':'none')">Toggle raw points</button>""" + svg_text + "</body></html>"
    stem.with_suffix(".html").write_text(html, encoding="utf-8")
    snapshot = {"source": str(source.relative_to(ROOT)), "source_utc": data["status"]["utc"],
                "counts": counts, "points": rows, "baselines": ext, "one_shot": one,
                "speed_note": "Historical paper speed, not newly benchmarked per dense point.",
                "frontiers": {y: {c: [p["arm"] for p in front([p for p in rows if c == "union" or p["core"] == c], "dc", y)]
                                  for c in ("E", "P", "union")} for y in ("ds", "t1")}}
    (out / "data.json").write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    status = data["status"]
    report = [
        "# Dense E/P Pareto Sweep on the Paper Baseline Figure", "",
        f"Scored {len(rows)}/167 dense settings: E {counts['E']}/76, P {counts['P']}/91. "
        f"Last ledger update: {status['utc']}. State: {status['state']}.", "",
        "The left and middle panels show every scored Cross600 point, separate measured E/P tracks, "
        "the per-core non-dominated frontiers, and the joint closed-set envelope. Lines connect observed "
        "settings only; no smoothing or interpolation is used. The right panel retains the paper's "
        "log-composite-versus-reported-speed view. Dense settings inherit the paper's reported E/P "
        "speeds (33.1/14.3 img/s); they were not re-benchmarked during this 4070 sweep.", "",
        "External baseline coordinates are carried over from the paper figure and its source ledger. "
        "Open-reference CLEAVE-One results remain a separate task formulation. Published baseline "
        "coverage and speed protocols differ; visual proximity is descriptive, not a paired test or a "
        "claim of strict superiority.", "",
        "Source rows were checked for 750 outputs, 600 Cross600 and 150 Same150 tasks, S10 decoding, "
        "and no Same150 bypass.", "",
        "| Branch | scored | Best log-composite point | DINO-C | DINO-S | Top-1 | LPIPS | Same150 Top-1 |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for core in ("E", "P"):
        best = max((p for p in rows if p["core"] == core), key=lambda p: p["comp"])
        report.append(f"| {core}-Core | {counts[core]}/{76 if core == 'E' else 91} | `{best['arm']}` | "
                      f"{best['dc']:.4f} | {best['ds']:.4f} | {best['t1']:.2f}% | "
                      f"{best['lpips']:.4f} | {best['same']:.2f}% |")
    report += ["", "| Branch | Highest Cross600 Top-1 point | DINO-C | DINO-S | Top-1 | LPIPS | Same150 Top-1 |",
               "|---|---|---:|---:|---:|---:|---:|"]
    for core in ("E", "P"):
        best = max((p for p in rows if p["core"] == core), key=lambda p: p["t1"])
        report.append(f"| {core}-Core | `{best['arm']}` | {best['dc']:.4f} | {best['ds']:.4f} | "
                      f"{best['t1']:.2f}% | {best['lpips']:.4f} | {best['same']:.2f}% |")
    report += ["", "Files: `cleave_pareto_dense.svg`, `.html`, and `data.json`; the JSON contains "
               "per-point values, baseline coordinates and frontier membership. The output folder "
               "keeps only this sweep's evidence and vector view; reference figures stay in their canonical source location.", ""]
    (out / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    plt.close(fig)
    print(json.dumps({"out": str(stem), "counts": counts, "best_composite":
                      {c: max((p for p in rows if p["core"] == c), key=lambda p:p["comp"])["arm"] for c in COLORS}}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "runs/dense_knob_paper_local_20261130/results.json")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/performance/dense_knob")
    args = parser.parse_args()
    render(args.results.resolve(), args.out.resolve())
