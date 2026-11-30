"""Hash-bound fixed-setting deployment points for the canonical Pareto plots."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


COLOR = "#ea580c"
EDGE = "#7c2d12"


def load_summary(repo: Path) -> dict:
    path = repo / "docs/performance/data/3060_deploy_summary.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "cleave_deploy_3060_plot_v1" or data.get("status") != "passed":
        raise ValueError("Deployment plot requires a passed final acceptance")
    acceptance = repo / data["acceptance_source"]
    if acceptance.is_file() and hashlib.sha256(acceptance.read_bytes()).hexdigest() != data["acceptance_sha256"]:
        raise ValueError("Deployment acceptance hash mismatch")
    for point in data["points"]:
        if (point["n_total"], point["n_cross"], point["n_same"]) != (750, 600, 150):
            raise ValueError("Deployment quality points require full Test750")
        source = repo / point["eval_source"]
        if source.is_file() and hashlib.sha256(source.read_bytes()).hexdigest() != point["eval_sha256"]:
            raise ValueError(f"Deployment evaluation hash mismatch: {source}")
    return data


def speed_points(summary: dict) -> list[dict]:
    timing = summary.get("timing")
    if not timing:
        return []
    if timing["source_contract"] != summary["source_contract"]:
        raise ValueError("Deployment speed and quality source contracts differ")
    out = []
    for point in summary["points"]:
        mode = "e_only" if point["branch"] == "E" else "e_to_p"
        for batch in (1, 4):
            row = timing["candidate"][f"{mode}_b{batch}"]["wall"]
            out.append({**point, "batch": batch, "ips": 1000 / row["per_img_p50_ms"],
                        "p50_ms": row["per_img_p50_ms"], "p95_ms": row["per_img_p95_ms"]})
    return out


def draw_static(summary: dict, axes, handles) -> None:
    from matplotlib.lines import Line2D

    if not summary:
        return
    for axis, key in zip(axes[:2], ("ds", "t1")):
        for point in summary["points"]:
            axis.scatter(point["dc"], point[key], marker="h", s=72, c=COLOR,
                         edgecolors=EDGE, linewidths=1.1, zorder=16)
    handles.append(Line2D([0], [0], color="none", marker="h", ms=7, mfc=COLOR, mec=EDGE,
                         label="3060 compile_ps quality: E .75 / P .72 only (warm speed: separate view)"))


def augment_html(document: str, summary: dict) -> str:
    """Overlay isolated markers; never connect the two settings into a curve."""
    if not summary:
        return document
    payload = {"points": summary["points"], "speed_points": speed_points(summary)}
    script = """
const DEPLOY3060 = __PAYLOAD__;
function drawDeploy3060(panel, yKey, isSpeed) {
  const rows = isSpeed ? DEPLOY3060.speed_points : DEPLOY3060.points;
  for (const point of rows) {
    const cx = panel.sx(point[isSpeed ? "ips" : "dc"]), cy = panel.sy(point[yKey]);
    const points = Array.from({length:6}, (_, i) => {
      const a = i * Math.PI / 3;
      return `${cx + 5.5 * Math.cos(a)},${cy + 5.5 * Math.sin(a)}`;
    }).join(" ");
    const mark = el("polygon", {points, fill:isSpeed && point.batch === 1 ? "none" : "#ea580c",
                                stroke:"#7c2d12", "stroke-width":1.4});
    mark.onmouseenter = () => {
      info.textContent = `[final_v2 / full750] ${point.label} | C=${point.dc.toFixed(5)} S=${point.ds.toFixed(5)} Top1=${point.t1.toFixed(2)}%`
        + (isSpeed ? ` | B${point.batch} warm CPU RGB→CPU RGB: ${point.p50_ms.toFixed(2)} / ${point.p95_ms.toFixed(2)} ms/img P50/P95` : " | fixed setting; no interpolated curve");
    };
    svg.appendChild(mark);
  }
}
""".replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False))
    document = document.replace("function renderTriptych() {", script + "\nfunction renderTriptych() {", 1)
    anchor = "    // External frontier dashed"
    if document.count(anchor) != 1:
        raise ValueError("Canonical triptych deployment overlay anchor changed")
    document = document.replace(anchor, '    if (!sp.isSpeed) drawDeploy3060({sx, sy}, yKey, false);\n' + anchor, 1)
    anchor = '    if (!isSpd) {\n      const v35 ='
    if document.count(anchor) != 1:
        raise ValueError("3060 panel deployment overlay anchor changed")
    document = document.replace(anchor, '    drawDeploy3060(panel, yK, isSpd);\n' + anchor, 1)
    legend = '<span class="lg-item"><span class="swatch" style="background:#ea580c"></span>compile_ps final_v2: E .75 / P .72 only; warm Host E2E B1/B4</span>'
    document = document.replace('  const spA = drawPanel(44, 22, 264, 242,',
                                '  legendEl.innerHTML += ' + json.dumps(legend) + ';\n  const spA = drawPanel(44, 22, 264, 242,', 1)
    return document


def save_focused(summary: dict, output: Path) -> None:
    """Readable fixed-point acceptance/latency figure beside the global plot."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if not summary or not summary.get("timing"):
        return
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    colors = {"E": "#0d9488", "P": "#ea580c"}
    for point in summary["points"]:
        gate = point["paired_gate"]["cross600"]
        baseline = {"dc": point["dc"] - gate["dino_c"]["delta"],
                    "ds": point["ds"] - gate["dino_s"]["delta"],
                    "t1": point["t1"] - gate["csd_top1_pp"]["delta"]}
        for axis, key in zip(axes[:2], ("ds", "t1")):
            axis.scatter(baseline["dc"], baseline[key], s=115, facecolors="none",
                         edgecolors=colors[point["branch"]], linewidths=1.5, zorder=3)
            axis.scatter(point["dc"], point[key], s=45, marker="h", c=colors[point["branch"]], zorder=4)
            axis.annotate(f'{point["branch"]} '+("l=.75" if point["branch"] == "E" else "s=.72"),
                          (point["dc"], point[key]), xytext=(8, -14 if point["branch"] == "E" else 8),
                          textcoords="offset points", color=colors[point["branch"]], fontsize=9)
    for index, point in enumerate(speed_points(summary)):
        mode = "e_only" if point["branch"] == "E" else "e_to_p"
        base = summary["timing"]["baseline"][f'{mode}_b{point["batch"]}']["wall"]["per_img_p50_ms"]
        axes[2].barh(index, base, height=.65, color="#cbd5e1")
        axes[2].barh(index, point["p50_ms"], height=.38, color=colors[point["branch"]])
        axes[2].text(base + 4, index, f'{base / point["p50_ms"]:.2f}x', va="center", fontsize=9)
    axes[2].set_yticks(range(4), ["E B1", "E B4", "P B1", "P B4"])
    axes[2].invert_yaxis()
    for axis, title, xlabel, ylabel in zip(axes, ("Full750: content vs style", "Full750: content vs target accuracy", "3060 warm Host E2E latency"),
            ("DINO-C ↑", "DINO-C ↑", "P50 ms/image ↓"), ("DINO-S ↑", "CSD Top-1 (%) ↑", "")):
        axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
        axis.grid(alpha=.22, linestyle="--")
        axis.set_axisbelow(True)
    axes[2].set_xlim(0, max(row["wall"]["per_img_p50_ms"] for row in summary["timing"]["baseline"].values()) * 1.24)
    fig.legend(handles=[Line2D([], [], marker="o", color="#64748b", markerfacecolor="none", linestyle="none", label="S3 baseline"),
                        Line2D([], [], marker="h", color=COLOR, linestyle="none", label="compile_ps; identical weights/solver/precision")],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, .99))
    fig.suptitle("RTX 3060: both 750-task non-inferiority gates passed", y=1.04, fontweight="bold")
    fig.text(.5, -.035, "Quality coordinates: Cross600; Same150 also passed. Two fixed settings only. CPU RGB→CPU RGB timing excludes file I/O and compile warm-up.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, .9))
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    svg = output.read_text(encoding="utf-8")
    output.with_suffix(".html").write_text(
        '<!doctype html><meta charset="utf-8"><title>3060 deployment acceptance</title>'
        '<style>body{margin:24px;font:15px system-ui;color:#172033;background:white}svg{width:100%;height:auto}'
        'code{font-size:13px}p{line-height:1.55;max-width:1100px}</style>'
        '<h1>RTX 3060 deployment: final_v2 accepted</h1>' + svg +
        '<p>Both independent E and P arms contain 750/750 tasks. All DINO-C, DINO-S, CSD Top-1, '
        'Same150 and LPIPS non-inferiority gates passed. The two fixed settings are E λ=.75 and P s=.72; '
        'this figure does not imply acceptance of every slider value. Warm latency includes H2D/D2H and '
        'excludes file I/O and compile warm-up.</p><p>Frozen-source manifest: <code>' +
        summary["source_contract"]["frozen_sha256"] + '</code></p>', encoding="utf-8")
