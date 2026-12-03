"""Append isolated R6.1 training results to the canonical Pareto artifacts."""
from __future__ import annotations

import base64
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from src.eval.pareto import frontier_indices
from src.eval.reporting.r6_checkpoint_curve import build_curve
from src.eval.reporting.r6_continuation import load_points as load_e_points


MATRIX = "r6-1-canonical-matrix"
CURVE = "r6-1-checkpoint-curve"
SVG_BEGIN = "<!-- R6_1_CANONICAL_BEGIN "
SVG_END = "<!-- R6_1_CANONICAL_END -->"
HTML_BEGIN = "<!-- R6_1_CANONICAL_HTML_BEGIN -->"
HTML_END = "<!-- R6_1_CANONICAL_HTML_END -->"
ARM_MARKERS = ("o", "s", "^", "D", "v", "P", "<", ">", "h", "8", "p", "*",
               "X", "d", "H", "1", "2", "3")
ROUTES = {"P": ("#c2410c", "E→P→S10; six-step A3-start sampler"),
          "E": ("#2563eb", "native E→S10; direct E forward")}
LINE_STYLES = {("P", "fixed_996"): "-", ("P", "ramp_998"): "--",
               ("E", "fixed_994"): "-", ("E", "fixed_996"): "--"}


def _matrix_points(snapshot: dict, snapshot_path: Path, continuation_path: Path) -> tuple[list[dict], int, int]:
    protocol = snapshot["protocol"]
    if (protocol["name"], protocol["decoder"], protocol["same_bypass"], protocol["counts"]) != (
            "test750", "S10", False, {"total": 750, "cross": 600, "same": 150}):
        raise ValueError("R6.1 matrix requires full Test750, S10, and no Same150 bypass")
    raw_points = snapshot["points"]
    expected_p_arms = {arm["arm"] for arm in snapshot["arms"] if arm["core"] == "P"}
    p_points = []
    for point in raw_points:
        if point["arm"] in expected_p_arms and not point["wrong_target"]:
            if (point["n_total"], point["n_cross"], point["n_same"]) != (750, 600, 150):
                raise ValueError(f"incomplete R6.1 P point: {point['arm']} {point['level_label']}")
            p_points.append({"arm": point["arm"], "route": "P", "ema": point["ema"],
                             "level": point["level"], "step": point["step"],
                             "c": point["cross600_dino_c"], "s": point["cross600_dino_s"],
                             "q": point["cross600_composite_dino_lse"],
                             "top1": point["cross600_target_top1"], "lpips": point["cross600_lpips"],
                             "same_top1": point["same150_target_top1"], "sha256": point["eval_sha256"]})
    continuation = json.loads(continuation_path.read_text(encoding="utf-8"))
    training_steps = {arm["arm"]: arm["steps"] for arm in snapshot["arms"]}
    training_steps.update({arm["arm"]: arm["steps"] for arm in continuation["arms"]})
    e_points = [{"arm": point["arm"], "route": "E", "ema": point["ema"], "level": point["level"],
                 "step": training_steps[point["arm"]], "c": point["c"], "s": point["s"], "q": point["lse"],
                 "top1": point["top1"], "lpips": point["lpips"],
                 "same_top1": point["same_top1"], "sha256": point["sha256"]}
                for point in load_e_points(snapshot_path, continuation_path)]
    if len(expected_p_arms) != 6 or {p["arm"] for p in p_points} != expected_p_arms:
        raise ValueError("R6.1 P points do not match the six completed training arms")
    if len(p_points) != 36 or len(e_points) != 72:
        raise ValueError(f"expected 36 formal P and 72 formal E points; got {len(p_points)} and {len(e_points)}")
    if {p["sha256"] for p in p_points} & {p["sha256"] for p in e_points}:
        raise ValueError("formal P and E result sets share an evaluation SHA")
    points = p_points + e_points
    if len({point["sha256"] for point in points}) != len(points):
        raise ValueError("duplicate R6.1 evaluation SHA in canonical quality points")
    matrix_controls = [point["eval_sha256"] for point in raw_points if point["wrong_target"]]
    if len(matrix_controls) != 16:
        raise ValueError(f"expected 16 formal matrix wrong-target controls; got {len(matrix_controls)}")
    continuation_controls = continuation["summary"]["omitted_wrong_target_control_points"]
    if continuation_controls != 24:
        raise ValueError(f"expected 24 continuation wrong-target controls; got {continuation_controls}")
    continuation_control_sha = [point["sha256"] for arm in continuation["arms"]
                                 for point in arm["points"] if point["wrong"]]
    if len(continuation_control_sha) != 20:
        raise ValueError(f"expected 20 new E wrong-target controls; got {len(continuation_control_sha)}")
    if len(set(matrix_controls) | set(continuation_control_sha)) != 36:
        raise ValueError("R6.1 matrix and E-continuation control evaluations are not unique")
    return points, 36, continuation_controls


def _matrix_figure(points: list[dict]):
    arms = sorted({point["arm"] for point in points})
    if len(arms) != len(ARM_MARKERS):
        raise ValueError(f"expected 18 R6.1 training arms; got {len(arms)}")
    markers = dict(zip(arms, ARM_MARKERS))
    colors = {route: ROUTES[route][0] for route in ROUTES}
    titles = {}
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "r6.1-canonical", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.65))
        for panel, (ax, metric, ylabel, title) in enumerate(zip(
                axes, ("s", "top1"), ("DINO-S ↑", "CSD Top-1 ↑"),
                ("DINO-C vs DINO-S", "DINO-C vs CSD Top-1"))):
            for route, style in (("P", ":"), ("E", (0, (2, 2)))):
                route_points = [point for point in points if point["route"] == route]
                coordinates = [(point["c"], point[metric]) for point in route_points]
                front = frontier_indices(coordinates)
                ax.plot(*zip(*(coordinates[index] for index in front)), color=colors[route], linestyle=style,
                        lw=1.6, zorder=2)
            for arm in arms:
                for route, ema in LINE_STYLES:
                    series = sorted((point for point in points
                                     if point["arm"] == arm and point["route"] == route and point["ema"] == ema),
                                    key=lambda point: point["level"])
                    if not series:
                        continue
                    ax.plot([p["c"] for p in series], [p[metric] for p in series], color=colors[route],
                            ls=LINE_STYLES[route, ema], lw=1.0, alpha=0.52, zorder=2.5)
                    for point in series:
                        gid = f"r61-matrix-{panel}-{len(titles)}"
                        ax.plot(point["c"], point[metric], ls="none", marker=markers[arm], ms=5,
                                color=colors[route], zorder=3, gid=gid)
                        setting = "λ" if route == "E" else "strength"
                        titles[gid] = (
                            f"{arm} · {ROUTES[route][1]} · {ema} · {setting}={point['level']:.2f}"
                            f" | C={point['c']:.5f} | S={point['s']:.5f} | Q={point['q']:.5f}"
                            f" | Top-1={point['top1']:.2%} | LPIPS={point['lpips']:.5f}"
                            f" | Same150 Top-1={point['same_top1']:.2%} | eval SHA256={point['sha256']}"
                        )
            ax.set(xlabel="DINO-C ↑", ylabel=ylabel, title=title)
            ax.grid(alpha=0.2)
        axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        arm_handles = [Line2D([], [], color="#475569", marker=markers[arm], ls="none", ms=5, label=arm)
                       for arm in arms]
        route_handles = [Line2D([], [], color=colors[route], ls=style, label=f"{route} · {ema}")
                         for (route, ema), style in LINE_STYLES.items()]
        route_handles.extend((Line2D([], [], color=colors["P"], ls=":", label="P-only internal frontier"),
                              Line2D([], [], color=colors["E"], ls=(0, (2, 2)), label="native E-only internal frontier")))
        fig.legend(handles=arm_handles, loc="lower center", bbox_to_anchor=(0.5, 0.115), ncol=6,
                   frameon=False, fontsize=7.5)
        fig.legend(handles=route_handles, loc="lower center", bbox_to_anchor=(0.5, 0.045), ncol=5,
                   frameon=False, fontsize=8)
        fig.subplots_adjust(left=0.075, right=0.99, top=0.85, bottom=0.31, wspace=0.24)
        fig.suptitle("R6.1 formal matrix · Cross600 / correct-target points", y=0.97)
    return fig, titles


def _svg_with_titles(path: Path, titles: dict[str, str]) -> str:
    svg = path.read_text(encoding="utf-8")
    for gid, title in titles.items():
        tag = f'<g id="{gid}">'
        if tag not in svg:
            raise ValueError(f"Matplotlib SVG point group missing: {gid}")
        svg = svg.replace(tag, f"{tag}<title>{escape(title)}</title>", 1)
    prefix = path.stem.replace("-", "_") + "_"
    for gid in sorted(re.findall(r'id="([^"]+)"', svg), key=len, reverse=True):
        svg = svg.replace(f'id="{gid}"', f'id="{prefix}{gid}"').replace(f'#{gid}', f'#{prefix}{gid}')
    return svg


def _inline_svg(svg: str) -> str:
    svg = re.sub(r"^\s*<\?xml.*?\?>\s*", "", svg, count=1, flags=re.S)
    return re.sub(r"<!DOCTYPE.*?>\s*", "", svg, count=1, flags=re.I | re.S)


def _write(path: Path, text: str) -> None:
    if not path.is_file() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def _append_svg(svg_path: Path, panels: list[tuple[str, str]]) -> None:
    vector = svg_path.read_text(encoding="utf-8")
    marked = re.search(re.escape(SVG_BEGIN) + r"(.*?) -->.*?" + re.escape(SVG_END), vector, flags=re.S)
    root = re.search(r"<svg\b[^>]*>", vector)
    if not root:
        raise ValueError("canonical Pareto SVG has no root")
    if marked:
        if vector.count(SVG_BEGIN) != 1 or vector.count(SVG_END) != 1:
            raise ValueError("duplicate or incomplete canonical R6.1 SVG markers")
        metadata = json.loads(marked[1])
        vector = vector[:marked.start()] + vector[marked.end():]
        root = re.search(r"<svg\b[^>]*>", vector)
        header = re.sub(r'viewBox="[^"]+"', f'viewBox="{metadata["viewbox"]}"', root.group())
        header = re.sub(r'height="[^"]+"', f'height="{metadata["height"]}"', header)
        vector = vector[:root.start()] + header + vector[root.end():]
        root = re.search(r"<svg\b[^>]*>", vector)
    header = root.group()
    viewbox = re.search(r'viewBox="([^"]+)"', header)
    height = re.search(r'height="([^"]+)"', header)
    if not viewbox or not height:
        raise ValueError("canonical Pareto SVG needs viewBox and height")
    x, y, width, original_height = map(float, viewbox[1].split())
    if (x, y) != (0.0, 0.0):
        raise ValueError("unexpected canonical Pareto SVG origin")
    metadata = {"viewbox": viewbox[1], "height": height[1]}
    unit = re.sub(r"[\d.]+", "", height[1])
    fragments, cursor = [], original_height
    for panel_id, panel_svg in panels:
        panel_root = re.search(r"<svg\b[^>]*>", panel_svg)
        panel_vb = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', panel_root.group())
        if not panel_vb:
            raise ValueError(f"R6.1 panel SVG has no viewBox: {panel_id}")
        panel_width, panel_height = map(float, panel_vb.groups())
        scale = width / panel_width
        encoded = base64.b64encode(panel_svg.encode("utf-8")).decode("ascii")
        fragments.append(f'<g id="{panel_id}" transform="translate(0 {cursor:g}) scale({scale:.12g})">'
                         f'<image width="{panel_width:g}" height="{panel_height:g}" '
                         f'xlink:href="data:image/svg+xml;base64,{encoded}"/></g>')
        cursor += panel_height * scale + 18 * scale
    updated_header = header.replace(viewbox[0], f'viewBox="0 0 {width:g} {cursor:g}"')
    updated_header = updated_header.replace(height[0], f'height="{cursor:g}{unit}"')
    vector = vector[:root.start()] + updated_header + vector[root.end():]
    marker = SVG_BEGIN + json.dumps(metadata, separators=(",", ":")) + " -->"
    vector = vector.replace("</svg>", marker + "".join(fragments) + SVG_END + "</svg>", 1)
    _write(svg_path, vector)


def render(repo: Path, fig_dir: Path) -> dict:
    repo, fig_dir = Path(repo), Path(fig_dir)
    matrix_path = repo / "docs/performance/data/r6_1_matrix_snapshot.json"
    continuation_path = repo / "docs/performance/data/r6_1_e_continuation_20261203.json"
    curve_path = repo / "docs/performance/data/r6_1_p_checkpoint_curve_test750.json"
    snapshot = json.loads(matrix_path.read_text(encoding="utf-8"))
    points, unique_controls, _ = _matrix_points(snapshot, matrix_path, continuation_path)
    output = fig_dir / "r6_1_training"
    output.mkdir(parents=True, exist_ok=True)
    matrix_fig, matrix_titles = _matrix_figure(points)
    matrix_svg_path = output / "r6_1_canonical_matrix.svg"
    matrix_fig.savefig(matrix_svg_path, metadata={"Date": None})
    plt.close(matrix_fig)
    matrix_svg = _svg_with_titles(matrix_svg_path, matrix_titles)
    matrix_caption = (
        f"R6.1 formal matrix: 108 correct-target points across 18 arms (36 P + 72 E); "
        f"{unique_controls} unique wrong-target controls excluded (four baseline controls recur in both ledgers). "
        "All are frozen Test750 / Cross600, S10, Same150 bypass=false; one seed, point estimates only. "
        "P is the six-step A3→P→S10 sampler; native E directly predicts and decodes through S10. "
        "Dashed internal envelopes are computed separately for P and native E, not merged with each other, "
        "production, external-literature, or holdout frontiers."
    )
    panels = [(MATRIX, matrix_svg)]
    captions = [(MATRIX, "R6.1 · Formal matrix", matrix_caption,
                 "r6_1_training/r6_1_canonical_matrix.svg")]
    if curve_path.is_file():
        curve_path_stat = curve_path.stat()
        curve_bytes = curve_path.read_bytes()
        if (curve_path_stat.st_size, curve_path_stat.st_mtime_ns) != (
                curve_path.stat().st_size, curve_path.stat().st_mtime_ns):
            raise ValueError("checkpoint curve ledger changed while preparing the snapshot")
        curve = json.loads(curve_bytes)
        config = json.loads((repo / "configs/training/r6_1_checkpoint_curve.json").read_text(encoding="utf-8"))
        dense_steps = config["dense_steps"]
        planned_new = (len(range(dense_steps[0], dense_steps[1] + 1, dense_steps[2]))
                       * len(config["dense_strengths"])
                       + len(config["formal_endpoints"])
                       + sum(len(steps) for steps in config["matched_steps"].values()))
        planned_reuses = sum(len(evals) + 1 for evals in config["reusable_formal_evals"].values())
        curve_metadata = curve.get("snapshot", {
            "captured_utc": datetime.fromtimestamp(curve_path_stat.st_mtime, tz=timezone.utc).isoformat(),
            "planned_new": planned_new, "planned_reuses": planned_reuses,
            "source_ledger_sha256": sha256(curve_bytes).hexdigest(),
            "worker_observed": "ledger snapshot only; active worker status not present in file",
            "exit_code": "unknown from raw ledger snapshot"})
        if (curve_metadata["planned_new"] != planned_new or curve_metadata["planned_reuses"] != planned_reuses):
            raise ValueError("checkpoint curve snapshot plan differs from the frozen config")
        dense_steps = sorted(checkpoint["step"] for checkpoint in curve["checkpoints"] if checkpoint["micro"] == 256)
        formal_checkpoints = sorted(checkpoint["id"] for checkpoint in curve["checkpoints"] if checkpoint["micro"] == 128)
        if (("dense_completed" in curve_metadata and curve_metadata["dense_completed"] != len(dense_steps))
                or ("dense_steps_observed" in curve_metadata
                    and sorted(curve_metadata["dense_steps_observed"]) != dense_steps)):
            raise ValueError("checkpoint curve metadata does not match the captured ledger")
        if (("formal_completed" in curve_metadata and curve_metadata["formal_completed"] != len(formal_checkpoints))
                or ("formal_checkpoints_observed" in curve_metadata
                    and sorted(curve_metadata["formal_checkpoints_observed"]) != formal_checkpoints)):
            raise ValueError("formal checkpoint completion metadata does not match the captured ledger")
        curve_fig, curve_titles, curve_caption = build_curve(curve, snapshot["points"], curve_metadata)
        curve_svg_path = output / "r6_1_p_checkpoint_curve.svg"
        curve_fig.savefig(curve_svg_path, metadata={"Date": None})
        plt.close(curve_fig)
        curve_svg = _svg_with_titles(curve_svg_path, curve_titles)
        panels.append((CURVE, curve_svg))
        captions.append((CURVE, "R6.1 · P checkpoint trajectory", curve_caption,
                         "r6_1_training/r6_1_p_checkpoint_curve.svg"))

    sections = []
    for panel_id, title, caption, link in captions:
        svg = next(svg for key, svg in panels if key == panel_id)
        sections.append(f'<section id="{panel_id}"><h2>{escape(title)}</h2><p>{escape(caption)}</p>'
                        f'{_inline_svg(svg)}<p><a href="{escape(link)}">Open standalone vector SVG</a></p></section>')
    standalone = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
                  '<meta name="viewport" content="width=device-width, initial-scale=1">'
                  '<title>R6.1 canonical research panels</title>'
                  '<style>body{margin:1rem auto;padding:0 1rem;max-width:80rem;font:1rem system-ui}'
                  'svg{display:block;width:100%;height:auto}section{margin:2rem 0}p{line-height:1.5}</style>'
                  '</head><body><h1>R6.1 · Isolated training research panels</h1>'
                  + "\n".join(sections) + '</body></html>')
    standalone_path = fig_dir / "r6_1_canonical.html"
    _write(standalone_path, standalone)

    canonical_html = fig_dir / "cleave_pareto_latest.html"
    canonical_svg = fig_dir / "cleave_pareto_latest.svg"
    document = canonical_html.read_text(encoding="utf-8")
    if document.count(HTML_BEGIN) > 1 or document.count(HTML_END) > 1:
        raise ValueError("duplicate or incomplete canonical R6.1 HTML markers")
    curve_link = (' · <a href="r6_1_training/r6_1_p_checkpoint_curve.svg">P checkpoint SVG</a>'
                  if curve_path.is_file() else "")
    section = (HTML_BEGIN + '<section id="r6-1-canonical-results" style="margin-top:24px">'
               '<h2>R6.1 · Formal training matrix and P checkpoint trajectory</h2>'
               '<p>Isolated research results; internal frontiers are not merged with production, deployment, '
               'external methods, or independent holdout results.</p>'
               '<iframe title="R6.1 canonical research panels" src="r6_1_canonical.html" loading="lazy" '
               'style="width:100%;height:1540px;border:0;background:white"></iframe>'
               '<p><a href="r6_1_canonical.html">Open the interactive R6.1 panel</a> · '
               '<a href="r6_1_training/r6_1_canonical_matrix.svg">Formal matrix SVG</a>'
               + curve_link + '</p></section>' + HTML_END)
    if HTML_END in document and HTML_BEGIN not in document:
        raise ValueError("canonical R6.1 HTML section markers are incomplete")
    if HTML_BEGIN in document:
        document = re.sub(re.escape(HTML_BEGIN) + r".*?" + re.escape(HTML_END),
                          lambda _: section, document, flags=re.S)
    else:
        if "</body>" not in document:
            raise ValueError("canonical Pareto HTML has no closing body")
        document = document.replace("</body>", section + "\n</body>", 1)
    _write(canonical_html, document)
    _append_svg(canonical_svg, panels)
    result = {"formal_correct_points": len(points), "formal_wrong_controls_excluded": unique_controls,
              "training_arms": len({point["arm"] for point in points}),
              "checkpoint_curve_included": curve_path.is_file(), "canonical_html": str(canonical_html),
              "canonical_svg": str(canonical_svg), "interactive_panel": str(standalone_path)}
    print(json.dumps(result, ensure_ascii=False))
    return result
