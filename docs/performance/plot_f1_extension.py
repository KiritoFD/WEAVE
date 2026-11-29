"""Independent fresh F1 plots; never merge these points with Cross600/old holdout.

The report producer validates complete unified evaluations. This small consumer
checks the exported point contract and locally readable source SHA256 values;
remote evaluation paths stay unchanged and explicitly retain producer provenance.
"""
from __future__ import annotations

import hashlib
import html
import json
import math
from pathlib import Path
import re
import sys

REPO = Path(__file__).resolve().parents[2]
SCHEMA = "f1_fresh_pareto_v1"
DATASET = "f1_fresh_artist_holdout750"
EXTERNAL_ARMS = frozenset({"F1_StyleGallery", "F1_StyTr2", "F1_AesPA"})
BRANCHES = ("E", "P", "One", "external", "control")
COLORS = {"E": "#0d9488", "P": "#059669", "One": "#7c3aed",
          "external": "#d97706", "control": "#64748b"}
BEGIN = "<!-- F1_FRESH_PARETO_BEGIN -->"
END = "<!-- F1_FRESH_PARETO_END -->"
SHA256 = re.compile(r"[0-9a-f]{64}")


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _number(value, field, low=None, high=None):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or (low is not None and value < low)
            or (high is not None and value > high)):
        raise ValueError(f"F1 {field}: require a finite number in [{low}, {high}]")
    return float(value)


def load_points(path):
    """Validate compact producer output without inventing missing measurements."""
    path = Path(path)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if payload.get("schema") != SCHEMA or payload.get("dataset") != DATASET:
        raise ValueError("F1 requires its fresh schema/dataset; old Holdout/Cross600 are separate")
    source_points = payload.get("points")
    if not isinstance(source_points, list):
        raise ValueError("F1 points must be a list")
    points, arms, evaluators, verified = [], set(), set(), {}
    for raw in source_points:
        point = dict(raw)
        for field in ("arm", "label", "branch"):
            if not isinstance(point.get(field), str) or not point[field].strip():
                raise ValueError(f"F1 missing {field}")
        if point["arm"] in arms:
            raise ValueError(f"F1 duplicate arm: {point['arm']}")
        arms.add(point["arm"])
        if point["branch"] not in BRANCHES:
            raise ValueError(f"F1 unknown branch: {point['branch']}")
        for field, expected in (("n_total", 750), ("n_cross", 750), ("n_same", 0)):
            if type(point.get(field)) is not int or point[field] != expected:
                raise ValueError(f"F1 {field} must be exactly integer {expected}")
        if type(point.get("control")) is not bool:
            raise ValueError("F1 control must be a boolean")
        point["control"] = point["control"] or point["arm"].endswith("wrong")
        if point["control"]:
            point["branch"] = "control"
        elif ((point["branch"] == "external") != (point["arm"] in EXTERNAL_ARMS)
              or point["branch"] == "control"):
            raise ValueError("F1 external provenance requires an exact reviewed external arm")
        for field in ("dc", "ds"):
            point[field] = _number(point.get(field), field, -1, 1)
        point["t1"] = _number(point.get("t1"), "Top-1 percent", 0, 100)
        point["lpips"] = _number(point.get("lpips"), "LPIPS", 0)
        for field in ("inst_dino_s", "inst_csd"):
            if field in point:
                point[field] = _number(point[field], field, -1, 1)
        evaluator = point.get("evaluator_hash")
        if not isinstance(evaluator, str) or SHA256.fullmatch(evaluator) is None:
            raise ValueError("F1 evaluator_hash must be SHA256")
        evaluators.add(evaluator)
        source = point.get("source")
        if (not isinstance(source, dict) or not isinstance(source.get("path"), str)
                or not source["path"].strip() or not isinstance(source.get("sha256"), str)
                or SHA256.fullmatch(source["sha256"]) is None):
            raise ValueError("F1 source requires its original path and SHA256")
        source_path = Path(source["path"])
        if not source_path.is_absolute():
            source_path = REPO / source_path
        if source_path.is_file():
            key = str(source_path)
            if key not in verified:
                verified[key] = _sha(source_path)
            if verified[key] != source["sha256"]:
                raise ValueError(f"F1 source SHA256 differs: {source['path']}")
            point["source_verification"] = "local_file_sha256_verified"
        else:
            point["source_verification"] = "remote_source_verified_by_report_producer"
        points.append(point)
    if len(evaluators) > 1:
        raise ValueError("F1 points must share one evaluator_hash")
    return {**payload, "points": points, "points_source": str(path),
            "points_sha256": _sha(path), "evaluator_hash": next(iter(evaluators), None)}


def frontier(points, metric):
    """Two maximized axes, coalescing tied coordinates; controls never qualify."""
    ordered = sorted((p for p in points if not p["control"]),
                     key=lambda p: (p["dc"], p[metric]), reverse=True)
    selected, best = [], -math.inf
    for point in ordered:
        if point[metric] > best:
            selected.append(point)
            best = point[metric]
    return list(reversed(selected))


def frontiers(points):
    external = [p for p in points if p["arm"] in EXTERNAL_ARMS and not p["control"]]
    internal = [p for p in points if p["arm"] not in EXTERNAL_ARMS and not p["control"]]
    return {metric: {"external": frontier(external, metric),
                     "internal": frontier(internal, metric)} for metric in ("ds", "t1")}


def _domain(values, low, high, padding):
    bottom, top = min(values), max(values)
    pad = max((top - bottom) * .12, padding)
    return max(low, bottom - pad), min(high, top + pad)


def build_svg(data):
    """Small dependency-free vector figure; plotted values retain full precision."""
    points = data["points"]
    fronts = frontiers(points)
    escape = lambda value: html.escape(str(value), quote=True)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 610" role="img" aria-labelledby="f1title f1desc">',
           '<title id="f1title">Fresh F1 Artist-Holdout750 Pareto plots</title>',
           '<desc id="f1desc">750 cross tasks, 150 sources, 38 artists; independent from old Holdout750 and Cross600. Controls excluded from both quality frontiers.</desc>',
           '<rect width="1160" height="610" fill="#fff"/>',
           '<g font-family="DejaVu Sans,Arial,sans-serif" fill="#172033">',
           '<text x="580" y="28" text-anchor="middle" font-size="19" font-weight="700">Fresh F1 · Independent Artist Holdout</text>',
           '<text x="580" y="50" text-anchor="middle" font-size="12">750 cross tasks · 150 sources · 38 artists · one shared referee contract</text>']
    x0, x1 = _domain([p["dc"] for p in points], -1, 1, .025)
    for panel, metric in enumerate(("ds", "t1")):
        left, top, width, height = 82 + 570 * panel, 105, 438, 315
        y0, y1 = _domain([p[metric] for p in points], -1 if metric == "ds" else 0,
                         1 if metric == "ds" else 100, .025 if metric == "ds" else 3)
        sx = lambda value: left + (value - x0) / (x1 - x0) * width
        sy = lambda value: top + height - (value - y0) / (y1 - y0) * height
        title = "(a) Content vs style similarity" if metric == "ds" else "(b) Content vs target recognition"
        ylabel = "DINO-S ↑" if metric == "ds" else "CSD Top-1 (%) ↑"
        svg.extend([f'<text x="{left + width / 2}" y="83" text-anchor="middle" font-size="14" font-weight="700">{title}</text>',
                    f'<text x="{left + width / 2}" y="465" text-anchor="middle" font-size="13">DINO-C ↑</text>',
                    f'<text transform="translate({left - 58} {top + height / 2}) rotate(-90)" text-anchor="middle" font-size="13">{ylabel}</text>'])
        for tick in range(5):
            x, y = x0 + (x1 - x0) * tick / 4, y0 + (y1 - y0) * tick / 4
            svg.extend([f'<line x1="{left}" x2="{left + width}" y1="{sy(y):.2f}" y2="{sy(y):.2f}" stroke="#dce2eb"/>',
                        f'<text x="{left - 9}" y="{sy(y) + 4:.2f}" text-anchor="end" font-size="11">{y:.2f}</text>',
                        f'<text x="{sx(x):.2f}" y="{top + height + 20}" text-anchor="middle" font-size="11">{x:.2f}</text>'])
        for branch in ("E", "P", "One"):
            group = sorted((p for p in points if p["branch"] == branch and not p["control"]), key=lambda p: p["dc"])
            if len(group) > 1:
                coords = " ".join(f"{sx(p['dc']):.2f},{sy(p[metric]):.2f}" for p in group)
                svg.append(f'<polyline class="branch-line" points="{coords}" fill="none" stroke="{COLORS[branch]}" stroke-width="1.5" opacity=".55"/>')
        for kind, color, dash in (("internal", "#172033", "2 4"), ("external", COLORS["external"], "7 4")):
            selected = fronts[metric][kind]
            if len(selected) > 1:
                coords = " ".join(f"{sx(p['dc']):.2f},{sy(p[metric]):.2f}" for p in selected)
                svg.append(f'<polyline class="{kind}-frontier" data-front-arms="{escape(json.dumps([p["arm"] for p in selected]))}" points="{coords}" fill="none" stroke="{color}" stroke-width="2" stroke-dasharray="{dash}"/>')
        for point in points:
            x, y, color = sx(point["dc"]), sy(point[metric]), COLORS[point["branch"]]
            classes = "point control" if point["control"] else "point quality"
            tooltip = (f"{point['label']} | C={point['dc']:.4f} S={point['ds']:.4f} "
                       f"Top-1={point['t1']:.2f}% LPIPS={point['lpips']:.4f}"
                       + (" | control; excluded from quality frontiers" if point["control"] else ""))
            svg.append(f'<g class="{classes}" data-arm="{escape(point["arm"])}" tabindex="0" role="button" aria-label="{escape(tooltip)}"><title>{escape(tooltip)}</title>')
            if point["control"]:
                svg.append(f'<path d="M{x - 5:.2f},{y - 5:.2f}l10,10m-10,0l10,-10" fill="none" stroke="{color}" stroke-width="2"/>')
            elif point["branch"] == "external":
                svg.append(f'<rect x="{x - 4.5:.2f}" y="{y - 4.5:.2f}" width="9" height="9" fill="{color}" stroke="white"/>')
            else:
                svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.8" fill="{color}" stroke="white"/>')
            svg.append(f'<text class="point-label" x="{x + 7:.2f}" y="{y - 7:.2f}" font-size="9" fill="{color}">{escape(point["label"])}</text></g>')
    for index, (branch, label) in enumerate((("E", "E-Core"), ("P", "P-Core"), ("One", "One-shot"),
                                           ("external", "External: SG / StyTr2 / AesPA"), ("control", "× Wrong-reference controls"))):
        x = (70, 215, 360, 520, 850)[index]
        svg.append(f'<text x="{x}" y="502" fill="{COLORS[branch]}" font-size="12" font-weight="700">{label}</text>')
    svg.extend(['<text x="70" y="532" font-size="11">Solid: measured branch settings. Dotted black: internal frontier. Dashed amber: reviewed external frontier only.</text>',
                '<text x="70" y="552" font-size="11">Frontiers are recomputed separately for each pair of maximized axes; controls never enter either quality frontier.</text>',
                '<text x="70" y="572" font-size="11">Fresh reconstructed F1 scores only; no historical Holdout750 or Cross600 points. Lines connect observed points.</text>',
                f'<text x="70" y="592" font-size="9" fill="#64748b">Evaluator SHA256: {escape(data["evaluator_hash"])}</text>', '</g></svg>'])
    return "\n".join(svg)


def build_html(data, svg):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("</", "<\/")
    return '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fresh F1 Artist-Holdout750 Pareto</title><style>
body{font:14px system-ui,sans-serif;color:#172033;background:#fff;margin:0;padding:16px}main{max-width:1200px;margin:auto}svg{width:100%;height:auto}.point{cursor:crosshair}.point:hover,.point:focus{filter:drop-shadow(0 0 3px #94a3b8)}.toolbar{display:flex;gap:20px;flex-wrap:wrap}pre{white-space:pre-wrap;font-size:12px;padding:12px;background:#f1f5f9;border-radius:8px;max-height:240px;overflow:auto}.hide-labels .point-label{display:none}.hide-controls .control{display:none}p{line-height:1.5}
</style></head><body><main><div class="toolbar"><label><input id="labels" type="checkbox" checked> Point labels</label><label><input id="controls" type="checkbox" checked> Wrong-reference controls</label><a href="r3_f1_pareto.svg">Open vector SVG</a></div>
__SVG__<p>Hover or focus a point to inspect measured values and original provenance. Locally readable source files are SHA-verified; remote paths retain the report producer's verification.</p><pre id="detail" aria-live="polite">No point selected.</pre></main>
<script type="application/json" id="f1-data">__DATA__</script><script>
(()=>{const data=JSON.parse(document.getElementById('f1-data').textContent),byArm=new Map(data.points.map(p=>[p.arm,p])),detail=document.getElementById('detail');document.querySelectorAll('[data-arm]').forEach(el=>{const show=()=>{detail.textContent=JSON.stringify(byArm.get(el.dataset.arm),null,2)};el.addEventListener('mouseenter',show);el.addEventListener('focus',show);el.addEventListener('click',show)});document.getElementById('labels').onchange=e=>document.body.classList.toggle('hide-labels',!e.target.checked);document.getElementById('controls').onchange=e=>document.body.classList.toggle('hide-controls',!e.target.checked)})();
</script></body></html>'''.replace("__SVG__", svg).replace("__DATA__", payload)


def _write(path, text):
    if not path.is_file() or path.read_text(encoding="utf-8") != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(text, encoding="utf-8")
        temp.replace(path)


def render(points_path, *, fig_dir=None, canonical_path=None):
    """Write only independent F1 figures and the canonical HTML extension."""
    points_path = Path(points_path)
    data = load_points(points_path)
    if not data or not data["points"]:
        return None
    fig_dir = Path(fig_dir) if fig_dir is not None else points_path.parent.parent / "figures"
    canonical = Path(canonical_path) if canonical_path is not None else fig_dir / "cleave_pareto_latest.html"
    # Validate the append target before writing any figure. Missing canonical is
    # allowed: the two standalone F1 artifacts still provide a complete view.
    existing = canonical.read_text(encoding="utf-8") if canonical.is_file() else None
    if existing is not None and "</body>" not in existing.lower():
        raise ValueError("Canonical Pareto HTML has no closing body; refusing to replace it")
    svg = build_svg(data)
    _write(fig_dir / "r3_f1_pareto.svg", svg)
    _write(fig_dir / "r3_f1_pareto.html", build_html(data, svg))
    if existing is not None:
        fragment = (f'{BEGIN}\n<section id="f1-fresh-pareto" aria-label="Independent fresh F1 artist holdout" style="margin-top:24px">'
                    '<h2 style="font:600 20px system-ui">Fresh F1 · Independent Artist Holdout</h2>'
                    '<p style="font:13px system-ui">750 cross tasks; separate from historical Holdout750 and Cross600. Wrong-reference controls are excluded from quality frontiers.</p>'
                    '<iframe title="Fresh F1 content-style and recognition Pareto plots" src="r3_f1_pareto.html" loading="lazy" style="width:100%;height:930px;border:0;background:white"></iframe>'
                    '<p><a href="r3_f1_pareto.html">Open interactive F1 view</a> · <a href="r3_f1_pareto.svg">Open F1 vector SVG</a></p></section>\n' + END)
        if BEGIN in existing or END in existing:
            if existing.count(BEGIN) != 1 or existing.count(END) != 1:
                raise ValueError("Canonical F1 HTML markers are incomplete or duplicated")
            updated = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END), lambda _: fragment, existing, flags=re.S)
        else:
            updated = re.sub(r"</body>", lambda match: fragment + "\n" + match[0], existing, count=1, flags=re.I)
        _write(canonical, updated)
    return {"dataset": DATASET, "n_points": len(data["points"]),
            "points_sha256": data["points_sha256"], "evaluator_hash": data["evaluator_hash"],
            "svg": str(fig_dir / "r3_f1_pareto.svg"), "html": str(fig_dir / "r3_f1_pareto.html"),
            "canonical_appended": existing is not None}


def cli(main, root, fig_dir, argv=None):
    """Two-line canonical integration; F1-only mode bypasses every legacy plot."""
    args = list(sys.argv[1:] if argv is None else argv)
    root, fig_dir = Path(root), Path(fig_dir)
    default = root / "docs/performance/data/r3_f1_points.json"
    if "--f1-results" in args:
        if len(args) > 2 or args[0] != "--f1-results" or (len(args) == 2 and args[1].startswith("--")):
            raise ValueError("Use --f1-results alone or --f1-results PATH, without other modes")
        selected = Path(args[1]) if len(args) == 2 else default
        receipt = render(selected, fig_dir=fig_dir)
        print(json.dumps(receipt or {"status": "no_fresh_f1_points_no_changes"}, ensure_ascii=False))
        return receipt
    main()
    if not args:
        return render(default, fig_dir=fig_dir)
    return None
