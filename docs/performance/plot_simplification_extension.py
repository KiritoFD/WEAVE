"""Append fixed-point 3060 simplification evidence without redrawing other results."""
from __future__ import annotations

import hashlib
import html
import json
import math
from pathlib import Path
import re
import sys

SCHEMA = "cleave_3060_simplification_analysis_v1"
VARIANTS = ("original6", "steps4", "rebuild_core8", "unfiltered8", "unfiltered4")
LABELS = {"original6": "Original bank / 6 steps", "steps4": "Original bank / 4 steps",
          "rebuild_core8": "Rebuilt Core8 / 6 steps", "unfiltered8": "Unfiltered K8 / 6 steps",
          "unfiltered4": "Unfiltered K4 / 6 steps"}
CONTRASTS = {"steps4": "steps4", "rebuild_core8": "rebuild_core8",
             "unfiltered8": "unfiltered8_vs_rebuild_core8",
             "unfiltered4": "unfiltered4_vs_unfiltered8"}
STATUS = {"reference": ("#475569", "Reference"), "pass": ("#059669", "Pass"),
          "reject": ("#dc2626", "Reject"), "inconclusive": ("#d97706", "Inconclusive"),
          "partial": ("#94a3b8", "Partial / not plotted")}
BEGIN, END = "<!-- CLEAVE_3060_SIMPLIFICATION_BEGIN -->", "<!-- CLEAVE_3060_SIMPLIFICATION_END -->"
SVG_BEGIN, SVG_END = "<!-- CLEAVE_3060_SIMPLIFICATION_SVG_BEGIN ", "<!-- CLEAVE_3060_SIMPLIFICATION_SVG_END -->"
REPO = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def number(value, field, lower=-math.inf, upper=math.inf):
    if (isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value)
            or not lower <= value <= upper):
        raise ValueError(f"Simplification {field}: finite number in [{lower}, {upper}] required")
    return float(value)


def load_points(path, repo=REPO):
    path = Path(path)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("schema") != SCHEMA or data.get("status") not in ("complete", "partial"):
        raise ValueError("Simplification plot requires a validated complete/partial analysis export")
    variants = data.get("variants", {})
    if set(variants) - set(VARIANTS):
        raise ValueError("Undeclared simplification variants")
    points, pending = [], []
    for index, name in enumerate(VARIANTS, 1):
        raw = variants.get(name)
        if not raw or tuple(raw.get(k) for k in ("n_total", "n_cross", "n_same")) != (750, 600, 150):
            pending.append(name)
            continue
        if any(type(raw[k]) is not int for k in ("n_total", "n_cross", "n_same")):
            raise ValueError(f"Simplification task counts must be integers: {name}")
        cross = raw["cross600"]
        point = {"name": name, "number": index, "label": LABELS[name],
                 "dc": number(cross["dino_c"], "DINO-C", -1, 1),
                 "ds": number(cross["dino_s"], "DINO-S", -1, 1),
                 "t1": number(cross["target_top1"], "Top-1 fraction", 0, 1) * 100,
                 "raw": raw, "status": "reference", "contrast": "original6"}
        if name != "original6":
            key = CONTRASTS[name]
            contrast = data.get("comparisons", {}).get(key)
            if not isinstance(contrast, dict) or contrast.get("status") not in ("pass", "reject", "inconclusive"):
                raise ValueError(f"Missing reviewed quality gate: {key}")
            point.update(status=contrast["status"], contrast=key, paired_gate=contrast)
        source = raw.get("eval_source")
        digest = raw.get("eval_sha256")
        if not isinstance(source, str) or re.fullmatch(r"[a-f0-9]{64}", str(digest)) is None:
            raise ValueError(f"Missing eval provenance for {name}")
        local = Path(source)
        if not local.is_absolute():
            local = Path(repo) / local
        if local.is_file() and sha(local) != digest:
            raise ValueError(f"Simplification eval SHA differs: {source}")
        point["ci"] = {}
        for metric, ci_key, scale in (("dc", "dino_c", 1), ("ds", "dino_s", 1), ("t1", "csd_top1_pp", 1)):
            ci = raw.get("source_ci", {}).get(ci_key)
            if ci is not None:
                low = number(ci["ci95_lo"], ci_key) * scale
                high = number(ci["ci95_hi"], ci_key) * scale
                if low > high:
                    raise ValueError(f"Inverted absolute CI for {name}/{ci_key}")
                point["ci"][metric] = [low, high]
        points.append(point)
    if data["status"] == "complete" and pending:
        raise ValueError("Complete simplification export lacks a full750 variant")
    return {**data, "points": points, "pending": pending, "data_sha256": sha(path), "data_source": str(path)}


def domain(values, minimum):
    low, high = min(values), max(values)
    pad = max((high - low) * .15, minimum)
    return low - pad, high + pad


def frontier(points, metric):
    return {p["name"] for p in points if not any(
        q["dc"] >= p["dc"] and q[metric] >= p[metric]
        and (q["dc"] > p["dc"] or q[metric] > p[metric]) for q in points)}


def marker(x, y, status, *, size=6):
    color = STATUS[status][0]
    if status == "reference":
        return f'<path d="M{x:.2f},{y-size:.2f}l{size},{size}l{-size},{size}l{-size},{-size}Z" fill="white" stroke="{color}" stroke-width="2"/>'
    if status == "reject":
        return f'<path d="M{x-size:.2f},{y-size:.2f}l{2*size},{2*size}m{-2*size},0l{2*size},{-2*size}" fill="none" stroke="{color}" stroke-width="2.5"/>'
    if status == "inconclusive":
        return f'<path d="M{x:.2f},{y-size-1:.2f}l{size+1},{2*size+1}h{-2*(size+1)}Z" fill="white" stroke="{color}" stroke-width="2"/>'
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{size}" fill="{color}" stroke="white" stroke-width="1.2"/>'


def build_svg(data):
    esc = lambda x: html.escape(str(x), quote=True)
    points = data["points"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 730" role="img" aria-labelledby="simplification-title">',
           '<title id="simplification-title">RTX 3060 fixed-checkpoint simplifications: complete Test750 arms</title>',
           '<rect width="1160" height="730" fill="white"/>',
           '<g font-family="DejaVu Sans,Arial,sans-serif" fill="#172033">',
           '<text x="580" y="28" text-anchor="middle" font-size="19" font-weight="700">RTX 3060 · Fixed-checkpoint simplification trials</text>',
           f'<text x="580" y="51" text-anchor="middle" font-size="12">{len(points)}/5 full Test750 arms · coordinates: Cross600 · Same150 included in each quality gate · P s=.72</text>']
    if points:
        for panel, metric in enumerate(("ds", "t1")):
            left, top, width, height = 85 + 575*panel, 105, 425, 300
            xs = [p["dc"] for p in points]
            ys = [p[metric] for p in points]
            x0, x1 = domain(xs, .0002)
            y0, y1 = domain(ys, .0002 if metric == "ds" else .12)
            sx = lambda x: left + (x-x0)/(x1-x0)*width
            sy = lambda y: top+height-(y-y0)/(y1-y0)*height
            label = "DINO-S ↑" if metric == "ds" else "CSD Top-1 (%) ↑"
            svg.extend([f'<text x="{left+width/2}" y="83" text-anchor="middle" font-size="14" font-weight="700">DINO-C vs {esc(label)}</text>',
                        f'<text x="{left+width/2}" y="452" text-anchor="middle" font-size="13">DINO-C ↑</text>',
                        f'<text transform="translate({left-61} {top+height/2}) rotate(-90)" text-anchor="middle" font-size="13">{esc(label)}</text>'])
            for tick in range(5):
                xv, yv = x0+(x1-x0)*tick/4, y0+(y1-y0)*tick/4
                svg.extend([f'<line x1="{left}" x2="{left+width}" y1="{sy(yv):.2f}" y2="{sy(yv):.2f}" stroke="#e2e8f0"/>',
                            f'<text x="{left-9}" y="{sy(yv)+4:.2f}" text-anchor="end" font-size="10">{yv:.4f}</text>' if metric == "ds" else f'<text x="{left-9}" y="{sy(yv)+4:.2f}" text-anchor="end" font-size="10">{yv:.2f}</text>',
                            f'<text x="{sx(xv):.2f}" y="{top+height+20}" text-anchor="middle" font-size="10">{xv:.4f}</text>'])
            front = frontier(points, metric)
            for point in points:
                x, y, color = sx(point["dc"]), sy(point[metric]), STATUS[point["status"]][0]
                tip = (f'{point["label"]} | {STATUS[point["status"]][1]} vs {point["contrast"]} | '
                       f'C={point["dc"]:.6f}, S={point["ds"]:.6f}, Top1={point["t1"]:.3f}% | full750 / Cross600')
                svg.append(f'<g class="simplification-point" data-arm="{point["name"]}" tabindex="0"><title>{esc(tip)}</title>')
                if point["name"] in front:
                    svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="10" fill="none" stroke="#94a3b8" stroke-width="1" stroke-dasharray="2 2"/>')
                svg.append(marker(x, y, point["status"]))
                offsets = {"original6": (22, -18), "steps4": (-25, 23), "rebuild_core8": (-39, -27),
                           "unfiltered8": (25, 23), "unfiltered4": (-27, 37)}
                dx, dy = offsets[point["name"]]
                svg.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{x+dx:.2f}" y2="{y+dy:.2f}" stroke="{color}" opacity=".6" stroke-width=".8"/>')
                svg.append(f'<text x="{x+dx:.2f}" y="{y+dy:.2f}" text-anchor="middle" font-size="12" font-weight="700" fill="{color}">{point["number"]}</text></g>')
    svg.extend(['<text x="70" y="484" font-size="11">Point-estimate zoom; absolute source-cluster CIs are retained in interactive details. Dotted rings: internal nondominated set.</text>',
                '<text x="70" y="503" font-size="11">Quality status uses a 150-source paired bootstrap; rings describe point estimates and do not imply acceptance.</text>',
                '<text x="70" y="532" font-size="11" font-weight="700">Arm / configuration</text>',
                '<text x="470" y="532" font-size="11" font-weight="700">Quality gate / causal reference</text>',
                '<text x="845" y="532" font-size="11" font-weight="700">C / S / Top-1 (%)</text>'])
    by_name = {p["name"]: p for p in points}
    refs = {"original6":"reference", "steps4":"original6", "rebuild_core8":"original6",
            "unfiltered8":"rebuild_core8", "unfiltered4":"unfiltered8"}
    for index, name in enumerate(VARIANTS):
        y = 558+index*25
        point = by_name.get(name)
        status = point["status"] if point else "partial"
        color, label = STATUS[status]
        values = f'{point["dc"]:.5f} / {point["ds"]:.5f} / {point["t1"]:.2f}' if point else "not plotted"
        svg.extend([f'<text x="70" y="{y}" font-size="12" fill="{color}">{index+1}. {esc(LABELS[name])}</text>',
                    f'<text x="470" y="{y}" font-size="11" fill="{color}">{esc(label)} / {refs[name]}</text>',
                    f'<text x="845" y="{y}" font-size="11">{values}</text>'])
    svg.extend(['<text x="70" y="697" font-size="10">Core8 reconstruction controls persisted-feature/reclustering changes. K4 vs K8 tests prototype count on the unfiltered bank.</text>',
                f'<text x="70" y="716" font-size="9" fill="#64748b">Analysis SHA256: {data["data_sha256"]}</text>', '</g></svg>'])
    return "\n".join(svg)


def build_html(data, svg):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    return ('''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>3060 simplification trials</title><style>
body{font:14px system-ui,sans-serif;color:#172033;background:white;margin:18px}main{max-width:1160px;margin:auto}svg{width:100%;height:auto}.simplification-point{cursor:crosshair}.simplification-point:hover{filter:drop-shadow(0 0 3px #64748b)}pre{font-size:12px;white-space:pre-wrap;padding:14px;background:#f1f5f9;max-height:260px;overflow:auto}.hide-ci .simplification-ci{display:none}p{line-height:1.5}
</style></head><body><main><p>Zoomed point estimates · <a href="3060_simplifications.svg">Vector SVG</a></p>__SVG__
<p>Green circle: pass; red cross: reject; amber triangle: inconclusive; hollow diamond: original reference. All plotted arms contain 750 complete task scores; coordinates summarize Cross600. Same150 participates in each paired quality gate. Hover a numbered marker for absolute 95% source-cluster intervals, provenance and paired comparisons. Partial arms have no plotted coordinate.</p><pre id="detail">No point selected.</pre></main><script id="simplification-data" type="application/json">__DATA__</script><script>
(()=>{const d=JSON.parse(document.getElementById('simplification-data').textContent),by=new Map(d.points.map(p=>[p.name,p])),out=document.getElementById('detail');document.querySelectorAll('[data-arm]').forEach(el=>{const show=()=>{const p=by.get(el.dataset.arm);out.textContent=JSON.stringify({point:p,vs_original6:d.comparisons[p.name],causal_comparison:d.comparisons[p.contrast],accepted_original6_parity:d.accepted_original6_parity,analysis_sha256:d.data_sha256},null,2)};el.onmouseenter=show;el.onfocus=show;el.onclick=show})})();
</script></body></html>''').replace("__SVG__", svg).replace("__DATA__", payload)


def write(path, content):
    path = Path(path)
    if not path.is_file() or path.read_text(encoding="utf-8") != content:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def append_svg(document, panel):
    pattern = re.escape(SVG_BEGIN) + r"(.*?) -->.*?" + re.escape(SVG_END)
    old = re.search(pattern, document, flags=re.S)
    root = re.search(r"<svg\b[^>]*>", document)
    if not root:
        raise ValueError("Canonical SVG has no root")
    header = root.group()
    if old:
        meta = json.loads(old[1])
        document = document[:old.start()] + document[old.end():]
        header = re.sub(r'viewBox="[^"]+"', f'viewBox="{meta["viewbox"]}"', header)
        header = re.sub(r'height="[^"]+"', f'height="{meta["height"]}"', header)
        document = document[:root.start()] + header + document[root.end():]
    root = re.search(r"<svg\b[^>]*>", document)
    header = root.group()
    vb = re.search(r'viewBox="([^"]+)"', header)
    height = re.search(r'height="([^"]+)"', header)
    if not vb or not height:
        raise ValueError("Canonical SVG needs viewBox and height")
    x, y, w, h = map(float, vb[1].split())
    if (x,y)!=(0.,0.):
        raise ValueError("Unexpected canonical SVG origin")
    meta = {"viewbox":vb[1], "height":height[1]}
    panel_root = re.search(r"<svg\b[^>]*>", panel)
    pw, ph = map(float, re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', panel_root.group()).groups())
    scale = w/pw
    new_height = h+ph*scale
    unit = re.sub(r"[\d.]+", "", height[1])
    header = header.replace(vb[0], f'viewBox="0 0 {w:g} {new_height:g}"')
    header = header.replace(height[0], f'height="{new_height:g}{unit}"')
    document = document[:root.start()] + header + document[root.end():]
    content = panel[panel_root.end():panel.rindex("</svg>")]
    fragment = (SVG_BEGIN+json.dumps(meta,separators=(",",":"))+" -->"+
                f'<g id="cleave-3060-simplifications" transform="translate(0 {h:g}) scale({scale:.12g})">'+content+"</g>"+SVG_END)
    end = document.rindex("</svg>")
    return document[:end]+fragment+document[end:]


def render(path, *, fig_dir=None):
    data = load_points(path)
    if not data:
        return {"status":"no_simplification_results_no_changes"}
    fig_dir = Path(fig_dir) if fig_dir is not None else REPO/"docs/performance/figures"
    latest_html, latest_svg = fig_dir/"cleave_pareto_latest.html", fig_dir/"cleave_pareto_latest.svg"
    document = latest_html.read_text(encoding="utf-8") if latest_html.is_file() else None
    vector = latest_svg.read_text(encoding="utf-8") if latest_svg.is_file() else None
    svg = build_svg(data)
    fragment = (BEGIN+'<section id="3060-simplification-results" style="margin-top:24px">'
                '<h2>RTX 3060 · Fixed-checkpoint simplification trials</h2>'
                '<p>Complete Test750 arms; Cross600 quality coordinates; Same150 also gated. Independent fixed configurations, with explicit pass/reject/inconclusive status.</p>'
                '<iframe title="3060 simplification quality and status" src="3060_simplifications.html" loading="lazy" style="width:100%;height:1080px;border:0;background:white"></iframe>'
                '<p><a href="3060_simplifications.html">Interactive result details</a> · <a href="3060_simplifications.svg">Vector SVG</a></p></section>'+END)
    if document is not None:
        if BEGIN in document or END in document:
            if document.count(BEGIN)!=1 or document.count(END)!=1:
                raise ValueError("Duplicated/incomplete canonical simplification markers")
            document = re.sub(re.escape(BEGIN)+r".*?"+re.escape(END),lambda _:fragment,document,flags=re.S)
        elif "</body>" in document:
            document = document.replace("</body>",fragment+"\n</body>",1)
        else:
            raise ValueError("Canonical HTML has no closing body")
    if vector is not None:
        vector = append_svg(vector, svg)
    write(fig_dir/"3060_simplifications.svg",svg)
    write(fig_dir/"3060_simplifications.html",build_html(data,svg))
    if document is not None:
        write(latest_html,document)
    if vector is not None:
        write(latest_svg,vector)
    return {"status":data["status"],"n_complete_full750":len(data["points"]),"pending":data["pending"],
            "analysis_sha256":data["data_sha256"],"canonical_html_updated":document is not None,"canonical_svg_updated":vector is not None}


def cli(main, repo, fig_dir):
    args = sys.argv[1:]
    default = Path(repo)/"docs/performance/data/3060_simplifications.json"
    if args and args[0]=="--simplification-results":
        if len(args)>2 or (len(args)==2 and args[1].startswith("--")):
            raise ValueError("Use --simplification-results [ANALYSIS_JSON] alone")
        result = render(args[1] if len(args)==2 else default,fig_dir=fig_dir)
        print(json.dumps(result,ensure_ascii=False))
        return result
    from docs.performance.plot_f1_extension import cli as previous_cli
    result = previous_cli(main,repo,fig_dir)
    if not args:
        return render(default,fig_dir=fig_dir)
    return result
