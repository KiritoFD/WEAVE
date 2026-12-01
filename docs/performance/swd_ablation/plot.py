"""Plot verified P SWD ablation and the original E-Core reference without GPU work."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.eval.pareto import frontier_indices

COLORS = {"p_swd_on": "#c4513d", "p_no_swd": "#3165c3", "e_original": "#158375"}
LABELS = {"p_swd_on": "P-Core · SWD on (P8 Final)",
          "p_no_swd": "P-Core · SWD off (3500 updates)",
          "e_original": "E-Core · original (1 NFE)"}


def load_data(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert data["schema"] == "cleave_swd_ablation_v1"
    for key in COLORS:
        assert data[key]
        assert all(point["counts"] == [750, 600, 150] for point in data[key])
    assert len(data["p_no_swd"]) == 5
    assert all(row["meta_equal"] for row in data["paired"])
    return data


def frontier(points, metric):
    return [points[index] for index in frontier_indices([(point["dc"], point[metric]) for point in points])]


def matched_content(data):
    shared_low = max(min(point["dc"] for point in data[key]) for key in ("p_swd_on", "p_no_swd"))
    shared_high = min(max(point["dc"] for point in data[key]) for key in ("p_swd_on", "p_no_swd"))
    rows = []
    for content in (.4, .5, .6, .65, .7, .75):
        if not shared_low <= content <= shared_high:
            continue
        row = {"dc": content}
        for metric in ("ds", "t1"):
            values = {}
            for key in ("p_swd_on", "p_no_swd"):
                points = sorted(data[key], key=lambda point: point["dc"])
                values[key] = float(np.interp(content, [point["dc"] for point in points],
                                             [point[metric] for point in points]))
            row[metric] = {**values, "no_minus_on": values["p_no_swd"] - values["p_swd_on"]}
        rows.append(row)
    return rows


def save_figure(data, destination, *, e_only=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    figure, axes = plt.subplots(1, 2, figsize=(13.6, 5.5))
    keys = ("e_original",) if e_only else tuple(COLORS)
    for axis, metric, ylabel in zip(axes, ("ds", "t1"), ("DINO-S ↑", "CSD Top-1 (%) ↑")):
        if not e_only:
            envelope = frontier(data["p_swd_on"] + data["p_no_swd"] + data["e_original"], metric)
            axis.plot([point["dc"] for point in envelope], [point[metric] for point in envelope],
                      linestyle=(0, (4, 3)), color="#334155", linewidth=1.25, alpha=.65, zorder=1)
        for key in keys:
            points = sorted(data[key], key=lambda point: point["dc"])
            marker = "D" if key == "e_original" else "o" if key == "p_no_swd" else "s"
            axis.plot([point["dc"] for point in points], [point[metric] for point in points],
                      color=COLORS[key], marker=marker, markersize=6 if key != "p_swd_on" else 4,
                      linewidth=2.2 if key != "p_swd_on" else 1.7,
                      markerfacecolor="white" if key == "p_swd_on" else COLORS[key], label=LABELS[key], zorder=3)
            for point in points:
                if key == "p_swd_on":
                    continue
                if key == "e_original" and point["knob"] not in ("l025", "l055", "l075", "l100"):
                    continue
                knob = int(point["knob"][1:]) / 100
                text = ("λ=" if key == "e_original" else "s=") + f"{knob:.2f}"
                shift = (7, 7) if key == "p_no_swd" else (-7, -16)
                align = "left" if key == "p_no_swd" else "right"
                if point["knob"] in ("s060", "l025"):
                    shift, align = (-7, 8), "right"
                axis.annotate(text, (point["dc"], point[metric]), xytext=shift,
                              textcoords="offset points", ha=align, fontsize=9, color=COLORS[key])
        axis.set_xlabel("DINO-C (content preservation) ↑")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=.18)
        axis.set_xlim((.53, .96) if e_only else (.32, .96))
        axis.set_ylim((.375, .52) if e_only and metric == "ds" else (.375, .612) if metric == "ds" else (0, 100))
        axis.set_title("Content–style similarity" if metric == "ds" else "Content–target recognition", pad=12)
    handles = [Line2D([0], [0], color=COLORS[key], lw=2, marker="D" if key == "e_original" else "o",
                      label=LABELS[key]) for key in keys]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .90), ncol=len(keys), frameon=False)
    figure.suptitle("E-Core reference curve" if e_only else "P-Core SWD ablation and E-Core reference", y=.99, fontsize=16)
    footer = ("Full test750 per point; plotted on Cross600. E-Core is the original trained model, not an E SWD-off ablation."
              if e_only else "Full test750 per point · Cross600 shown · identical P8 inference schedules · dashed: E ∪ P non-dominated envelope")
    figure.text(.5, .035, footer, ha="center", fontsize=9, color="#475569")
    figure.subplots_adjust(left=.075, right=.97, bottom=.15, top=.76, wspace=.25)
    for suffix in ("svg", "png"):
        figure.savefig(destination.with_suffix("." + suffix), dpi=190)
    plt.close(figure)
    svg_path = destination.with_suffix(".svg")
    svg_path.write_text("\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")


def build_html(data, *, fragment=False):
    compact = {key: [{field: point[field] for field in ("knob", "dc", "ds", "t1", "lpips", "same")}
                     for point in data[key]] for key in COLORS}
    markup = '''<div id="swd-pareto">
<style>
#swd-pareto{color:var(--foreground,#172033);font-family:system-ui,sans-serif}
#swd-pareto .legend{display:flex;gap:18px;flex-wrap:wrap;margin-bottom:12px}
#swd-pareto .panels{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:20px}
#swd-pareto svg{width:100%;display:block;overflow:visible}
#swd-pareto svg text{fill:currentColor;font-size:12px}
#swd-pareto .detail{margin-top:14px;min-height:2.5em}
</style>
<div class="legend"><span style="color:var(--viz-series-2,#c4513d)">□ P-Core SWD on</span><span style="color:var(--viz-series-1,#3165c3)">● P-Core SWD off</span><span style="color:var(--viz-series-3,#158375)">◆ E-Core original</span></div>
<div class="panels"><svg data-metric="ds" role="img" aria-label="DINO-C versus DINO-S, full test750 Cross600 results"></svg><svg data-metric="t1" role="img" aria-label="DINO-C versus CSD Top-1, full test750 Cross600 results"></svg></div>
<div class="detail" aria-live="polite">Cross600 · P8 matched inference · dashed: E ∪ P Pareto · E has no SWD-off result</div>
</div>
<script>
(() => {
const root=document.getElementById('swd-pareto'), data=__DATA__;
const token={p_swd_on:'var(--viz-series-2,#c4513d)',p_no_swd:'var(--viz-series-1,#3165c3)',e_original:'var(--viz-series-3,#158375)'};
const names={p_swd_on:'P SWD on',p_no_swd:'P SWD off',e_original:'E original'};
const ns='http://www.w3.org/2000/svg';
const element=(tag,attrs,text)=>{const node=document.createElementNS(ns,tag);for(const [name,value] of Object.entries(attrs))node.setAttribute(name,value);if(text!==undefined)node.textContent=text;return node;};
const front=(rows,metric)=>{let best=-Infinity;return [...rows].sort((a,b)=>b.dc-a.dc||b[metric]-a[metric]).filter(point=>{if(point[metric]<=best)return false;best=point[metric];return true;}).reverse();};
function draw(){
root.querySelectorAll('svg').forEach(svg=>{
const metric=svg.dataset.metric,width=svg.clientWidth,height=340,left=52,right=18,top=38,bottom=46;
svg.replaceChildren();svg.setAttribute('viewBox',`0 0 ${width} ${height}`);
const limits=metric==='ds'?[.375,.612]:[0,100],sx=value=>left+(value-.32)/.64*(width-left-right),sy=value=>height-bottom-(value-limits[0])/(limits[1]-limits[0])*(height-top-bottom);
svg.appendChild(element('text',{x:width/2,y:18,'text-anchor':'middle'},metric==='ds'?'Content–style similarity':'Content–target recognition'));
for(const tick of [.4,.5,.6,.7,.8,.9]){const pos=sx(tick);svg.appendChild(element('line',{x1:pos,x2:pos,y1:top,y2:height-bottom,stroke:'currentColor',opacity:.12}));svg.appendChild(element('text',{x:pos,y:height-bottom+20,'text-anchor':'middle'},tick.toFixed(1)));}
for(const tick of metric==='ds'?[.4,.45,.5,.55,.6]:[0,20,40,60,80,100]){const pos=sy(tick);svg.appendChild(element('line',{x1:left,x2:width-right,y1:pos,y2:pos,stroke:'currentColor',opacity:.12}));svg.appendChild(element('text',{x:left-8,y:pos+4,'text-anchor':'end'},metric==='ds'?tick.toFixed(2):tick+'%'));}
svg.appendChild(element('text',{x:width/2,y:height-4,'text-anchor':'middle'},'DINO-C ↑'));
svg.appendChild(element('text',{x:14,y:height/2,'text-anchor':'middle',transform:`rotate(-90 14 ${height/2})`},metric==='ds'?'DINO-S ↑':'CSD Top-1 (%) ↑'));
const envelope=front([...data.p_swd_on,...data.p_no_swd,...data.e_original],metric);svg.appendChild(element('polyline',{points:envelope.map(point=>`${sx(point.dc)},${sy(point[metric])}`).join(' '),fill:'none',stroke:'var(--muted-foreground,#64748b)','stroke-width':1.4,'stroke-dasharray':'4 3',opacity:.7}));
for(const key of ['p_swd_on','p_no_swd','e_original']){const points=[...data[key]].sort((a,b)=>a.dc-b.dc);svg.appendChild(element('polyline',{points:points.map(point=>`${sx(point.dc)},${sy(point[metric])}`).join(' '),fill:'none',stroke:token[key],'stroke-width':2.2}));for(const point of points){const x=sx(point.dc),y=sy(point[metric]);const mark=element(key==='p_no_swd'?'circle':'rect',key==='p_no_swd'?{cx:x,cy:y,r:4.8,fill:token[key]}:{x:x-3.5,y:y-3.5,width:7,height:7,fill:key==='p_swd_on'?'var(--background,#fff)':token[key],stroke:token[key],transform:key==='e_original'?`rotate(45 ${x} ${y})`:''});const detail=`${names[key]} ${point.knob} | C=${point.dc.toFixed(4)} S=${point.ds.toFixed(4)} Top-1=${point.t1.toFixed(2)}% LPIPS=${point.lpips.toFixed(4)} Same=${point.same.toFixed(2)}%`;mark.appendChild(element('title',{},detail));mark.setAttribute('data-tooltip',detail);mark.onclick=()=>root.querySelector('.detail').textContent=detail;mark.onmouseenter=mark.onclick;svg.appendChild(mark);}}
});}
new ResizeObserver(draw).observe(root);draw();
})();
</script>'''.replace("__DATA__", json.dumps(compact, separators=(",", ":")))
    if fragment:
        return markup
    return '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SWD ablation and E-Core Pareto</title><body style="max-width:1320px;margin:24px auto;padding:0 20px"><h2>SWD ablation and E-Core reference</h2>' + markup + '</body></html>'


def render(path=None, *, update_latest=False):
    directory = Path(__file__).resolve().parent
    data = load_data(path or directory / "results.json")
    figures = directory / "figures"
    figures.mkdir(exist_ok=True)
    data["matched_content_interpolation"] = matched_content(data)
    (directory / "analysis.json").write_text(json.dumps({"paired": data["paired"],
        "matched_content_interpolation": data["matched_content_interpolation"]}, indent=2) + "\n", encoding="utf-8")
    save_figure(data, figures / "swd_pareto")
    save_figure(data, figures / "ecore_pareto", e_only=True)
    (figures / "swd_pareto.html").write_text(build_html(data), encoding="utf-8")
    (figures / "swd-pareto-inline.html").write_text(build_html(data, fragment=True), encoding="utf-8")
    if update_latest:
        import shutil
        latest = REPO / "docs/performance/figures"
        for suffix in ("svg", "png"):
            shutil.copyfile(figures / f"swd_pareto.{suffix}", latest / f"cleave_pareto_latest.{suffix}")
        shutil.copyfile(figures / "swd_pareto.html", latest / "cleave_pareto_latest.html")
    print(f"Wrote P SWD on/off + original E-Core Pareto: {figures}")
    return data


if __name__ == "__main__":
    render(update_latest="--update-latest" in sys.argv)
