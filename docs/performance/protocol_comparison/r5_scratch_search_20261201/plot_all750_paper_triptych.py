"""Paper-style All750 triptych overlay for verified R5 fixed_996 points.

Speed is an explicitly marked historical architecture-level proxy, not an R5
checkpoint benchmark. The canonical paper files are never modified.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.eval.pareto import frontier_indices

PERF_ROOT = ROOT.parents[1]
PAPER = PERF_ROOT / "protocol_comparison" / "comparison.json"
R5 = ROOT / "r5_all750_data.json"
OUT_SVG = ROOT / "r5_all750_paper_triptych.svg"
OUT_HTML = ROOT / "r5_all750_paper_triptych.html"

COLORS = {
    "P00": "#2563eb", "P01": "#60a5fa", "P04": "#059669", "P05": "#dc2626",
    "E00": "#64748b", "E01": "#0ea5e9", "E02": "#d97706", "E03": "#9333ea", "E04": "#0d9488",
}
MARKERS = {"P00":"o", "P01":"v", "P04":"s", "P05":"^", "E00":"o", "E01":"s", "E02":"^", "E03":"D", "E04":"P"}
LABELS = {"P00":"P00 control", "P01":"P01 Y16", "P04":"P04 η×0.5", "P05":"P05 η×1.5",
          "E00":"E00 control", "E01":"E01 G η×0.667", "E02":"E02 G η×1.333", "E03":"E03 β₁=.9", "E04":"E04 D η×0.5"}


def front(rows, xkey, ykey, *, min_x=False):
    if not rows:
        return []
    indices = frontier_indices([(row[xkey], row[ykey]) for row in rows], minimize_x=min_x)
    return sorted((rows[i] for i in indices), key=lambda row: row[xkey])


def main():
    base = json.loads(PAPER.read_text(encoding="utf-8"))
    r5_data = json.loads(R5.read_text(encoding="utf-8"))
    for point in r5_data["points"]:
        point.update(dc=point["dino_c"], ds=point["dino_s"],
                     t1=point["target_top1_pct"], ips=point["speed_proxy_ips"],
                     slog=point["composite"])
    assert r5_data["protocol"].startswith("All750")
    assert r5_data["composite_formula"] == "ln(DINO-C)+0.5*(ln(DINO-S)+ln(CSD Top1 fraction))"
    historical = base["ours"]
    external = base["baselines"]
    points = r5_data["points"]
    colors = {"E":"#0d9488", "P":"#059669"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.15), dpi=190, constrained_layout=True)
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8.2, "svg.fonttype":"none", "pdf.fonttype":42})
    specifications = [("dc","ds","DINO-C (All750) ↑","DINO-S (All750) ↑","(a) All750 content vs style"),
                      ("dc","t1","DINO-C (All750) ↑","CSD Top-1 (All750, %) ↑","(b) All750 content vs specificity"),
                      ("ips","slog","Historical warm speed proxy (img/s, log) ↑","ln(C)+½[ln(S)+ln(Top-1/100)] ↑","(c) Speed proxy vs All750 score")]
    for panel,(ax,(xkey,ykey,xlabel,ylabel,title)) in enumerate(zip(axes,specifications)):
        ext=[p for p in external if p.get(xkey) is not None and p.get("scopes",{}).get("all750",{}).get(xkey) is not None]
        # comparison.json records each scope at the row root when points() materializes it.
        ext=[]
        for raw in external:
            scope=raw.get("scopes",{}).get("all750",{})
            x=raw.get("ips") if xkey=="ips" else scope.get(xkey)
            y=scope.get(ykey)
            if x is None or y is None or x<=0: continue
            ext.append({**raw,**scope,"ips":x,"name":raw["name"]})
        # External points are references, not a claim that R5 was included in a public-literature frontier.
        for p in ext:
            if p.get("literature"):
                ax.scatter(p[xkey],p[ykey],marker="s",s=24,c="#94a3b8",alpha=.58,edgecolors="white",linewidths=.4,zorder=2)
        # Historical released paper curves (All750 metrics, measured at their recorded settings).
        for core,color in (("P","#64748b"),("E","#475569")):
            rows=sorted((p for p in historical if p.get("branch")==core and p.get("scopes",{}).get("all750",{}).get(xkey) is not None),key=lambda p:p["knob"])
            if not rows: continue
            vals=[]
            for p in rows:
                sc=p["scopes"]["all750"]
                vals.append({"x":p.get("ips") if xkey=="ips" else sc.get(xkey),"y":sc.get(ykey),"name":p["name"],"knob":p["knob"]})
            vals=[p for p in vals if p["x"] is not None and p["y"] is not None]
            if panel<2:
                ax.plot([p["x"] for p in vals],[p["y"] for p in vals],"--",lw=1.15,color=color,alpha=.72,zorder=3)
            ax.scatter([p["x"] for p in vals],[p["y"] for p in vals],s=13,c=color,alpha=.42,zorder=3)
        # New R5 arms: color encodes training intervention, markers join measured inference knob levels.
        for arm in LABELS:
            rows=sorted((p for p in points if p["arm"]==arm),key=lambda p:p["value"])
            if not rows:continue
            xs=[p["speed_proxy_ips"] if xkey=="ips" else p[xkey] for p in rows]
            ys=[p[ykey] for p in rows]
            if panel<2:
                ax.plot(xs,ys,color=COLORS[arm],lw=1.55,alpha=.68,zorder=5)
            ax.scatter(xs,ys,c=COLORS[arm],marker=MARKERS[arm],s=37,edgecolors="white",linewidths=.55,label=LABELS[arm],zorder=7)
            for p,x,y in zip(rows,xs,ys):
                knob=("λ=" if p["core"]=="E" else "s=")+f"{p['value']:.2f}"
                if panel<2:
                    ax.annotate(knob,(x,y),xytext=(3,4),textcoords="offset points",fontsize=6.1,color=COLORS[arm])
        # Observed combined frontier for this exact two-axis panel, not an interpolated envelope.
        union=[]
        for p in points:
            x=p["speed_proxy_ips"] if xkey=="ips" else p[xkey]
            union.append({"x":x,"y":p[ykey],"arm":p["arm"]})
        f=front(union,"x","y",min_x=xkey=="ips")
        if len(f)>1:
            ax.plot([p["x"] for p in f],[p["y"] for p in f],color="#111827",ls=(0,(4,3)),lw=1.8,zorder=8)
        ax.set_title(title,fontweight="bold")
        ax.set_xlabel(xlabel,fontweight="bold");ax.set_ylabel(ylabel,fontweight="bold")
        ax.grid(True,ls=":",alpha=.35)
        if xkey=="ips": ax.set_xscale("log")
    # Compact legend separates new experiment knobs from historical references.
    handles=[Line2D([],[],color=COLORS[k],marker=MARKERS[k],lw=1.5,ms=5,label=LABELS[k]) for k in LABELS if any(p["arm"]==k for p in points)]
    handles += [Line2D([],[],color="#64748b",ls="--",label="Released paper E/P curves (All750)"),
                Line2D([],[],color="#111827",ls=(0,(4,3)),label="R5 observed two-axis envelope"),
                Line2D([],[],color="#94a3b8",marker="s",ls="",label="External references")]
    fig.legend(handles=handles,loc="outside lower center",ncol=5,frameon=False,fontsize=7.1)
    fig.suptitle("All750 · R5 training-parameter results overlaid on the paper's three-panel metric design",fontsize=12,fontweight="bold")
    fig.text(.5,.018,"R5 uses fixed_996; all points are full test750 (600 Cross + 150 Same, no bypass). Third-panel x uses historical core speed proxies only (P 14.3 / E 33.1 img/s), not R5 checkpoint benchmarks.",ha="center",fontsize=7.1,color="#475569")
    fig.savefig(OUT_SVG,bbox_inches="tight",facecolor="white")
    svg=OUT_SVG.read_text(encoding="utf-8");svg=svg[svg.index("<svg"):]
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>R5 All750 paper triptych</title><style>body{margin:0;font-family:system-ui,sans-serif}svg{display:block;width:100%;height:auto}</style><body>'''+svg+"</body></html>"
    OUT_HTML.write_text(html,encoding="utf-8")
    print(OUT_SVG)


if __name__=="__main__": main()
