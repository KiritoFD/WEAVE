"""Plot accepted phase-A points beside public and historical quality references."""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path


def render(namespace: dict, path: Path) -> None:
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from src.eval.ablation.analysis import check_eval
    from src.eval.pareto import frontier_indices

    report = json.loads(path.read_text(encoding='utf-8'))
    repo, output = namespace['REPO'], namespace['FIG_DIR']
    tasks = json.loads((repo / 'eval_protocol/tasks_750.json').read_text(encoding='utf-8'))['tasks']
    for point in report['points']:
        source = repo / point['eval_source']
        assert hashlib.sha256(source.read_bytes()).hexdigest() == point['eval_sha256'], source
        check_eval(source, tasks)
    references = json.loads((repo / 'docs/presentation/figures/pareto_points.json').read_text(encoding='utf-8'))['cross600']
    def coordinates(rows):
        return [{'label': p['name'], 'dc': p['dino_c'], 'ds': p['dino_s'], 't1': p['target_top1_percent']} for p in rows]
    public = coordinates([p for p in references['external'] if p['literature']])
    other = coordinates([p for p in references['external'] if not p['literature']])
    groups = [('Public literature', public, '#64748b', 's'),
              ('Commercial / other references', other, '#d97706', '^'),
              ('Historical E/P (separate contract)', coordinates(references['ours']), '#059669', 'o'),
              (f"Phase A: {len(report['points'])}/177 arms verified", report['points'], '#7c3aed', '*')]
    static, axes = plt.subplots(1, 2, figsize=(13, 5))
    interactive = make_subplots(rows=1, cols=2, subplot_titles=('Content vs style', 'Content vs target accuracy'))
    for label, points, color, marker in groups:
        for column, (axis, key, ylabel) in enumerate(zip(axes, ('ds', 't1'), ('DINO-S ↑', 'CSD Top-1 (%) ↑')), 1):
            axis.scatter([p['dc'] for p in points], [p[key] for p in points], label=label, color=color, marker=marker, s=65)
            front = [points[i] for i in frontier_indices([(p['dc'], p[key]) for p in points])]
            axis.plot([p['dc'] for p in front], [p[key] for p in front], color=color, ls='--', lw=1)
            names = [p['label'] for p in points]
            interactive.add_trace(go.Scatter(x=[p['dc'] for p in points], y=[p[key] for p in points], mode='markers',
                name=label, legendgroup=label, showlegend=column == 1, marker={'color': color, 'size': 10},
                text=names, hovertemplate='%{text}<br>DINO-C=%{x:.5f}<br>value=%{y:.5f}<extra>%{fullData.name}</extra>'), row=1, col=column)
            interactive.add_trace(go.Scatter(x=[p['dc'] for p in front], y=[p[key] for p in front], mode='lines',
                line={'color': color, 'dash': 'dash', 'width': 1}, showlegend=False, hoverinfo='skip'), row=1, col=column)
            axis.set(xlabel='DINO-C ↑', ylabel=ylabel)
            axis.grid(alpha=.25)
            interactive.update_xaxes(title_text='DINO-C ↑', row=1, col=column)
            interactive.update_yaxes(title_text=ylabel, row=1, col=column)
    axes[0].legend(fontsize=8)
    static.suptitle('RTX 3060 phase A / full Test750; Cross600 coordinates; Same150 validated separately')
    static.tight_layout()
    interactive.update_layout(template='plotly_white', title='3060 phase A: verified full750 arms, partial matrix', height=550)
    output.mkdir(parents=True, exist_ok=True)
    caption = 'Measured points only. Dashed lines join non-dominated observations within each group; they are not interpolated outcomes. No independent Holdout or training-seed uncertainty was measured in this phase. Timing is omitted because generation wall time is not an inference benchmark.'
    for destination in (output, repo / 'docs/ablation/figures'):
        destination.mkdir(parents=True, exist_ok=True)
        stem = 'cleave_pareto_latest' if destination == output else 'phase_a_verified'
        static.savefig(destination / f'{stem}.svg')
        static.savefig(destination / f'{stem}.png', dpi=160)
        document = interactive.to_html(include_plotlyjs=True, full_html=True)
        (destination / f'{stem}.html').write_text(document.replace('</body>', '<p>' + html.escape(caption) + '</p></body>'), encoding='utf-8')
    plt.close(static)
    print(f"Wrote phase-A SVG/PNG/interactive HTML: {len(report['points'])} verified arms")
