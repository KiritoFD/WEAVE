"""Plot accepted ablation points beside public and historical quality references."""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path
import sys


def render(namespace: dict, path: Path) -> None:
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from src.eval.ablation.analysis import check_eval
    from src.eval.pareto import frontier_indices

    report = json.loads(path.read_text(encoding='utf-8'))
    repo, output = namespace['REPO'], namespace['FIG_DIR']
    trained = []
    for position, argument in enumerate(sys.argv):
        if argument != '--trained-results':
            continue
        trained_report = json.loads(Path(sys.argv[position + 1]).read_text(encoding='utf-8'))
        assert trained_report['status'] == 'verified'
        assert len(trained_report['points']) == trained_report['verified_arms']
        trained.extend(trained_report['points'])
    tasks = json.loads((repo / 'eval_protocol/tasks_750.json').read_text(encoding='utf-8'))['tasks']
    for point in report['points'] + trained:
        source = repo / point['eval_source']
        assert hashlib.sha256(source.read_bytes()).hexdigest() == point['eval_sha256'], source
        check_eval(source, tasks)
        if point in trained:
            assert hashlib.sha256(source.with_name('meta.json').read_bytes()).hexdigest() == point['meta_sha256']
    references = json.loads((repo / 'docs/presentation/figures/pareto_points.json').read_text(encoding='utf-8'))['cross600']
    def coordinates(rows):
        return [{'label': p['name'], 'dc': p['dino_c'], 'ds': p['dino_s'], 't1': p['target_top1_percent']} for p in rows]
    public = coordinates([p for p in references['external'] if p['literature']])
    other = coordinates([p for p in references['external'] if not p['literature']])
    groups = [('Public literature', public, '#64748b', 's'),
              ('Commercial / other references', other, '#d97706', '^'),
              ('Historical E/P (separate contract)', coordinates(references['ours']), '#059669', 'o'),
              (f"Phase A: {len(report['points'])}/177 arms verified", report['points'], '#7c3aed', '*')]
    for family, weight, color, markers in (
            ('B1', 'online', '#2563eb', ('D', 'o', 's')),
            ('B1', 'fixed_994', '#dc2626', ('v', 's', 'D')),
            ('B2', 'online', '#0891b2', ('P', '^', 'o')),
            ('B2', 'fixed_994', '#c026d3', ('X', '*', 'v'))):
        for (batch, seed), marker in zip(((96, 42), (32, 42), (32, 43)), markers):
            points = [p for p in trained if p['checkpoint']['name'].startswith(family + '_')
                      and p['checkpoint']['weight_type'] == weight
                      and p['checkpoint']['seed'] == seed
                      and p['training_request']['e']['batch_size'] == batch]
            if points:
                groups.append((f'{family} seed{seed} / batch{batch} / {weight} ({len(points)} pts)', points, color, marker))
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
    static.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=4, fontsize=7)
    static.suptitle('RTX 3060 full Test750 ablations; Cross600 coordinates; Same150 validated separately')
    static.tight_layout(rect=(0, .14, 1, .94))
    interactive.update_layout(template='plotly_white', title=f"3060 accepted ablations: A {len(report['points'])}/177 + trained B1/B2 {len(trained)} points; total {len(report['points']) + len(trained)}", height=600)
    output.mkdir(parents=True, exist_ok=True)
    caption = 'Measured points only. Dashed lines join non-dominated observations within each group; they are not interpolated outcomes. Historical, phase-A, batch96 and batch32 trained B1/B2 contracts and training seeds remain separate. Seed42 B1/B2 and seed43 B1 are accepted; seed43 B2, seed44 and P/C remain pending. No independent Holdout or three-seed summary is included. Timing is omitted because generation wall time is not an inference benchmark.'
    for destination in (output, repo / 'docs/ablation/figures'):
        destination.mkdir(parents=True, exist_ok=True)
        stem = 'cleave_pareto_latest' if destination == output else ('ablation_verified' if trained else 'phase_a_verified')
        static.savefig(destination / f'{stem}.svg')
        static.savefig(destination / f'{stem}.png', dpi=160)
        document = interactive.to_html(include_plotlyjs=True, full_html=True)
        (destination / f'{stem}.html').write_text(document.replace('</body>', '<p>' + html.escape(caption) + '</p></body>'), encoding='utf-8')
    plt.close(static)
    print(f"Wrote SVG/PNG/interactive HTML: A {len(report['points'])} arms, trained B1/B2 {len(trained)} points")
