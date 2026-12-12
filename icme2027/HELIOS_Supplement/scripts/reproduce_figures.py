#!/usr/bin/env python3
"""Reproduce the 3-panel All750 Pareto triptych from data/*.csv."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader((HERE / 'data/frontier_all750.csv').open(encoding='utf-8')))
main = list(csv.DictReader((HERE / 'data/main_results.csv').open(encoding='utf-8')))
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
for curve, col in [('P11_k1_2b', '#059669'), ('P00_k1_4b', '#047857'), ('P00_k8_4b', '#94a3b8')]:
    pts = sorted([r for r in rows if r['curve'] == curve], key=lambda x: float(x['s']))
    axes[0].plot([float(r['dino_c']) for r in pts], [float(r['dino_s']) for r in pts], marker='o', ms=3.5, label=curve, color=col)
    axes[1].plot([float(r['dino_c']) for r in pts], [float(r['csd_top1_pct']) for r in pts], marker='o', ms=3.5, label=curve, color=col)
bases = [m for m in main if not m['method'].startswith('HELIOS_')]
for m in bases:
    axes[0].scatter(float(m['dino_c']), float(m['dino_s']), marker='s', s=25, color='#3f77aa')
    axes[1].scatter(float(m['dino_c']), float(m['csd_top1_pct']), marker='s', s=25, color='#3f77aa')
    if m['ms_img']:
        axes[2].scatter(1000.0 / float(m['ms_img']), float(m['bss']), marker='s', s=25, color='#3f77aa')
for h in [m for m in main if m['method'].startswith('HELIOS_')]:
    axes[2].scatter(1000.0 / float(h['ms_img']), float(h['bss']), marker='o', s=45, color='#059669')
axes[0].set(xlabel='DINO-C', ylabel='DINO-S', title='(a) Content vs Style')
axes[1].set(xlabel='DINO-C', ylabel='CSD Top-1 (%)', title='(b) Content vs Specificity')
axes[2].set(xlabel='Throughput (img/s, log)', ylabel='BSS', xscale='log', title='(c) BSS vs Speed')
for ax in axes:
    ax.grid(alpha=0.25)
axes[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(HERE / 'figures/reproduced_frontier.png', dpi=200)
print('Saved figures/reproduced_frontier.png')
