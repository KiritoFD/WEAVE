#!/usr/bin/env python3
"""Reproduce the All750 Pareto plot from data/frontier_all750.csv."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader((HERE / 'data/frontier_all750.csv').open(encoding='utf-8')))
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for curve, col in [('P11_k1_2b', '#059669'), ('P00_k1_4b', '#047857'), ('P00_k8_4b', '#64748b')]:
    pts = [r for r in rows if r['curve'] == curve]
    ax.plot([float(r['dino_c']) for r in pts], [float(r['csd_top1_pct']) for r in pts], marker='o', label=curve, color=col)
ax.set_xlabel('DINO-C (Content)')
ax.set_ylabel('CSD Top-1 (%)')
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(HERE / 'figures/reproduced_frontier.png', dpi=200)
print('Saved figures/reproduced_frontier.png')
