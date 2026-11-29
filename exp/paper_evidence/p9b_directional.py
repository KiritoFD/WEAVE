"""Recompute registered P9B direction contrasts from recovered task-level rows."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .common import ROOT, read, sha, write
from .scoring import _cluster_ci

OUT = ROOT / 'runs/paper_evidence_r3/s3/p9b_directional_existing.json'
ARMS = ('D0_sdvae', 'D1_wikiart_ft', 'D2_s10b')
METRICS = ('csd', 'dino_s')


def _load(tag):
    p = ROOT / 'runs/v35_final/measured' / tag / 'eval.json'
    rows = read(p)['rows']
    if len(rows) != 750 or len({r['task_id'] for r in rows}) != 750:
        raise ValueError(f'{tag}: expected 750 unique rows')
    return p, {r['task_id']: r for r in rows}


def run():
    tasks = {t['task_id']: t for t in read(ROOT / 'eval_protocol/tasks_750.json')['tasks']}
    out = {'protocol': 'Recovered P9B exact task rows; same target-score component on correct and wrong requested-target latent; source-cluster paired bootstrap.',
           'inputs': {}, 'contrasts': {}}
    for level in ('s085', 's100'):
        for metric in METRICS:
            out['contrasts'][f'{level}_{metric}'] = {}
            for decoder in ARMS:
                correct_path, correct = _load(f'P9B_p8_{level}_{decoder}')
                wrong_path, wrong = _load(f'P9B_p8_{level}_wrong_{decoder}')
                crows, wrows, source, diffs = [], [], [], []
                for tid in sorted(tasks):
                    task = tasks[tid]
                    if not task['is_cross']:
                        continue
                    cr, wr = correct[tid], wrong[tid]
                    target = int(task['target_style_id'])
                    key = 'csd_scores_5' if metric == 'csd' else 'style_scores_5'
                    cval, wval = float(cr[key][target]), float(wr[key][target])
                    if not np.isfinite(cval + wval):
                        raise ValueError(f'Nonfinite {metric}: {tid}')
                    crows.append(tid); wrows.append(tid); source.append(task['source_stem'])
                    diffs.append(cval - wval)
                base = f'{level}_{decoder}'
                out['inputs'][base] = {
                    'correct': str(correct_path.relative_to(ROOT)), 'correct_sha256': sha(correct_path),
                    'wrong': str(wrong_path.relative_to(ROOT)), 'wrong_sha256': sha(wrong_path),
                    'cross_tasks': len(diffs), 'source_clusters': len(set(source))}
                out['contrasts'][f'{level}_{metric}'][decoder] = _cluster_ci(diffs, source)
                out['contrasts'][f'{level}_{metric}'][decoder]['_task_differences'] = dict(zip(crows, diffs))
        for metric in METRICS:
            key = f'{level}_{metric}'
            decoder_rows = out['contrasts'][key]
            for base, candidate in (('D0_sdvae', 'D2_s10b'), ('D1_wikiart_ft', 'D2_s10b')):
                a = decoder_rows[base]['_task_differences']
                b = decoder_rows[candidate]['_task_differences']
                ids = sorted(a.keys() & b.keys())
                task_meta = tasks
                decoder_rows[f'{candidate}_minus_{base}'] = _cluster_ci(
                    [b[tid] - a[tid] for tid in ids],
                    [task_meta[tid]['source_stem'] for tid in ids])
            for decoder in ARMS:
                del decoder_rows[decoder]['_task_differences']
    out['interpretation'] = ('Finite endpoint contrast for the originally requested target score; this is not a local derivative. '
                             'CSD and DINO style use their target-class component. Wrong-run target-follow is a separate statistic.')
    write(OUT, out)
    print(json.dumps(out, indent=2), flush=True)
    return out


if __name__ == '__main__':
    run()
