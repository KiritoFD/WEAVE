"""Summarize registered same-reference rows without mixing historical SG scores."""
from __future__ import annotations

from .common import ROOT, sha, write
from .matched_content import ARMS, METRICS, load_comparison
from .scoring import _cluster_ci

OUT = ROOT / 'docs/archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/evidence/s2_matched_one_instance.json'


def run():
    path, pack, tasks, arms, baseline = load_comparison()
    sg = {r['task_id']: r for r in baseline}
    result = {
        'schema': 'r3_same_reference_summary_v2',
        'protocol': 'Canonical test750 development set; not Artist-Holdout.',
        'reference_contract': 'Same five original SG RGB references, verified SHA and per-task joins.',
        'evaluation_contract': 'S2 shared center-crop RGB512 bilinear preprocessing and frozen referee; SG preserved outputs rescored. Historical SG C/LPIPS belong to a separate scoring contract.',
        'source_clusters': 150, 'cross600': 600, 'same150': 150,
        'inputs': {'comparison': path.relative_to(ROOT).as_posix(), 'comparison_sha256': sha(path),
                   'tasks_sha256': sha(ROOT / 'eval_protocol/tasks_750.json')},
        'sg_rescored': {}, 'arms': {},
    }
    for split, cross in (('cross600', True), ('same150', False), ('all750', None)):
        ids = sorted(t['task_id'] for t in tasks if cross is None or t['is_cross'] == cross)
        clusters = [sg[tid]['src_stem'] for tid in ids]
        result['sg_rescored'][split] = {
            metric: _cluster_ci([sg[tid][metric] for tid in ids], clusters) for metric in METRICS}
        for arm in ARMS:
            by_id = {r['task_id']: r for r in arms[arm]}
            block = result['arms'].setdefault(arm, {'n': 750, 'metrics': {}})
            for metric in METRICS:
                q = block['metrics'].setdefault(metric, {})
                q[split] = _cluster_ci([by_id[tid][metric] for tid in ids], clusters)
                q[f'paired_{split}_delta_vs_sg'] = _cluster_ci(
                    [by_id[tid][metric] - sg[tid][metric] for tid in ids], clusters)
    write(OUT, result)
    print(f'Wrote {OUT.relative_to(ROOT)}: four exact test750 arms and common SG rescoring')
    return result


if __name__ == '__main__':
    run()
