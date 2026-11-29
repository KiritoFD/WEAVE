from __future__ import annotations
import hashlib
from pathlib import Path
import json
from .common import ROOT, read, write

OUT = ROOT / 'docs/CLEAVE_PAPER_REVIEW_R3/evidence/s2_matched_one_instance.json'
BASE = ROOT / 'runs/paper_evidence_r3/s2/matched_one'
ARM_NAMES = ('Matched_One_35', 'Matched_One_50', 'Matched_One_65', 'Matched_One_80')
METRICS = ('dino_c', 'inst_dino_s', 'inst_csd', 'dino_s', 'lpips', 'target_top1')


def run():
    tasks = read(ROOT / 'eval_protocol/tasks_750.json')['tasks']
    task_map = {r['task_id']: r for r in tasks}
    detailed_path = BASE / 'matched_one_instance_comparison.json'
    if not detailed_path.is_file():
        detailed_path = ROOT / 'runs/paper_evidence_r3/s2/matched_one_instance_comparison.json'
    summary_path = BASE / 'matched_one_metrics.json'
    if not summary_path.is_file():
        summary_path = ROOT / 'runs/paper_evidence_r3/s2/matched_one_metrics.remote.json'
    detailed = read(detailed_path)
    summary = read(summary_path)
    expected_ids = [r['task_id'] for r in tasks]
    if detailed['n'] != 750 or detailed['cross600'] != 600 or detailed['same150'] != 150:
        raise ValueError('S2 source coverage does not match canonical test750')
    result = {
        'protocol': 'Canonical test750; development set; not F1 Artist-Holdout.',
        'reference_contract': summary['reference_contract'],
        'task_ids_sha256': hashlib.sha256('\n'.join(expected_ids).encode()).hexdigest(),
        'source_clusters': 150,
        'cross600': 600,
        'same150': 150,
        'arms': {},
    }
    for arm in ARM_NAMES:
        per_task = detailed['paired_task_rows'][arm]
        ids = [r['task_id'] for r in per_task]
        if ids != sorted(expected_ids) or len(set(ids)) != 750:
            raise ValueError(f'{arm}: paired rows do not have exact canonical task coverage')
        if sum(bool(r['is_cross']) for r in per_task) != 600:
            raise ValueError(f'{arm}: incorrect Cross600 denominator')
        block = {'n': len(per_task), 'metrics': {}}
        for metric in METRICS:
            stat_metric = 'dino_s' if metric == 'bank_dino_s' else metric
            stats = detailed['arms'][arm][stat_metric]
            summary_metric = 'bank_dino_s' if metric == 'dino_s' else metric
            block['metrics'][metric] = {
                'cross600': stats['v36_cross600'],
                'same150': {
                    key: value for key, value in summary['arms'][arm]['metrics'][summary_metric]['same150'].items()
                },
                'paired_cross600_delta_vs_sg': stats['delta_cross600'],
                'paired_same150_delta_vs_sg': stats['delta_same150'],
            }
        block['task_ids_sha256'] = hashlib.sha256('\n'.join(ids).encode()).hexdigest()
        result['arms'][arm] = block
    write(OUT, result)
    print(f'Wrote {OUT.relative_to(ROOT)} with {len(result["arms"])} arms and {len(expected_ids)} tasks/arm')


if __name__ == '__main__':
    run()
