"""Verify the completed matched-reference test750 evidence in place."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .common import ROOT, read, sha, write

BASE = ROOT / 'runs/paper_evidence_r3/s2/matched_one'
SG_ROOT = ROOT.parent / 'StyleGallery_src/StyleGallery-main/sg750_run'
ARMS = ('Matched_One_35', 'Matched_One_50', 'Matched_One_65', 'Matched_One_80')


def _id_sha(ids):
    return hashlib.sha256('\n'.join(ids).encode()).hexdigest()


def validate():
    tasks = read(ROOT / 'eval_protocol/tasks_750.json')['tasks']
    ids = [t['task_id'] for t in tasks]
    if len(ids) != 750 or len(set(ids)) != 750:
        raise ValueError('Canonical test750 task IDs must be unique')
    completed = read(BASE / 'generation_complete.json')
    contract = read(BASE / 'contract.json')
    if completed['n_per_arm'] != 750 or completed['evaluation_set'] != 'test750':
        raise ValueError('Generation completion marker has the wrong protocol')
    if completed['contract'] != contract:
        raise ValueError('Completion marker and current contract differ')
    manifest = [json.loads(line) for line in
                (BASE / 'matched_one_manifest.jsonl').read_text(encoding='utf-8').splitlines() if line]
    if [r['task_id'] for r in manifest] != ids:
        raise ValueError('Matched-reference manifest task order differs from canonical test750')
    execution = [json.loads(line) for line in
                 (ROOT / 'docs/baseline/StyleGallery/execution.jsonl').read_text(encoding='utf-8').splitlines()
                 if line]
    exec_by_id = {r['task_id']: r for r in execution}
    if len(exec_by_id) != 750 or set(exec_by_id) != set(ids):
        raise ValueError('StyleGallery execution records do not cover test750')
    image_hashes = {}
    for i, row in enumerate(manifest):
        name = f'{i:04d}_{hashlib.sha256(row["task_id"].encode()).hexdigest()[:10]}.png'
        source_path = SG_ROOT / name
        if not source_path.is_file() or Path(exec_by_id[row['task_id']]['result']).name != name:
            raise FileNotFoundError(f'Missing original StyleGallery output for {row["task_id"]}')
        digest = sha(source_path)
        if not exec_by_id[row['task_id']]['success'] or exec_by_id[row['task_id']]['returncode'] != 0:
            raise ValueError(f'StyleGallery execution failed for {row["task_id"]}')
        image_hashes[row['task_id']] = digest

    result = {
        'protocol': 'Canonical test750 development set; not Artist-Holdout.',
        'n': 750,
        'cross600': 600,
        'same150': 150,
        'task_ids_sha256': _id_sha(ids),
        'sg_execution_sha256': sha(ROOT / 'docs/baseline/StyleGallery/execution.jsonl'),
        'sg_output_sha256': image_hashes,
        'arms': {},
    }
    for arm in ARMS:
        metrics = read(BASE / 'raw' / arm / 'score.json')
        rows = metrics['rows']
        arm_ids = [r['task_id'] for r in rows]
        if len(arm_ids) != 750 or len(set(arm_ids)) != 750 or set(arm_ids) != set(ids):
            raise ValueError(f'{arm}: score rows do not cover the exact 750 IDs')
        if metrics.get('contract') != contract:
            raise ValueError(f'{arm}: score contract differs')
        raw_meta = read(BASE / 'raw' / arm / 'meta.json')
        raw_ids = [tid for batch in raw_meta['batches'] for tid in batch['ids']]
        if raw_ids != ids or raw_meta.get('complete') is not True:
            raise ValueError(f'{arm}: raw batches incomplete, duplicate, or reordered')
        if any(not all(k in r for k in ('inst_dino_s', 'inst_csd', 'dino_c', 'dino_s', 'lpips', 'target_top1'))
               for r in rows):
            raise ValueError(f'{arm}: required metric is missing')
        result['arms'][arm] = {
            'n': len(rows),
            'cross600': sum(bool(r['is_cross']) for r in rows),
            'same150': sum(not r['is_cross'] for r in rows),
            'raw_batches': len(raw_meta['batches']),
            'task_ids_sha256': _id_sha(arm_ids),
            'metrics_sha256': sha(BASE / 'raw' / arm / 'score.json'),
        }
        if result['arms'][arm]['cross600'] != 600 or result['arms'][arm]['same150'] != 150:
            raise ValueError(f'{arm}: incorrect split denominator')
    comparison_path = BASE / 'matched_one_instance_comparison.json'
    comparison = read(comparison_path)
    if comparison.get('n') != 750 or comparison.get('cross600') != 600 or comparison.get('same150') != 150:
        raise ValueError('Paired comparison coverage is incorrect')
    for arm in ARMS:
        if len(comparison['paired_task_rows'][arm]) != 750:
            raise ValueError(f'{arm}: exact paired task rows are missing')
        for metric in ('inst_dino_s', 'inst_csd'):
            ci = comparison['arms'][arm][metric]['delta_cross600']
            if ci['n'] != 600 or ci['bootstrap_draws'] != 2000 or ci['n_source_clusters'] != 150:
                raise ValueError(f'{arm}: incomplete paired {metric} bootstrap')
    result['comparison_sha256'] = sha(comparison_path)
    out = ROOT / 'runs/paper_evidence_r3/s2/s2_validation.json'
    write(out, result)
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == '__main__':
    validate()
