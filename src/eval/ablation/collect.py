"""Accept recovered full-family Test750 scores and their frozen PNG metadata."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from src.eval.ablation.analysis import check_eval
from src.eval.ablation.runner import contract_hash, phase_arms
from src.eval.runner import summarize_measured_arm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    destination = root / 'docs/ablation/data'
    tasks = json.loads((root / 'eval_protocol/tasks_750.json').read_text())['tasks']
    task_ids = [task['task_id'] for task in tasks]
    assert len(task_ids) == len(set(task_ids)) == 750
    manifest_path = args.source / 'run_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    arms = {arm['name']: arm for arm in phase_arms(set(manifest['families']))}
    families = {}
    for family, expected in (('baseline', 9), ('A1', 32), ('A2', 55), ('A3', 29), ('A4', 40), ('A5', 12)):
        source = args.source / f'{family}_summary.json'
        if not source.is_file():
            continue
        summary = json.loads(source.read_text(encoding='utf-8'))
        assert len(summary['arms']) == expected, family
        families[family] = summary
    points = []
    for family, summary in families.items():
        for name, recorded in sorted(summary['arms'].items()):
            source = args.source / 'measured' / name / 'eval.json'
            meta_path = args.source / 'png' / name / 'meta.json'
            check_eval(source, tasks)
            measured = json.loads(source.read_text())
            rows = measured['rows']
            assert len({row['src_stem'] for row in rows}) == 150
            assert sum(row['is_cross'] for row in rows) == 600
            for metric in ('dino_c', 'dino_s', 'target_top1', 'target_margin', 'clip_s', 'style_affinity', 'lpips'):
                assert np.isfinite([row[metric] for row in rows]).all(), (name, metric)
            meta = json.loads(meta_path.read_text())
            assert meta['complete'] and meta['n_tasks'] == meta['n_written'] == 750
            expected_contract = contract_hash({'run': manifest['contract_sha256'], 'arm': arms[name]})
            assert meta['arm'] == name and meta['ablation_contract_sha256'] == expected_contract
            assert meta['run_manifest_sha256'] == manifest_sha
            assert meta['checkpoint_sha256'] == manifest['checkpoints']
            assert [task for batch in meta['batches'] for task in batch['ids']] == task_ids
            assert all(len(batch['ids']) == len(batch['pixel_sha256']) and
                       all(len(digest) == 64 for digest in batch['pixel_sha256']) for batch in meta['batches'])
            actual = summarize_measured_arm(name, source.parent)
            for scope in ('cross600', 'same150'):
                assert actual[scope]['n'] == (600 if scope == 'cross600' else 150)
                assert all(abs(actual[scope][key] - value) < 1e-10 for key, value in recorded[scope].items())
            assert all(row['n'] == 120 for row in actual['per_target_cross120'].values())
            saved = destination / 'measured' / name
            saved.mkdir(parents=True, exist_ok=True)
            for original in (source, meta_path):
                target = saved / original.name
                if target.is_file():
                    assert target.read_bytes() == original.read_bytes(), f'Existing evidence changed: {target}'
                shutil.copyfile(original, target)
            points.append({'label': name, 'family': family,
                           'dc': actual['cross600']['dino_c'], 'ds': actual['cross600']['dino_s'],
                           't1': 100 * actual['cross600']['csd_top1'],
                           **{scope: actual[scope] for scope in ('cross600', 'same150', 'per_target_cross120')},
                           'eval_source': (saved / 'eval.json').relative_to(root).as_posix(),
                           'eval_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                           'meta_sha256': hashlib.sha256(meta_path.read_bytes()).hexdigest()})
    for family in families:
        shutil.copyfile(args.source / f'{family}_summary.json', destination / f'{family}_summary.json')
    shutil.copyfile(manifest_path, destination / 'run_manifest.json')
    report = {'status': 'complete_matrix' if len(points) == 177 else 'partial_matrix',
              'complete_matrix': len(points) == 177, 'verified_arms': len(points), 'total_arms': 177,
              'verified_at_utc': datetime.now(timezone.utc).isoformat(),
              'protocol': 'Test750 / Cross600 + Same150 / S10B / frozen release 20261207 / RTX 3060',
              'contract_sha256': manifest['contract_sha256'], 'run_manifest_sha256': manifest_sha,
              'pixel_verification': 'Referee checked original PNGs remotely; recovered metadata audited locally',
              'families': list(families), 'points': points}
    (destination / 'phase_a_verified.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    table = ['# 新 A 矩阵完整指标', '', 'Test750 同序750任务；主列Cross600，末列Same150；全部RTX 3060。', '',
             '| 臂 | DINO-C | DINO-S | Top-1 % | CLIP-S | Margin | Affinity | LPIPS | Same Top-1 % |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for point in points:
        row = point['cross600']
        values = [row[key] for key in ('dino_c', 'dino_s', 'clip_s', 'csd_margin', 'style_affinity', 'lpips')]
        table.append(f"| {point['label']} | {values[0]:.4f} | {values[1]:.4f} | {point['t1']:.2f} | "
                     f"{values[2]:.4f} | {values[3]:.4f} | {values[4]:.4f} | {values[5]:.4f} | "
                     f"{100 * point['same150']['csd_top1']:.2f} |")
    (root / 'docs/ablation/metrics.md').write_text('\n'.join(table) + '\n', encoding='utf-8')
    print(json.dumps({'verified_arms': len(points), 'families': list(families)}))


if __name__ == '__main__':
    main()
