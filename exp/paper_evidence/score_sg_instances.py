"""Score instance similarity for the preserved StyleGallery test750 images."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

from .common import ROOT, OUT, read, sha, write
from .scoring import _cluster_ci, _features, _load_referee


DEST = ROOT / 'runs/paper_evidence_r3/s2/matched_one'
SG_IMAGES = ROOT / 'docs/baseline/StyleGallery/images'
SG_OUTPUT_ROOT = ROOT.parent / 'StyleGallery_src/StyleGallery-main/sg750_run'
# Match storage_3060's original F-drive WSL cold checkout by default.
COLD_ROOT = Path(os.environ.get('WEAVE_COLD_ROOT') or Path('/', 'mnt', 'f', 'WEAVE'))

def _sg_file(name: str) -> Path:
    for path in (ROOT / 'docs/baseline/StyleGallery' / name, COLD_ROOT / 'docs/baseline/StyleGallery' / name):
        if path.is_file():
            return path
    raise FileNotFoundError(f'StyleGallery file missing from hot and cold paths: {name}')
SCORE_LOG = OUT / 's2/logs/score_sg_instances.progress.log'


def _canonical(image):
    from PIL import Image

    try:
        image.draft('RGB', (768, 768))
    except Exception:
        pass
    image = image.convert('RGB')
    width, height = image.size
    if width != height:
        side = min(width, height)
        image = image.crop(((width-side)//2, (height-side)//2,
                            (width+side)//2, (height+side)//2))
    return image.resize((512, 512), Image.Resampling.BILINEAR)


def _image_path(index: int, task_id: str) -> Path:
    suffix = hashlib.sha256(task_id.encode()).hexdigest()[:10]
    name = f'{index:04d}_{suffix}.png'
    local = SG_IMAGES / name
    remote_copy = SG_OUTPUT_ROOT / name
    return local if local.is_file() else remote_copy


def _log(message: str) -> None:
    line = f'{time.strftime("%Y-%m-%dT%H:%M:%S%z")} {message}'
    print(line, flush=True)
    SCORE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with SCORE_LOG.open('a', encoding='utf-8') as stream:
        stream.write(line + '\n')


def score(*, expected_sg_sha256: str):
    started = time.monotonic()
    from PIL import Image
    SCORE_LOG.parent.mkdir(parents=True, exist_ok=True)
    SCORE_LOG.write_text('', encoding='utf-8')

    tasks = read(ROOT / 'eval_protocol/tasks_750.json')['tasks']
    if len(tasks) != 750 or len({row['task_id'] for row in tasks}) != 750:
        raise ValueError('Expected canonical unique test750 task set')
    with (ROOT / 'docs/baseline/StyleGallery/sg750_manifest.csv').open(
            encoding='utf-8-sig', newline='') as stream:
        manifest = list(csv.DictReader(stream))
    if len(manifest) != 750 or [row['task_id'] for row in manifest] != [t['task_id'] for t in tasks]:
        raise ValueError('StyleGallery image manifest does not match canonical task order')

    previous = read(ROOT / 'runs/paper_evidence_r3/s1/same150/per_task.json')['rows']
    previous_sg = {r['task_id']: r['metrics']['StyleGallery'] for r in previous
                   if 'StyleGallery' in r['metrics']}
    historical_sg = read(ROOT / 'docs/baseline/StyleGallery/eval_stylegallery.json')['rows']
    historical_by_id = {r['task_id']: r for r in historical_sg}
    if len(historical_by_id) != 750:
        raise ValueError('Historical StyleGallery per-task result must contain 750 unique task IDs')
    execution = [json.loads(line) for line in
                 (ROOT / 'docs/baseline/StyleGallery/execution.jsonl').read_text(encoding='utf-8').splitlines()
                 if line.strip()]
    execution_sha = sha(ROOT / 'docs/baseline/StyleGallery/execution.jsonl')
    if execution_sha != expected_sg_sha256:
        raise ValueError('StyleGallery execution log changed from the frozen S2 contract')
    if len(execution) != 750 or {row['task_id'] for row in execution} != {t['task_id'] for t in tasks}:
        raise ValueError('StyleGallery execution evidence is incomplete or mismatched')
    execution_by_id = {row['task_id']: row for row in execution}
    if any(not row.get('success') or row.get('returncode') != 0 for row in execution):
        raise ValueError('StyleGallery execution log contains failed tasks')
    if not SG_OUTPUT_ROOT.is_dir():
        raise FileNotFoundError(f'Preserved StyleGallery output directory missing: {SG_OUTPUT_ROOT}')
    images, paths = [], []
    for index, (task, record) in enumerate(zip(tasks, manifest)):
        path = _image_path(index, task['task_id'])
        if not path.is_file():
            raise FileNotFoundError(f'Missing preserved StyleGallery image: {path}')
        remote_path = SG_OUTPUT_ROOT / path.name
        if not remote_path.is_file():
            raise FileNotFoundError(f'Missing original remote StyleGallery output: {path.name}')
        if path != remote_path and sha(remote_path) != sha(path):
            raise ValueError(f'Local and original StyleGallery PNG differ: {path.name}')
        if task['task_id'] != record['task_id']:
            raise ValueError(f'SG manifest task mismatch at index {index}')
        digest = sha(path)
        exec_record = execution_by_id[task['task_id']]
        if Path(exec_record['result']).name != path.name:
            raise ValueError(f'StyleGallery execution output filename mismatch: {task["task_id"]}')
        old = previous_sg.get(task['task_id'])
        if old is not None and old.get('output_sha256') != digest:
            raise ValueError(f'S1 Same150 StyleGallery output changed: {task["task_id"]}')
        with Image.open(path) as image:
            images.append(_canonical(image))
        paths.append((remote_path, digest))
    _log('validated SG task/reference/image contracts for 750 IDs; loading frozen CSD/DINO referees')

    referee = _load_referee('cuda')
    dino, csd, csd_scores = _features(images, referee, batch=8)
    _log('scored 750 preserved SG outputs with frozen CSD and DINO')
    from .matched_one import input_contract
    _, _, refs = input_contract(full_test750=True)
    ref_manifest = read(ROOT / 'eval_protocol/references_v1.json')['references']
    ref_images, source_images = [], []
    for style, path in refs.items():
        with Image.open(path) as image:
            ref_images.append(_canonical(image))
    for task in tasks:
        source_path = ROOT / task['source_rel_path']
        if sha(source_path) != task['source_sha256']:
            raise ValueError(f'Source image hash mismatch: {task["task_id"]}')
        with Image.open(source_path) as image:
            source_images.append(_canonical(image))
    ref_dino, ref_csd, _ = _features(ref_images, referee, batch=1)
    source_dino, _, _ = _features(source_images, referee, batch=8)
    _log('scored source and five original task reference images')
    import torch
    from src.utils.features import reference_bank
    bank = reference_bank('cuda')['dino']
    del referee
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    from src.utils import _local_eval_refs
    from src.utils import features as feature_module
    ref_contract = read(DEST / 'contract.json')['references']
    for style, path in refs.items():
        if sha(path) != ref_contract[style]['sha256']:
            raise ValueError(f'Original reference hash mismatch: {style}')
    style_index = {style: i for i, style in enumerate(refs)}
    ref_csd_by_style = {style: ref_csd[i] for i, style in enumerate(refs)}
    from src.utils._local_eval_refs import to_lpips_input
    lpips_values = []
    import lpips
    lpips_model = lpips.LPIPS(net='alex', verbose=False).cuda().eval()
    with torch.inference_mode():
        for start in range(0, len(images), 4):
            generated = __import__('torch').stack([
                __import__('torch').from_numpy(np.array(images[i], copy=True)).permute(2, 0, 1)
                for i in range(start, min(start + 4, len(images)))
            ]).float() / 255
            sources = __import__('torch').stack([
                __import__('torch').from_numpy(np.array(source_images[i], copy=True)).permute(2, 0, 1)
                for i in range(start, min(start + 4, len(images)))
            ]).float() / 255
            values = lpips_model(to_lpips_input(generated.cuda()), to_lpips_input(sources.cuda()))
            lpips_values.extend(values.flatten().cpu().numpy().tolist())
    _log('scored SG source LPIPS with RGB01 inputs')
    del lpips_model
    gc.collect()
    torch.cuda.empty_cache()
    scores = csd_scores
    task_by_id = {r['task_id']: r for r in tasks}
    rows = []
    for i, (task, (path, digest)) in enumerate(zip(tasks, paths)):
        style = task['target_style']
        sid = int(task['target_style_id'])
        source_stem = task['source_stem']
        bank_rows = bank[sid].detach().cpu().numpy()
        keep = [j for j, rec in enumerate(ref_manifest[style]) if rec['stem'] != source_stem]
        rows.append({
            'task_id': task['task_id'], 'src_stem': source_stem,
            'is_cross': bool(task['is_cross']), 'target_style': style,
            'output_file': path.name, 'output_sha256': digest,
            'dino_c': float(dino[i] @ source_dino[i]),
            'inst_dino_s': float(dino[i] @ ref_dino[style_index[style]]),
            'inst_csd': float(csd[i] @ ref_csd_by_style[style]),
            'bank_dino_s': float(np.max(dino[i] @ bank_rows[keep].T)),
            'dino_s': float(np.max(dino[i] @ bank_rows[keep].T)),
            'target_top1': int(scores[i].argmax() == sid),
            'lpips': float(lpips_values[i]),
        })

    metrics_path = DEST / 'matched_one_metrics.json'
    metrics = read(metrics_path)
    v36_by_arm = {}
    for arm in ('Matched_One_35', 'Matched_One_50', 'Matched_One_65', 'Matched_One_80'):
        pack = read(DEST / 'raw' / arm / 'score.json')
        if len(pack['rows']) != 750 or len({r['task_id'] for r in pack['rows']}) != 750:
            raise ValueError(f'{arm} scored rows are incomplete')
        v36_by_arm[arm] = {r['task_id']: r for r in pack['rows']}

    result = {
        'protocol': 'Canonical preprocessing and frozen referee are shared across preserved SG RGB outputs, original sources, original task references, and V36 outputs.',
        'n': len(rows), 'cross600': sum(r['is_cross'] for r in rows),
        'same150': sum(not r['is_cross'] for r in rows),
        'reference_hashes': read(DEST / 'contract.json')['references'],
        'runtime': {'python': platform.python_version(), 'torch': torch.__version__,
                    'device': 'cuda', 'sys_executable': sys.executable},
        'bootstrap': {'method': 'source-cluster paired bootstrap', 'draws': 2000,
                      'seed': 20261129, 'clusters_cross': 150},
        'sg_execution_sha256': sha(ROOT/'docs/baseline/StyleGallery/execution.jsonl'),
        'sg_manifest_sha256': sha(ROOT/'docs/baseline/StyleGallery/sg750_manifest.csv'),
        'sg_result_sha256': sha(ROOT/'docs/baseline/StyleGallery/eval_stylegallery.json'),
        'source_shas': {t['task_id']: t['source_sha256'] for t in tasks},
        'output_hashes': {r['task_id']: r['output_sha256'] for r in rows},
        'arms': {}, 'per_task_rows': rows, 'paired_task_rows': {},
        'elapsed_seconds': time.monotonic() - started,
    }
    result['evaluator_code_sha256'] = {
        'local_eval_refs.py': sha(Path(_local_eval_refs.__file__)),
        'features.py': sha(Path(feature_module.__file__)),
    }
    _log('beginning exact task-ID joins and 2,000-draw source-cluster paired bootstrap')
    sg_map = {r['task_id']: r for r in rows}
    for arm, by_id in v36_by_arm.items():
        if set(by_id) != set(sg_map):
            raise ValueError(f'{arm} task ID coverage differs from StyleGallery')
        result['paired_task_rows'][arm] = [
            {
                'task_id': tid,
                'src_stem': task_by_id[tid]['source_stem'],
                'is_cross': bool(task_by_id[tid]['is_cross']),
                'stylegallery': {metric: sg_map[tid][metric] for metric in
                                 ('inst_dino_s', 'inst_csd', 'dino_c', 'dino_s', 'lpips', 'target_top1')},
                'v36': {metric: by_id[tid][metric] for metric in
                        ('inst_dino_s', 'inst_csd', 'dino_c', 'dino_s', 'lpips', 'target_top1')},
            }
            for tid in sorted(sg_map)
        ]
        block = {}
        for metric in ('inst_dino_s', 'inst_csd', 'dino_c', 'dino_s', 'lpips', 'target_top1'):
            deltas = np.asarray([by_id[tid][metric] - sg_map[tid][metric]
                                 for tid in sorted(sg_map)], dtype=float)
            clusters = [task_by_id[tid]['source_stem'] for tid in sorted(sg_map)]
            block[metric] = {
                'v36_cross600': _cluster_ci([by_id[tid][metric] for tid in sorted(sg_map)
                                             if task_by_id[tid]['is_cross']],
                                            [task_by_id[tid]['source_stem'] for tid in sorted(sg_map)
                                             if task_by_id[tid]['is_cross']]),
                'sg_cross600': _cluster_ci([sg_map[tid][metric] for tid in sorted(sg_map)
                                            if task_by_id[tid]['is_cross']],
                                           [task_by_id[tid]['source_stem'] for tid in sorted(sg_map)
                                            if task_by_id[tid]['is_cross']]),
                'delta_cross600': _cluster_ci([by_id[tid][metric] - sg_map[tid][metric]
                                               for tid in sorted(sg_map) if task_by_id[tid]['is_cross']],
                                              [task_by_id[tid]['source_stem'] for tid in sorted(sg_map)
                                               if task_by_id[tid]['is_cross']]),
                'delta_same150': _cluster_ci([by_id[tid][metric] - sg_map[tid][metric]
                                              for tid in sorted(sg_map) if not task_by_id[tid]['is_cross']],
                                             [task_by_id[tid]['source_stem'] for tid in sorted(sg_map)
                                              if not task_by_id[tid]['is_cross']]),
                'delta_all750': _cluster_ci(deltas, clusters),
            }
        result['arms'][arm] = block
    write(DEST / 'matched_one_instance_comparison.json', result)
    metrics['paired_instance_vs_sg'] = result['arms']
    write(metrics_path, metrics)
    gc.collect()
    torch.cuda.empty_cache()
    _log(f'completed exact task-ID joins and source-cluster CI; elapsed={result["elapsed_seconds"]:.1f}s')
    print(json.dumps({arm: {m: block[m]['delta_cross600'] for m in block}
                      for arm, block in result['arms'].items()}, indent=2), flush=True)
    _log(f'completed exact task-ID joins and source-cluster CI; elapsed={result["elapsed_seconds"]:.1f}s')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--expected-sg-sha256', required=True)
    score(expected_sg_sha256=parser.parse_args().expected_sg_sha256)
