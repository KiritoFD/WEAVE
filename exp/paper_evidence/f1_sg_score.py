"""Score completed fresh F1 StyleGallery outputs against their original inputs."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

from .common import ROOT, read, sha, write
from .f1_sg import SELECTION
from .f1_shared_protocol import (check_evaluation_contract, feature_contract,
                                 validate_features, validate_output_u8)

DEFAULT_BASE = ROOT / 'runs/paper_evidence_r3/f1/rebuilt_v1'
STYLES = ('Early_Renaissance', 'Impressionism', 'Minimalism', 'Rococo', 'Ukiyo_e')
BOOT = 2000
SEED = 20261129


def _cluster_summary(rows, key):
    values = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
    clusters = np.asarray([r['src_stem'] for r in rows], dtype=str)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError(f'Cannot summarize empty/nonfinite F1 SG {key}')
    names, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(names))
    counts = np.bincount(inv, minlength=len(names))
    draws = np.random.default_rng(SEED).integers(0, len(names), size=(BOOT, len(names)))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    return {'mean': float(values.mean()), 'ci95': np.percentile(means, [2.5, 97.5]).tolist(),
            'p10': float(np.percentile(values, 10)), 'p90': float(np.percentile(values, 90)),
            'n': len(values), 'n_source_clusters': len(names), 'bootstrap_draws': BOOT, 'seed': SEED}


def _canonical_task_map(spec):
    tasks = spec['tasks']
    if len(tasks) != 750 or len({t['task_id'] for t in tasks}) != 750:
        raise ValueError('Fresh F1 spec requires exact 750 unique tasks')
    if sum(bool(t.get('is_cross')) for t in tasks) != 750:
        raise ValueError('Fresh F1 SG evaluation must be cross-style on all 750 rows')
    return {t['task_id']: t for t in tasks}


def _verify_png(path, file_sha, pixel_sha):
    from PIL import Image
    if sha(path) != file_sha:
        raise ValueError(f'Canonical PNG file SHA changed: {path}')
    with Image.open(path) as image:
        if image.size != (512, 512) or image.mode != 'RGB':
            raise ValueError(f'Expected exact RGB512 PNG: {path}')
        actual = hashlib.sha256(np.asarray(image, dtype=np.uint8).tobytes()).hexdigest()
    if actual != pixel_sha:
        raise ValueError(f'Canonical PNG pixel SHA changed: {path}')


def run(base: Path = DEFAULT_BASE, *, device='cuda', batch=4):
    import torch
    from PIL import Image
    from src.utils.features import FeatureStack

    if batch < 1:
        raise ValueError('F1 SG scoring requires a positive batch size')
    base = Path(base).resolve()
    spec_path = base / 'artist_holdout_750_spec.pt'
    prep_path = base / 'sg_fresh_preprocess_manifest.json'
    contract_path = base / 'f1_reference_contract.provenance.json'
    csv_path = base / 'sg_fresh_manifest.csv'
    run_dir = base / 'sg_artist750'
    execution_path = run_dir / 'execution.jsonl'
    output_path = run_dir / 'eval.json'
    if output_path.is_file():
        existing = read(output_path)
        expected = {'spec_sha256': sha(spec_path), 'preprocess_sha256': sha(prep_path),
                    'reference_contract_provenance_sha256': sha(contract_path),
                    'execution_sha256': sha(execution_path), 'batch_size': batch}
        if existing.get('inputs') != expected:
            raise ValueError('Existing F1 SG eval is from a different scorer/input contract')
        evaluator_hash = check_evaluation_contract(existing.get('evaluator_contract'))
        if (existing.get('scorer', {}).get('module_sha256') != sha(Path(__file__))
                or len(existing.get('rows', [])) != 750
                or any(row.get('evaluator_hash') != evaluator_hash for row in existing['rows'])):
            raise ValueError('Existing F1 SG evaluator/driver contract is stale or incomplete')
        return existing
    spec = torch.load(spec_path, map_location='cpu', weights_only=False)
    tasks = spec['tasks']
    task_by_id = _canonical_task_map(spec)
    prep = read(prep_path)
    csv_rows = list(__import__('csv').DictReader(csv_path.open(encoding='utf-8', newline='')))
    execution = [json.loads(line) for line in execution_path.read_text(encoding='utf-8').splitlines() if line]
    if len(csv_rows) != 750 or [r['task_id'] for r in csv_rows] != [t['task_id'] for t in tasks]:
        raise ValueError('SG CSV task IDs/order differ from fresh spec')
    if prep.get('manifest_sha256') != sha(csv_path) or prep.get('identity_provenance', {}).get('spec', {}).get('sha256') != sha(spec_path):
        raise ValueError('Fresh SG materialization provenance differs from spec or CSV')
    exec_by_id = {}
    for attempt in execution:
        tid = attempt.get('task_id')
        if tid not in task_by_id:
            raise ValueError(f'Unknown task in StyleGallery execution log: {tid}')
        index = int(attempt['index'])
        if task_by_id[tid]['task_id'] != csv_rows[index]['task_id']:
            raise ValueError(f'StyleGallery original task index mismatch: {tid}')
        if attempt.get('source_path') != csv_rows[index]['source_path'] or attempt.get('ref_paths') != [csv_rows[index]['style_paths']]:
            raise ValueError(f'StyleGallery original source/reference path mismatch: {tid}')
        exec_by_id[tid] = attempt
    if set(exec_by_id) != set(task_by_id):
        raise ValueError(f'StyleGallery execution coverage incomplete: {len(exec_by_id)}/750')
    for row in csv_rows:
        attempt = exec_by_id[row['task_id']]
        if not attempt.get('success') or not Path(attempt['result']).is_file():
            raise ValueError(f'StyleGallery output missing/failed: {row["task_id"]}')

    stack = FeatureStack(device)
    evaluator_contract = feature_contract(stack, spec)
    evaluator_hash = check_evaluation_contract(evaluator_contract)
    identity = float(stack.lpips_vs(spec['src_u8'][:1], spec['src_u8'][:1].float() / 255., batch=1)[0])
    if not np.isfinite(identity) or abs(identity) > 1e-6:
        raise ValueError(f'SG LPIPS Identity failed: {identity}')
    proto = np.asarray(stack.csd_prototypes)
    source_u8 = spec['src_u8']
    src_dino = spec['src_dino'].float().cpu().numpy()
    src_csd = spec['src_csd'].float().cpu().numpy()
    refs_dino = [r.float().cpu().numpy() for r in spec['ref_dino']]
    refs_clip = spec['ref_clip'].float().cpu().numpy()
    refs_original_dino = spec['ref_dino_original'].float().cpu().numpy()
    refs_original_csd = spec['ref_csd_original'].float().cpu().numpy()
    contract = read(contract_path)
    details = [json.loads(line) for line in (base / 'f1_reference_contract.jsonl').read_text(encoding='utf-8').splitlines() if line]
    if len(details) != 750 or [r['task_id'] for r in details] != [t['task_id'] for t in tasks]:
        raise ValueError('F1 reference JSONL does not preserve exact fresh task order')
    eval_inputs = {'spec_sha256': sha(spec_path), 'preprocess_sha256': sha(prep_path),
                   'reference_contract_provenance_sha256': sha(contract_path),
                   'execution_sha256': sha(execution_path), 'batch_size': batch}
    scorer = {'module': str(Path(__file__).relative_to(ROOT)), 'module_sha256': sha(Path(__file__)),
              'feature_stack_code_sha256': sha(ROOT / 'src/utils/features.py'),
              'referee_code_sha256': sha(ROOT / 'src/utils/_local_eval_refs.py'),
              'device': device, 'torch': torch.__version__,
              'model_states': evaluator_contract['contract']['models'],
              'lpips_identity': identity,
              'input_preprocess': {'source': 'fresh spec.src_u8 exact RGB512; RGB01=uint8/255',
                                   'reference': 'original references_v1; JPEG draft RGB768, center crop, BILINEAR512',
                                   'output': 'saved SG PNG RGB512; direct BICUBIC512 (same size is lossless)',
                                   'lpips': 'saved SG uint8/255 and spec source_u8/255; map RGB01->[-1,1]'}}
    rows = []
    for start in range(0, 750, batch):
        group_tasks = tasks[start:start + batch]
        group_rows = csv_rows[start:start + batch]
        group_details = details[start:start + batch]
        images = []
        pixels = []
        for task, manifest, detail in zip(group_tasks, group_rows, group_details):
            attempt = exec_by_id[task['task_id']]
            output_file = Path(attempt['result'])
            if not output_file.is_absolute():
                output_file = run_dir / output_file
            if not output_file.is_file():
                raise FileNotFoundError(f'Missing generated SG image: {output_file}')
            output_sha = sha(output_file)
            with Image.open(output_file) as image:
                rgb = image.convert('RGB').resize((512, 512), Image.Resampling.BICUBIC)
                images.append(rgb.copy())
                pixels.append(np.asarray(rgb, dtype=np.uint8))
            index = int(task['source_pos'])
            source_sha = hashlib.sha256(source_u8[index].permute(1, 2, 0).contiguous().numpy().tobytes()).hexdigest()
            if source_sha != detail['spec_rgb512_sha256']:
                raise ValueError(f'Source pixel SHA differs from frozen spec: {task["task_id"]}')
            _verify_png(Path(manifest['source_path']), manifest['source_png_sha256'], detail['spec_rgb512_sha256'])
            _verify_png(Path(manifest['style_paths']), manifest['ref_png_sha256'], detail['canonical_rgb_sha256'])
        features = stack.extract(images, batch=batch)
        validate_features(features, len(group_tasks))
        group_u8 = torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).contiguous()
        validate_output_u8(group_u8)
        dino = features['dino'].float().cpu().numpy()
        csd = features['csd']
        clip = features['clip'].float().cpu().numpy()
        csd_scores = csd @ proto.T
        for i, (task, manifest, detail, attempt, image, out_rgb) in enumerate(
                zip(group_tasks, group_rows, group_details,
                    [exec_by_id[t['task_id']] for t in group_tasks], images, pixels)):
            target = int(task['target_style_id'])
            source_pos = int(task['source_pos'])
            ref_index = int(detail['ref_index'])
            source_rgb = source_u8[source_pos:source_pos + 1]
            output_u8 = group_u8[i:i + 1]
            lpips = float(stack.lpips_vs(output_u8, source_rgb.float() / 255., batch=1)[0])
            style_scores = [float((dino[i] @ bank.T).max()) for bank in refs_dino]
            clip_scores = (clip[i] @ refs_clip.T).astype(np.float64)
            pred = int(np.argmax(csd_scores[i]))
            rows.append({
                'task_id': task['task_id'], 'src_stem': task['source_stem'], 'src_artist': task['source_artist'],
                'src_style': task['source_style'], 'tgt_style': task['target_style'],
                'src_style_id': int(task['source_style_id']), 'tgt_style_id': target, 'is_cross': True,
                'pred_class': pred, 'style_scores_5': style_scores, 'clip_scores_5': clip_scores.tolist(),
                'csd_scores_5': csd_scores[i].tolist(), 'dino_s': style_scores[target],
                'dino_c': float(dino[i] @ src_dino[source_pos]), 'lpips': lpips,
                'target_top1': int(pred == target),
                'target_margin': float(csd_scores[i, target] - np.delete(csd_scores[i], target).max()),
                'dT': float(csd_scores[i, target] - src_csd[source_pos] @ proto[target]),
                'inst_dino_s': float(dino[i] @ refs_original_dino[ref_index]),
                'inst_csd': float(csd[i] @ refs_original_csd[ref_index]),
                'ref_index': ref_index, 'ref_id': detail['ref_id'],
                'ref_original_sha256': detail['ref_original_sha256'],
                'ref_canonical_rgb_sha256': detail['canonical_rgb_sha256'],
                'source_rgb_original_sha256': detail['source_rgb_sha256'],
                'source_pixel_sha256': detail['spec_rgb512_sha256'],
                'output_pixel_sha256': hashlib.sha256(out_rgb.tobytes()).hexdigest(),
                'evaluator_hash': evaluator_hash,
                'driver_sha256': scorer['module_sha256'], 'output_sha256': sha(attempt['result']),
                'output_path': attempt['result'], 'stylegallery_attempt_index': int(attempt['index']),
            })
        print(f'F1_SG_SCORE {min(start + len(group_tasks), 750)}/750', flush=True)
    if len(rows) != 750 or len({r['task_id'] for r in rows}) != 750:
        raise ValueError('F1 SG scorer did not produce the exact 750 rows')
    by_style = {}
    for style_id, style in enumerate(STYLES):
        subset = [r for r in rows if r['tgt_style_id'] == style_id]
        by_style[style] = {'n': len(subset), 'csd_top1': float(np.mean([r['target_top1'] for r in subset])),
                           'dino_c': float(np.mean([r['dino_c'] for r in subset])),
                           'dino_s': float(np.mean([r['dino_s'] for r in subset])),
                           'clip_s': float(np.mean([r['clip_scores_5'][style_id] for r in subset])),
                           'lpips': float(np.mean([r['lpips'] for r in subset]))}
    result = {'schema': 'f1_fresh_stylegallery_eval_v1',
              'scope': 'Fresh reconstructed 38-artist source selection; not historical F1 reproduction.',
              'n_total': 750, 'n_cross': 750, 'n_same': 0,
              'inputs': eval_inputs,
              'evaluator_contract': evaluator_contract,
              'evaluator_hash': evaluator_hash,
              'contract': {'spec_sha256': eval_inputs['spec_sha256'],
                           'reference_contract_sha256': eval_inputs['reference_contract_provenance_sha256'],
                           'manifest_sha256': sha(csv_path), 'preprocess_sha256': eval_inputs['preprocess_sha256'],
                           'execution_sha256': eval_inputs['execution_sha256'], 'config': SELECTION,
                           'source_preprocess': 'exact fresh F1 spec src_u8 BICUBIC512 direct RGB, no crop',
                           'reference_preprocess': 'exact raw references_v1 RGB center-square crop, bilinear512',
                           'scorer_output_preprocess': 'RGB BICUBIC512 for DINO/CSD/CLIP/LPIPS; documented separately from generation input'},
              'scorer': scorer,
              'cross750': {'csd_top1': float(np.mean([r['target_top1'] for r in rows])),
                           'csd_margin': float(np.mean([r['target_margin'] for r in rows])),
                           'dino_c': float(np.mean([r['dino_c'] for r in rows])),
                           'dino_s': float(np.mean([r['dino_s'] for r in rows])),
                           'clip_s': float(np.mean([r['clip_scores_5'][r['tgt_style_id']] for r in rows])),
                           'lpips': float(np.mean([r['lpips'] for r in rows]))},
              'per_target': by_style, 'rows': rows}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(output_path)
    provenance = {'status': 'complete', 'output_sha256': sha(output_path), 'inputs': eval_inputs,
                  'scorer': scorer, 'evaluator_hash': evaluator_hash,
                  'n_rows': len(rows), 'n_source_clusters': 150,
                  'fresh_scope': True, 'created_utc': dt.datetime.now(dt.timezone.utc).isoformat()}
    write(base / 'sg_artist750_score_provenance.json', provenance)
    print(json.dumps({'status': 'complete', 'n': len(rows), 'cross750': result['cross750']}, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, default=DEFAULT_BASE)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch', type=int, default=4)
    args = parser.parse_args()
    result = run(args.base, device=args.device, batch=args.batch)
    print('F1_SG_EVAL', result['cross750']['csd_top1'], result['cross750']['dino_c'], flush=True)


if __name__ == '__main__':
    main()
