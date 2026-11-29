"""Prepare and run the frozen StyleGallery LCM comparison for fresh F1.

This module never creates or resamples the 150-source fresh F1 spec. It accepts
only the completed ``rebuilt_v1`` spec and its audited original-RGB reference
contract, materializes protocol-aligned 512px PNGs, and invokes the existing
StyleGallery runner at the registered LCM 28/3/15/42 quality settings.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path, PureWindowsPath

from .common import ROOT, read, sha, write

DEFAULT_BASE = ROOT / 'runs/paper_evidence_r3/f1/rebuilt_v1'
DEFAULT_REPO = ROOT.parent / 'StyleGallery_src/StyleGallery-main'
DEFAULT_SD15 = ROOT.parent / 'weights/sd15-diffusers'
DEFAULT_PYTHON = Path(sys.executable)
REFS = ROOT / 'eval_protocol/references_v1.json'
TASKS = ROOT / 'eval_protocol/tasks_750.json'
SELECTION = {'mode': 'lcm', 'steps': 28, 'iters': 3, 'noise_steps': 15, 'seed': 42,
             'lr': 0.25, 'c_ratio': 0.33}


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_canonical(path: Path, size: int = 512) -> bytes:
    """Use the same JPEG draft/center-crop/bilinear RGB pixels as fresh V36 referee refs."""
    import numpy as np
    from PIL import Image
    with Image.open(path) as image:
        try:
            image.draft('RGB', (768, 768))
        except Exception:
            pass
        image = image.convert('RGB')
        width, height = image.size
        if width != height:
            side = min(width, height)
            image = image.crop(((width - side) // 2, (height - side) // 2,
                                (width + side) // 2, (height + side) // 2))
        image = image.resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.uint8).tobytes()


def _resolve_original(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_file():
        return candidate.resolve()
    win = PureWindowsPath(path)
    if win.drive and len(win.drive) == 2:
        candidate = Path('/mnt') / win.drive[0].lower() / Path(*win.parts[1:])
        if candidate.is_file():
            return candidate.resolve()
    normalized = path.replace('\\', '/')
    for marker in ('/WEAVE/', 'WEAVE/'):
        if marker in normalized:
            candidate = ROOT / normalized.split(marker, 1)[1]
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError(f'Original RGB path is not available by exact path mapping: {path}')


def _validate_original_pixels(path: Path, expected_file: str, expected_pixels: str,
                              pixel_reader, cache: set):
    """Read each immutable bitmap once while preserving every row comparison."""
    key = (str(path), expected_file, expected_pixels)
    if key not in cache:
        if sha(path) != expected_file:
            raise ValueError(f'Original RGB file hash changed: {path}')
        if _sha_bytes(pixel_reader(path)) != expected_pixels:
            raise ValueError(f'Original RGB canonical pixel hash changed: {path}')
        cache.add(key)


def _load_spec(base: Path):
    import torch
    spec_path = base / 'artist_holdout_750_spec.pt'
    audit_path = base / 'artist_holdout_audit.json'
    provenance_path = base / 'rebuild_provenance.json'
    contract_path = base / 'f1_reference_contract.provenance.json'
    csv_path = base / 'f1_reference_contract.csv'
    jsonl_path = base / 'f1_reference_contract.jsonl'
    for path in (spec_path, audit_path, provenance_path, contract_path, csv_path, jsonl_path):
        if not path.is_file():
            raise FileNotFoundError(f'Required completed fresh F1 identity artifact is missing: {path}')
    spec = torch.load(spec_path, map_location='cpu', weights_only=False)
    audit = read(audit_path)
    provenance = read(provenance_path)
    reference_provenance = read(contract_path)
    if audit != spec.get('audit') or audit != provenance.get('contract', {}).get('audit'):
        raise ValueError('Fresh F1 spec/audit/rebuild provenance identity mismatch')
    if (audit.get('n_sources') != 150 or audit.get('n_tasks') != 750
            or audit.get('n_unique_source_artists') != 38 or audit.get('overlap_pids') != 0):
        raise ValueError('Fresh F1 audit does not satisfy 150/750/38 and zero PID overlap')
    if reference_provenance.get('status') != 'complete' or reference_provenance.get('n_tasks') != 750:
        raise ValueError('F1 original RGB reference contract is not a completed 750-row export')
    if reference_provenance.get('spec_sha256') != sha(spec_path):
        raise ValueError('F1 reference contract was exported from a different frozen spec')
    if (reference_provenance.get('csv_sha256') != sha(csv_path)
            or reference_provenance.get('jsonl_sha256') != sha(jsonl_path)
            or reference_provenance.get('audit_sha256') != sha(audit_path)
            or provenance.get('spec', {}).get('sha256') != sha(spec_path)
            or spec.get('rebuild_contract', {}).get('schema') != 'f1_fresh_rebuild_v1'):
        raise ValueError('Fresh F1 export/rebuild provenance hashes or fresh scope differ')
    rows = list(csv.DictReader(csv_path.open(encoding='utf-8', newline='')))
    json_rows = [json.loads(line) for line in jsonl_path.read_text(encoding='utf-8').splitlines() if line]
    tasks = spec['tasks']
    if len(rows) != 750 or len(json_rows) != 750 or len(tasks) != 750:
        raise ValueError('Fresh F1 source/reference manifest must contain exactly 750 rows')
    if [r['task_id'] for r in rows] != [t['task_id'] for t in tasks]:
        raise ValueError('Fresh F1 CSV order/task IDs differ from immutable spec order')
    if [r['task_id'] for r in json_rows] != [t['task_id'] for t in tasks]:
        raise ValueError('Fresh F1 JSONL order/task IDs differ from immutable spec order')
    tasks_contract = json.loads(TASKS.read_text(encoding='utf-8-sig'))
    source_u8 = spec.get('src_u8')
    if (not isinstance(source_u8, torch.Tensor) or tuple(source_u8.shape) != (150, 3, 512, 512)
            or source_u8.dtype != torch.uint8):
        raise ValueError('Fresh F1 source_u8 must be original selected RGB pixels, uint8 (150,3,512,512)')
    if len(tasks_contract.get('tasks', [])) != 750:
        raise ValueError('Canonical test750 task contract is unavailable or malformed')
    source_files, reference_files, source_tensors = set(), set(), {}
    resolved_paths = {}
    from .f1_reference_contract import _f1_source_rgb
    for index, (csv_row, row, task) in enumerate(zip(rows, json_rows, tasks)):
        if row['task_id'] != task['task_id'] or csv_row['task_id'] != task['task_id']:
            raise ValueError(f'Fresh F1 manifest task order mismatch at index {index}')
        if int(row['original_task_index']) != index or int(row['source_pos']) != int(task['source_pos']):
            raise ValueError(f'Fresh F1 original task/source position mismatch at index {index}')
        if int(row['ref_index']) != int(task['target_style_id']) * 30 + index % 30:
            raise ValueError(f'Fresh F1 reference index does not preserve original task order: {row["task_id"]}')
        for field in ('source_id', 'artist_id', 'source_style', 'source_style_id',
                      'target_style', 'target_style_id', 'is_cross'):
            task_key = {'source_id': 'source_stem', 'artist_id': 'source_artist', 'is_cross': None}.get(field, field)
            if field == 'is_cross':
                if row[field] is not True:
                    raise ValueError(f'Fresh F1 source is not cross-movement: {row["task_id"]}')
            elif row[field] != task[task_key]:
                raise ValueError(f'Fresh F1 contract {field} mismatch: {row["task_id"]}')
        if csv_row['source_style'] != task['source_style'] or csv_row['target_style'] != task['target_style']:
            raise ValueError(f'SG CSV styles mismatch: {row["task_id"]}')
        if int(csv_row['is_cross']) != 1:
            raise ValueError(f'SG CSV must mark all fresh F1 tasks as cross: {row["task_id"]}')
        pos = int(task['source_pos'])
        if pos not in source_tensors:
            pixels = source_u8[pos].permute(1, 2, 0).contiguous().numpy().tobytes()
            source_tensors[pos] = _sha_bytes(pixels)
        if source_tensors[pos] != row['spec_rgb512_sha256']:
            raise ValueError(f'Fresh source PNG pixel hash differs from immutable spec: {row["task_id"]}')
        for field in ('source_path', 'ref_path'):
            if row[field] not in resolved_paths:
                resolved_paths[row[field]] = _resolve_original(row[field])
        source, reference = (resolved_paths[row[field]] for field in ('source_path', 'ref_path'))
        _validate_original_pixels(source, row['source_rgb_sha256'], row['canonical_source_rgb_sha256'],
                                  lambda path: _f1_source_rgb(path).tobytes(), source_files)
        _validate_original_pixels(reference, row['ref_original_sha256'], row['canonical_rgb_sha256'],
                                  _check_canonical, reference_files)
        if row['canonical_source_rgb_sha256'] != row['spec_rgb512_sha256']:
            raise ValueError(f'Original source differs from frozen source tensor: {row["task_id"]}')
        if row['ref_id'] != Path(row['ref_path']).stem:
            raise ValueError(f'Original reference ID does not match exact file path: {row["task_id"]}')
        if row['target_style'] != task['target_style'] or int(row['target_style_id']) != task['target_style_id']:
            raise ValueError(f'Original reference target movement mismatch: {row["task_id"]}')
        if row['source_path'] != csv_row['source_path'] or row['ref_path'] != csv_row['style_paths']:
            raise ValueError(f'SG manifest paths differ from detailed contract: {row["task_id"]}')
    return spec, rows, json_rows, {
        'spec': {'path': str(spec_path), 'sha256': sha(spec_path)},
        'audit': {'path': str(audit_path), 'sha256': sha(audit_path)},
        'rebuild_provenance': {'path': str(provenance_path), 'sha256': sha(provenance_path)},
        'reference_contract': {'csv_sha256': sha(csv_path), 'jsonl_sha256': sha(jsonl_path),
                               'provenance_sha256': sha(contract_path)},
        'n_sources': 150, 'n_source_artists': 38, 'n_tasks': 750,
        'task_ids_sha256': hashlib.sha256('\n'.join(t['task_id'] for t in tasks).encode()).hexdigest(),
    }


def _png_record(path: Path, pixels, expected_pixel_sha: str):
    """Keep encoded-file hashes and decoded RGB pixel hashes separate."""
    import numpy as np
    from PIL import Image
    pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
    if pixels.shape != (512, 512, 3) or _sha_bytes(pixels.tobytes()) != expected_pixel_sha:
        raise ValueError(f'Input pixels differ from the frozen canonical bitmap: {path}')
    if path.is_file():
        with Image.open(path) as image:
            if image.size != (512, 512) or image.mode != 'RGB' or _sha_bytes(np.asarray(image).tobytes()) != expected_pixel_sha:
                raise ValueError(f'Previously staged PNG pixels changed: {path}')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels).save(path, format='PNG', compress_level=1)
    return {'path': str(path), 'png_sha256': sha(path), 'pixel_sha256': expected_pixel_sha}


def prepare(base: Path, repo: Path):
    """CPU-only validate and materialize exact source/reference inputs for SG."""
    import numpy as np
    import torch
    from PIL import Image
    base, repo = base.resolve(), repo.resolve()
    if not (repo / 'batch_stylegallery_fast.py').is_file() or not (repo / 'utils.py').is_file():
        raise FileNotFoundError(f'Not the pinned StyleGallery repository: {repo}')
    spec, rows, detail, provenance = _load_spec(base)
    source_dir, ref_dir = base / 'sg_fresh_images' / 'source', base / 'sg_fresh_images' / 'references'
    manifest_path = base / 'sg_fresh_manifest.csv'
    prep_path = base / 'sg_fresh_preprocess_manifest.json'
    if prep_path.is_file() and manifest_path.is_file():
        current = read(prep_path)
        if current.get('identity_provenance') != provenance or current.get('manifest_sha256') != sha(manifest_path):
            raise ValueError('Existing SG materialization inputs differ from immutable fresh identity contract')
        for entry in current['source_pngs'] + current['reference_pngs']:
            if not Path(entry['path']).is_file() or sha(entry['path']) != entry['png_sha256']:
                raise ValueError(f'Existing SG canonical PNG missing or changed: {entry["path"]}')
        return current
    if manifest_path.exists() or prep_path.exists():
        raise FileExistsError('Fresh SG completion marker exists without its matching manifest; refusing overwrite')
    source_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)
    csv_fields = ['task_id', 'source_path', 'style_paths', 'source_style', 'target_style', 'is_cross',
                  'original_task_index', 'source_id', 'artist_id', 'source_rgb_sha256',
                  'source_png_sha256', 'target_style_id', 'ref_id', 'ref_original_sha256',
                  'ref_png_sha256', 'ref_index', 'source_contract_path', 'reference_contract_path']
    output_rows, original_rows = [], []
    written_sources, written_refs = {}, {}
    for row, original in zip(rows, detail):
        index = int(row['original_task_index'])
        source_pos = int(row['source_pos'])
        src_target = source_dir / f'{source_pos:03d}.png'
        ref_target = ref_dir / f'{int(row["ref_index"]):03d}.png'
        if source_pos not in written_sources:
            pix = spec['src_u8'][source_pos].permute(1, 2, 0).contiguous().numpy()
            staged = _png_record(src_target, pix, row['spec_rgb512_sha256'])
            written_sources[source_pos] = {**staged,
                                           'raw_path': row['source_path'], 'raw_sha256': row['source_rgb_sha256'],
                                           'spec_pixel_sha256': row['spec_rgb512_sha256'],
                                           'preprocess': 'f1_fresh_spec.src_u8 exact RGB pixels; direct PIL BICUBIC 512, no crop'}
        if int(row['ref_index']) not in written_refs:
            raw_ref = _resolve_original(row['ref_path'])
            image_bytes = _check_canonical(raw_ref)
            ref_pixels = np.frombuffer(image_bytes, dtype=np.uint8).reshape(512, 512, 3)
            staged = _png_record(ref_target, ref_pixels, row['canonical_rgb_sha256'])
            written_refs[int(row['ref_index'])] = {**staged,
                                                    'raw_path': str(raw_ref),
                                                    'raw_sha256': row['ref_original_sha256'],
                                                    'canonical_pixel_sha256': row['canonical_rgb_sha256'],
                                                    'preprocess': 'V36 exact JPEG draft RGB768, center-square crop, bilinear512'}
        materialized_source = Path(written_sources[source_pos]['path'])
        materialized_ref = Path(written_refs[int(row['ref_index'])]['path'])
        if written_sources[source_pos]['pixel_sha256'] != row['spec_rgb512_sha256']:
            raise ValueError(f'Materialized F1 source PNG pixel SHA mismatch: {row["task_id"]}')
        if written_refs[int(row['ref_index'])]['pixel_sha256'] != row['canonical_rgb_sha256']:
            raise ValueError(f'Materialized original ref PNG pixel SHA mismatch: {row["task_id"]}')
        extra = {'original_task_index': index, 'source_id': row['source_id'],
                 'artist_id': row['artist_id'], 'source_rgb_sha256': row['source_rgb_sha256'],
                 'source_png_sha256': written_sources[source_pos]['png_sha256'],
                 'target_style_id': row['target_style_id'], 'ref_id': row['ref_id'],
                 'ref_original_sha256': row['ref_original_sha256'],
                 'ref_png_sha256': written_refs[int(row['ref_index'])]['png_sha256'],
                 'ref_index': row['ref_index'], 'source_contract_path': str(src_target),
                 'reference_contract_path': str(materialized_ref)}
        output_rows.append({'task_id': row['task_id'], 'source_path': str(src_target),
                            'style_paths': str(materialized_ref), 'source_style': row['source_style'],
                            'target_style': row['target_style'], 'is_cross': 1, **extra})
        original_rows.append({**row, **extra, 'stylegallery_source_png': str(src_target),
                              'stylegallery_reference_png': str(materialized_ref),
                              'source_pixel_sha256_used': written_sources[source_pos]['pixel_sha256'],
                              'reference_pixel_sha256_used': written_refs[int(row['ref_index'])]['pixel_sha256']})
    if len(output_rows) != 750 or len({r['task_id'] for r in output_rows}) != 750:
        raise ValueError('F1 SG manifest does not contain exactly 750 unique original tasks')
    with manifest_path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(output_rows)
    write(base / 'sg_fresh_reference_contract.json', {'schema': 'f1_sg_original_reference_contract_v1',
          'protocol': 'Fresh recovered selection; source exact F1 spec RGB; each F1 V36 reference is exact original RGB canonically center-cropped/bilinear resized; no S10-rendered images',
          'source_count': len(written_sources), 'reference_count': len(written_refs),
          'sources': list(written_sources.values()), 'references': list(written_refs.values()),
          'tasks': original_rows})
    report = {'schema': 'f1_sg_materialization_v1', 'utc': dt.datetime.now(dt.timezone.utc).isoformat(),
              'status': 'inputs_validated_and_materialized_cpu_only', 'identity_provenance': provenance,
              'repo': str(repo), 'repo_commit': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo,
                  capture_output=True, text=True).stdout.strip() or None,
              'pretrained_paths': {'sd15': str(repo / 'pretrained_models/runwayml_stable-diffusion-v1-5'),
                                   'dinov2_base': str(repo / 'pretrained_models/facebook/dinov2-base'),
                                   'lcm_lora': str(repo / 'pretrained_models/lcm-lora-sd1.5/lcm-lora-sdv1-5')},
              'quality_config': SELECTION, 'manifest': str(manifest_path),
              'manifest_sha256': sha(manifest_path), 'n_tasks': 750, 'n_sources': 150,
              'n_source_artists': 38, 'n_sources_cross': 750,
              'source_pngs': list(written_sources.values()),
              'reference_pngs': list(written_refs.values()),
              'sg_image_input': 'Original F1 source bitmap and original V36 reference RGB, separately canonicalized per their producing pipeline; task source/ref pathways remain matched to each producer.'}
    write(prep_path, report)
    return report


def _check_environment(repo: Path, python: Path):
    env = os.environ.copy()
    env.update(PYTHONPATH=str(ROOT), PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_HOME=str(repo / '.hf'))
    script = ('import importlib.util,json,torch;'
              'mods=["torch","diffusers","transformers","accelerate","timm","sklearn","safetensors","cv2"];'
              'print(json.dumps({"python":__import__("sys").executable,"torch":torch.__version__,"cuda":torch.cuda.is_available(),'
              '"modules":{m:bool(importlib.util.find_spec(m)) for m in mods}}))')
    proc = subprocess.run([str(python), '-c', script], cwd=repo, env=env,
                          capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout.splitlines()[-1])
    required = ('torch', 'diffusers', 'transformers', 'accelerate', 'timm', 'sklearn', 'safetensors', 'cv2')
    if not data['cuda'] or any(not data['modules'][m] for m in required):
        raise RuntimeError(f'SG WSL environment is not ready (CUDA and required modules): {data}')
    if not (repo / 'pretrained_models/runwayml_stable-diffusion-v1-5/model_index.json').is_file():
        raise FileNotFoundError('F1 SG SD1.5 model_index is missing at the exact SG repository path')
    if not (repo / 'pretrained_models/facebook/dinov2-base/model.safetensors').is_file():
        raise FileNotFoundError('F1 SG DINOv2-base weights are missing from the exact SG repository path')
    if not (repo / 'pretrained_models/lcm-lora-sd1.5/lcm-lora-sdv1-5/pytorch_lora_weights.safetensors').is_file():
        raise FileNotFoundError('F1 SG official LCM LoRA is missing from the exact SG repository path')
    data['lora_sha256'] = sha(repo / 'pretrained_models/lcm-lora-sd1.5/lcm-lora-sdv1-5/pytorch_lora_weights.safetensors')
    data['sd15_model_index_sha256'] = sha(repo / 'pretrained_models/runwayml_stable-diffusion-v1-5/model_index.json')
    return data


def _validate_run(base: Path, materialization: dict, repo: Path, *, require_complete=True):
    run_dir = base / 'sg_artist750'
    manifest = Path(materialization['manifest'])
    rows = list(csv.DictReader(manifest.open(encoding='utf-8', newline='')))
    spec = __import__('torch').load(base / 'artist_holdout_750_spec.pt', map_location='cpu', weights_only=False)
    task_ids = [t['task_id'] for t in spec['tasks']]
    if len(rows) != 750 or [r['task_id'] for r in rows] != task_ids:
        raise ValueError('SG manifest must retain exact 750 fresh spec task IDs and original order')
    tasks_by_id = {t['task_id']: t for t in spec['tasks']}
    attempts_path = run_dir / 'execution.jsonl'
    attempts = [json.loads(line) for line in attempts_path.read_text(encoding='utf-8').splitlines() if line] if attempts_path.is_file() else []
    by_id = {}
    for entry in attempts:
        tid = entry.get('task_id')
        if tid not in tasks_by_id:
            raise ValueError(f'SG attempt contains an unknown fresh task ID: {tid}')
        if (entry.get('mode'), entry.get('steps'), entry.get('iters'), entry.get('seed')) != ('lcm', 28, 3, 42):
            raise ValueError(f'SG executed quality parameters differ from fixed LCM28/3/42: {tid}')
        if tid in by_id:
            if entry.get('index') != by_id[tid].get('index'):
                raise ValueError(f'SG task retry changed original manifest index: {tid}')
            by_id[tid] = entry
        else:
            by_id[tid] = entry
    successful, missing, failures = [], [], []
    for index, (csv_row, task) in enumerate(zip(rows, spec['tasks'])):
        tid = task['task_id']
        entry = by_id.get(tid)
        if entry is None or entry.get('index') != index:
            missing.append(tid)
            continue
        if (entry.get('source_style') != task['source_style'] or entry.get('target_style') != task['target_style']
                or entry.get('is_cross') != 1 or Path(entry['source_path']).resolve() != Path(csv_row['source_path']).resolve()
                or entry.get('ref_paths') != [csv_row['style_paths']]):
            raise ValueError(f'SG executed input paths/styles differ from frozen manifest: {tid}')
        if entry.get('success') is True:
            result = Path(entry['result'])
            if not result.is_file() or sha(result) != entry.get('output_sha256', sha(result)):
                raise ValueError(f'SG successful output absent or SHA mismatch: {tid}')
            successful.append(tid)
        else:
            failures.append({'task_id': tid, 'returncode': entry.get('returncode'),
                             'error_log': str(run_dir / (f'{index:04d}_' + hashlib.sha256(tid.encode()).hexdigest()[:10] + '.error.log'))})
    provenance_path = base / 'sg_artist750_provenance.json'
    existing_attempts = attempts
    provenance = {'schema': 'f1_sg_fresh_run_v1', 'status': 'complete' if len(successful) == 750 else 'incomplete',
                  'materialization_sha256': sha(base / 'sg_fresh_preprocess_manifest.json'),
                  'manifest_sha256': sha(manifest), 'runner': str(repo / 'batch_stylegallery_fast.py'),
                  'runner_sha256': sha(repo / 'batch_stylegallery_fast.py'),
                  'execution_sha256': sha(attempts_path), 'spec_sha256': sha(base / 'artist_holdout_750_spec.pt'),
                  'quality_config': SELECTION, 'n_expected': 750, 'n_success': len(successful),
                  'n_missing': len(missing), 'n_failures': len(failures), 'missing_task_ids': missing,
                  'failures': failures, 'attempts': existing_attempts,
                  'images': {e['task_id']: {'path': e['result'], 'sha256': sha(e['result'])}
                             for e in attempts if e.get('success') and e.get('result')},
                  'protocol_scope': 'Fresh reconstructed 38-artist source selection; independent new StyleGallery results, not reproduction of historical F1 spec or score.'}
    write(provenance_path, provenance)
    if require_complete and len(successful) != 750:
        raise RuntimeError(f'SG run incomplete: success {len(successful)}/750, missing {len(missing)}, failures {len(failures)}')
    return provenance


def run(base: Path = DEFAULT_BASE, repo: Path = DEFAULT_REPO, *, python=DEFAULT_PYTHON,
        prepare_only=False, no_score=False, cpu_dino=False):
    base, repo = base.resolve(), repo.resolve()
    report = prepare(base, repo)
    environment = _check_environment(repo, Path(python))
    if 'environment' not in report:
        report['environment'] = environment
        report['python'] = str(python)
        write(base / 'sg_fresh_preprocess_manifest.json', report)
    if prepare_only:
        print(json.dumps({'status': report['status'], 'manifest_sha256': report['manifest_sha256'],
                          'n_tasks': report['n_tasks'], 'n_sources': report['n_sources']}, indent=2))
        return report
    run_dir = base / 'sg_artist750'
    run_dir.mkdir(parents=True, exist_ok=True)
    if not (base / 'sg_artist750_provenance.json').is_file() or read(base / 'sg_artist750_provenance.json').get('n_success') != 750:
        args = [str(python), '-u', str(repo / 'batch_stylegallery_fast.py'), '--repo', str(repo),
                '--manifest', str(base / 'sg_fresh_manifest.csv'), '--out', str(run_dir),
                '--mode', 'lcm', '--steps', '28', '--iters', '3', '--noise-steps', '15', '--seed', '42']
        if cpu_dino:
            args.append('--cpu-dino')
        env = os.environ.copy()
        env.update(PYTHONUNBUFFERED='1', HF_ENDPOINT='https://hf-mirror.com', HF_HOME=str(repo / '.hf'))
        # The persistent runner's safe output names depend on original CSV index.
        # Retry the same full manifest so completed files remain skipped and input
        # task/ref indices can never change when only a few failures remain.
        for attempt in range(3):
            subprocess.run(args, cwd=repo, env=env, check=True)
            partial = _validate_run(base, report, repo, require_complete=False)
            if partial['n_success'] == 750:
                break
            print(f'F1_SG_RETRY {attempt + 1}/3 complete={partial["n_success"]}/750', flush=True)
    provenance = _validate_run(base, report, repo)
    if not no_score:
        subprocess.run([str(python), '-u', '-m', 'exp.paper_evidence.f1_sg_score', '--base', str(base)],
                       cwd=ROOT, check=True)
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=DEFAULT_BASE)
    parser.add_argument('--repo', type=Path, default=DEFAULT_REPO)
    parser.add_argument('--python', type=Path, default=DEFAULT_PYTHON)
    parser.add_argument('--run', action='store_true', help='Run generation and isolated scoring after CPU preparation')
    parser.add_argument('--prepare-only', action='store_true', help='CPU contract/materialization only; no GPU runner')
    parser.add_argument('--no-score', action='store_true', help='Run official generation only; score in the next isolated process')
    parser.add_argument('--cpu-dino', action='store_true', help='Move only DINOv2 to CPU to reduce GPU memory')
    args = parser.parse_args()
    try:
        result = run(args.base, args.repo, python=args.python, prepare_only=args.prepare_only or not args.run,
                     no_score=args.no_score, cpu_dino=args.cpu_dino)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        print(json.dumps({'status': 'failed', 'error': str(error)}, ensure_ascii=False))
        return 2
    print(json.dumps({'status': result['status'], 'manifest_sha256': result.get('manifest_sha256'),
                      'n_tasks': result.get('n_tasks'), 'n_success': result.get('n_success')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
