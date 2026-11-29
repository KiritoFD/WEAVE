"""Export the original frozen F1 reference mapping for StyleGallery, without resampling.

The exporter is deliberately strict: it requires the original selected-record
spec and V36 eval-assets cache and validates each task-order reference against
references_v1 by its indexed record, relative path and SHA-256. It never builds
the spec, guesses by filename, or substitutes rendered/decoded images.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path, PureWindowsPath

from .common import ROOT, read, sha, write

F1_DIR = ROOT / 'runs/paper_audit/f1_artist_holdout'
SPEC_PATH = F1_DIR / 'artist_holdout_750_spec.pt'
AUDIT_PATH = F1_DIR / 'artist_holdout_audit.json'
V36_CACHE = ROOT / 'runs/v36_art_foundation/cache/v36_eval_assets.pt'
REFS_PATH = ROOT / 'eval_protocol/references_v1.json'
TASKS_PATH = ROOT / 'eval_protocol/tasks_750.json'
DEFAULT_OUT = F1_DIR
PREPROCESS_ID = 'V36_prepare_data._load_uint8_batch:v1;jpeg_draft_RGB768;RGB;center_square_crop;PIL_BILINEAR_512;uint8'
F1_SOURCE_PREPROCESS_ID = 'f1_artist_holdout.build_or_load_artist_holdout_spec;PIL_RGB_resize_512_BICUBIC_no_crop;uint8'
SG_PREPROCESS_ID = 'StyleGallery.utils.load_image(path,(512,512)); implementation not present in this checkout'
STYLES = ('Early_Renaissance', 'Impressionism', 'Minimalism', 'Rococo', 'Ukiyo_e')


def _pixel_sha(rgb_u8) -> str:
    import numpy as np
    arr = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    return hashlib.sha256(memoryview(arr).cast('B')).hexdigest()


def _local_record_path(value: str) -> Path:
    """Resolve a recorded absolute path only by exact path or explicit WEAVE root."""
    path = Path(value)
    if path.is_file():
        return path.resolve()
    normalized = value.replace('\\', '/')
    for marker in ('/WEAVE/', 'WEAVE/'):
        if marker in normalized:
            candidate = ROOT / normalized.split(marker, 1)[1]
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError(f'Recorded original RGB path unavailable; no stem search allowed: {value}')


def _canonical_rgb(path: Path):
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        try:
            im.draft('RGB', (768, 768))
        except Exception:
            pass
        im = im.convert('RGB')
        width, height = im.size
        if width != height:
            side = min(width, height)
            im = im.crop(((width - side) // 2, (height - side) // 2,
                          (width + side) // 2, (height + side) // 2))
        im = im.resize((512, 512), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def _f1_source_rgb(path: Path):
    """Reproduce F1 source pixels exactly: direct RGB resize, BICUBIC, no crop."""
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB').resize((512, 512), Image.Resampling.BICUBIC), dtype=np.uint8)


def _load_original_spec(path: Path, audit_path: Path = AUDIT_PATH):
    if not path.is_file():
        raise FileNotFoundError(f'Original frozen F1 spec missing: {path}; refusing to rebuild or resample')
    import torch
    blob = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(blob, dict):
        raise ValueError('Frozen F1 spec must be a dict')
    records, tasks, pixels = blob.get('selected_records'), blob.get('tasks'), blob.get('src_u8')
    if not isinstance(records, list) or len(records) != 150:
        raise ValueError('Frozen F1 spec must contain exactly 150 original selected_records')
    if not isinstance(tasks, list) or len(tasks) != 750:
        raise ValueError('Frozen F1 spec must contain exactly 750 original tasks')
    if not isinstance(pixels, torch.Tensor) or tuple(pixels.shape) != (150, 3, 512, 512) or pixels.dtype != torch.uint8:
        raise ValueError('Frozen F1 source RGB must be uint8 (150,3,512,512)')
    if not audit_path.is_file():
        raise FileNotFoundError(f'Frozen F1 audit missing: {audit_path}')
    audit = read(audit_path)
    if audit != blob.get('audit'):
        raise ValueError('F1 audit JSON differs from the embedded audit in the frozen spec')
    expected_audit = {'n_sources': 150, 'n_tasks': 750, 'n_unique_source_artists': 38,
                      'overlap_train4400_artists': 0, 'overlap_v36_seen_artists': 0,
                      'overlap_test750_artists': 0, 'overlap_refs_artists': 0, 'overlap_pids': 0}
    for key, expected in expected_audit.items():
        if audit.get(key) != expected:
            raise ValueError(f'F1 audit {key}: expected {expected}, got {audit.get(key)!r}')
    return blob, pixels


def _validate_spec_tasks(blob, refs_v1):
    records, tasks = blob['selected_records'], blob['tasks']
    if any(not isinstance(r.get(key), str) or not r[key]
           for r in records for key in ('path', 'art_slug', 'artist', 'style')):
        raise ValueError('Every frozen source record must retain path, artist slug/name and movement')
    if any('-'.join(r['artist'].strip().lower().replace('-', ' ').replace('_', ' ').split()) != r['art_slug']
           for r in records):
        raise ValueError('Frozen source artist slug differs from the original artist name')
    if any(r['style'] in STYLES for r in records):
        raise ValueError('Frozen F1 source movement overlaps Core-5')
    if len({r.get('art_slug') for r in records}) != 38:
        raise ValueError('Original frozen records must preserve 38 unique source artists')
    canonical = []
    for pos, record in enumerate(records):
        for target_id, target_style in enumerate(STYLES):
            task_index = pos * 5 + target_id
            task = tasks[task_index]
            original_stem = PureWindowsPath(record['path']).stem
            expected = {'task_id': f'f1_{task_index:04d}', 'source_pos': pos,
                        'source_stem': f'art_ho_{pos:03d}__{record["art_slug"]}__{original_stem}',
                        'source_artist': record['art_slug'], 'source_style': record['style'],
                        'source_style_id': 5, 'target_style_id': target_id,
                        'target_style': target_style}
            if any(task.get(key) != value for key, value in expected.items()):
                raise ValueError(f'Frozen F1 task order/source/artist mismatch at {task_index}: {task.get("task_id")}')
            # Original F1 tasks omit this flag; source/target IDs above prove cross.
            if 'is_cross' in task and task['is_cross'] is not True:
                raise ValueError(f'Frozen F1 task is not cross-movement at {task_index}')
            canonical.append(task)
    indexed_records = []
    for style in STYLES:
        rows = refs_v1.get(style)
        if not isinstance(rows, list) or len(rows) != 30:
            raise ValueError(f'references_v1 must contain exactly 30 records for {style}')
        for row in rows:
            if row.get('style') != style or int(row.get('style_id', -1)) != STYLES.index(style):
                raise ValueError(f'references_v1 style/index mismatch: {style}/{row}')
            indexed_records.append(row)
    return canonical, indexed_records


def reference_index(task_index: int, target_style_id: int) -> int:
    if not 0 <= task_index < 750 or not 0 <= target_style_id < len(STYLES):
        raise ValueError('F1 task index/target style ID outside frozen contract')
    return target_style_id * 30 + task_index % 30


def validate_cached_reference_records(cached_records, indexed_records):
    if not isinstance(cached_records, list) or len(cached_records) != 150:
        raise ValueError('V36 refs150.records must preserve the indexed 150-record list')
    if cached_records != indexed_records:
        raise ValueError('V36 refs150.records do not exactly match references_v1 canonical ordered records')


def validate_frozen_reference_tensors(spec, refs150):
    """Tie the cache to the reference tensors actually frozen for F1 generation."""
    import torch
    checked = {}
    for frozen_key, cache_key, shape in (
        ('refs150_z', 'z_ref', (150, 4, 64, 64)),
        ('refs150_stat', 'stat_1561', (150, 1561)),
    ):
        frozen, cached = spec.get(frozen_key), refs150.get(cache_key)
        for label, tensor in ((f'F1 spec.{frozen_key}', frozen), (f'V36 refs150.{cache_key}', cached)):
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
                raise ValueError(f'{label} must have exact shape {shape}')
            if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
                raise ValueError(f'{label} must be a finite floating-point tensor')
        if frozen.dtype != cached.dtype or not torch.equal(frozen, cached):
            raise ValueError(f'Frozen F1 {frozen_key} does not exactly equal V36 refs150.{cache_key}')
        checked[frozen_key] = {'cache_key': cache_key, 'shape': list(shape),
                               'dtype': str(frozen.dtype), 'comparison': 'exact dtype and torch.equal',
                               'finite': True}
    return checked


def preflight(spec_path: Path = SPEC_PATH, cache_path: Path = V36_CACHE,
              audit_path: Path = AUDIT_PATH):
    required = (spec_path, audit_path, cache_path, REFS_PATH, TASKS_PATH)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError('Required original frozen assets missing; no reconstruction/resampling allowed: '
                                + ', '.join(missing))
    from exp.v36_art_foundation import CACHE_DIR
    if cache_path.resolve() != (CACHE_DIR / 'v36_eval_assets.pt').resolve():
        raise ValueError('Only the canonical V36 v36_eval_assets.pt is accepted')
    return {'required_paths': [str(p.resolve()) for p in required], 'status': 'assets_present'}


def build_contract(spec_path: Path = SPEC_PATH, cache_path: Path = V36_CACHE,
                   audit_path: Path = AUDIT_PATH):
    """Validate all source/reference identities and return rows without writing."""
    preflight(spec_path, cache_path, audit_path)
    import torch
    spec, src_u8 = _load_original_spec(spec_path, audit_path)
    refs_doc = read(REFS_PATH)
    refs_v1 = refs_doc['references']
    tasks, indexed = _validate_spec_tasks(spec, refs_v1)
    assets = torch.load(cache_path, map_location='cpu', weights_only=False)
    refs150 = assets.get('refs150')
    if not isinstance(refs150, dict):
        raise ValueError('V36 eval-assets cache lacks refs150')
    cached_records = refs150.get('records')
    validate_cached_reference_records(cached_records, indexed)
    reference_tensor_checks = validate_frozen_reference_tensors(spec, refs150)

    source_rows = []
    for pos, record in enumerate(spec['selected_records']):
        path = _local_record_path(record['path'])
        raw_sha = sha(path)
        pixels_sha = _pixel_sha(src_u8[pos].permute(1, 2, 0).numpy())
        f1_rgb_sha = _pixel_sha(_f1_source_rgb(path))
        if pixels_sha != f1_rgb_sha:
            raise ValueError(f'F1 source tensor does not reproduce from recorded original RGB path: {path}')
        source_rows.append({'source_pos': pos, 'source_id': spec['tasks'][pos * 5]['source_stem'],
                            'artist_id': record['art_slug'], 'source_artist': record['artist'],
                            'source_style': record['style'], 'source_rgb_path': str(path),
                            'source_rgb_sha256': raw_sha, 'spec_rgb512_sha256': pixels_sha,
                            'canonical_source_rgb_sha256': f1_rgb_sha})

    rows = []
    for task_index, task in enumerate(tasks):
        ref_index = reference_index(task_index, task['target_style_id'])
        ref_record = indexed[ref_index]
        cache_record = cached_records[ref_index]
        if ref_record != cache_record:
            raise ValueError(f'V36 cached/reference record mismatch at index {ref_index}')
        if ref_record.get('style') != task['target_style'] or int(ref_record.get('style_id', -1)) != task['target_style_id']:
            raise ValueError(f'Indexed V36 reference has the wrong target movement for {task["task_id"]}')
        ref_path = ROOT / ref_record['rel_path']
        if not ref_path.is_file():
            raise FileNotFoundError(f'Indexed original reference RGB missing: {ref_path}')
        reference_sha = sha(ref_path)
        if reference_sha != ref_record.get('sha256'):
            raise ValueError(f'Indexed original reference RGB SHA mismatch: {ref_path}')
        canonical_ref_sha = _pixel_sha(_canonical_rgb(ref_path))
        source = source_rows[task['source_pos']]
        expected_source_hash = task.get('source_sha256')
        if expected_source_hash and sha(source['source_rgb_path']) != expected_source_hash:
            raise ValueError(f'F1 source raw SHA differs from task record at {task["task_id"]}')
        rows.append({
            'task_id': task['task_id'], 'original_task_index': task_index,
            'source_id': task['source_stem'], 'source_pos': task['source_pos'],
            'artist_id': task['source_artist'], 'source_artist': source['source_artist'],
            'source_style': task['source_style'], 'source_style_id': task['source_style_id'],
            'source_path': source['source_rgb_path'], 'source_rgb_sha256': source['source_rgb_sha256'],
            'spec_rgb512_sha256': source['spec_rgb512_sha256'],
            'canonical_source_rgb_sha256': source['canonical_source_rgb_sha256'],
            'target_style': task['target_style'], 'target_style_id': task['target_style_id'],
            'is_cross': True, 'ref_index': ref_index, 'ref_id': ref_record['stem'],
            'ref_path': str(ref_path.resolve()), 'ref_rel_path': ref_record['rel_path'],
            'ref_original_sha256': reference_sha, 'canonical_rgb_sha256': canonical_ref_sha,
            'source_preprocess_id': F1_SOURCE_PREPROCESS_ID,
            'preprocess_id': PREPROCESS_ID, 'sg_preprocess_id': SG_PREPROCESS_ID,
            'expected_v36_output_id': task['task_id'],
            'v36_output_verification': 'not_checked_against_original_raw',
            'reference_arm_scope': 'correct_target_reference_arms_only; excludes_wrong_ref_arms',
        })
    if len(rows) != 750 or len({r['task_id'] for r in rows}) != 750:
        raise ValueError('F1 reference contract did not produce exact frozen 750 unique task rows')
    return rows, {'spec_path': str(spec_path.resolve()), 'spec_sha256': sha(spec_path),
                  'audit_path': str(audit_path.resolve()), 'audit_sha256': sha(audit_path),
                  'v36_eval_assets_path': str(cache_path.resolve()),
                  'v36_eval_assets_sha256': sha(cache_path),
                  'references_v1_path': str(REFS_PATH.resolve()), 'references_v1_sha256': sha(REFS_PATH),
                  'tasks_path': str(TASKS_PATH.resolve()), 'tasks_sha256': sha(TASKS_PATH),
                  'reference_index_formula': 'target_style_id*30 + original_task_index%30; original F1 eval loop order',
                  'reference_cache_schema': 'v36_eval_assets.pt["refs150"]={records,z_ref,stat_1561}; records flattened sorted style keys',
                  'reference_tensor_checks': reference_tensor_checks,
                  'reference_arm_scope': 'correct_target_reference_arms_only; excludes_wrong_ref_arms',
                  'original_v36_raw_verification': 'not_performed; expected_v36_output_id is an expected task ID only',
                  'n_tasks': 750, 'n_sources': 150, 'n_unique_source_artists': 38,
                  'preprocess_id': PREPROCESS_ID, 'source_preprocess_id': F1_SOURCE_PREPROCESS_ID}


def export(out_dir: Path = DEFAULT_OUT, spec_path: Path = SPEC_PATH, cache_path: Path = V36_CACHE,
           *, audit_path: Path = AUDIT_PATH, dry_run: bool = False):
    rows, provenance = build_contract(spec_path, cache_path, audit_path)
    if dry_run:
        return {'status': 'identity_contract_verified_no_files_written',
                'n_tasks': len(rows), 'provenance': provenance}
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, jsonl_path = out_dir / 'f1_reference_contract.csv', out_dir / 'f1_reference_contract.jsonl'
    fields = ['task_id', 'source_path', 'style_paths', 'source_style', 'target_style', 'is_cross',
              'original_task_index', 'source_id', 'source_pos', 'artist_id', 'source_artist',
              'source_rgb_sha256', 'spec_rgb512_sha256', 'canonical_source_rgb_sha256',
              'target_style_id', 'ref_index', 'ref_id', 'ref_path', 'ref_rel_path',
              'ref_original_sha256', 'canonical_rgb_sha256', 'source_preprocess_id',
              'preprocess_id', 'sg_preprocess_id',
              'expected_v36_output_id', 'v36_output_verification', 'reference_arm_scope']
    for path in (csv_path, jsonl_path, out_dir / 'f1_reference_contract.provenance.json'):
        if path.exists():
            raise FileExistsError(f'Refusing to overwrite existing F1 reference contract: {path}')
    with csv_path.open('w', encoding='utf-8', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, 'style_paths': row['ref_path'], 'source_path': row['source_path'],
                             'is_cross': 1})
    with jsonl_path.open('w', encoding='utf-8', newline='') as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    provenance['csv_sha256'] = sha(csv_path)
    provenance['jsonl_sha256'] = sha(jsonl_path)
    provenance['status'] = 'complete'
    write(out_dir / 'f1_reference_contract.provenance.json', provenance)
    return {'status': 'complete', 'n_tasks': len(rows), 'csv': str(csv_path),
            'jsonl': str(jsonl_path), 'provenance': provenance}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, default=SPEC_PATH)
    parser.add_argument('--v36-cache', type=Path, default=V36_CACHE)
    parser.add_argument('--audit', type=Path, default=AUDIT_PATH,
                        help='Matching audit JSON; default is the original historical F1 audit')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--dry-run', action='store_true', help='Validate identity assets but write no manifest files')
    args = parser.parse_args(argv)
    try:
        result = export(args.out_dir, args.spec, args.v36_cache, audit_path=args.audit, dry_run=args.dry_run)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({'status': 'failed_no_manifest_written', 'reason': str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
