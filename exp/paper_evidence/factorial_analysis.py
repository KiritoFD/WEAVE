"""CPU-only B3 main effects and interactions from the eight frozen eval files."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

from .common import ROOT, read, sha, write
from .factorial_b3 import ARMS, METRICS, _metric_map
from .scoring import BOOT, SEED, _cluster_ci

LEVELS = {'s085': .85, 's100': 1.0}
SPLITS = {'Cross600': 600, 'Same150': 150, 'All750': 750}
SOURCE_FOLLOW_FIELDS = ('src_top1', 'source_top1', 'src_follow', 'pred_eq_src')
DEFAULT_OUT = ROOT / 'docs/archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/evidence/b3_effects_existing.json'
CONTRASTS = {
    'capacity_main_44_minus_22': {'22_raw': -.5, '22_ea3': -.5, '44_raw': .5, '44_ea3': .5},
    'startpoint_main_ea3_minus_raw': {'22_raw': -.5, '22_ea3': .5, '44_raw': -.5, '44_ea3': .5},
    'interaction_capacity_by_startpoint': {'22_raw': 1., '22_ea3': -1., '44_raw': -1., '44_ea3': 1.},
    'capacity_at_raw': {'22_raw': -1., '44_raw': 1.},
    'capacity_at_ea3': {'22_ea3': -1., '44_ea3': 1.},
    'startpoint_at_22': {'22_raw': -1., '22_ea3': 1.},
    'startpoint_at_44': {'44_raw': -1., '44_ea3': 1.},
}


def _ids_sha(ids):
    return hashlib.sha256('\n'.join(ids).encode('utf-8')).hexdigest()


def validate_tasks(spec):
    """Validate the exact 150-source x five-target dependency structure."""
    tasks = spec['tasks']
    by_id = {t['task_id']: t for t in tasks}
    sources = {s['source_stem']: s for s in spec['sources']}
    if len(tasks) != 750 or len(by_id) != 750 or len(sources) != 150 or len(spec['sources']) != 150:
        raise ValueError('Canonical definition requires 750 unique tasks and 150 unique sources')
    groups = {}
    for task in tasks:
        src = sources.get(task['source_stem'])
        if src is None:
            raise ValueError(f'Unknown canonical source: {task["task_id"]}')
        for key in ('source_style', 'source_style_id', 'source_rel_path', 'source_sha256'):
            if task[key] != src[key]:
                raise ValueError(f'Canonical source mapping differs at {task["task_id"]}/{key}')
        expected_id = f'{task["source_style"]}/{task["source_stem"]}/{task["target_style"]}'
        if task['task_id'] != expected_id:
            raise ValueError(f'Canonical task ID does not encode source/target: {task["task_id"]}')
        if bool(task['is_cross']) != (task['source_style_id'] != task['target_style_id']):
            raise ValueError(f'Canonical Cross/Same mismatch: {task["task_id"]}')
        groups.setdefault(task['source_stem'], []).append(task)
    for stem, rows in groups.items():
        if len(rows) != 5 or {t['target_style_id'] for t in rows} != set(range(5)):
            raise ValueError(f'{stem}: five unique target styles required')
        if sum(not t['is_cross'] for t in rows) != 1:
            raise ValueError(f'{stem}: exactly one canonical Same task required')
    if sum(bool(t['is_cross']) for t in tasks) != 600:
        raise ValueError('Canonical Cross600/Same150 denominators differ')
    return by_id


def validate_rows(data, by_id, label):
    rows = data['rows']
    ids = [r['task_id'] for r in rows]
    if len(ids) != 750 or len(set(ids)) != 750 or set(ids) != set(by_id):
        raise ValueError(f'{label}: rows must contain the exact 750 canonical task IDs once')
    for row in rows:
        task = by_id[row['task_id']]
        for field, canonical in (('src_stem', 'source_stem'), ('src_style_id', 'source_style_id'),
                                 ('tgt_style_id', 'target_style_id'), ('src_style', 'source_style'),
                                 ('tgt_style', 'target_style')):
            if row.get(field) != task[canonical]:
                raise ValueError(f'{label}: {field} mapping differs at {row["task_id"]}')
        if not isinstance(row.get('is_cross'), bool) or row['is_cross'] != task['is_cross']:
            raise ValueError(f'{label}: canonical split mismatch at {row["task_id"]}')
        for metric in METRICS:
            if metric not in row or not np.isfinite(float(row[metric])):
                raise ValueError(f'{label}: missing/non-finite {metric} at {row["task_id"]}')
        if float(row['target_top1']) not in (0., 1.):
            raise ValueError(f'{label}: target_top1 must be binary')
    for field, expected in (('n_total', 750), ('n_cross', 600), ('n_same', 150)):
        if field in data and data[field] != expected:
            raise ValueError(f'{label}: summary denominator {field} differs from canonical rows')
    return rows


def _split_ids(by_id, split):
    ids = sorted(tid for tid, task in by_id.items()
                 if split == 'All750' or bool(task['is_cross']) == (split == 'Cross600'))
    if len(ids) != SPLITS[split]:
        raise ValueError(f'{split}: incorrect denominator')
    return ids


def add_source_follow(rows, by_id, label):
    """Derive source prediction from saved CSD scores, never target failures."""
    enriched = []
    methods, ties, verified_flags = {}, 0, 0
    fields = {key: sum(key in row for row in rows)
              for key in ('csd_scores_5', *SOURCE_FOLLOW_FIELDS)}
    for row in rows:
        task = by_id[row['task_id']]
        value, method = None, None
        if 'csd_scores_5' in row:
            scores = np.asarray(row['csd_scores_5'], dtype=float)
            if scores.shape != (5,) or not np.isfinite(scores).all():
                raise ValueError(f'{label}: invalid five-class CSD scores at {row["task_id"]}')
            ties += int(np.count_nonzero(scores == scores.max()) > 1)
            pred = int(scores.argmax())
            value = int(pred == task['source_style_id'])
            method = 'argmax(csd_scores_5)==canonical_source_style_id'
            if int(pred == task['target_style_id']) != int(row['target_top1']):
                raise ValueError(f'{label}: CSD scores disagree with target_top1 at {row["task_id"]}')
        for field in SOURCE_FOLLOW_FIELDS:
            if field not in row:
                continue
            flag = float(row[field])
            if not np.isfinite(flag) or flag not in (0., 1.):
                raise ValueError(f'{label}: {field} must be binary at {row["task_id"]}')
            if value is None:
                value, method = int(flag), field
            elif int(flag) != value:
                raise ValueError(f'{label}: saved {field} disagrees with source prediction at {row["task_id"]}')
            verified_flags += 1
        record = dict(row)
        if value is not None:
            if not task['is_cross'] and value != int(row['target_top1']):
                raise ValueError(f'{label}: Same150 source/target predictions disagree at {row["task_id"]}')
            record['source_follow'] = value
            methods[method] = methods.get(method, 0) + 1
        enriched.append(record)
    available = [r for r in enriched if 'source_follow' in r]
    return enriched, {
        'status': 'available' if len(available) == len(rows) else 'unavailable_incomplete_source_predictions',
        'n_available': len(available), 'n_missing': len(rows) - len(available),
        'coverage_by_split': {split: sum('source_follow' in r for r in enriched
                                       if split == 'All750' or r['is_cross'] == (split == 'Cross600'))
                              for split in SPLITS},
        'saved_field_counts': fields, 'derivation_counts': methods,
        'saved_binary_flags_verified': verified_flags, 'argmax_ties': ties,
        'argmax_tie_rule': 'first index, matching numpy and the frozen evaluator',
        'available_task_ids_sha256': _ids_sha(sorted(r['task_id'] for r in available)),
        'missing_policy': 'Source-lock effects unavailable unless every cell has all canonical IDs; '
                          'target prediction errors are never substituted for source-follow.',
    }


def _ci(values, sources, metric):
    result = _cluster_ci(values, sources, n_boot=BOOT, seed=SEED)
    result['unit'] = 'probability' if metric in ('target_top1', 'source_follow') else 'metric units'
    if metric in ('target_top1', 'source_follow'):
        result['mean_pp'] = 100 * result['mean']
        result['ci95_pp'] = [100 * x for x in result['ci95']]
    return result


def analyze_level(arms, by_id, metrics=METRICS):
    if set(arms) != set(ARMS):
        raise ValueError('Four registered capacity/startpoint cells required')
    output = {}
    for split in SPLITS:
        ids = _split_ids(by_id, split)
        sources = [by_id[tid]['source_stem'] for tid in ids]
        output[split] = {'n_tasks': len(ids), 'n_source_clusters': len(set(sources)),
                         'task_ids_sha256': _ids_sha(ids), 'metrics': {}}
        for metric in metrics:
            # Reuse the experiment's exact-ID four-cell pairing checks.
            maps, _ = _metric_map(arms, metric)
            values = {cell: np.asarray([maps[cell][tid][metric] for tid in ids], dtype=float)
                      for cell in ARMS}
            effects = {}
            for name, coefficients in CONTRASTS.items():
                paired = sum(coefficients.get(cell, 0.) * values[cell] for cell in ARMS)
                effects[name] = _ci(paired, sources, metric)
            output[split]['metrics'][metric] = {
                'per_cell_finite_count': {cell: int(np.isfinite(v).sum()) for cell, v in values.items()},
                'cell_means': {cell: float(v.mean()) for cell, v in values.items()},
                'effects': effects,
            }
            if metric == 'source_follow':
                output[split]['metrics'][metric]['cell_rate_ci'] = {
                    cell: _ci(values[cell], sources, metric) for cell in ARMS}
    return output


def content_ranges(analyses):
    """Check measured segment overlap only; never extrapolate disjoint branches."""
    output = {}
    for split in SPLITS:
        segments = {}
        for cell in ARMS:
            c085 = analyses['s085'][split]['metrics']['dino_c']['cell_means'][cell]
            c100 = analyses['s100'][split]['metrics']['dino_c']['cell_means'][cell]
            segments[cell] = {'C_s085': c085, 'C_s100': c100,
                              'delta_C_s100_minus_s085': c100 - c085,
                              'measured_segment_range': [min(c085, c100), max(c085, c100)]}
        lo = max(v['measured_segment_range'][0] for v in segments.values())
        hi = min(v['measured_segment_range'][1] for v in segments.values())
        has_common = lo <= hi
        output[split] = {
            'branches': segments, 'common_interval_exists': has_common,
            'common_C_interval': [lo, hi] if has_common else None,
            'intersection_lower_bound': lo, 'intersection_upper_bound': hi,
            'gap_if_disjoint': max(0., lo - hi),
            'matched_content_analysis': 'eligible for within-segment interpolation only' if has_common
                                         else 'not estimable: four branches have no common measured C interval',
            'extrapolation_permitted': False,
            'note': 'Ranges use the two observed aggregate endpoints, not a proved response curve. '
                    'Fixed-strength factorial effects are not fixed-content causal effects.',
        }
    return output


def run(eval_root=ROOT / 'runs/v35_final/measured', output=DEFAULT_OUT):
    task_path = ROOT / 'eval_protocol/tasks_750.json'
    by_id = validate_tasks(read(task_path))
    analyses, inputs, source_lock = {}, {}, {}
    for level in LEVELS:
        arms = {}
        inputs[level] = {}
        for cell in ARMS:
            path = Path(eval_root) / f'R3B3_{cell}_{level}' / 'eval.json'
            rows = validate_rows(read(path), by_id, f'{level}/{cell}')
            rows, source_audit = add_source_follow(rows, by_id, f'{level}/{cell}')
            arms[cell] = rows
            inputs[level][cell] = {'path': path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
                                    'sha256': sha(path), 'n_rows': len(rows),
                                    'cross600': sum(r['is_cross'] for r in rows),
                                    'same150': sum(not r['is_cross'] for r in rows),
                                    'n_source_clusters': len({r['src_stem'] for r in rows}),
                                    'task_ids_sha256': _ids_sha(sorted(r['task_id'] for r in rows)),
                                    'source_follow_audit': source_audit}
        complete = all(inputs[level][cell]['source_follow_audit']['status'] == 'available' for cell in ARMS)
        metrics = (*METRICS, 'source_follow') if complete else METRICS
        analyses[level] = analyze_level(arms, by_id, metrics=metrics)
        source_lock[level] = {'status': 'available' if complete else 'unavailable_incomplete_source_predictions',
                              'effects_computed': complete,
                              'required_denominator': 'all four cells x exact 750 canonical task IDs',
                              'metric': 'source_follow',
                              'definition': 'CSD five-class top-1 prediction equals the canonical source style ID',
                              'interpretation': 'Cross600 source-follow is the source-style-lock diagnostic. '
                                                'Same150 source equals target, so this is target accuracy there. '
                                                'All750 mixes these meanings and is supplemental.'}
    result = {
        'schema': 'r3_b3_existing_eight_arm_effects_v2',
        'utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'protocol': 'Frozen B3 rows; exact canonical test750 task/source/split validation; '
                    'Cross600 primary, Same150 separate, All750 supplemental. No generation or training.',
        'inputs': {'tasks_sha256': sha(task_path), 'eval_files': inputs},
        'levels': LEVELS, 'matrix': {k: {'capacity_recipe': v[0], 'startpoint': v[1]} for k, v in ARMS.items()},
        'contrast_coefficients': CONTRASTS,
        'bootstrap': {'draws': BOOT, 'seed': SEED, 'resampling_unit': '150 canonical source-image clusters',
                      'method': 'paired percentile bootstrap; all four cells joined before contrast; '
                                'retain all selected targets and repeated source draws',
                      'multiplicity_adjustment': 'none; marginal 95% intervals; no simultaneous inference'},
        'analyses': analyses, 'source_lock': source_lock, 'content_range_check': content_ranges(analyses),
        'claim_limits': ['Evaluation-source uncertainty only; no training-seed inference.',
                         'Capacity changes width and conditioning dimensions; not parameter count alone.',
                         'Positive capacity/main effects denote 44 minus 22, startpoint denotes E+A3 minus raw.',
                         'Interaction is (44,E+A3 - 22,E+A3) - (44,raw - 22,raw).',
                         'For LPIPS lower is better; positive effects need not be improvements.',
                         'Source-follow uses saved CSD class predictions, not one minus target accuracy.',
                         'Same150 source-follow equals target accuracy and cannot diagnose source-style lock.',
                         'No equal-content effects are inferred outside common measured C support.'],
    }
    write(output, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval-root', type=Path, default=ROOT / 'runs/v35_final/measured')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    result = run(args.eval_root, args.out)
    print(json.dumps({'output': str(args.out), 'levels': list(LEVELS),
                      'C_overlap': {split: value['common_C_interval']
                                    for split, value in result['content_range_check'].items()}}, indent=2))


if __name__ == '__main__':
    main()
