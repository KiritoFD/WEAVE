"""CPU closure of fresh F1 evidence, separate from canonical Cross600.

The balanced subset is frozen before this program reads scores, but after core
generation/native inspection: descriptive, not a preregistered checkpoint.
No generator/referee model or CUDA context is constructed here.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .common import ROOT, read, sha, write
from .f1_continuation import CORE_ARMS
from .f1_shared_protocol import check_evaluation_contract
from .lpips_repair import validate_spec
from .matched_content import equal_content
from . import f1_statistics as stats

BASE = ROOT / 'runs/paper_evidence_r3/f1/rebuilt_v1'
POINTS = ROOT / 'docs/performance/data/r3_f1_points.json'
FIG_DIR = ROOT / 'docs/performance/figures'
EXTERNAL = ('F1_StyTr2', 'F1_AesPA', 'F1_StyleGallery')
ARMS = tuple(CORE_ARMS) + EXTERNAL
METRICS = ('dino_c', 'dino_s', 'target_top1', 'lpips', 'inst_dino_s', 'inst_csd')
BRANCHES = {
    'E': tuple(f'F1_CLEAVE_E_l{x}' for x in ('050', '075', '100')),
    'P': tuple(f'F1_CLEAVE_PE_s{x}' for x in ('060', '085', '100', '150')),
    'One': tuple(f'F1_CLEAVE_One_t{x}' for x in ('35', '50', '65')),
}


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def balanced190(tasks, spec_sha, *, seed=stats.SEED):
    """Choose one source per artist by input-only seeded SHA ordering."""
    sources = {}
    ordered = []
    for task in tasks:
        task_id = task.get('task_id', '')
        _require(task_id.startswith('f1_') and task_id[4:].isdigit(), 'F1 task_id is not canonical')
        index = int(task_id[4:])
        _require(index < 750 and task['source_pos'] == index // 5
                 and task['target_style_id'] == index % 5, 'F1 task ID/order mapping changed')
        ordered.append((index, task))
    _require(len({i for i, _ in ordered}) == len(ordered), 'Duplicate canonical F1 task index')
    for index, task in ordered:
        pos = task['source_pos']
        row = sources.setdefault(pos, {'source_pos': pos, 'source_stem': task['source_stem'],
                                       'artist': task['source_artist'], 'tasks': []})
        _require(row['artist'] == task['source_artist'] and row['source_stem'] == task['source_stem'],
                 'Inconsistent frozen source identity')
        row['tasks'].append({'task_id': task['task_id'], 'original_task_index': index,
                             'target_style_id': task['target_style_id']})
    for row in sources.values():
        row['tasks'].sort(key=lambda t: t['original_task_index'])
    _require(len(tasks) == 750 and len(sources) == 150, 'Need fresh 150-source/750-task inputs')
    artists = sorted({r['artist'] for r in sources.values()})
    _require(len(artists) == 38, 'Balanced subset requires exactly 38 artists')
    selected = []
    for artist in artists:
        candidates = [r for r in sources.values() if r['artist'] == artist]
        key = lambda r: hashlib.sha256(f"{seed}\n{artist}\n{r['source_stem']}".encode()).hexdigest()
        chosen = min(candidates, key=lambda r: (key(r), r['source_stem']))
        _require(len(chosen['tasks']) == 5 and {t['target_style_id'] for t in chosen['tasks']} == set(range(5)),
                 'Every balanced source must retain all five original targets')
        selected.append({**chosen, 'selection_sha256': key(chosen)})
    records = sorted(({**t, 'source_pos': r['source_pos'], 'source_stem': r['source_stem'],
                       'source_artist': r['artist']}
                      for r in selected for t in r['tasks']), key=lambda t: t['original_task_index'])
    return {'schema': 'f1_artist_balanced190_v1', 'dataset': 'f1_fresh_artist_holdout750',
        'spec_sha256': spec_sha, 'seed': seed, 'n_tasks': 190, 'n_sources': 38, 'n_artists': 38,
        'selection_rule': 'min SHA256(seed LF artist LF source_stem) per artist; ties by source_stem',
        'score_access': 'none; input-only deterministic selection',
        'timing_boundary': 'Late-frozen after core generation/native inspection; descriptive, not preregistered. Full750 remains primary.',
        'sources': selected, 'tasks': records, 'task_ids_sha256': stats._hash_ids([t['task_id'] for t in records])}


def freeze190(base, spec):
    path = base / 'report/artist_balanced190.json'
    selection = balanced190(list(spec.tasks.values()), spec.manifest['spec']['sha256'])
    if path.is_file():
        existing = read(path)
        _require({k: v for k, v in existing.items() if k != 'frozen_utc'} == selection,
                 'Existing balanced190 input selection changed; refusing overwrite')
    else:
        existing = {**selection, 'frozen_utc': _now()}
        write(path, existing)
    return path, existing


def wait_for_queues(base):
    """Wait for core and followthrough locks, then read final persisted status."""
    core_status_path = base / 'queue_status.json'
    with (base / 'queue.lock').open('a') as lock:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX)
    core = read(core_status_path) if core_status_path.is_file() else {'state': 'missing_status'}
    required = ('generate', 'measure', 'instances', 'lpips')
    core_ok = core.get('state') == 'finished' and all(
        core.get('stages', {}).get(k, {}).get('status') == 'complete' for k in required)
    if not core_ok:
        return {'core': core, 'followthrough': {'state': 'not_run_core_incomplete'}, 'state': 'partial'}
    follow_lock = base / 'followthrough.lock'
    # Followthrough may be launched just after the core tmux exits. Wait for its
    # lock/status rather than winning a race and reporting a false partial.
    while not follow_lock.exists() and not (base / 'followthrough_status.json').is_file():
        print('F1_REPORT_WAIT core=complete followthrough=not_started', flush=True)
        time.sleep(5)
    with follow_lock.open('a') as lock:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX)
    follow_path = base / 'followthrough_status.json'
    while not follow_path.is_file():
        print('F1_REPORT_WAIT core=complete followthrough=status_pending', flush=True)
        time.sleep(5)
    follow = read(follow_path)
    required_stages = ('unified_core', 'stytr2_generate', 'stytr2_unified',
                       'aespa_generate', 'aespa_unified', 'sg_generate', 'sg_unified')
    # A failed optional method is represented explicitly in outstanding. All
    # remaining methods must have a completed stage or an explicit failure.
    outstanding = set(follow.get('failed_or_unavailable', []))
    stages_ok = all(follow.get('stages', {}).get(name, {}).get('status') == 'complete'
                    for name in required_stages if name not in outstanding)
    state = 'complete' if follow.get('state') == 'complete' and stages_ok else 'partial'
    return {'core': core, 'followthrough': follow, 'state': state,
            'required_followthrough_stages': list(required_stages), 'all_required_stages_complete': stages_ok}


def _summary(rows):
    output = {}
    sources = [r['src_stem'] for r in rows]
    artists = [r['src_artist'] for r in rows]
    for metric in METRICS:
        values = np.asarray([float(r[metric]) for r in rows])
        _require(np.isfinite(values).all(), 'Nonfinite metric in validated unified arm')
        def ci(labels, macro=False):
            return stats._paired_bootstrap(values, np.zeros(len(values)), labels,
                                           seed=stats.SEED, macro=macro)['candidate']
        output[metric] = {'n': len(rows), 'source_cluster': ci(sources),
                          'artist_cluster': ci(artists), 'artist_macro': ci(artists, True),
                          'p10': float(np.percentile(values, 10)),
                          'p90': float(np.percentile(values, 90))}
    return output


def _load_arms(base, spec):
    verified, coverage, envelope = {}, {}, None
    for arm in ARMS:
        path = base / 'measured_unified' / arm / 'eval.json'
        if not path.is_file():
            coverage[arm] = {'status': 'missing', 'expected_tasks': 750, 'path': str(path)}
            continue
        try:
            data = read(path)
            _require(data.get('schema') == 'f1_unified_eval_v1', 'Only fresh unified scores accepted')
            check_evaluation_contract(data['evaluator_contract'], envelope)
            rows, manifest = stats.load_scores(path, spec)
            lpips = stats.lpips_contract(path.resolve(), manifest['sha256'], spec)
            _require(lpips['status'] == 'valid', 'Unverified fresh LPIPS: ' + str(lpips.get('reason')))
            ordered = [rows[tid] for tid in spec.tasks]
            _require(all(all(np.isfinite(float(r[m])) for m in METRICS) for r in ordered),
                     'All six metrics must be finite for all 750 tasks')
            envelope = data['evaluator_contract']
            verified[arm] = {'rows': ordered, 'source': manifest, 'lpips': lpips}
            coverage[arm] = {'status': 'complete', 'n_tasks': 750, 'eval_sha256': manifest['sha256']}
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, AttributeError) as error:
            coverage[arm] = {'status': 'invalid', 'expected_tasks': 750, 'path': str(path), 'reason': str(error)}
    return verified, coverage, envelope


def _stats_inventory(base, verified, spec_sha):
    records = []
    for external in EXTERNAL:
        for arm in CORE_ARMS:
            if arm.endswith('wrong'):
                continue
            path = base / 'statistics' / f'{arm}_vs_{external}.json'
            item = {'candidate': arm, 'baseline': external, 'path': str(path), 'status': 'missing'}
            if path.is_file() and arm in verified and external in verified:
                data = read(path)
                inputs = data.get('inputs', {})
                valid = (data.get('schema') == 'f1_paired_statistics_v1'
                    and inputs.get('spec', {}).get('spec', {}).get('sha256') == spec_sha
                    and inputs.get('candidate', {}).get('sha256') == verified[arm]['source']['sha256']
                    and inputs.get('baseline', {}).get('sha256') == verified[external]['source']['sha256']
                    and all(data.get('metrics', {}).get(m, {}).get('status') == 'complete' for m in METRICS))
                item.update(status='complete' if valid else 'invalid', sha256=sha(path))
            records.append(item)
    return records


def _same_references(groups):
    tables = [{r['task_id']: r for r in rows} for rows in groups]
    if any(set(t) != set(tables[0]) for t in tables[1:]):
        return False
    fields = ('ref_index', 'ref_id', 'ref_original_sha256')
    for tid in tables[0]:
        first = tuple(tables[0][tid].get(k) for k in fields)
        if not first[1] or not first[2] or any(tuple(t[tid].get(k) for k in fields) != first for t in tables[1:]):
            return False
    return True


def matched_content(verified, tasks):
    output = {}
    for branch, order in BRANCHES.items():
        for external in EXTERNAL:
            key = branch + '_vs_' + external
            missing = [arm for arm in (*order, external) if arm not in verified]
            if missing:
                output[key] = {'status': 'missing_inputs', 'missing_arms': missing}
                continue
            instances = branch == 'One' and _same_references([verified[a]['rows'] for a in (*order, external)])
            metrics = ('dino_c', 'dino_s', 'target_top1', 'lpips') + (('inst_dino_s', 'inst_csd') if instances else ())
            report = equal_content({a: verified[a]['rows'] for a in order}, verified[external]['rows'],
                                   tasks, order=order, metrics=metrics)
            report.update(status='complete' if report['primary_inference_stable'] else 'descriptive_or_no_bracket',
                          branch=branch, baseline=external, instance_comparison=instances,
                          metric_scope='movement and exact-instance' if instances else 'movement only',
                          no_cross_branch_interpolation=True, dataset='f1_fresh_artist_holdout750')
            if branch == 'One' and not instances:
                report['instance_exclusion_reason'] = 'Actual original per-task references differ'
            report['coverage_complete'] = (report.get('n') == 750
                and report.get('valid_draws', 0) + report.get('no_bracket_draws', 0)
                    + report.get('ambiguous_draws', 0) == report.get('n_draws', 2000)
                and all(all(count == 750 for count in arm_counts.values())
                        for arm_counts in report.get('coverage', {}).values()))
            report['no_bracket_or_ambiguity_recorded'] = (report.get('point') is None
                or report.get('ambiguous_draws', 0) > 0 or report.get('no_bracket_draws', 0) > 0
                or report.get('valid_draw_ratio', 0) < .95 or not instances)
            output[key] = report
    return output


def wrong_controls(verified):
    output = {}
    for correct, wrong in (('F1_CLEAVE_PE_s100', 'F1_CLEAVE_PE_s100_wrong'),
                           ('F1_CLEAVE_One_t50', 'F1_CLEAVE_One_t50_wrong')):
        key = correct + '_minus_wrong'
        if correct not in verified or wrong not in verified:
            output[key] = {'status': 'missing_inputs'}
            continue
        a = {r['task_id']: r for r in verified[correct]['rows']}
        b = {r['task_id']: r for r in verified[wrong]['rows']}
        ids = sorted(a)
        _require(set(a) == set(b), 'Wrong-reference controls must share exact tasks')
        contrasts = {}
        keys = ('target_top1', 'dino_c', 'dino_s', 'lpips',
                'expected_reference_dino_s', 'expected_reference_csd')
        for metric in keys:
            if not all(metric in a[t] and metric in b[t] for t in ids):
                contrasts[metric] = {'status': 'missing'}
                continue
            av, bv = np.asarray([float(a[t][metric]) for t in ids]), np.asarray([float(b[t][metric]) for t in ids])
            _require(np.isfinite(av).all() and np.isfinite(bv).all(), 'Nonfinite wrong-control metric')
            sources, artists = [a[t]['src_stem'] for t in ids], [a[t]['src_artist'] for t in ids]
            contrasts[metric] = {'status': 'complete',
                'source_cluster': stats._paired_bootstrap(av, bv, sources, seed=stats.SEED),
                'artist_cluster': stats._paired_bootstrap(av, bv, artists, seed=stats.SEED),
                'artist_macro': stats._paired_bootstrap(av, bv, artists, seed=stats.SEED, macro=True)}
        follow = [float(np.mean([int(int(np.argmax(t[tid]['csd_scores_5'])) == t[tid]['run_target_style_id'])
                                for tid in ids])) for t in (a, b)]
        output[key] = {'status': 'complete' if all(v['status'] == 'complete' for v in contrasts.values()) else 'partial',
            'correct_arm': correct, 'wrong_arm': wrong, 'n_tasks': 750,
            'contrasts_correct_minus_wrong_on_expected_target': contrasts,
            'actual_requested_target_follow_correct_wrong': follow,
            'boundary': 'Expected-reference fields keep the original correct reference; native inst_* follows actual input and is not subtracted across different references.'}
    return output


def pareto_points(verified, quality):
    points = []
    for arm in ARMS:
        if arm not in verified:
            continue
        q = quality[arm]['full750']
        branch = next((b for b, arms in BRANCHES.items() if arm in arms),
                      'control' if arm.endswith('wrong') else 'external')
        mean = lambda m: q[m]['source_cluster']['mean']
        points.append({'label': arm.replace('F1_', ''), 'arm': arm, 'branch': branch,
            'dc': mean('dino_c'), 'ds': mean('dino_s'), 't1': mean('target_top1') * 100,
            'lpips': mean('lpips'), 'inst_dino_s': mean('inst_dino_s'), 'inst_csd': mean('inst_csd'),
            'evaluator_hash': verified[arm]['rows'][0]['evaluator_hash'],
            'n_total': 750, 'n_cross': 750, 'n_same': 0, 'control': arm.endswith('wrong'),
            'source': {k: verified[arm]['source'][k] for k in ('path', 'sha256')}})
    return points


def completion(coverage, fixed, matched, controls, queue_state):
    gaps = []
    if len(coverage) != 15 or any(v['status'] != 'complete' for v in coverage.values()):
        gaps.append('15 complete unified arms required')
    if len(fixed) != 30 or any(v['status'] != 'complete' for v in fixed):
        gaps.append('30 complete six-metric fixed-point paired statistics required')
    if len(matched) != 9 or any(v['status'] not in ('complete', 'descriptive_or_no_bracket')
                                 or (v['status'] == 'descriptive_or_no_bracket'
                                     and (not v.get('no_bracket_or_ambiguity_recorded')
                                          or not v.get('coverage_complete')))
                                 for v in matched.values()):
        gaps.append('Nine branch/external matched-content analyses or explicit no-bracket/ambiguous coverage required')
    if len(controls) != 2 or any(v['status'] != 'complete' for v in controls.values()):
        gaps.append('Two complete wrong-reference expected-target controls required')
    if queue_state != 'complete':
        gaps.append('Followthrough queue state is ' + str(queue_state))
    return ('complete' if not gaps else 'partial'), gaps


def _markdown(report, out):
    lines = ['# Fresh F1 execution report', '', 'Status: **' + report['status'] + '**. ' + report['scope'], '',
        'All750 is primary. Balanced190 is late-frozen, deterministic and descriptive; it was not preregistered before core generation/native inspection.', '',
        '| Arm | n | C | Bank-S | Top-1 | LPIPS | Inst-DINO-S | Inst-CSD |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm, item in report['quality'].items():
        q = item['full750']
        v = [q[m]['source_cluster']['mean'] for m in METRICS]
        lines.append(f'| {arm} | 750 | {v[0]:.4f} | {v[1]:.4f} | {v[2]*100:.2f}% | {v[3]:.4f} | {v[4]:.4f} | {v[5]:.4f} |')
    lines += ['', 'Source/artist CIs, artist-macro, balanced190, equal-C and wrong-reference results are in f1_report.json.', '',
        'The F1 plot is independent of canonical Cross600 and historical Work-Holdout. E/P are class-conditioned; One/external are instance-conditioned. Wrong controls do not enter the quality frontier.', '', '## Coverage', '']
    lines.extend(f'- {arm}: {v["status"]}' + (': ' + v['reason'] if v.get('reason') else '')
                 for arm, v in report['coverage'].items())
    lines += ['', '## Remaining gates', ''] + (['- ' + g for g in report['missing_gates']] or ['- None.'])
    lines += ['', '## Figures', '', '- ../../../../../docs/performance/figures/r3_f1_pareto.svg',
              '- ../../../../../docs/performance/figures/r3_f1_pareto.html', '',
              'No native aggregate, partial-task imputation, fabricated speed, or cross-branch interpolation is used.']
    (out / 'F1_REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(base=BASE, *, freeze_only=False, wait=False, preflight=False, render=True, points_path=POINTS):
    base = Path(base).resolve()
    spec_path = base / 'artist_holdout_750_spec.pt'
    if not spec_path.is_file():
        return {'status': 'missing_inputs', 'scope': 'fresh F1 only', 'missing': [str(spec_path)]}
    spec = validate_spec(spec_path)
    freeze_path, subset = freeze190(base, spec)
    if freeze_only:
        return {'status': 'input_subset_frozen', 'path': str(freeze_path), 'sha256': sha(freeze_path),
                'n_tasks': 190, 'timing_boundary': subset['timing_boundary']}
    if wait:
        queue = wait_for_queues(base)
    else:
        core = read(base / 'queue_status.json') if (base / 'queue_status.json').is_file() else {'state': 'missing_status'}
        follow = read(base / 'followthrough_status.json') if (base / 'followthrough_status.json').is_file() else {'state': 'missing_status'}
        required = ('generate', 'measure', 'instances', 'lpips')
        core_ok = core.get('state') == 'finished' and all(core.get('stages', {}).get(k, {}).get('status') == 'complete' for k in required)
        queue = {'core': core, 'followthrough': follow,
                 'state': 'complete' if core_ok and follow.get('state') == 'complete' else 'partial'}
    if preflight:
        return {'status': 'preflight_only', 'dataset': 'f1_fresh_artist_holdout750',
                'subset_sha256': sha(freeze_path), 'queue_state': queue.get('followthrough', {}).get('state'),
                'score_files_present': {a: (base / 'measured_unified' / a / 'eval.json').is_file() for a in ARMS}}
    verified, coverage, envelope = _load_arms(base, spec)
    selected = {t['task_id'] for t in subset['tasks']}
    quality = {a: {'full750': _summary(v['rows']),
                   'balanced190_late_descriptive': _summary([r for r in v['rows'] if r['task_id'] in selected])}
               for a, v in verified.items()}
    fixed = _stats_inventory(base, verified, spec.manifest['spec']['sha256'])
    matched = matched_content(verified, list(spec.tasks.values()))
    controls = wrong_controls(verified)
    status, gaps = completion(coverage, fixed, matched, controls, queue.get('state'))
    out = base / 'report'
    report = {'schema': 'f1_fresh_report_v1', 'dataset': 'f1_fresh_artist_holdout750',
        'status': status, 'scope': 'Fresh rebuilt F1: 750 cross tasks / 150 sources / 38 artists; not historical reproduction.',
        'created_utc': _now(), 'spec': spec.manifest['spec'], 'evaluator_hash': envelope['evaluator_hash'] if envelope else None,
        'balanced190': {'path': str(freeze_path), 'sha256': sha(freeze_path), **subset},
        'coverage': coverage, 'quality': quality, 'fixed_point_statistics': fixed,
        'matched_content': matched, 'wrong_controls': controls, 'queue_status': queue, 'missing_gates': gaps,
        'code': {'path': str(Path(__file__).resolve()), 'sha256': sha(Path(__file__))}}
    points = {'schema': 'f1_fresh_pareto_v1', 'dataset': 'f1_fresh_artist_holdout750',
        'created_utc': report['created_utc'], 'status': status,
        'scope': report['scope'], 'n_total': 750, 'n_cross': 750, 'n_same': 0,
        'points': pareto_points(verified, quality)}
    write(out / 'f1_report.json', report)
    write(points_path, points)
    if render and points['points']:
        from docs.performance.plot_f1_extension import render as render_f1
        report['figures'] = render_f1(Path(points_path))
        write(out / 'f1_report.json', report)
    _markdown(report, out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--freeze-only', action='store_true')
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--no-render', action='store_true')
    parser.add_argument('--points', type=Path, default=POINTS)
    args = parser.parse_args()
    result = run(args.base, freeze_only=args.freeze_only, wait=args.wait,
                 preflight=args.preflight, render=not args.no_render, points_path=args.points)
    print(json.dumps({k: result[k] for k in ('status', 'dataset', 'missing_gates', 'path', 'missing') if k in result},
                     ensure_ascii=True, indent=2), flush=True)
    return 0 if result['status'] in ('complete', 'input_subset_frozen', 'preflight_only') else 2


if __name__ == '__main__':
    raise SystemExit(main())
