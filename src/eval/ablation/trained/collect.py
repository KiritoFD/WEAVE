"""Accept recovered trained Test750 evidence and compute source-paired B1 effects."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np

from src.eval.ablation.analysis import check_eval
from src.eval.ablation.runner import contract_hash
from src.eval.ablation.trained.contracts import Request, checkpoint_arms
from src.eval.runner import summarize_measured_arm
from src.utils.runtime import read_json, sha256_file


METRICS = ('target_top1', 'dino_c', 'dino_s', 'lpips', 'target_margin', 'clip_s', 'style_affinity')


def preserve(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        assert destination.read_bytes() == source.read_bytes(), destination
        return
    shutil.copyfile(source, destination)


def factorial(rows, n_boot=2000, seed=20261208):
    sources = sorted({row['src_stem'] for row in rows[0]})
    assert len(sources) == 150
    picks = np.random.default_rng(seed).integers(0, 150, (n_boot, 150))
    result = {'n_sources': 150, 'n_boot': n_boot, 'seed': seed, 'scopes': {}}
    for scope, is_cross in (('cross600', True), ('same150', False)):
        values = np.asarray([[[np.mean([row[key] for row in cell
                                        if row['src_stem'] == source and row['is_cross'] == is_cross])
                               for key in METRICS] for source in sources] for cell in rows])
        values[:, :, 0] *= 100
        full, swd_off, nogan, both = values
        effects = {'disable_swd_with_gan': swd_off - full,
                   'disable_gan_with_swd': nogan - full,
                   'disable_swd_without_gan': both - nogan,
                   'disable_gan_without_swd': both - swd_off,
                   'interaction': both - swd_off - nogan + full}
        result['scopes'][scope] = {}
        for name, value in effects.items():
            draws = value[picks].mean(axis=1)
            result['scopes'][scope][name] = {
                key: {'delta': float(value[:, index].mean()),
                      'ci95': np.percentile(draws[:, index], [2.5, 97.5]).tolist(),
                      'scale': 'percentage_points' if key == 'target_top1' else 'native'}
                for index, key in enumerate(METRICS)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--expected-checkpoints', type=int, required=True)
    parser.add_argument('--factorial', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[4]
    source = args.source.resolve()
    destination = root / 'docs/ablation/data/trained' / args.name
    assert destination.resolve().is_relative_to(root / 'docs/ablation/data/trained')
    destination.mkdir(parents=True, exist_ok=True)
    export = read_json(source / 'export_receipt.json')
    assert export['queue'].startswith('TRAINED_E_TEST750_DONE')
    assert (source / 'release/queue.status').read_text(encoding='utf-8-sig') == export['queue']
    for name, expected in export['files'].items():
        assert (source / name).resolve().is_relative_to(source), name
        assert sha256_file(source / name) == expected, name
    request = Request.read(source / 'release/requests.json')
    assert len(request.checkpoints) == export['checkpoints'] == args.expected_checkpoints
    tasks = read_json(source / 'release/tasks_750.json')['tasks']
    assert tasks == read_json(root / 'eval_protocol/tasks_750.json')['tasks']
    ids = [task['task_id'] for task in tasks]
    assert len(ids) == len(set(ids)) == 750
    points, all_rows, contracts = [], {}, []
    generation_seconds, scoring_seconds = 0., 0.
    for item in request.checkpoints:
        output = source / 'outputs' / item.name
        manifest_path = output / 'run_manifest.json'
        manifest = read_json(manifest_path)
        raw_contract = {key: value for key, value in manifest.items()
                        if key not in ('contract_sha256', 'created_utc')}
        assert contract_hash(raw_contract) == manifest['contract_sha256']
        singleton = source / 'release/requests' / f'{item.name}.json'
        assert sha256_file(singleton) == manifest['request_sha256']
        single_request = asdict(Request.read(singleton))
        expected_request = {**asdict(request), 'checkpoints': [asdict(item)],
                            'output_dir': single_request['output_dir']}
        assert single_request == expected_request == manifest['request']
        assert manifest['tasks'] == ids
        assert manifest['task_sha256'] == sha256_file(source / 'release/tasks_750.json')
        assert manifest['production_bundle']['manifest_sha256'] == request.production_manifest_sha256
        assert manifest['production_bundle']['assets'] == request.production_assets
        training_path = source / 'release/training' / f'{item.name}.json'
        assert sha256_file(training_path) == item.training_request_sha256
        training = read_json(training_path)
        assert request.component in training['cores']
        assert training['seed'] == item.seed and training[request.component.lower()]['updates'] == item.step
        assert training[request.component.lower()]['paired_rng'] is True
        contracts.append({key: manifest[key] for key in ('task_sha256', 'tasks', 'code_sha256',
                          'reference_manifest_sha256', 'source_sha256', 'production_bundle',
                          'precision', 'epsilon_seed', 'schedule')})
        assert contracts[-1] == contracts[0]
        expected_assets = {**request.production_assets,
                           'ecore.pt' if request.component == 'E' else 'pcore.pt': item.sha256}
        bundle_path = output / 'bundles' / item.name / 'manifest.json'
        bundle = read_json(bundle_path)
        assert {name: asset['sha256'] for name, asset in bundle['assets'].items()} == expected_assets
        assert bundle['trained_checkpoint'] == asdict(item)
        assert bundle['replaced_component'] == request.component
        assert bundle['production_manifest_sha256'] == request.production_manifest_sha256
        grouped_scoring = []
        for arm in checkpoint_arms(request.component, item):
            name = arm['name']
            directory = output / 'measured' / name
            eval_path, meta_path = directory / 'eval.json', output / 'png' / name / 'meta.json'
            check_eval(eval_path, tasks)
            measured, meta, receipt = read_json(eval_path), read_json(meta_path), read_json(directory / 'score_receipt.json')
            rows = measured['rows']
            assert measured['n_total'] == 750 and len({row['src_stem'] for row in rows}) == 150
            assert sum(row['is_cross'] for row in rows) == 600
            source_targets = {}
            for row, task in zip(rows, tasks):
                assert (row['src_style_id'], row['tgt_style_id'], row['is_cross']) == (
                    task['source_style_id'], task['target_style_id'], task['is_cross'])
                assert (row['src_stem'], row['src_style'], row['tgt_style']) == (
                    task['source_stem'], task['source_style'], task['target_style'])
                source_targets.setdefault(row['src_stem'], set()).add(row['tgt_style_id'])
                for key in (*METRICS, 'dT', 'G', 'pred_eq_src', 'pred_eq_imp',
                            'style_scores_5', 'clip_scores_5', 'csd_scores_5', 'extra_specificity'):
                    assert np.isfinite(row[key]).all(), (name, key)
                for key, size in (('style_scores_5', 5), ('clip_scores_5', 5),
                                  ('csd_scores_5', 5), ('extra_specificity', 4)):
                    assert len(row[key]) == size, (name, key)
            assert all(len(targets) == 5 for targets in source_targets.values())
            arm_sha = contract_hash({'run': manifest['contract_sha256'], 'arm': arm})
            assert meta['complete'] and meta['n_tasks'] == meta['n_written'] == 750
            assert meta['arm'] == name and meta['decoder'] == 'S10' and meta['storage'] == 'png'
            assert [task for batch in meta['batches'] for task in batch['ids']] == ids
            offset = 0
            for batch in meta['batches']:
                assert batch['offset'] == offset and len(batch['ids']) == len(batch['pixel_sha256'])
                assert all(len(digest) == 64 and int(digest, 16) >= 0 for digest in batch['pixel_sha256'])
                offset += len(batch['ids'])
            assert meta['training_checkpoint'] == asdict(item)
            assert meta['request_sha256'] == manifest['request_sha256']
            assert meta['run_manifest_sha256'] == sha256_file(manifest_path)
            assert meta['bundle_manifest_sha256'] == sha256_file(bundle_path)
            assert meta['epsilon_seed'] == manifest['epsilon_seed']
            assert meta['checkpoint_sha256'] == expected_assets
            assert meta['ablation_contract_sha256'] == receipt['arm_contract_sha256'] == arm_sha
            assert receipt['eval_sha256'] == sha256_file(eval_path)
            assert receipt['png_meta_sha256'] == sha256_file(meta_path)
            assert receipt['summary_sha256'] == sha256_file(directory / 'summary_arm.json')
            assert receipt['micro_batch'] == request.referee_batch and receipt['hardware']['csd_fp16'] == '0'
            actual = summarize_measured_arm(name, directory)
            recorded = read_json(directory / 'summary_arm.json')
            for scope in ('cross600', 'same150', 'per_target_cross120'):
                assert actual[scope] == recorded[scope], (name, scope)
            saved = destination / 'measured' / name
            for path in (eval_path, meta_path, directory / 'score_receipt.json', directory / 'summary_arm.json'):
                preserve(path, saved / path.name)
            points.append({'label': name, 'family': f'trained_{args.name}', 'checkpoint': asdict(item),
                           'training_request': training, 'dc': actual['cross600']['dino_c'],
                           'ds': actual['cross600']['dino_s'], 't1': 100 * actual['cross600']['csd_top1'],
                           **{scope: actual[scope] for scope in ('cross600', 'same150', 'per_target_cross120')},
                           'eval_source': (saved / 'eval.json').relative_to(root).as_posix(),
                           'eval_sha256': receipt['eval_sha256'], 'meta_sha256': receipt['png_meta_sha256']})
            all_rows[name] = rows
            grouped_scoring.append(receipt['group_scoring_seconds'])
        generation_seconds += read_json(output / 'receipts' / f'{item.name}_generation.json')['seconds_this_invocation']
        scoring_seconds += max(grouped_scoring)
    evidence = destination / 'evidence'
    preserve(source / 'export_receipt.json', evidence / 'export_receipt.json')
    for path in (source / 'release').rglob('*'):
        if path.is_file():
            preserve(path, evidence / path.relative_to(source))
    for item in request.checkpoints:
        output = source / 'outputs' / item.name
        for path in output.rglob('*.json'):
            if path.relative_to(output).parts[0] not in ('measured', 'png'):
                preserve(path, evidence / path.relative_to(source))
    report = {'status': 'verified', 'verified_at_utc': datetime.now(timezone.utc).isoformat(),
              'checkpoints': len(request.checkpoints), 'verified_arms': len(points),
              'rows': 750 * len(points), 'pixel_verification': export['pixel_verification'],
              'generation_seconds': generation_seconds, 'scoring_seconds_by_group': scoring_seconds,
              'timing_scope': 'Receipts omit queue validation and process startup; not total wall time.',
              'cuda_used': False, 'png_pixels_reread': False,
              'evidence_dir': evidence.relative_to(root).as_posix(),
              'points': points}
    (destination / 'verified.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if args.factorial:
        assert request.component == 'E'
        seed = request.checkpoints[0].seed
        assert all(item.seed == seed for item in request.checkpoints)
        comparisons = {}
        for weight in ('online', 'fixed_994'):
            for suffix in ('e_l050', 'e_l075', 'e_l090', 'e_l100', 'p_s100'):
                cells = [all_rows[f'{arm}_seed{seed}_{weight}_{weight}_{suffix}']
                         for arm in ('B1_full', 'B1_swd_off', 'B1_nogan', 'B1_nogan_swd_off')]
                comparisons[f'{weight}_{suffix}'] = factorial(cells)
        (destination / 'factorial.json').write_text(json.dumps(comparisons, indent=2), encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'points'}, indent=2))


if __name__ == '__main__':
    main()
