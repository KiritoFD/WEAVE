"""Compare B2 against same-seed B1 full using paired Test750 source clusters."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from src.eval.metrics import bootstrap_source_ci
from src.utils.runtime import read_json, sha256_file


METRICS = ('target_top1', 'dino_c', 'dino_s', 'lpips', 'target_margin', 'clip_s', 'style_affinity')
CHANGES = {'B2_vgg_only': {'include_cnx_discriminator': False},
           'B2_cnx_only': {'include_vgg_discriminator': False},
           'B2_lcn_off': {'disable_lcn': True}}
PROTOCOL = ('task_sha256', 'tasks', 'code_sha256', 'source_sha256', 'precision',
            'schedule', 'epsilon_seed', 'reference_manifest_sha256', 'production_bundle')


def load_verified(directory: Path) -> dict:
    report = read_json(directory / 'verified.json')
    assert report['status'] == 'verified' and report['rows'] == 750 * report['verified_arms']
    return {point['label']: point for point in report['points']}


def checkpoint_contract(directory: Path, point: dict, initialization: dict) -> dict:
    item, training = point['checkpoint'], point['training_request']
    assert item['seed'] == training['seed'] == 42 and item['step'] == training['e']['updates'] == 2800
    assert training['cores'] == ['E'] and training['scratch'] and training['e']['paired_rng']
    manifest = read_json(directory / 'evidence/outputs' / item['name'] / 'run_manifest.json')
    initial = initialization['arms'][training['run_name']]
    assert initial['shared_init_dir'] == training['shared_init_dir']
    assert initial['training_request_sha256'] == item['training_request_sha256']
    assert initial['checkpoints'][item['weight_type']]['sha256'] == item['sha256']
    assert initial['checkpoints'][item['weight_type']]['init_sha256'] == initial['state_sha256']
    assert manifest['checkpoints'][0]['state_shapes']
    request = {key: value for key, value in manifest['request'].items()
               if key not in ('checkpoints', 'output_dir')}
    return {'protocol': {key: manifest[key] for key in PROTOCOL}, 'request': request,
            'recipe': manifest['checkpoints'][0]['recipe'],
            'state_shapes': manifest['checkpoints'][0]['state_shapes']}


def measured_rows(directory: Path, point: dict) -> list[dict]:
    path = directory / 'measured' / point['label'] / 'eval.json'
    assert sha256_file(path) == point['eval_sha256']
    measured = read_json(path)
    assert (measured['n_total'], measured['n_cross'], measured['n_same']) == (750, 600, 150)
    rows = measured['rows']
    assert len(rows) == len({row['task_id'] for row in rows}) == 750
    assert np.isfinite([[row[key] for key in METRICS] for row in rows]).all()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--variants', type=Path, required=True)
    parser.add_argument('--initialization', type=Path, required=True)
    args = parser.parse_args()
    control_dir, variants_dir = args.control.resolve(), args.variants.resolve()
    control, variants = load_verified(control_dir), load_verified(variants_dir)
    initialization = read_json(args.initialization)
    assert initialization['status'] == 'CPU_STEP0_AND_CHECKPOINT_INIT_SHA_VERIFIED'
    assert initialization['cuda_used'] is False and initialization['generator_equal'] is True
    initial_arms = ('B1_full_seed42', *(f'{variant}_seed42' for variant in CHANGES))
    generator_hashes = {initialization['arms'][arm]['generator_sha256'] for arm in initial_arms}
    assert len(generator_hashes) == 1
    picks = np.random.default_rng(20261208).integers(0, 150, (2000, 150))
    comparisons, shared_protocol = {}, None
    for weight in ('online', 'fixed_994'):
        for suffix in ('e_l050', 'e_l075', 'e_l090', 'e_l100', 'p_s100'):
            baseline = control[f'B1_full_seed42_{weight}_{weight}_{suffix}']
            baseline_contract = checkpoint_contract(control_dir, baseline, initialization)
            if shared_protocol is None:
                shared_protocol = baseline_contract['protocol']
            assert baseline_contract['protocol'] == shared_protocol
            baseline_rows = measured_rows(control_dir, baseline)
            for variant, changes in CHANGES.items():
                candidate = variants[f'{variant}_seed42_{weight}_{weight}_{suffix}']
                contract = checkpoint_contract(variants_dir, candidate, initialization)
                assert contract['protocol'] == shared_protocol
                assert contract['request'] == baseline_contract['request']
                assert contract['recipe'] == {**baseline_contract['recipe'], **changes}
                assert contract['state_shapes'] == baseline_contract['state_shapes']
                expected_training = {**baseline['training_request'],
                    'run_name': f'{variant}_seed42',
                    'shared_init_dir': initialization['arms'][f'{variant}_seed42']['shared_init_dir'],
                    'e': {**baseline['training_request']['e'], **changes}}
                assert candidate['training_request'] == expected_training
                rows = measured_rows(variants_dir, candidate)
                assert [row['task_id'] for row in rows] == [row['task_id'] for row in baseline_rows]
                assert [row['task_id'] for row in rows] == shared_protocol['tasks']
                identity = ('src_stem', 'src_style', 'tgt_style', 'src_style_id', 'tgt_style_id', 'is_cross')
                assert all(all(row[key] == base[key] for key in identity)
                           for row, base in zip(rows, baseline_rows))
                scopes = {}
                for scope, is_cross in (('cross600', True), ('same150', False)):
                    selected = [index for index, row in enumerate(rows) if row['is_cross'] == is_cross]
                    clusters = [rows[index]['src_stem'] for index in selected]
                    assert len(selected) == (600 if is_cross else 150) and len(set(clusters)) == 150
                    differences = np.asarray([[rows[index][key] - baseline_rows[index][key]
                                               for key in METRICS] for index in selected])
                    differences[:, 0] *= 100
                    scopes[scope] = {}
                    for column, key in enumerate(METRICS):
                        interval = bootstrap_source_ci(differences[:, column], clusters,
                            n_boot=2000, seed=20261208, draws=picks)
                        scopes[scope][key] = {'delta': interval['mean'], 'ci95': interval['ci95'],
                            'n': interval['n'], 'n_sources': interval['n_clusters'],
                            'scale': 'percentage_points' if key == 'target_top1' else 'native'}
                comparisons[f'{variant}_{weight}_{suffix}'] = {
                    'variant_arm': candidate['label'], 'control_arm': baseline['label'],
                    'training_factor': changes, 'scopes': scopes}
    assert len(comparisons) == 30
    report = {'status': 'verified_source_paired', 'verified_at_utc': datetime.now(timezone.utc).isoformat(),
        'training_seeds': [42], 'n_sources': 150, 'n_boot': 2000, 'bootstrap_seed': 20261208,
        'difference': 'B2 variant minus B1 full, same training seed, weight type and working point',
        'limitation': 'Source-cluster uncertainty within Test750 development tasks and seed42 only; '
                      'not training-seed uncertainty or a blind holdout result.',
        'protocol': shared_protocol, 'initialization_sha256': sha256_file(args.initialization),
        'initialization': initialization, 'discriminator_state_equality_required': False,
        'cuda_used': False, 'comparisons': comparisons}
    destination = variants_dir / 'paired.json'
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': report['status'], 'comparisons': len(comparisons),
                      'output': str(destination)}, indent=2))


if __name__ == '__main__':
    main()
