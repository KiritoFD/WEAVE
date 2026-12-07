"""Train paired E B1/B2 arms across real seeds in separate serial workers."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch

from src.train.config import TrainingRequest
from src.train.core.support.r5_state import state_sha256


ARMS = [
    ('B1_full', {}),
    ('B1_swd_off', {'disable_patch_swd': True}),
    ('B1_nogan', {'include_gan_discriminator': False}),
    ('B1_nogan_swd_off', {'include_gan_discriminator': False, 'disable_patch_swd': True}),
    ('B2_vgg_only', {'include_cnx_discriminator': False}),
    ('B2_cnx_only', {'include_vgg_discriminator': False}),
    ('B2_lcn_off', {'disable_lcn': True}),
]


def derive_init(parent: Path, destination: Path, config: dict) -> None:
    initial = torch.load(parent, map_location='cpu', weights_only=False)
    assert state_sha256(initial['g'], initial['d']) == initial['state_sha256']
    keep = tuple(kind for kind in ('vgg', 'cnx') if config[f'include_{kind}_discriminator'])
    discriminator = ({key: value for key, value in initial['d'].items()
                      if any(key.startswith(f'heads.{kind}_') or key.startswith(f'proj_{kind}_')
                             for kind in keep)} if config['include_gan_discriminator'] else None)
    derived = {**initial, 'd': discriminator,
               'state_sha256': state_sha256(initial['g'], discriminator or {})}
    if destination.is_file():
        saved = torch.load(destination, map_location='cpu', weights_only=False)
        assert saved['state_sha256'] == derived['state_sha256']
        assert state_sha256(saved['g'], saved['d'] or {}) == derived['state_sha256']
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(derived, destination)
    receipt = {'generator_sha256': state_sha256(initial['g'], {}),
               'parent_sha256': hashlib.sha256(parent.read_bytes()).hexdigest(),
               'derived_sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
               'd_keys': sorted(discriminator or {}), 'config': config}
    destination.with_suffix('.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    base = json.loads(args.config.read_text(encoding='utf-8'))
    assert base['e']['paired_rng'] and base['scratch'] and not base['evaluate']
    for seed in (42, 43, 44):
        for arm, changes in ARMS:
            name = f'{arm}_seed{seed}'
            e_config = {**base['e'], **changes}
            full_init = root / base['output_dir'] / f'init_full_seed{seed}' / 'E_step0.pt'
            init = full_init
            if changes and set(changes) != {'disable_patch_swd'} and set(changes) != {'disable_lcn'}:
                init = full_init.parent.parent / f'init_{name}' / 'E_step0.pt'
                derive_init(full_init, init, e_config)
            request = {**base, 'seed': seed, 'run_name': name,
                       'shared_init_dir': init.parent.relative_to(root).as_posix(),
                       'e': e_config}
            parsed = TrainingRequest.from_dict(request)
            directory = root / base['output_dir'] / name
            status = directory / 'status.json'
            if status.is_file():
                saved = json.loads(status.read_text(encoding='utf-8'))
                if saved['cores']['E']['status'] == 'TRAINED':
                    result = saved['cores']['E']
                    expected_request = parsed.to_dict()
                    actual_request = dict(saved['request'])
                    del expected_request['provenance'], actual_request['provenance']
                    assert actual_request == expected_request, f'Changed completed request: {name}'
                    assert result['updates'] == base['e']['updates']
                    resume = torch.load(directory / 'e/ecore' / name / 'resume_final.pt',
                                        map_location='cpu', weights_only=False)
                    assert resume['step'] == base['e']['updates']
                    assert resume['init_sha256'] == result['init_sha256']
                    assert all((directory / 'e/ecore' / name / f'{weight}.pt').stat().st_size > 0
                               for weight in [*base['e']['ema_weights'], 'online'])
                    del resume
                    print(f'REUSE_TRAINED {name}', flush=True)
                    continue
            config = root / base['output_dir'] / f'{name}.json'
            config.parent.mkdir(parents=True, exist_ok=True)
            config.write_text(json.dumps(request, indent=2), encoding='utf-8')
            subprocess.run([sys.executable, '-u', 'train.py', '--config', str(config)], cwd=root, check=True)
    print('PAIRED_E_B1_B2_TRAINED_NEEDS_TEST750', flush=True)


if __name__ == '__main__':
    main()
