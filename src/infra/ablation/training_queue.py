"""Run the B1 factorial in separate workers with identical generator step0 tensors."""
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    base = json.loads(args.config.read_text(encoding='utf-8'))
    state = root / base['output_dir']
    state.mkdir(parents=True, exist_ok=True)
    init_full = root / base['shared_init_dir'] / 'E_step0.pt'
    init_nogan = state / 'init_nogan_seed42' / 'E_step0.pt'
    arms = [('B1_full_seed42', False, True), ('B1_swd_off_seed42', True, True),
            ('B1_nogan_seed42', False, False), ('B1_nogan_swd_off_seed42', True, False)]
    for name, swd_off, gan_on in arms:
        request = {**base, 'run_name': name,
                   'e': {**base['e'], 'disable_patch_swd': swd_off,
                         'include_gan_discriminator': gan_on}}
        if not gan_on:
            initial = torch.load(init_full, map_location='cpu', weights_only=False)
            assert state_sha256(initial['g'], initial['d']) == initial['state_sha256']
            if not init_nogan.is_file():
                init_nogan.parent.mkdir(parents=True, exist_ok=True)
                torch.save({**initial, 'd': None,
                            'state_sha256': state_sha256(initial['g'], {})}, init_nogan)
            derived = torch.load(init_nogan, map_location='cpu', weights_only=False)
            assert derived['d'] is None
            assert state_sha256(derived['g'], {}) == state_sha256(initial['g'], {})
            receipt = {'generator_sha256': state_sha256(initial['g'], {}),
                       'parent_file_sha256': hashlib.sha256(init_full.read_bytes()).hexdigest(),
                       'derived_file_sha256': hashlib.sha256(init_nogan.read_bytes()).hexdigest(),
                       'derivation': 'Identical G tensors; remove unused D tensors only'}
            (state / 'nogan_step0_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
            request['shared_init_dir'] = init_nogan.parent.relative_to(root).as_posix()
            del initial, derived
        TrainingRequest.from_dict(request)
        config = state / f'{name}.json'
        config.write_text(json.dumps(request, indent=2), encoding='utf-8')
        subprocess.run([sys.executable, '-u', 'train.py', '--config', str(config)], cwd=root, check=True)
    print('B1_TRAINING_DONE_NEEDS_TEST750_EVALUATION', flush=True)


if __name__ == '__main__':
    main()
