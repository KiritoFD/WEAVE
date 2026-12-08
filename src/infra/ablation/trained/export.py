"""Export completed E weights from an explicit frozen training contract, using CPU only."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import torch


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--family', choices=('B1', 'B2'), required=True)
    parser.add_argument('--seed', type=int, choices=(42, 43, 44), required=True)
    parser.add_argument('--batch-size', type=int, required=True)
    parser.add_argument('--micro-batch', type=int, required=True)
    args = parser.parse_args()
    release = args.release.resolve()
    sys.path.insert(0, str(release))
    from src.train.config import TrainingRequest
    from src.train.train import request_sha256
    output = (release / args.output_root).resolve()
    assert output.is_relative_to(release)
    manifest_path = release / 'source_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    for name, expected in manifest.items():
        path = release / name
        assert path.resolve().is_relative_to(release)
        assert sha(path) == expected, name
    variants = {'B1': ('full', 'swd_off', 'nogan', 'nogan_swd_off'),
                'B2': ('vgg_only', 'cnx_only', 'lcn_off')}[args.family]
    files = {'training_source_manifest.json': manifest_path}
    for variant in variants:
        arm = f'{args.family}_{variant}_seed{args.seed}'
        config_path, status_path = output / f'{arm}.json', output / arm / 'status.json'
        config = json.loads(config_path.read_text())
        status = json.loads(status_path.read_text())
        assert status['status'] == 'TRAINED' and status['cores']['E']['updates'] == 2800
        assert config['run_name'] == arm and config['cores'] == ['E'] and config['seed'] == args.seed
        request = TrainingRequest.from_dict({**config, 'provenance': status['request']['provenance']})
        assert status['request'] == json.loads(json.dumps(request.to_dict(), default=str)), arm
        assert status['config_sha256'] == request_sha256(request), arm
        assert set(json.loads(request.provenance['source_files'])).issubset(manifest)
        assert config['e']['paired_rng'] and config['e']['updates'] == 2800
        assert config['e']['batch_size'] == args.batch_size
        assert config['e']['micro'] == args.micro_batch
        files[f'{arm}.json'], files[f'{arm}/status.json'] = config_path, status_path
        for weight in ('online', 'fixed_994'):
            name = f'{arm}/e/ecore/{arm}/{weight}.pt'
            path = output / name
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            assert checkpoint['step'] == 2800 and checkpoint['weight_type'] == weight
            assert checkpoint['recipe']['seed'] == args.seed
            assert checkpoint['recipe']['eff_batch'] == args.batch_size
            assert checkpoint['recipe']['micro'] == args.micro_batch
            files[name] = path
            del checkpoint
    receipt = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'cuda_used': False,
               'release': str(release), 'output_root': str(output), 'family': args.family,
               'seed': args.seed, 'batch_size': args.batch_size, 'micro_batch': args.micro_batch,
               'source_files': len(manifest), 'files': {name: sha(path) for name, path in files.items()}}
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    assert not args.archive.exists(), args.archive
    receipt_path = args.archive.with_suffix('.export.json')
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    with tarfile.open(args.archive, 'w:gz') as archive:
        for name, path in files.items():
            archive.add(path, arcname=name)
        archive.add(receipt_path, arcname='training_export_receipt.json')
    print(json.dumps({'archive': str(args.archive), 'bytes': args.archive.stat().st_size,
                      'sha256': sha(args.archive), 'files': len(files)}, indent=2))


if __name__ == '__main__':
    main()
