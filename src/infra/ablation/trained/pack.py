"""Recover completed trained-evaluation JSON evidence without loading CUDA."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tarfile


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--release', type=Path, required=True)
parser.add_argument('--request-group', required=True)
parser.add_argument('--archive', type=Path, required=True)
args = parser.parse_args()
release = args.release.resolve()
aggregate = release / 'requests' / f'{args.request_group}.json'
request = json.loads(aggregate.read_text(encoding='utf-8-sig'))
queue = (release / 'logs/queue.status').read_text(encoding='utf-8-sig')
assert queue.startswith('TRAINED_E_TEST750_DONE'), queue
source = json.loads((release / 'source_manifest.json').read_text(encoding='utf-8-sig'))
for name, expected in source.items():
    assert hashlib.sha256((release / name).read_bytes()).hexdigest() == expected, name
files = {'release/requests.json': aggregate,
         'release/source_manifest.json': release / 'source_manifest.json',
         'release/installation_receipt.json': release / 'installation_receipt.json',
         'release/queue.status': release / 'logs/queue.status',
         'release/tasks_750.json': release / 'eval_protocol/tasks_750.json'}
for checkpoint in request['checkpoints']:
    name = checkpoint['name']
    singleton = release / 'requests' / args.request_group / f'{name}.json'
    raw = json.loads(singleton.read_text(encoding='utf-8-sig'))
    expected = {**request, 'checkpoints': [checkpoint], 'output_dir': raw['output_dir']}
    assert raw == expected, name
    output = (release / raw['output_dir']).resolve()
    summary = json.loads((output / 'trained_summary.json').read_text(encoding='utf-8-sig'))
    assert summary['status'] == 'measured' and set(summary['checkpoints']) == {name}, name
    files[f'release/requests/{name}.json'] = singleton
    training = release / checkpoint['training_request']
    assert training.resolve().is_relative_to(release)
    files[f'release/training/{name}.json'] = training
    for path in output.rglob('*.json'):
        files[f'outputs/{name}/{path.relative_to(output).as_posix()}'] = path
receipt = {'request_group': args.request_group, 'queue': queue,
           'checked_at': datetime.now(timezone.utc).isoformat(),
           'cuda_used': False, 'png_pixels_reread': False,
           'source_files_verified': len(source), 'checkpoints': len(request['checkpoints']),
           'files': {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()},
           'pixel_verification': 'Completed frozen scorer validated each PNG pixel hash before accepting scores.'}
args.archive.parent.mkdir(parents=True, exist_ok=True)
receipt_path = args.archive.with_suffix('.export.json')
receipt_path.write_text(json.dumps(receipt, indent=2), encoding='utf-8')
with tarfile.open(args.archive, 'w:gz') as archive:
    for name, path in files.items():
        archive.add(path, arcname=name)
    archive.add(receipt_path, arcname='export_receipt.json')
print(json.dumps({'archive': str(args.archive), 'bytes': args.archive.stat().st_size,
                  'files': len(files), 'checkpoints': receipt['checkpoints']}), flush=True)
