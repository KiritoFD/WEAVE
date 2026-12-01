import datetime
import json
from pathlib import Path

ROOT = Path('/root/Workspace/WEAVE')
inventory = json.loads(Path('/root/Workspace/disk_audit_20261130/cache_inventory_input.json').read_text())
output = []
for item in inventory:
    relative = 'runs/' + item['path']
    directory = ROOT / relative
    parts = relative.split('/')
    row = {'path': relative, 'exists': directory.is_dir(), 'scores': [], 'metadata': {}}
    if 'raw' in parts:
        raw_index = parts.index('raw')
        arm = parts[raw_index + 1] if len(parts) > raw_index + 1 else ''
        base = ROOT.joinpath(*parts[:raw_index])
        measured = base / 'measured' / arm
        for candidate in sorted(measured.glob('*.json')) if measured.is_dir() else []:
            if candidate.name.startswith('summary') or candidate.name == 'eval.json':
                try:
                    value = json.loads(candidate.read_text())
                    cross = value.get('cross600', value.get('summary', {}).get('cross600', {}))
                    same = value.get('same150', value.get('summary', {}).get('same150', {}))
                    rows = value.get('rows', [])
                    row['scores'].append({'path': str(candidate.relative_to(ROOT)),
                                          'n_total': value.get('n_total', len(rows) if isinstance(rows, list) else None),
                                          'n_cross': value.get('n_cross', cross.get('n')),
                                          'n_same': value.get('n_same', same.get('n')),
                                          'cross600': cross, 'same150': same})
                except (OSError, ValueError, AttributeError) as error:
                    row.setdefault('errors', []).append(str(error))
        metadata = directory / 'meta.json'
        if metadata.exists():
            try:
                value = json.loads(metadata.read_text())
                row['metadata'] = {key: val for key, val in value.items()
                                   if isinstance(val, (str, int, float, bool)) or val is None}
                row['metadata_keys'] = list(value)
            except (OSError, ValueError, AttributeError) as error:
                row.setdefault('errors', []).append(str(error))
    output.append(row)

payload = {'observed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'root': str(ROOT), 'directories': output,
           'method': 'existing directory checks and small evaluation JSON; no hashing or tensors'}
Path('/root/Workspace/disk_audit_20261130/cache_score_audit.json').write_text(json.dumps(payload))
print(json.dumps({'directories': len(output), 'with_scores': sum(bool(row['scores']) for row in output)}))
