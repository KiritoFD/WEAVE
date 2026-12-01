"""Read-only WEAVE asset catalogue. Metadata only; no hashing or CUDA."""
import collections
import datetime
import json
import os
import re
import stat
from pathlib import Path

ROOT = Path('/root/Workspace/WEAVE')
OUT = Path('/root/Workspace/disk_audit_20261130')
OUT.mkdir(exist_ok=True)
RUNS = ROOT / 'runs'
skip_parts = {'__pycache__', '.git', 'node_modules'}
files = []
records = {}
errors = []
for directory, dirs, names in os.walk(RUNS, followlinks=False):
    dirs[:] = [d for d in dirs if d not in skip_parts and not (Path(directory) / d).is_symlink()]
    for name in names:
        p = Path(directory) / name
        if p.is_symlink():
            continue
        try:
            s = p.stat()
        except OSError as e:
            errors.append([str(p), str(e)])
            continue
        rel = p.relative_to(ROOT).as_posix()
        f = {'path': rel, 'bytes': s.st_size, 'allocated': s.st_blocks * 512,
             'mtime': s.st_mtime, 'nlink': s.st_nlink, 'inode': s.st_ino}
        if p.suffix.lower() in {'.pt', '.pth', '.ckpt', '.safetensors', '.npz', '.npy'}:
            files.append(f)
        if p.suffix.lower() == '.json' and s.st_size < 2 * 1024**2 and not name.startswith('disk_'):
            try:
                raw = json.loads(p.read_text())
                if re.search(r'runs/v(22|28|29|33|35)_|runs/v27_mainline', rel):
                    records[rel] = raw
            except Exception as e:
                errors.append([rel, type(e).__name__])

import torch
torch.set_num_threads(1)

def schema(x, depth=0):
    if isinstance(x, torch.Tensor):
        return {'shape': list(x.shape), 'dtype': str(x.dtype)}
    if isinstance(x, dict):
        if depth >= 3:
            return {'keys': list(map(str, x.keys()))[:40], 'count': len(x)}
        return {str(k): schema(v, depth + 1) for k, v in list(x.items())[:65]}
    if isinstance(x, (list, tuple)):
        return {'len': len(x), 'sample': [schema(v, depth + 1) for v in x[:2]]}
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x if not isinstance(x, str) else x[:1200]
    return type(x).__name__

def brief(x, depth=0):
    if depth >= 4:
        if isinstance(x, (dict, list)):
            return {'type': type(x).__name__, 'len': len(x)}
        return x if isinstance(x, (str, int, float, bool)) or x is None else type(x).__name__
    if isinstance(x, dict):
        return {str(k): brief(v, depth + 1) for k, v in list(x.items())[:100]}
    if isinstance(x, list):
        return {'len': len(x), 'sample': [brief(v, depth + 1) for v in x[:2]]}
    if isinstance(x, str):
        return x[:500]
    return x if isinstance(x, (int, float, bool)) or x is None else type(x).__name__

schemas = {}
for f in files:
    p = ROOT / f['path']
    parts = set(p.parts)
    is_cache = bool(parts & {'cache', 'pools', 'cached_latents', 'cached_p8_latents'})
    is_cache |= p.name in {'pairs.pt', 'foundation.pt'}
    if not is_cache or p.suffix != '.pt' or 'ref_feats' in parts:
        continue
    try:
        data = torch.load(p, map_location='cpu', weights_only=False, mmap=True)
        schemas[f['path']] = schema(data)
        del data
    except Exception as e:
        schemas[f['path']] = {'error': str(e)[:350]}

# A representative file suffices for each homogeneous raw/features/latent family.
for key in ['v35_final/raw', 'sparse16_cleave_16h/raw', 'sparse16_cleave_16h/latents',
            'v27_mainline/raw', 'v35_final/calib', 'v35_final/holdout',
            'v34_frontier/holdout', 'v29_biglittle/measured']:
    choices = [f for f in files if f['path'].startswith('runs/' + key + '/')]
    if not choices:
        continue
    f = choices[0]
    try:
        data = torch.load(ROOT / f['path'], map_location='cpu', weights_only=False, mmap=True)
        schemas[f['path']] = schema(data)
        del data
    except Exception as e:
        schemas[f['path']] = {'error': str(e)[:350]}

payload = {'created': datetime.datetime.now().astimezone().isoformat(),
           'root': str(ROOT), 'binary_files': files,
           'json_records': {k: brief(v) for k, v in records.items()},
           'cache_schemas': schemas, 'errors': errors,
           'method': 'os.stat + small JSON + CPU mmap tensor schema; no hashes; no CUDA'}
target = OUT / 'weave_evidence.json'
target.write_text(json.dumps(payload, ensure_ascii=False))
print(json.dumps({'files': len(files), 'records': len(records), 'schemas': len(schemas),
                  'errors': len(errors), 'output': str(target)}))
