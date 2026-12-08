"""Prepare the narrow CUDA style-bank repair from a verified, inactive P release."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--base', type=Path, required=True)
parser.add_argument('--overlay', type=Path, required=True)
args = parser.parse_args()
base, overlay = args.base.resolve(), args.overlay.resolve()
assert not overlay.exists(), overlay
manifest = json.loads((base / 'source_manifest.json').read_text())
name = 'src/train/core/p_core.py'
original = (base / name).read_bytes()
assert hashlib.sha256(original).hexdigest() == manifest[name]
before = original.decode('utf-8').replace('\r\n', '\n')
after = before
changes = (
    ('norm417_all = cnx_bank["norm_417_all"]', 'norm417_all = cnx_bank["norm_417_all"].to(device)'),
    ('sub_raw417 = cnx_bank["sub_raw417"]', 'sub_raw417 = cnx_bank["sub_raw417"].to(device)'),
    ('        norm417_all = norm417_all.to(device)\n        sub_raw417 = sub_raw417.to(device)\n', ''),
    ('            if r6_zero_copy:\n                u_sub = sub_raw417[tid, sub_k].float()\n'
     '            else:\n                u_sub = sub_raw417[tid_cpu, sub_k].to(device, non_blocking=True).float()',
     '            u_sub = sub_raw417[tid, sub_k].float()'),
    ('sub_raw417[tid_burn.cpu(), sub_k].to(device).float()',
     'sub_raw417[tid_burn, sub_k.to(device)].float()'),
)
for old, new in changes:
    assert after.count(old) == 1, old
    after = after.replace(old, new)
assert len(after.splitlines()) <= 1500
target = overlay / name
target.parent.mkdir(parents=True)
target.write_text(after, encoding='utf-8')
config_name = 'configs/training/ablation/small_batch_p_4090.json'
config = json.loads((base / config_name).read_text())
assert config['p']['batch_size'] == 64 and config['p']['micro'] == 16
assert config['p']['paired_rng'] and config['p']['updates'] == 3500
config['output_dir'] = 'runs/ablation_small_batch_p_v2_20261208'
config['shared_init_dir'] = config['output_dir'] + '/init_seed42'
target = overlay / config_name
target.parent.mkdir(parents=True)
target.write_text(json.dumps(config, indent=2), encoding='utf-8')
overlay.with_suffix('.patch').write_text(''.join(difflib.unified_diff(
    before.splitlines(True), after.splitlines(True), fromfile=name, tofile=name)), encoding='utf-8')
print(json.dumps({'original_sha256': manifest[name],
                  'repaired_sha256': hashlib.sha256(after.encode()).hexdigest(),
                  'changes': len(changes), 'rng_changed': False}, indent=2))
