"""Freeze P SWD evaluation in two-image chunks under the four-GiB reserve contract."""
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
assert not overlay.exists()
name = 'src/train/core/p_core.py'
raw = (base / name).read_bytes()
assert hashlib.sha256(raw).hexdigest() == json.loads((base / 'source_manifest.json').read_text())[name]
before = raw.decode().replace('\r\n', '\n')
old = 'swd_micro = (6 if base_dim <= 224 else 3) if vram_total_gb(device) > 13.5 else 2'
assert before.count(old) == 1
after = before.replace(old, 'swd_micro = 2  # Frozen small-batch cohort: SWD uses weighted two-image chunks.')
target = overlay / name
target.parent.mkdir(parents=True)
target.write_text(after, encoding='utf-8')
config_name = 'configs/training/ablation/small_batch_p_4090.json'
config = json.loads((base / config_name).read_text())
config['output_dir'] = 'runs/ablation_small_batch_p_v4_20261208'
config['shared_init_dir'] = config['output_dir'] + '/init_seed42'
target = overlay / config_name
target.parent.mkdir(parents=True)
target.write_text(json.dumps(config, indent=2), encoding='utf-8')
overlay.with_suffix('.patch').write_text(''.join(difflib.unified_diff(
    before.splitlines(True), after.splitlines(True), fromfile=name, tofile=name)), encoding='utf-8')
print(json.dumps({'swd_micro': 2, 'selected_pixel_count': 6,
                  'statistic': 'weighted per-two-image SWD; differs from pooled-six SWD',
                  'repaired_sha256': hashlib.sha256(after.encode()).hexdigest()}, indent=2))
