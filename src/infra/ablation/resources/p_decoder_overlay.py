"""Checkpoint only differentiable S10 decoding, retaining the six-image SWD statistic."""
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
name = 'src/train/core/support/pcore_helpers.py'
raw = (base / name).read_bytes()
assert hashlib.sha256(raw).hexdigest() == json.loads((base / 'source_manifest.json').read_text())[name]
before = raw.decode().replace('\r\n', '\n')
old = 'decode_s10(self.pixel.decoder, z1_hat, dtype=torch.bfloat16, batch=B, enable_grad=True, output_cpu=False)'
assert before.count(old) == 1 and before.count('import torch\n') == 1
after = before.replace('import torch\n', 'import torch\nfrom torch.utils.checkpoint import checkpoint\n')
after = after.replace(old, 'checkpoint(decode_s10, self.pixel.decoder, z1_hat, dtype=torch.bfloat16, batch=B, enable_grad=True, output_cpu=False, use_reentrant=False)')
target = overlay / name
target.parent.mkdir(parents=True)
target.write_text(after, encoding='utf-8')
config_name = 'configs/training/ablation/small_batch_p_4090.json'
config = json.loads((base / config_name).read_text())
config['output_dir'] = 'runs/ablation_small_batch_p_v3_20261208'
config['shared_init_dir'] = config['output_dir'] + '/init_seed42'
target = overlay / config_name
target.parent.mkdir(parents=True)
target.write_text(json.dumps(config, indent=2), encoding='utf-8')
overlay.with_suffix('.patch').write_text(''.join(difflib.unified_diff(
    before.splitlines(True), after.splitlines(True), fromfile=name, tofile=name)), encoding='utf-8')
print(json.dumps({'original_sha256': hashlib.sha256(raw).hexdigest(),
                  'repaired_sha256': hashlib.sha256(after.encode()).hexdigest(),
                  'effective_batch': config['p']['batch_size'], 'micro': config['p']['micro'],
                  'swd_statistic_unchanged': True}, indent=2))
