"""Build an external P controller that normalizes recorded request JSON."""
import argparse
import hashlib
import json
from pathlib import Path


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--release', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
release = args.release.resolve()
name = 'src/infra/ablation/paired_p_queue.py'
source = release / name
raw = source.read_bytes()
assert hashlib.sha256(raw).hexdigest() == json.loads((release / 'source_manifest.json').read_text())[name]
before = raw.decode('utf-8')
old = 'expected, actual = request.to_dict(), dict(status["request"])'
root = 'root = Path(__file__).resolve().parents[3]'
assert before.count(old) == before.count(root) == 1
after = before.replace(old, 'expected, actual = request.to_dict(), TrainingRequest.from_dict(status["request"]).to_dict()')
after = after.replace(root, f'root = Path({str(release)!r})')
assert not args.output.exists()
args.output.write_text(after, encoding='utf-8')
print(json.dumps({'frozen_source_sha256': hashlib.sha256(raw).hexdigest(),
                  'external_controller_sha256': hashlib.sha256(after.encode()).hexdigest(),
                  'changed_training_code': False}, indent=2))
