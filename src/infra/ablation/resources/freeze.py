"""Stage a new training release from verified frozen sources and explicit overlays."""
import argparse
import hashlib
import json
from pathlib import Path


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--base', type=Path, required=True)
parser.add_argument('--release', type=Path, required=True)
parser.add_argument('--overlay', type=Path, required=True)
args = parser.parse_args()
base, release, overlay = args.base.resolve(), args.release.resolve(), args.overlay.resolve()
assert release.parent == base.parent and release != base and not release.exists()
original = json.loads((base / 'source_manifest.json').read_text(encoding='utf-8'))
release.mkdir()
manifest = {}
for name, expected in original.items():
    source, target = base / name, release / name
    assert target.resolve().is_relative_to(release), name
    content = source.read_bytes()
    assert hashlib.sha256(content).hexdigest() == expected, name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    manifest[name] = expected
changes = {}
for source in overlay.rglob('*'):
    if not source.is_file():
        continue
    name = source.relative_to(overlay).as_posix()
    content = source.read_bytes()
    target = release / name
    assert target.resolve().is_relative_to(release), name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    manifest[name] = hashlib.sha256(content).hexdigest()
    changes[name] = manifest[name]
for name in ('weights_local', 'deliver', 'datasets', 'data'):
    (release / name).symlink_to((base / name).resolve(), target_is_directory=True)
(release / 'runs').mkdir(exist_ok=True)
for name in ('v19', 'v32_nodino', 'v28_unified', 'v18'):
    (release / 'runs' / name).symlink_to((base / 'runs' / name).resolve(), target_is_directory=True)
for name, expected in manifest.items():
    assert hashlib.sha256((release / name).read_bytes()).hexdigest() == expected, name
(release / 'source_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
receipt = {'base': str(base), 'release': str(release), 'files': len(manifest),
           'base_manifest_sha256': hashlib.sha256((base / 'source_manifest.json').read_bytes()).hexdigest(),
           'overlays': changes}
(release / 'installation_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
print(json.dumps(receipt, indent=2), flush=True)
