"""Read trained-Test750 workers and artifacts without changing either GPU."""
import argparse
import base64
from datetime import datetime, timezone, timedelta
import gzip
import json
from pathlib import Path
import subprocess


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--release', default=r'I:\Latent_Style\WEAVE_ABLATION_EVAL_20261207')
parser.add_argument('--request-group', default='trained_e_b1_seed42')
parser.add_argument('--socket', default='weave_ablation_trained_e_20261207')
parser.add_argument('--session', default='weave-trained-e')
args = parser.parse_args()
now = datetime.now(timezone(timedelta(hours=8)))
root = Path(__file__).resolve().parents[4]
save_dir = root / 'runs/ablation_maintenance/trained'
save_dir.mkdir(parents=True, exist_ok=True)
snapshot = {'checked_at_local': now.isoformat(), 'connection': 'CHECKING',
            'request_group': args.request_group}


def save():
    content = json.dumps(snapshot, ensure_ascii=False, indent=2)
    (save_dir / 'latest.json').write_text(content, encoding='utf-8')
    (save_dir / f'{args.request_group}_latest.json').write_text(content, encoding='utf-8')
    (save_dir / f'{args.request_group}_{now:%Y%m%dT%H%M%S}.json').write_text(content, encoding='utf-8')


code = Path(__file__).with_name('inspect.ps1').read_text(encoding='utf-8')
parameters = ' '.join("-{} '{}'".format(key, value.replace("'", "''")) for key, value in
                      [('Release', args.release), ('RequestGroup', args.request_group),
                       ('Socket', args.socket), ('Session', args.session)])
code = '& {\n' + code + '\n} ' + parameters
payload = base64.b64encode(gzip.compress(code.encode('utf-8'))).decode('ascii')
bootstrap = (f"$bytes=[Convert]::FromBase64String('{payload}');"
             "$gzip=[IO.Compression.GzipStream]::new([IO.MemoryStream]::new($bytes),"
             "[IO.Compression.CompressionMode]::Decompress);"
             "$reader=[IO.StreamReader]::new($gzip,[Text.Encoding]::UTF8);"
             "Invoke-Expression ($reader.ReadToEnd())")
encoded = base64.b64encode(bootstrap.encode('utf-16-le')).decode('ascii')
assert len(encoded) < 7000
try:
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                             '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=2',
                             '-p', '42', 'Administrator@127.0.0.1',
                             'powershell', '-NoProfile', '-EncodedCommand', encoded],
                            capture_output=True, timeout=50)
except subprocess.TimeoutExpired:
    snapshot.update(connection='UNKNOWN', execution='UNKNOWN', error='SSH exceeded 50 seconds')
    save()
    raise
snapshot.update(ssh_exit=result.returncode, stderr=result.stderr.decode('utf-8', errors='replace'))
if result.returncode:
    snapshot.update(connection='UNKNOWN', execution='UNKNOWN')
    save()
    raise SystemExit(result.returncode)
remote = json.loads(result.stdout.decode('utf-8-sig'))
identity = remote['hostname'] == 'USER-20250629DN' and any(
    'GPU-e5246026-3194-ef25-6d57-b0d17d33c780' in row for row in remote['gpu'])
snapshot.update(connection='CONNECTED', identity_matches=identity, remote=remote,
                evaluation_validated=False)
save()
assert identity, '3060 hardware identity mismatch'
print(json.dumps({'checked_at': remote['checked_at'], 'queue': remote['queue'],
                  'workers': remote['workers'], 'gpu': remote['gpu'],
                  'png_count': sum(item['png_count'] for item in remote['checkpoints']),
                  'eval_count': sum(item['eval_count'] for item in remote['checkpoints']),
                  'tmux': remote['tmux']}, ensure_ascii=False, indent=2))
