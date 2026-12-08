"""Read one 3060 snapshot through SSH; never launch or alter remote experiments."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone, timedelta
import gzip
import json
from pathlib import Path
import re
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[3]
CST = timezone(timedelta(hours=8))


def save_snapshot(save_dir: Path, now: datetime, snapshot: dict) -> None:
    text = json.dumps(snapshot, ensure_ascii=False, indent=2)
    (save_dir / 'latest.json').write_text(text, encoding='utf-8')
    (save_dir / f"{now:%Y%m%dT%H%M%S}.json").write_text(text, encoding='utf-8')
    with (save_dir / 'checks.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({key: value for key, value in snapshot.items() if key != 'remote'}, ensure_ascii=False) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=42)
    parser.add_argument('--save-dir', type=Path, default=ROOT / 'runs/ablation_maintenance')
    args = parser.parse_args()
    now = datetime.now(CST)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    snapshot = {'checked_at_local': now.isoformat(), 'connection': 'CHECKING'}
    code = Path(__file__).with_name('inspect.ps1').read_text(encoding='utf-8-sig')
    payload = base64.b64encode(gzip.compress(code.encode('utf-8'))).decode('ascii')
    bootstrap = (f"$bytes=[Convert]::FromBase64String('{payload}');"
                 "$stream=[IO.MemoryStream]::new($bytes);"
                 "$gzip=[IO.Compression.GzipStream]::new($stream,[IO.Compression.CompressionMode]::Decompress);"
                 "$reader=[IO.StreamReader]::new($gzip,[Text.Encoding]::UTF8); Invoke-Expression ($reader.ReadToEnd())")
    encoded = base64.b64encode(bootstrap.encode('utf-16-le')).decode('ascii')
    assert len(encoded) < 7000, 'Inspector exceeds the Windows SSH command length budget'
    try:
        result = subprocess.run(
            ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'ConnectionAttempts=1',
             '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=2', '-p', str(args.port),
             'Administrator@127.0.0.1', 'powershell', '-NoProfile', '-EncodedCommand', encoded],
            capture_output=True, timeout=50,
        )
    except subprocess.TimeoutExpired as error:
        snapshot.update(connection='UNKNOWN', execution='UNKNOWN', error='SSH snapshot exceeded 50 seconds',
                        stdout=(error.stdout or b'').decode('utf-8', errors='replace'),
                        stderr=(error.stderr or b'').decode('utf-8', errors='replace'))
        save_snapshot(args.save_dir, now, snapshot)
        raise
    snapshot.update(ssh_exit=result.returncode, stderr=result.stderr.decode('utf-8', errors='replace'),
                    stderr_base64=base64.b64encode(result.stderr).decode('ascii'))
    if result.returncode:
        snapshot.update(connection='UNKNOWN', execution='UNKNOWN', stdout=result.stdout.decode('utf-8', errors='replace'))
    else:
        remote = json.loads(result.stdout.decode('utf-8-sig'))
        expected = json.loads((ROOT / 'runs/ablation_launch_20261207/run_manifest.json').read_text(encoding='utf-8-sig'))
        identity = (remote['contract_sha256'] == expected['contract_sha256']
                    and remote['hostname'] == 'USER-20250629DN'
                    and any('GPU-e5246026-3194-ef25-6d57-b0d17d33c780' in row for row in remote['gpu'])
                    and all(row['matches'] for row in remote['code']))
        snapshot.update(connection='CONNECTED', identity_matches=identity, remote=remote)
        arms = remote['arms']
        complete = sum(arm['complete'] for arm in arms)
        summary_count = len(remote['family_summaries'])
        snapshot.update(generated_images=sum(arm['written'] for arm in arms),
                        generated_arms=complete, total_arms=177, total_images=132750,
                        eval_files_present=len(remote['eval_files']), family_summaries_present=summary_count,
                        evaluation_validated=False)
        execution = 'STOPPED_NEEDS_INSPECTION'
        if remote['workers']:
            execution = 'RUNNING'
        elif complete == 177 and summary_count == 6 and len(remote['eval_files']) == 177 and (
                remote['queue_status'].startswith('DONE')
                or 'PHASE A CONTROLLER DONE' in remote['log_tail']):
            execution = 'QUEUE_DONE_NEEDS_ACCEPTANCE'
        elif remote['tmux_exit'] == 0:
            execution = 'TMUX_ALIVE_NEEDS_INSPECTION'
        snapshot['execution'] = execution if identity else 'IDENTITY_MISMATCH'
        scoring_seconds = [float(match[1]) for line in remote['log_tail']
                           if (match := re.search(r'measure \[.*\] 750 ([\d.]+)s', line))]
        if scoring_seconds:
            snapshot['recent_scoring_seconds_per_arm'] = statistics.median(scoring_seconds)
        snapshot['eta_note'] = 'Use new-image generation, scoring and reload timings; resumed-arm log elapsed may be PNG hash validation only.'
    save_snapshot(args.save_dir, now, snapshot)
    print(json.dumps({key: value for key, value in snapshot.items() if key not in {'remote', 'stdout', 'stderr', 'stderr_base64'}}, ensure_ascii=False, indent=2))
    if result.returncode:
        raise SystemExit(result.returncode)
    if not snapshot['identity_matches']:
        raise SystemExit('Remote identity or active source differs from the frozen contract')


if __name__ == '__main__':
    main()
