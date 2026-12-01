#!/usr/bin/env python3
"""Stat exact cache candidates and check for open file descriptors; never deletes or hashes."""

import csv
from datetime import datetime, timezone
import json
import argparse
import os
from collections import Counter
from pathlib import Path
import stat


ROOT = Path('/root/Workspace/WEAVE')
LEDGER = Path(__file__).resolve().parents[1] / 'data' / 'cache_disposition.csv.gz'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--ledger', type=Path, default=Path('docs/1130clean/data/cache_disposition.csv'))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    candidates = []
    import gzip
    opener = gzip.open if args.ledger.suffix == '.gz' else open
    with opener(args.ledger, mode='rt', encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            if row.get('entry_type') == 'file' and row.get('candidate_for_later', '').lower() == 'true':
                candidates.append(row)

    problems = []
    ready = []
    allocated_by_root = Counter()
    targets = set()
    for row in candidates:
        relative = row['path']
        path = root / relative
        try:
            resolved = path.resolve(strict=True)
            info = path.lstat()
            if (not resolved.is_relative_to(root) or resolved != path or not stat.S_ISREG(info.st_mode)
                    or info.st_nlink != 1 or info.st_dev != root.stat().st_dev):
                raise ValueError('not a canonical single-link regular WEAVE file')
            if os.path.normpath(relative) != row['path']:
                raise ValueError('path resolves through an alias or symlink')
            observed = (info.st_ino, info.st_mtime_ns, info.st_size, info.st_blocks * 512, info.st_nlink)
            expected = (int(row['inode']), int(float(row['mtime']) * 1_000_000_000),
                        int(row['bytes']), int(row['allocated']), int(row['nlink']))
            # CSV mtime was serialized as float seconds; tolerate at most 1 ms of text conversion.
            if observed[:1] != expected[:1] or abs(info.st_mtime - float(row['mtime'])) > 0.001 or observed[2:] != expected[2:]:
                raise ValueError('file stat changed since inventory')
            targets.add(str(path))
            ready.append(dict(path=relative, allocated_bytes=observed[3], category=row['category']))
            components = Path(relative).parts
            group = '/'.join(components[:4])
            allocated_by_root[group] += observed[3]
        except (OSError, ValueError, KeyError) as error:
            problems.append(dict(path=relative, issue=str(error)))

    open_fds = []
    for process in Path('/proc').glob('[0-9]*'):
        try:
            descriptors = (process / 'fd').iterdir()
            for descriptor in descriptors:
                try:
                    target = str(descriptor.resolve(strict=True))
                except OSError:
                    continue
                if target in targets:
                    open_fds.append(dict(pid=process.name, path=target))
        except OSError:
            continue

    output = dict(
        observed_utc=datetime.now(timezone.utc).isoformat(),
        status='READ_ONLY_CANDIDATE_AUDIT', hash_used=False, deleted=0,
        candidate_files=len(candidates), ready_files=len(ready),
        ready_allocated_bytes=sum(row['allocated_bytes'] for row in ready),
        allocated_by_root=dict(sorted(allocated_by_root.items())),
        changed_or_missing=problems, open_descriptors=open_fds,
        candidates=ready,
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0 if not problems and not open_fds else 2


if __name__ == '__main__':
    raise SystemExit(main())
