#!/usr/bin/env python3
"""Preview the cache/raw disposition manifest; execute only approved exact files."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import stat
import sys
from pathlib import Path


DEFAULT_ROOT = Path('/root/Workspace/WEAVE')
CONFIRM_TOKEN = 'DELETE_APPROVED_CACHE_FILES_1130'
ALLOWED_SUFFIXES = {'.pt', '.pth', '.ckpt', '.safetensors', '.npy', '.npz'}
PROTECTED_PARTS = {'r4_recipe_tuning', 'r4_day_20261130', 'holdout', 'calib'}


def parse_args():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='Read-only cache/raw cleanup preview by default.')
    parser.add_argument('--plan', type=Path, default=script_dir.parent / 'data' / 'cache_cleanup_plan.json.gz')
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--audit-candidates', action='store_true',
                        help='read-only stat check all exact files marked candidate_for_later')
    parser.add_argument('--confirm-token')
    parser.add_argument('--log', type=Path, default=script_dir.parent / 'data' / 'cache_cleanup_execution.csv')
    return parser.parse_args()


def safe_file(root: Path, relative: str) -> Path:
    if not relative or Path(relative).is_absolute():
        raise ValueError('manifest path must be relative')
    candidate = (root / relative).resolve(strict=False)
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ValueError(f'path escapes project root: {relative}') from error
    parts = candidate.relative_to(root).parts
    if not parts or parts[0] != 'runs':
        raise ValueError(f'path outside runs/: {relative}')
    if PROTECTED_PARTS.intersection(parts) or 'calib' in str(candidate).split('/'):
        raise ValueError(f'protected path: {relative}')
    if candidate.suffix.lower() not in ALLOWED_SUFFIXES:
        raise ValueError(f'unsupported suffix: {relative}')
    return candidate


def inspect(root: Path, entry: dict) -> dict:
    result = {'path': entry['path'], 'status': 'READY', 'allocated': int(entry['allocated'])}
    try:
        path = safe_file(root, entry['path'])
        current = path.lstat()
    except (OSError, ValueError, KeyError) as error:
        result.update(status='MISSING_OR_INVALID', detail=str(error))
        return result
    checks = {
        'regular': stat.S_ISREG(current.st_mode),
        'not_symlink': not stat.S_ISLNK(current.st_mode),
        'inode': current.st_ino == int(entry['inode']),
        'mtime': abs(current.st_mtime - float(entry['mtime'])) <= 0.01,
        'bytes': current.st_size == int(entry['bytes']),
        'allocated': current.st_blocks * 512 == int(entry['allocated']),
        'nlink': current.st_nlink == int(entry['nlink']),
    }
    failed = [key for key, value in checks.items() if not value]
    if failed:
        result.update(status='CHANGED', detail=', '.join(failed))
    return result


def main() -> int:
    args = parse_args()
    if args.execute:
        raise SystemExit('cache cleanup is disabled after the 2026-11-30 incident; this script is retained as evidence only')
    root = args.root.resolve()
    with gzip.open(args.plan, mode='rt', encoding='utf-8') as handle:
        plan = json.load(handle)
    if plan.get('status') != 'APPROVED_FOR_EXECUTION' and args.execute:
        raise SystemExit('refusing execute: manifest status is not APPROVED_FOR_EXECUTION')
    if args.audit_candidates:
        candidates = [entry for entry in plan['directories']
                      if entry.get('entry_type') == 'file' and entry.get('candidate_for_later')]
        reports = [inspect(root, entry) for entry in candidates]
        bad = [row for row in reports if row['status'] != 'READY']
        print(json.dumps({'mode': 'CANDIDATE_AUDIT_READ_ONLY', 'plan_status': plan.get('status'),
                          'candidate_files': len(candidates), 'ready': len(candidates)-len(bad),
                          'changed_or_missing': len(bad),
                          'candidate_allocated_bytes': sum(row['allocated'] for row in reports),
                          'candidate_allocated_gib': round(sum(row['allocated'] for row in reports)/2**30, 3),
                          'deleted': 0}, ensure_ascii=False, indent=2))
        for row in bad[:100]:
            print(f"{row['status']:18} {row['allocated']:>12} {row['path']} {row.get('detail', '')}")
        return 0 if not bad else 2
    paths = plan.get('execute_file_paths', [])
    if len(paths) != len(set(paths)):
        raise SystemExit('manifest has duplicate exact paths')
    indexed = {entry['path']: entry for entry in plan['directories'] if entry.get('entry_type') == 'file'}
    missing = [path for path in paths if path not in indexed]
    if missing:
        raise SystemExit(f'manifest execute paths lack recorded file stat: {missing[:5]}')
    entries = [indexed[path] for path in paths]
    reports = [inspect(root, entry) for entry in entries]
    bad = [row for row in reports if row['status'] != 'READY']
    expected = sum(row['allocated'] for row in reports)
    print(json.dumps({'mode': 'EXECUTE' if args.execute else 'PREVIEW_ONLY',
                      'plan_status': plan.get('status'), 'root': str(root),
                      'approved_exact_files': len(entries), 'ready': len(entries)-len(bad),
                      'not_ready': len(bad), 'expected_allocated_bytes': expected,
                      'expected_allocated_gib': round(expected/2**30, 3),
                      'delete_now_files': 0, 'note': 'directory_summary rows are never executable'},
                     ensure_ascii=False, indent=2))
    for row in reports:
        print(f"{row['status']:18} {row['allocated']:>12} {row['path']} {row.get('detail','')}")
    if not args.execute:
        return 0 if not bad else 2
    if args.confirm_token != CONFIRM_TOKEN:
        print(f'refusing execute: require --confirm-token {CONFIRM_TOKEN}', file=sys.stderr)
        return 3
    if bad:
        print('refusing execute: all paths must validate before the first unlink', file=sys.stderr)
        return 4

    before = os.statvfs(root).f_bavail * os.statvfs(root).f_frsize
    completed = []
    for entry in entries:
        safe_file(root, entry['path']).unlink()
        completed.append({'action': 'DELETED', **entry})
    after_stat = os.statvfs(root)
    after = after_stat.f_bavail * after_stat.f_frsize
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.writer(handle)
        writer.writerow(['action','path','bytes','allocated','inode','mtime','free_before','free_after'])
        for row in completed:
            writer.writerow(['DELETED', row['path'], row['bytes'], row['allocated'], row['inode'], row['mtime'], before, after])
    print(json.dumps({'deleted': len(completed), 'free_delta_bytes': after-before, 'log': str(args.log)}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
