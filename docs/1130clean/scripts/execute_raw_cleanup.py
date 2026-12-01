#!/usr/bin/env python3
"""Delete only the separately audited old raw batch files. Requires exact plan validation."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import stat
import sys


ROOT = Path('/root/Workspace/WEAVE')
CONFIRM = 'DELETE_AUDITED_OLD_RAW_20261130'


def fail(message):
    raise SystemExit(message)


def live_file(root, entry):
    p = root / entry[0]
    if p.resolve(strict=True) != p or not p.is_relative_to(root):
        fail(f'non-canonical path: {entry[0]}')
    if 'raw' not in p.parts or not p.name.startswith('batch_') or p.suffix != '.pt':
        fail(f'outside approved raw batch scope: {entry[0]}')
    s = p.lstat()
    current = [entry[0], s.st_ino, s.st_mtime_ns, s.st_size, s.st_blocks * 512]
    if (not stat.S_ISREG(s.st_mode) or s.st_nlink != 1 or current != entry
            or s.st_dev != root.stat().st_dev):
        fail(f'file changed since audit: {entry[0]}')
    return p


def read_json(path):
    with path.open(encoding='utf-8-sig') as f:
        return json.load(f)


def open_candidates(root, paths):
    wanted = {str(root / p) for p in paths}
    matches = []
    for proc in Path('/proc').glob('[0-9]*'):
        fd_dir = proc / 'fd'
        try:
            fds = list(fd_dir.iterdir())
        except OSError:
            continue
        for fd in fds:
            try:
                target = str(fd.resolve(strict=True))
            except OSError:
                continue
            if target in wanted:
                matches.append((proc.name, str(fd), target))
    return matches


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('audit', type=Path)
    ap.add_argument('plan', type=Path)
    ap.add_argument('record', type=Path)
    ap.add_argument('--root', type=Path, default=ROOT)
    ap.add_argument('--write-plan', action='store_true')
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--verify-after', action='store_true',
                    help='verify an already completed deletion from its recorded manifest; never unlink')
    ap.add_argument('--confirm-token')
    args = ap.parse_args()
    if args.write_plan or args.execute or args.verify_after:
        fail('raw cleanup is disabled after the 2026-11-30 incident; this script is retained as evidence only')
    audit = read_json(args.audit)
    if audit.get('status') != 'AUDITED_ONLY_NOT_EXECUTED' or audit.get('hash_used'):
        fail('source audit status or hash policy is invalid')
    root = args.root if args.write_plan else args.root.resolve(strict=True)

    if args.write_plan:
        plans = []
        for arm in audit['raw_arms']:
            prefix = arm['arm'] + '/'
            if not arm['files'] or any(not e[0].startswith(prefix) for e in arm['files']):
                fail(f'empty or escaping file list: {arm["arm"]}')
            plans.append({k: arm[k] for k in ('arm', 'score', 'cross600', 'retained_batches', 'files')})
        out = dict(
            status='PROPOSED_NOT_EXECUTED',
            generated_utc=datetime.now(timezone.utc).isoformat(), root=str(root).replace('\\', '/'),
            source_audit=str(args.audit), hash_used=False,
            policy='Only listed batch_*.pt files in the 132 explicit old raw arms; retain 25 representative tasks per arm. Keep meta, measured, checkpoints, caches, all other arms.',
            arms=plans,
            files=[entry for arm in plans for entry in arm['files']],
        )
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        temp = args.plan.with_name(args.plan.name + '.tmp')
        temp.write_text(json.dumps(out, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')
        temp.replace(args.plan)
        print(json.dumps({'plan': str(args.plan), 'arms': len(plans), 'files': len(out['files']),
                          'allocated_bytes': sum(e[4] for e in out['files']),
                          'allocated_gib': round(sum(e[4] for e in out['files']) / 2**30, 3),
                          'deleted': 0}, indent=2))
        return 0

    plan = read_json(args.plan)
    if plan.get('status') not in {'PROPOSED_NOT_EXECUTED', 'EXECUTED_UNINTENDED_DURING_PREVIEW'} or plan.get('hash_used'):
        fail('plan status or hash policy is invalid')
    if plan.get('root') != str(root) or len(plan['arms']) != 132:
        fail('unexpected project root or arm count')
    entries = plan['files']
    paths = [e[0] for e in entries]
    if len(paths) != len(set(paths)) or len(entries) != 3322:
        fail('unexpected duplicate or file count')
    delete_paths = set(paths)
    if args.verify_after:
        if args.execute or not args.record.is_file():
            fail('--verify-after requires an existing execution record and forbids --execute')
        recorded = read_json(args.record)
        if recorded.get('status') != 'EXECUTED_AND_VERIFIED' or set(recorded.get('path_manifest', [])) != delete_paths:
            fail('execution record does not match the exact plan')
        tasks = read_json(root / 'eval_protocol/tasks_750.json')['tasks']
        task_ids = {t['task_id'] for t in tasks}
        styles = {t['source_style'] for t in tasks}
        for path in paths:
            if (root / path).exists():
                fail(f'planned file remains: {path}')
        for arm in plan['arms']:
            raw = root / arm['arm']
            meta = read_json(raw / 'meta.json')
            score = read_json(root / arm['score'])
            rows = score.get('rows', [])
            names = {p.name for p in raw.iterdir() if p.name.startswith('batch_')}
            manifest = {b['file']: b['ids'] for b in meta['batches']}
            if (meta.get('n_tasks') != 750 or len(rows) != 750
                    or {row['task_id'] for row in rows} != task_ids
                    or [score[k] for k in ('n_total', 'n_cross', 'n_same')] != [750, 600, 150]
                    or names != set(arm['retained_batches']) or set(manifest) != names | {Path(p).name for p in paths if p.startswith(arm['arm'] + '/')}
                    or set().union(*(set(v) for v in manifest.values())) != task_ids):
                fail(f'post-delete raw/score integrity failed: {arm["arm"]}')
            retained_ids = set().union(*(set(manifest[n]) for n in names))
            if {next(t['source_style'] for t in tasks if t['task_id'] == i) for i in retained_ids} != styles:
                fail(f'post-delete representative styles incomplete: {arm["arm"]}')
        recorded['post_delete_verified_utc'] = datetime.now(timezone.utc).isoformat()
        recorded['post_delete_verified_arms'] = len(plan['arms'])
        recorded['post_delete_verified_score_rows'] = 750 * len(plan['arms'])
        recorded['post_delete_verified_retained_batches'] = sum(
            len(arm['retained_batches']) for arm in plan['arms'])
        recorded['post_delete_verified_missing_candidate_files'] = len(paths)
        args.record.write_text(json.dumps(recorded, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({k: recorded[k] for k in (
            'status', 'executed_utc', 'arms', 'files', 'allocated_bytes',
            'expected_free_delta_bytes', 'free_before_bytes', 'free_after_bytes',
            'post_delete_verified_utc', 'post_delete_verified_arms',
            'post_delete_verified_score_rows', 'post_delete_verified_retained_batches',
            'post_delete_verified_missing_candidate_files', 'deleted',
        )}, indent=2))
        return 0
    if args.execute:
        if args.confirm_token != CONFIRM:
            fail(f'require --confirm-token {CONFIRM}')
        if open_candidates(root, paths):
            fail(f'candidate raw is open by a running process: {open_candidates(root, paths)[:12]}')

    # Revalidate every input before the first unlink, and verify whole-arm
    # task coverage, stored measurements, and one retained example from each style.
    tasks = read_json(root / 'eval_protocol/tasks_750.json')['tasks']
    task_ids = {t['task_id'] for t in tasks}
    styles = {t['source_style'] for t in tasks}
    checked = []
    for arm in plan['arms']:
        raw = root / arm['arm']
        meta = read_json(raw / 'meta.json')
        score = read_json(root / arm['score'])
        names = {p.name for p in raw.iterdir() if p.name.startswith('batch_')}
        retained = set(arm['retained_batches'])
        arm_entries = [e for e in arm['files']]
        arm_paths = {e[0] for e in arm_entries}
        if (meta.get('n_tasks') != 750 or len(score.get('rows', [])) != 750
                or {row['task_id'] for row in score['rows']} != task_ids
                or [score[k] for k in ('n_total', 'n_cross', 'n_same')] != [750, 600, 150]
                or not retained or not retained < names
                or arm_paths != {p for p in delete_paths if p.startswith(arm['arm'] + '/')}
                or any(not (raw / n).is_file() for n in retained)):
            fail(f'arm metadata, measurements, or retention plan changed: {arm["arm"]}')
        manifest = {b['file']: b['ids'] for b in meta['batches']}
        if set(manifest) != names or set().union(*(set(v) for v in manifest.values())) != task_ids:
            fail(f'raw manifest is no longer a complete test750: {arm["arm"]}')
        retained_ids = set().union(*(set(manifest[n]) for n in retained))
        if {next(t['source_style'] for t in tasks if t['task_id'] == i) for i in retained_ids} != styles:
            fail(f'representative outputs do not cover every source style: {arm["arm"]}')
        for entry in arm_entries:
            checked.append(live_file(root, entry))
    if len(checked) != len(entries):
        fail('file validation count differs')
    if args.execute and open_candidates(root, paths):
        fail('a process opened candidate raw after initial validation')

    def available():
        return os.statvfs(root).f_bavail * os.statvfs(root).f_frsize

    before = available()
    if not args.execute:
        print(json.dumps({
            'status': 'PREVIEW_ONLY_NO_FILES_DELETED', 'arms': len(plan['arms']),
            'files_validated': len(checked), 'allocated_bytes': sum(e[4] for e in entries),
            'free_before_bytes': before, 'deleted': 0,
        }, indent=2))
        return 0
    result = dict(
        status='DELETION_IN_PROGRESS',
        started_utc=datetime.now(timezone.utc).isoformat(), arms=len(plan['arms']),
        files=len(checked), allocated_bytes=sum(e[4] for e in entries),
        bytes=sum(e[3] for e in entries), free_before_bytes=before,
        deleted=0, hash_used=False, path_manifest=paths,
    )
    if args.execute:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        args.record.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for index, path in enumerate(checked, start=1):
        if not args.execute:
            fail('internal guard: unlink reached without --execute')
        path.unlink()
        if args.execute and index % 100 == 0:
            result['deleted'] = index
            result['last_progress_utc'] = datetime.now(timezone.utc).isoformat()
            result['remaining_files'] = len(checked) - result['deleted']
            args.record.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    after = available()
    remaining = [p for p in paths if (root / p).exists()]
    if remaining:
        fail(f'{len(remaining)} candidate files remain after unlink; first={remaining[:5]}')
    for arm in plan['arms']:
        raw = root / arm['arm']
        if (not (root / arm['score']).is_file() or not (raw / 'meta.json').is_file()
                or any(not (raw / name).is_file() for name in arm['retained_batches'])):
            fail(f'post-delete retention verification failed: {arm["arm"]}')
    result = dict(
        status='EXECUTED_AND_VERIFIED', executed_utc=datetime.now(timezone.utc).isoformat(),
        arms=len(plan['arms']), files=len(checked),
        allocated_bytes=sum(e[4] for e in entries), expected_free_delta_bytes=after-before,
        bytes=sum(e[3] for e in entries), free_before_bytes=before, free_after_bytes=after,
        retained_example_batches_per_arm='one per source style', score_rows_per_arm=750,
        deleted=0 if not args.execute else len(checked), hash_used=False,
        path_manifest=[e[0] for e in entries],
    )
    args.record.parent.mkdir(parents=True, exist_ok=True)
    args.record.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'path_manifest'}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
