"""Resume the frozen phase-A runner with generation and scoring in disjoint processes."""
from __future__ import annotations

import argparse
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import uuid


def verify(release: Path, output: Path) -> dict:
    manifest = json.loads((output / 'run_manifest.json').read_text(encoding='utf-8-sig'))
    for name, digest in manifest['code'].items():
        assert hashlib.sha256((release / name).read_bytes()).hexdigest() == digest, name
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--token')
    parser.add_argument('--generator', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(args.release))
    from src.eval.ablation.analysis import check_eval
    from src.eval.runner import run_measure_batch_subprocess

    manifest = verify(args.release, args.output)
    tasks = json.loads((args.release / 'eval_protocol/tasks_750.json').read_text(encoding='utf-8-sig'))['tasks']
    receipt_path = args.state / 'yield.json'
    if args.generator:
        import src.eval.ablation.runner as runner
        generate_arm = runner.generate_arm

        def reuse_scored_arm(pipe, arm, tasks, epsilon, source_cache, image_root,
                            route_indices, k_banks, *, batch_size, metadata):
            raw = Path(image_root) / arm['name']
            measured = args.output / 'measured' / arm['name'] / 'eval.json'
            meta_path = raw / 'meta.json'
            if meta_path.is_file() and measured.is_file():
                meta = json.loads(meta_path.read_text(encoding='utf-8-sig'))
                if meta['complete']:
                    assert meta['ablation_contract_sha256'] == arm['contract_sha256']
                    assert [task_id for batch in meta['batches'] for task_id in batch['ids']] == [task['task_id'] for task in tasks]
                    check_eval(measured, tasks)
                    print(f"REUSE_SCORED_ARM {arm['name']} pixel hashes verified by prior referee", flush=True)
                    return raw
            return generate_arm(pipe, arm, tasks, epsilon, source_cache, image_root,
                                route_indices, k_banks, batch_size=batch_size, metadata=metadata)

        runner.generate_arm = reuse_scored_arm

        def yield_to_referee(items, *, device, write_png, micro_batch):
            for _, measured, _ in items:
                if (Path(measured) / 'eval.json').is_file():
                    check_eval(Path(measured) / 'eval.json', tasks)
            if all((Path(measured) / 'eval.json').is_file() for _, measured, _ in items):
                return run_measure_batch_subprocess(items, device=device, write_png=write_png, micro_batch=micro_batch)
            receipt = {'token': args.token, 'pid': os.getpid(), 'contract_sha256': manifest['contract_sha256'],
                       'items': [[str(raw), str(measured), name] for raw, measured, name in items]}
            receipt_path.write_text(json.dumps(receipt, indent=2), encoding='utf-8')
            print(f'YIELD_TO_REFEREE {args.token}', flush=True)
            raise SystemExit(73)

        runner.run_measure_batch_subprocess = yield_to_referee
        sys.argv = ['runner', '--families', ','.join(manifest['families']), '--bundle-dir', manifest['bundle_dir'],
                    '--out-dir', str(args.output), '--device', manifest['device'], '--seed', str(manifest['seed']),
                    '--batch-size', str(manifest['batch_size']), '--referee-batch', str(manifest['referee_batch']),
                    '--compile-mode', manifest['compile_mode']]
        runner.main()
        return

    args.state.mkdir(parents=True, exist_ok=True)
    with (args.state / 'controller.lock').open('a+b') as lock:
        lock.seek(0)
        lock.write(b'1')
        lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        # Score the already generated prefix before loading the generator again.
        items = []
        for raw in sorted((args.output / 'png').iterdir()):
            meta = json.loads((raw / 'meta.json').read_text(encoding='utf-8-sig'))
            if not meta['complete']:
                continue
            measured = args.output / 'measured' / raw.name
            if (measured / 'eval.json').is_file():
                check_eval(measured / 'eval.json', tasks)
            items.append((str(raw), str(measured), raw.name))
        if items:
            run_measure_batch_subprocess(items, device=manifest['device'], write_png=False, micro_batch=manifest['referee_batch'])
        while True:
            token = uuid.uuid4().hex
            command = [sys.executable, '-u', str(Path(__file__).resolve()), '--release', str(args.release),
                       '--output', str(args.output), '--state', str(args.state), '--generator', '--token', token]
            child = subprocess.Popen(command, cwd=args.release)
            code = child.wait()
            if code == 0:
                print('PHASE A CONTROLLER DONE', flush=True)
                return
            if code != 73:
                raise SystemExit(code)
            receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
            assert receipt['token'] == token and receipt['pid'] == child.pid, 'Stale generator receipt'
            assert receipt['contract_sha256'] == manifest['contract_sha256'], 'Changed contract'
            verify(args.release, args.output)
            print(f'SCORE_AFTER_GENERATOR_EXIT pid={child.pid}', flush=True)
            run_measure_batch_subprocess(receipt['items'], device=manifest['device'], write_png=False,
                                         micro_batch=manifest['referee_batch'])


if __name__ == '__main__':
    main()
