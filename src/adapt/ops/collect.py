"""Validate completed adaptation evaluations and build resumable delivery chunks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tarfile

from PIL import Image
import paths

BASE = paths.WEAVE_ROOT.parent
OUT = BASE / 'WEAVE_ADAPT_R5/runs/adapt_r5/ops/delivery_20261209'
ARMS = ('E_l050', 'E_l075', 'E_l090', 'E_l100', 'P_s060', 'P_s085',
        'P_s100', 'P_s125', 'P_s150')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    validation, artifacts = {}, []
    for dataset in ('r5', 'p2a'):
        release = BASE / f'WEAVE_ADAPT_{dataset.upper()}'
        run = release / f'runs/adapt_{dataset}'
        evaluation = run / 'eval750_20261209'
        board = run / 'board_20261209/tasks_750.json'
        tasks = json.loads(board.read_text(encoding='utf-8'))['tasks']
        expected = {f"{t['task_id']}__{t['target_style']}.png" for t in tasks}
        assert len(expected) == len(tasks) == 750
        assert sum(t['is_cross'] for t in tasks) == 600
        summaries, images = {}, []
        for arm in ARMS:
            folder = evaluation / arm
            actual = {p.name for p in folder.glob('*.png')}
            assert actual == expected, (dataset, arm, len(actual))
            result = json.loads((folder / 'eval.json').read_text(encoding='utf-8'))
            rows = result['rows']
            assert len(rows) == len({r['task_id'] for r in rows}) == 750
            assert [r['task_id'] for r in rows] == [t['task_id'] for t in tasks]
            assert sum(r['is_cross'] for r in rows) == 600
            for row, task in zip(rows, tasks):
                assert row['src_stem'] == task['source']
                assert row['tgt_style'] == task['target_style']
                assert len(row['csd_scores_5']) == 5
            for filename in sorted(actual):
                path = folder / filename
                with Image.open(path) as image:
                    assert image.size == (512, 512), path
                    image.verify()
                images.append({'path': f'{arm}/{filename}', 'bytes': path.stat().st_size,
                               'sha256': sha256(path)})
            summaries[arm] = result['summary']
            print(dataset, arm, 'validated 750 PNGs and 750 metric rows', flush=True)
        validation[dataset] = {
            'images': len(images), 'arms': len(ARMS), 'tasks_sha256': sha256(board),
            'summary': summaries,
        }
        compact = OUT / f'{dataset}_metrics.json'
        compact.write_text(json.dumps(validation[dataset], ensure_ascii=False, indent=2),
                           encoding='utf-8')
        image_manifest = OUT / f'{dataset}_images.json'
        image_manifest.write_text(json.dumps(images, indent=2), encoding='utf-8')
        archive = OUT / f'{dataset}_delivery.tar'
        e_name = 'adapt_r5_e' if dataset == 'r5' else 'adapt_p2a_e_restart_20261209'
        with tarfile.open(archive.with_suffix('.tar.part'), 'w') as packed:
            packed.add(evaluation, arcname=f'{dataset}/eval750_20261209')
            packed.add(board, arcname=f'{dataset}/tasks_750.json')
            packed.add(image_manifest, arcname=f'{dataset}/images_manifest.json')
            for core, name, weight in (('p', f'adapt_{dataset}_p', 'fixed_996.pt'),
                                       ('e', e_name, 'fixed_994.pt')):
                model_dir = run / name / core
                model_dir = model_dir / ('ecore/' + name if core == 'e' else name)
                packed.add(model_dir / weight, arcname=f'{dataset}/training/{core}_{weight}')
                packed.add(run / name / 'status.json', arcname=f'{dataset}/training/{core}_status.json')
                packed.add(run / name / 'config', arcname=f'{dataset}/training/{core}_config')
            packed.add(BASE / f'WEAVE/datasets/adapt/{dataset}/curated/test',
                       arcname=f'{dataset}/references')
        archive.with_suffix('.tar.part').replace(archive)
        with archive.open('rb') as handle:
            index = 0
            while data := handle.read(16 * 1024 * 1024):
                part = OUT / f'{dataset}_delivery.part{index:04d}'
                part.write_bytes(data)
                artifacts.append({'name': part.name, 'bytes': len(data),
                                  'sha256': hashlib.sha256(data).hexdigest()})
                index += 1
        validation[dataset]['archive'] = {
            'name': archive.name, 'bytes': archive.stat().st_size, 'sha256': sha256(archive),
            'parts': index,
        }
        print(dataset, 'archive and chunks ready', validation[dataset]['archive'], flush=True)
    (OUT / 'manifest.json').write_text(json.dumps({'artifacts': artifacts, 'datasets': validation},
                                                 ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT / 'COMPLETE').touch()
    print('DELIVERY_READY', flush=True)


if __name__ == '__main__':
    main()
