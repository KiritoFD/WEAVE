"""Restore explicitly named R3 hot assets to the existing I-drive workspace."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

ROOT = Path(__file__).resolve().parents[2]
# Keep the reviewed WSL cold/hot drives as defaults; other machines must
# explicitly configure both roots rather than silently moving assets.
COLD = Path(os.environ.get('WEAVE_COLD_ROOT') or Path('/', 'mnt', 'f', 'WEAVE'))
HOT_ROOT = Path(os.environ.get('WEAVE_3060_HOT_ROOT') or
                Path('/', 'mnt', 'i', 'Latent_Style', 'WEAVE'))
REPORT = ROOT / 'runs/paper_evidence_r3/storage_manifest_3060.json'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def verified_copy(source, target, records):
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = digest(source)
    if target.exists() and not target.is_symlink():
        if digest(target) != expected:
            raise ValueError(f'Existing different asset; preserve both and investigate: {target}')
    else:
        temp = target.with_name(target.name + '.hotcopy')
        shutil.copy2(source, temp)
        if temp.stat().st_size != source.stat().st_size or digest(temp) != expected:
            raise ValueError(f'Copy verification failed: {source}')
        if target.is_symlink():
            target.unlink()
        temp.replace(target)
    records.append({'path': str(target.relative_to(ROOT)), 'source': str(source),
                    'bytes': source.stat().st_size, 'sha256': expected, 'tier': 'hot_I'})
    print('HOT', target.relative_to(ROOT), source.stat().st_size, flush=True)


def restore_directory(relative, records, hot_names=None, *, cold_root=None):
    target = ROOT / relative
    source = (COLD if cold_root is None else Path(cold_root)) / relative
    if not source.is_dir():
        raise FileNotFoundError(source)
    if target.is_symlink():
        if target.resolve() != source.resolve():
            raise ValueError(f'Unexpected link target: {target}')
        staging = target.with_name(target.name + '.hotcopy')
        staging.mkdir(exist_ok=True)
        for item in source.iterdir():
            destination = staging / item.name
            if item.is_file() and (hot_names is None or item.name in hot_names):
                verified_copy(item, destination, records)
            elif not destination.exists():
                destination.symlink_to(item, target_is_directory=item.is_dir())
        target.unlink()
        staging.replace(target)
    else:
        target.mkdir(parents=True, exist_ok=True)
        for item in source.iterdir():
            if item.is_file() and (hot_names is None or item.name in hot_names):
                verified_copy(item, target / item.name, records)
    # Record final paths, rather than the transient staging directory.
    for row in records:
        row['path'] = row['path'].replace(relative + '.hotcopy/', relative + '/')


def run(*, cold_root=None, hot_root=None):
    cold_root = COLD if cold_root is None else Path(cold_root)
    hot_root = HOT_ROOT if hot_root is None else Path(hot_root)
    if ROOT.resolve() != hot_root.expanduser().resolve():
        raise RuntimeError(f'This operation is limited to the configured 3060 hot repository '
                           f'{hot_root}; current repository: {ROOT}')
    records = []
    restore_directory('runs/deploy_bundle_v35', records, cold_root=cold_root)
    engines = {f'{module}_b{batch}_fp16.plan'
               for module in ('a0', 's10', 'ecore', 'pcore') for batch in (1, 4)}
    restore_directory('runs/v35_3060_opt/trt_engines', records, engines, cold_root=cold_root)
    explicit = [
        'runs/v34_frontier/stage_c/C2_44m_q32/C2_44m_q32_final.pt',
        'runs/v32_nodino/cache/k8_cnx417_bank.pt',
        'runs/v34_frontier/cache/v34_analytic_priors.pt',
        'runs/v35_final/p8_final_report.json',
        'docs/archive/historical/v35/data/p8_final_report.json',
        'docs/baseline/StyleGallery/execution.jsonl',
        'docs/baseline/StyleGallery/sg750_manifest.csv',
        'docs/baseline/StyleGallery/eval_stylegallery.json',
    ]
    for relative in explicit:
        source, target = cold_root / relative, ROOT / relative
        if source.is_file():
            verified_copy(source, target, records)
        elif target.is_file():
            records.append({'path': relative, 'tier': 'hot_I_existing',
                            'bytes': target.stat().st_size, 'sha256': digest(target)})
        else:
            records.append({'path': relative, 'status': 'check_local_or_4090_not_yet_resolved'})
    images = ROOT / 'docs/baseline/StyleGallery/images'
    existing = ROOT.parent / 'StyleGallery_src/StyleGallery-main/sg750_run'
    if not images.exists() and existing.is_dir():
        images.parent.mkdir(parents=True, exist_ok=True)
        images.symlink_to(existing, target_is_directory=True)
    records.append({'path': str(images.relative_to(ROOT)), 'target': str(images.resolve()),
                    'tier': 'hot_I_existing_link'})
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'policy': f'Active code, checkpoints, engines, caches and current outputs on {ROOT}; '
                  f'{cold_root} retains cold originals and old exports. No checkpoint deleted.',
        'assets': records}, indent=2), encoding='utf-8')
    print('MANIFEST', REPORT, flush=True)


def install_b3_reuse():
    """Restore archived scores only after matching all frozen input assets."""
    import tarfile
    work = ROOT / 'runs/paper_evidence_r3'
    expected = json.loads((work/'b3_reuse_inputs.json').read_text())
    for relative, wanted in expected.items():
        if relative=='tasks_canonical_json_sha256':continue
        actual = digest(ROOT/relative)
        if actual != wanted:
            if relative=='eval_protocol/tasks_750.json':
                document=json.loads((ROOT/relative).read_text(encoding='utf-8-sig'))
                canonical=hashlib.sha256(json.dumps(document,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
                if canonical==expected.get('tasks_canonical_json_sha256'):continue
            raise ValueError(f'B3 archived input differs: {relative}')
    files = json.loads((work/'b3_reuse_manifest.json').read_text())
    with tarfile.open(work/'b3_reuse.tgz') as archive:
        for member in archive.getmembers():
            path = (ROOT/member.name).resolve()
            if not path.is_relative_to(ROOT.resolve()) or not member.isfile():
                raise ValueError(f'Invalid archive member: {member.name}')
            if path.exists():
                if digest(path) != files[member.name]:
                    raise ValueError(f'Different existing score: {member.name}')
            else:
                path.parent.mkdir(parents=True,exist_ok=True)
                with archive.extractfile(member) as stream, path.open('wb') as out:
                    shutil.copyfileobj(stream,out)
            if digest(path)!=files[member.name]:raise ValueError(member.name)
    from exp.v35_final.common import make_v35_schedule
    tasks=json.loads((ROOT/'eval_protocol/tasks_750.json').read_text())['tasks']
    ids={t['task_id'] for t in tasks}
    aliases=[]
    for level,knob in (('s085',.85),('s100',1.0)):
        schedule=make_v35_schedule(knob,ws_mul=1.0,wc_mul=1.2,dtau0=-.05)
        for cell,original,startpoint in (('44_raw','P9_Ponly_raw_src','raw_src'),('44_ea3','P8_CLEAVE_Final','ecore_a3')):
            source_tag=f'{original}_{level}';target_tag=f'R3B3_{cell}_{level}'
            meta=json.loads((ROOT/'runs/v35_final/raw'/source_tag/'meta.json').read_text())
            score=json.loads((ROOT/'runs/v35_final/measured'/source_tag/'eval.json').read_text())
            if meta.get('schedule')!=schedule or meta.get('startpoint_mode')!=startpoint or meta.get('steps')!=6:
                raise ValueError(f'Archived B3 schedule mismatch: {source_tag}')
            if len(score['rows'])!=750 or {r['task_id'] for r in score['rows']}!=ids:
                raise ValueError(f'Archived B3 task coverage mismatch: {source_tag}')
            existing=any((ROOT/'runs/v35_final'/tier/target_tag).exists() and
                         (ROOT/'runs/v35_final'/tier/target_tag).resolve()!=(ROOT/'runs/v35_final'/tier/source_tag).resolve()
                         for tier in ('raw','measured'))
            if existing:
                aliases.append({'arm':target_tag,'original':source_tag,'reused':False,'reason':'A newly generated cell already exists; keep its output and allow its running process to finish.'})
                continue
            for tier in ('raw','measured'):
                target=ROOT/'runs/v35_final'/tier/target_tag
                source=ROOT/'runs/v35_final'/tier/source_tag
                if not target.exists():target.symlink_to(source,target_is_directory=True)
            aliases.append({'arm':target_tag,'original':source_tag,'raw_scope':'Archived metadata; pixel shards retained on 4090. Scores used for factorial statistics.'})
    (work/'b3_reuse_verified.json').write_text(json.dumps({'inputs':expected,'files':files,'aliases':aliases},indent=2))
    print('B3_REUSE_VERIFIED',len(aliases),'arms',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install-b3-reuse',action='store_true')
    parser.add_argument('--cold-root', type=Path, default=COLD,
                        help='Cold asset checkout (WEAVE_COLD_ROOT; default: original F-drive WSL checkout)')
    parser.add_argument('--hot-root', type=Path, default=HOT_ROOT,
                        help='Required active checkout (WEAVE_3060_HOT_ROOT; default: original I-drive WSL checkout)')
    args=parser.parse_args()
    install_b3_reuse() if args.install_b3_reuse else run(cold_root=args.cold_root, hot_root=args.hot_root)
