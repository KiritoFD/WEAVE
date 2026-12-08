#!/usr/bin/env python3
"""Retired read-only audit tool. Candidate generation is disabled after the 2026-11-30 deletion incident."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import stat


ROOT = Path('/root/Workspace/WEAVE')
BATCH = re.compile(r'batch_\d+\.pt')
# Named, non-anchor settings only. Preserve all wrong-target, P5, P7-P9,
# holdout, calibration, decoder and teacher/control arms by construction.
RAW = {
    'v24': r'(?:M1_(?:lin_g(?:25|55)|p1_dswd_g50)|M[34]_res_s(?:075|135)|M5_clean_s(?:065|100)|M6_flow4_s(?:055|085))',
    'v26': r'(?:S0_vgg_global_(?:ds25|ds50|len(?:3000|6000|9000)|routebal)_t45|SR[1-4]_w\d+)',
    'v27_mainline': r'(?:flow_pnp_(?:structure|joint)_s(?:01|03|07|09)_c0\.45_g0\.2|prism1_unified_s[123]000_l(?:045|080))',
    'v30_decoupled': r'B[0-3]_[a-zA-Z0-9]+_s(?:075|125|150)',
    'v31_editflow': r'(?:A0_5StylePoolC|A1_EditFlow|A1b_NeutralBridge|A2_EditFlow_RCSM|A2b_NeutralBridge_RCSM)_s(?:075|125|150)',
    'v32_nodino': r'PCore_NoDINO_s085_c(?:[2-9]|11)',
    'v33_semantic_control': r'P2_S(?:0_upsample16|1_hi32|2_hi32_pert30)_tau(?:035|050|065|075)(?:_st(?:8|12))?',
    'v34_frontier': r'(?:B0_k8_discrete|B[12]_inst_(?:417|tex1101)|C0_22m_q32|C1_22m_s2_joint|C3_44m_s2_joint)_s(?:075|125|150)',
    'v35_final': r'(?:Lite_A[03]|P0_A[1-5]_(?:10_00|00_10|10_10|05_10|10_05)|P3_Q[123]_(?:whiten_poolc|pca32_poolc|stiefel_nopc)|P4_R[01]_(?:stiefel|whiten)_seed2)_s(?:075|125|150)',
}

FEATURES = {
    'v25 reference encoder memoization': (
        'runs/v25/cache/ref_feats/ref_*.pt', 'exp/v25/reference_teacher_v2.py',
        'Cache miss recomputes from the reference latent and frozen encoder; V25 only.'),
    'V28 K12 TTO features': (
        'runs/v28_unified/cache/pure_train_subschool_bank_k12.pt', 'exp/v28_unified/tto_ablation.py',
        'Historical TTO only; current R4 uses the V32 K8 CNX417 bank.'),
    'V30 edge/interior ablation features': (
        'runs/v30_decoupled/cache/v30_edge_interior_cache.pt', 'exp/v30_decoupled/p12_train.py',
        'Rebuilt from V18/V21 and Pool C by the historical P12 ablation.'),
    'V33 optional semantic-control ablations': (
        'runs/v33_semantic_control/cache/v33_*.pt', 'exp/v33_semantic_control/assets.py',
        'Historical Q64, routing and perturbation controls. R4 default disables the adapter; retain until no active adapter ablation needs them.'),
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def fingerprint(path, base):
    if path.resolve(strict=True) != path or not path.is_relative_to(base):
        raise ValueError(f'non-canonical path: {path}')
    s = path.lstat()
    if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1 or s.st_dev != base.stat().st_dev or not s.st_size:
        raise ValueError(f'not a nonempty, single-link regular file on expected filesystem: {path}')
    return [str(path.relative_to(base)), s.st_ino, s.st_mtime_ns, s.st_size, s.st_blocks * 512]


def raw_arm(root, folder, spec, examples):
    arm = folder.name
    score_path = folder.parent.parent / 'measured' / arm / 'eval.json'
    meta = read(folder / 'meta.json')
    score = read(score_path)
    entries = meta['batches']
    refs = [b['file'] for b in entries]
    ids = [i for b in entries for i in b['ids']]
    found = {p.name for p in folder.iterdir() if p.name.startswith('batch_')}
    if (meta['n_tasks'] != 750 or meta.get('arm') != arm or len(ids) != 750 or set(ids) != spec
            or len(refs) != len(set(refs)) or set(refs) != found
            or any(not BATCH.fullmatch(n) for n in refs)):
        raise ValueError('raw manifest does not match full frozen task set and live batches')
    rows = score['rows']
    if (len(rows) != 750 or {r['task_id'] for r in rows} != spec
            or sum(r['is_cross'] for r in rows) != 600
            or [score[k] for k in ('n_total', 'n_cross', 'n_same')] != [750, 600, 150]):
        raise ValueError('measured rows do not cover the full frozen protocol')
    keep = {b['file'] for b in entries if not examples.isdisjoint(b['ids'])}
    if not keep or keep == found:
        raise ValueError('no separable representative subset')
    return {
        'arm': str(folder.relative_to(root)), 'score': str(score_path.relative_to(root)),
        'cross600': {k: sum(float(r[k]) for r in rows if r['is_cross']) / 600
                     for k in ('target_top1', 'dino_c', 'dino_s', 'lpips')},
        'retained_batches': sorted(keep), 'retained_bytes': sum(fingerprint(folder/n, root)[4] for n in keep),
        'files': [fingerprint(folder/n, root) for n in sorted(found - keep)],
    }


def pool_shards(root):
    # Read the already-written recipe identifier; never hash a file. mmap loads
    # metadata and touches only the small IDs, not the teacher tensors.
    import torch

    pooldir = root / 'runs/v28_unified/pools'
    for label, count, key, shard_key, n_shards, producer in (
        ('A', 7500, 'src', 'ids', 24, 'phase2_pools.py'),
        ('B', 7500, 'src', 'ids', 24, 'phase2_pools.py'),
        ('C', 1200, 'real_idx', 'real_idx', 7, 't3_reverse.py'),
        ('V22_clean', 7500, 'src', 'ids', 24, 'phase3_4_5.py'),
    ):
        aggregate = pooldir / f'pool_{label}.pt'
        group = f'V28 Pool {label} build shards'
        try:
            files = sorted((pooldir / f'shards_pool_{label}').glob('*.pt'))
            p = torch.load(aggregate, mmap=True, weights_only=True, map_location='cpu')
            shards = [torch.load(f, mmap=True, weights_only=True, map_location='cpu') for f in files]
            if len(files) != n_shards or len(p[key]) != count or not p['recipe_hash'] or any(
                t['recipe_hash'] != p['recipe_hash'] for t in shards
            ):
                raise ValueError('aggregate count, shard count or stored recipe differs')
            shard_ids = torch.cat([t[shard_key] for t in shards])
            if label == 'C':
                # Pool C deliberately filters 1,760 scored real-source candidates
                # to the 1,200 lowest-geometry-error samples in its final pool.
                # Those discarded alternatives cannot be reconstructed from it.
                if not torch.isin(p[key], shard_ids).all() or len(shard_ids) <= len(p[key]):
                    raise ValueError('Pool C selected indices are not a strict subset of generated shards')
                yield group, dict(
                    producer=f'exp/v28_unified/{producer}', keep=str(aggregate.relative_to(root)),
                    reason='Retain: shards contain 560 geometry-ranked candidates discarded from the final pool.',
                    candidate_files=[], retained_files=[fingerprint(f, root) for f in files],
                ), None
            else:
                expected = (~p['same']).nonzero().flatten()
                if len(expected) != 6000 or not torch.equal(shard_ids, expected):
                    raise ValueError('shard IDs do not match ordered aggregate cross-style rows')
                yield group, dict(
                    producer=f'exp/v28_unified/{producer}', keep=str(aggregate.relative_to(root)),
                    reason='Aggregate count, stored recipe ID, and ordered cross-style IDs agree; shards resume an interrupted build.',
                    candidate_files=[fingerprint(f, root) for f in files], retained_files=[],
                ), None
        except (OSError, KeyError, ValueError, RuntimeError) as e:
            yield group, None, str(e)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--skip-pools', action='store_true', help='skip PyTorch CPU-only shard verification')
    ap.add_argument('--post-delete-plan', type=Path,
                    help='read-only audit retained raw files and full measured output for completed cleanup arms')
    args = ap.parse_args()
    if args.post_delete_plan or not args.skip_pools:
        raise SystemExit('historical raw/cache candidate regeneration is disabled after the 2026-11-30 incident')
    raise SystemExit('This audit contains historical code only; do not regenerate candidate manifests.')
    root = ROOT.resolve(strict=True)
    if args.post_delete_plan:
        plan = read(args.post_delete_plan)
        if plan.get('root') != str(root) or plan.get('status') != 'EXECUTED_UNINTENDED_DURING_PREVIEW':
            raise SystemExit('post-delete audit requires this exact executed incident plan')
        tasks = read(root / 'eval_protocol/tasks_750.json')['tasks']
        task_ids = {t['task_id'] for t in tasks}
        style_by_id = {t['task_id']: t['source_style'] for t in tasks}
        expected_styles = set(style_by_id.values())
        summaries = []
        for arm in plan['arms']:
            raw = root / arm['arm']
            meta = read(raw / 'meta.json')
            score = read(root / arm['score'])
            names = {p.name for p in raw.iterdir() if p.name.startswith('batch_')}
            manifest = {b['file']: b['ids'] for b in meta['batches']}
            retained = set(arm['retained_batches'])
            planned = {Path(e[0]).name for e in arm['files']}
            measured_ids = {r['task_id'] for r in score['rows']}
            retained_ids = set().union(*(set(manifest[n]) for n in names)) if names else set()
            valid = (
                meta.get('n_tasks') == 750 and len(score['rows']) == 750
                and measured_ids == task_ids
                and [score[k] for k in ('n_total', 'n_cross', 'n_same')] == [750, 600, 150]
                and names == retained and set(manifest) == retained | planned
                and set().union(*(set(v) for v in manifest.values())) == task_ids
                and {style_by_id[i] for i in retained_ids} == expected_styles
                and all(not (root / e[0]).exists() for e in arm['files'])
            )
            if not valid:
                raise SystemExit(f'post-delete score/raw integrity failed: {arm["arm"]}')
            sizes = [fingerprint(raw / n, root) for n in sorted(names)]
            meta_size = fingerprint(raw / 'meta.json', root)
            summaries.append(dict(
                path=arm['arm'], arm=Path(arm['arm']).name, category='模型输出 raw (RGB + z_final)',
                files=len(sizes) + 1, raw_batch_files=len(sizes),
                logical_bytes=sum(x[3] for x in sizes) + meta_size[3],
                allocated_bytes=sum(x[4] for x in sizes) + meta_size[4],
                retained_batch_allocated_bytes=sum(x[4] for x in sizes),
                retained_batches=sorted(names), full_score_rows=len(score['rows']), status='VERIFIED',
            ))
        print(json.dumps(dict(
            observed_utc=datetime.now(timezone.utc).isoformat(), status='POST_DELETE_VERIFIED',
            arms=len(summaries), score_rows=sum(x['full_score_rows'] for x in summaries),
            remaining_batch_files=sum(x['raw_batch_files'] for x in summaries),
            remaining_directory_files=sum(x['files'] for x in summaries),
            remaining_allocated_bytes=sum(x['allocated_bytes'] for x in summaries),
            no_candidate_batch_files_remain=True, arms_detail=summaries,
        ), ensure_ascii=True, separators=(',', ':')))
        return 0
    tasks = read(root / 'eval_protocol/tasks_750.json')['tasks']
    spec = {t['task_id'] for t in tasks}
    first_sources = {}
    for t in tasks:
        first_sources.setdefault(t['source_style'], t['source_stem'])
    examples = {t['task_id'] for t in tasks if t['source_stem'] == first_sources[t['source_style']]}
    assert len(spec) == 750 and len(examples) == 25
    arms, skipped, caches = [], {}, {}
    totals = defaultdict(lambda: {'arms': 0, 'files': 0, 'bytes': 0, 'retained_bytes': 0})
    for run, pattern in RAW.items():
        for path in sorted((root / 'runs' / run / 'raw').iterdir()):
            if not re.fullmatch(pattern, path.name):
                continue
            try:
                arm = raw_arm(root, path, spec, examples)
                arms.append(arm)
                t = totals[run]
                t['arms'] += 1
                t['files'] += len(arm['files'])
                t['bytes'] += sum(f[4] for f in arm['files'])
                t['retained_bytes'] += arm['retained_bytes']
            except (OSError, ValueError, KeyError) as e:
                skipped[str(path.relative_to(root))] = str(e)
    for label, (pattern, producer, reason) in FEATURES.items():
        files = []
        for f in sorted(root.glob(pattern)):
            try:
                files.append(fingerprint(f, root))
            except (OSError, ValueError) as e:
                skipped[str(f.relative_to(root))] = str(e)
        caches[label] = dict(producer=producer, reason=reason, candidate_files=files, retained_files=[])
    if not args.skip_pools:
        for label, info, error in pool_shards(root):
            if error:
                skipped[label] = error
            else:
                caches[label] = info
    # Package cache assessment is deliberately separate from WEAVE and its models.
    package_caches = {}
    for label, base, paths in (
        ('pip HTTP/wheel payloads', Path('/root/.cache/pip'), ('http/**/*', 'http-v2/**/*', 'wheels/**/*')),
        ('orphaned pip unpack staging', Path('/tmp'), ('pip-unpack-*/**/*',)),
        ('conda package archives only', Path('/opt/conda/pkgs'), ('*.conda', '*.tar.bz2')),
    ):
        unique = {}
        for pattern in paths:
            for path in base.glob(pattern):
                if path.is_symlink() or not path.is_file():
                    continue
                try:
                    f = fingerprint(path, base)
                    unique[f[0]] = f
                except (OSError, ValueError):
                    continue
        fs = list(unique.values())
        package_caches[label] = dict(base=str(base), files=fs, bytes=sum(f[4] for f in fs))
    print(json.dumps(dict(
        observed_utc=datetime.now(timezone.utc).isoformat(), status='AUDITED_ONLY_NOT_EXECUTED',
        root=str(root), file_fields=['path', 'inode', 'mtime_ns', 'bytes', 'allocated_bytes'],
        hash_used=False, test750_example_ids=sorted(examples), raw_summary=totals, raw_arms=arms,
        cache_summary={k: dict(candidate_files=len(v['candidate_files']),
                               candidate_bytes=sum(f[4] for f in v['candidate_files']),
                               retained_files=len(v['retained_files']),
                               retained_bytes=sum(f[4] for f in v['retained_files']))
                       for k, v in caches.items()},
        feature_caches=caches, skipped=skipped, package_caches=package_caches,
    ), ensure_ascii=True, separators=(',', ':')))


if __name__ == '__main__':
    main()
