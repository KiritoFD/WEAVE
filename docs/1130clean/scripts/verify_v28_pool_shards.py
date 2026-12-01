#!/usr/bin/env python3
"""Read-only mmap validation of V28 aggregate pools against their build shards.

The 2026-11-30 execution compared ordered cross IDs and every persisted teacher
supervision tensor row-by-row. It calculated no file content hashes.
"""

import argparse
import json
from pathlib import Path


DEFAULT_ROOT = Path('/root/Workspace/WEAVE')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    import torch

    root = args.root.resolve(strict=True)
    pool_dir = root / 'runs/v28_unified/pools'
    rows = []
    for label, count, key, shard_key, shard_count in (
        ('A', 7500, 'src', 'ids', 24),
        ('B', 7500, 'src', 'ids', 24),
        ('V22_clean', 7500, 'src', 'ids', 24),
    ):
        aggregate = torch.load(pool_dir / f'pool_{label}.pt', mmap=True,
                               weights_only=True, map_location='cpu')
        shards_dir = pool_dir / f'shards_pool_{label}'
        paths = sorted(shards_dir.glob('*.pt'))
        shards = [torch.load(path, mmap=True, weights_only=True, map_location='cpu')
                  for path in paths]
        ids = torch.cat([shard[shard_key] for shard in shards])
        expected = (~aggregate['same']).nonzero().flatten()
        payload_keys = {
            'A': ('hiC', 'mid', 'hiS', 'rand_hiC', 'rand_mid', 'rand_hiS'),
            'B': ('hiC', 'mid', 'hiS'),
            'V22_clean': ('hiC', 'hiS'),
        }[label]
        payload_match = all(
            torch.equal(torch.cat([shard[name] for shard in shards]), aggregate[name][ids])
            for name in payload_keys
        )
        valid = (
            len(aggregate[key]) == count and len(paths) == shard_count
            and len(expected) == 6000 and len(ids) == 6000
            and bool(aggregate.get('recipe_hash'))
            and all(shard.get('recipe_hash') == aggregate['recipe_hash'] for shard in shards)
            and torch.equal(ids, expected)
            and payload_match
        )
        if not valid:
            raise SystemExit(f'pool {label}: aggregate and ordered cross-ID shards differ')
        rows.append(dict(pool=label, aggregate_rows=len(aggregate[key]),
                         shards=len(paths), shard_cross_ids=len(ids),
                         recipe_id_match=True, ordered_cross_ids_match=True,
                         payload_keys=list(payload_keys), payload_tensors_match=True,
                         shard_bytes=sum(path.stat().st_blocks * 512 for path in paths)))

    aggregate = torch.load(pool_dir / 'pool_C.pt', mmap=True,
                           weights_only=True, map_location='cpu')
    paths = sorted((pool_dir / 'shards_pool_C').glob('*.pt'))
    shards = [torch.load(path, mmap=True, weights_only=True, map_location='cpu')
              for path in paths]
    ids = torch.cat([shard['real_idx'] for shard in shards])
    selected = aggregate['real_idx']
    valid = (
        len(selected) == 1200 and len(paths) == 7 and len(ids) == 1760
        and bool(aggregate.get('recipe_hash'))
        and all(shard.get('recipe_hash') == aggregate['recipe_hash'] for shard in shards)
        and bool(torch.isin(selected, ids).all()) and len(torch.unique(ids)) == 1760
    )
    if not valid:
        raise SystemExit('pool C: candidate selection cannot be reconstructed from its shards')
    rows.append(dict(pool='C', aggregate_rows=len(selected), shards=len(paths),
                     candidate_source_ids=len(ids), selected_ids=1200,
                     filtered_candidate_ids=560, recipe_id_match=True,
                     aggregate_selection_is_subset=True, payload_tensors_match=False,
                     note='1,760 candidates remain across shards; aggregate keeps only 1,200, so the shards preserve unique selection provenance',
                     shard_bytes=sum(path.stat().st_blocks * 512 for path in paths)))
    print(json.dumps(dict(status='READ_ONLY_V28_POOL_AUDIT', hash_used=False,
                          deleted=0, pools=rows), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
