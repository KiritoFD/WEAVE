import pytest
import torch

from src.train.core.support.paired_p_sampling import paired_p_indices
from src.train.core.support.pcore_helpers import _build_style_counts


def _sample(batch_size, fraction):
    pool_count = round(batch_size * fraction)
    full_counts = _build_style_counts(batch_size)
    max_pool = max(round(batch_size * .15), round(batch_size * .25))
    common_counts = _build_style_counts(batch_size - max_pool)
    self_counts = _build_style_counts(batch_size - pool_count)
    pools = [torch.arange(style * 1000, (style + 1) * 1000) for style in range(5)]
    indices = paired_p_indices(
        pools, batch_size, pool_count, 42, 17, device="cpu", full_counts=full_counts,
        common_counts=common_counts, self_counts=self_counts)
    return indices, pool_count, self_counts


@pytest.mark.parametrize("fraction", [0.0, 0.15, 0.25])
def test_paired_pool_c_fraction_preserves_effective_batch_and_style_mix(fraction):
    batch_size = 128
    indices, pool_count, self_counts = _sample(batch_size, fraction)

    assert len(indices) == batch_size - pool_count
    assert torch.equal(torch.bincount(indices // 1000, minlength=5), torch.tensor(self_counts))


def test_paired_pool_c_arms_share_declared_common_prefix():
    no_pool, _, _ = _sample(128, 0.0)
    pool_15, _, _ = _sample(128, 0.15)
    pool_25, _, _ = _sample(128, 0.25)
    common_counts = _build_style_counts(128 - round(128 * .25))
    offsets = [0, *torch.tensor(common_counts).cumsum(0).tolist()]

    for left, right in ((no_pool, pool_15), (no_pool, pool_25), (pool_15, pool_25)):
        for style, count in enumerate(common_counts):
            start = offsets[style]
            assert torch.equal(left[start:start + count], right[start:start + count])


@pytest.mark.parametrize("pool_count", [-1, 33])
def test_paired_pool_c_rejects_out_of_range_count(pool_count):
    batch_size = 128
    full = _build_style_counts(batch_size)
    self_counts = _build_style_counts(batch_size - pool_count) if 0 <= pool_count <= batch_size else full
    common = _build_style_counts(96)
    pools = [torch.arange(100) for _ in range(5)]

    with pytest.raises(ValueError, match="registered 0/.15/.25 range"):
        paired_p_indices(pools, batch_size, pool_count, 42, 0, device="cpu",
                         full_counts=full, common_counts=common, self_counts=self_counts)
