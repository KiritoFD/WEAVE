"""Shared target, paired sampling, and loss-weight formulas."""
from __future__ import annotations
import torch

MODE_PATTERN_2TIER = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 3, 3])

def _sample_strengths_and_targets(
    modes_base: torch.Tensor,
    n_cross: int,
    gen: torch.Generator,
    interp_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (strengths (n_cross,), tier_code (n_cross,)) for cross tasks.

    For 2tier: 0->0.45(hiC), 1->1.00(hiS), 2->[0.05,0.45](low lerp), 3->[0.45,1.00](mid lerp).
    For 3tier: 0->0.40±0.03(hiC), 1->0.75±0.04(mid), 2->1.00[-0.04,0](hiS), 3->[0.04,0.40](low lerp).
    """
    device = modes_base.device
    if interp_mode == "2tier":
        r = torch.rand(n_cross, device=device, generator=gen)
        m0, m1, m2, m3 = (modes_base == mode for mode in range(4))
        s = m0 * 0.45 + m1 + m2 * (0.05 + 0.40 * r) + m3 * (0.45 + 0.55 * r)
        return s, modes_base
    r = torch.rand(n_cross, device=device, generator=gen)
    jit = torch.rand(n_cross, device=device, generator=gen)
    exact_flag = torch.rand(n_cross, device=device, generator=gen) < 0.55
    # 3tier: anchor around real endpoints {0.40, 0.75, 1.00} + low-end [0.04, 0.40]
    s0 = torch.where(exact_flag, torch.full_like(r, 0.40), 0.37 + 0.06 * jit)
    s1 = torch.where(exact_flag, torch.full_like(r, 0.75), 0.71 + 0.08 * jit)
    s2 = torch.where(exact_flag, torch.full_like(r, 1.00), 0.96 + 0.04 * jit)
    s3 = 0.04 + 0.36 * r
    s = torch.where(
        modes_base == 0, s0,
        torch.where(modes_base == 1, s1, torch.where(modes_base == 2, s2, s3)),
    )
    return s, modes_base
def _compute_targets(
    source: torch.Tensor,
    hi_c: torch.Tensor,
    mid: torch.Tensor | None,
    hi_s: torch.Tensor,
    strength: torch.Tensor,
    tier_code: torch.Tensor,
    interp_mode: str,
) -> torch.Tensor:
    alpha = strength[:, None, None, None]
    if interp_mode == "2tier":
        low = source.lerp(hi_c, (alpha / 0.45).clamp(0.0, 1.0))
        high = hi_c.lerp(hi_s, ((alpha - 0.45) / 0.55).clamp(0.0, 1.0))
        return torch.where(alpha <= 0.45, low, high)
    # 3tier: zero blind interpolation between hiC/mid/hiS!
    low = source.lerp(hi_c, (alpha / 0.40).clamp(0.0, 1.0))
    t0 = torch.where(tier_code[:, None, None, None] == 0, hi_c,
         torch.where(tier_code[:, None, None, None] == 1, mid if mid is not None else hi_c.lerp(hi_s, 0.55),
         torch.where(tier_code[:, None, None, None] == 2, hi_s, low)))
    return t0

def relaxed_l1_weight(levels: torch.Tensor, min_weight: float = 0.12) -> torch.Tensor:
    """Keep L1=1.0 for lambda<=0.40 and smoothly relax to min_weight for lambda>=0.75."""
    frac = ((0.75 - levels) / 0.35).clamp(0.0, 1.0)
    return min_weight + (1.0 - min_weight) * frac
def _sample_duel_batch(
    pairs: dict,
    same_ids: torch.Tensor,
    cross_ids: torch.Tensor,
    step: int,
    eff_batch: int,
    pixel_micro: int,
    gen: torch.Generator,
    pixel_sampling: str = "random",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """20% identity + 80% continuous 2tier cross sampling (zero l060 dead zone)."""
    prev_same, next_same = ((step - 1) * eff_batch) // 5, (step * eff_batch) // 5
    n_same = next_same - prev_same
    n_cross = eff_batch - n_same

    si = same_ids[torch.randint(len(same_ids), (n_same,), generator=gen)]
    ci = cross_ids[torch.randint(len(cross_ids), (n_cross,), generator=gen)]
    prev_cross = (step - 1) * eff_batch - prev_same
    modes_b = MODE_PATTERN_2TIER[torch.arange(prev_cross, prev_cross + n_cross) % len(MODE_PATTERN_2TIER)]
    modes_b = modes_b[torch.randperm(n_cross, generator=gen)]
    cross_l, cross_tc = _sample_strengths_and_targets(modes_b, n_cross, gen, "2tier")

    same_l = torch.rand(n_same, generator=gen)
    same_tc = torch.zeros(n_same, dtype=torch.long)

    all_idx = torch.cat((ci, si))
    all_l = torch.cat((cross_l, same_l))
    all_tc = torch.cat((cross_tc, same_tc))
    is_cross = torch.cat((torch.ones(n_cross, dtype=torch.bool), torch.zeros(n_same, dtype=torch.bool)))

    if pixel_sampling not in {"random", "stratified"}:
        raise ValueError("pixel_sampling must be random or stratified")
    perm = torch.randperm(eff_batch, generator=gen)
    candidates = perm[is_cross[perm]]
    if pixel_sampling == "stratified":
        candidates = perm[torch.isin(perm, candidates)]
        target_styles = all_tc[candidates]
        selected = []
        for target_style in range(5):
            style_rows = candidates[target_styles == target_style]
            if len(style_rows):
                selected.append(style_rows[:1])
        if len(selected) != 5:
            raise ValueError("stratified pixel batch did not cover all five target styles")
        pix_cands = torch.cat(selected)
        remaining = candidates[~torch.isin(candidates, pix_cands)]
        extra = remaining[torch.randperm(len(remaining), generator=gen)[:pixel_micro - 5]]
        pix_cands = torch.cat((pix_cands, extra))
    else:
        pix_cands = candidates[:pixel_micro]
    rest = perm[~torch.isin(perm, pix_cands)]
    order = torch.cat((pix_cands, rest))
    return all_idx[order], all_l[order], all_tc[order]

