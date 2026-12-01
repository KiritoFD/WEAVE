from __future__ import annotations

import torch
import torch.nn.functional as F

from exp.r4_recipe_tuning.conditioning import make_draft_transform, reconstruct_memberships
from exp.v35_final import build_pcore_startpoint


def _old_bank_from_cpu_inputs(raw: torch.Tensor, gray: torch.Tensor, *, seed: int = 20261132):
    from exp.v20.submode_patchswd import _kmeans_unit

    norm_half = raw.half()
    scene = F.normalize(F.avg_pool2d(gray.float(), 4).flatten(1), dim=-1)
    core = [torch.arange(style * 180, (style + 1) * 180) for style in range(5)]
    sub_raw = torch.zeros(5, 8, 417)
    sub_scene = torch.zeros(5, 8, scene.shape[1], dtype=torch.float16)
    for style, ids in enumerate(core):
        _, labels = _kmeans_unit(F.normalize(norm_half[ids].float(), dim=-1), k=8, iters=35, seed=seed + style)
        for cluster in range(8):
            selected = ids[labels == cluster]
            selected = selected if len(selected) else ids
            sub_raw[style, cluster] = raw[selected].mean(0)
            sub_scene[style, cluster] = F.normalize(scene[selected].mean(0), dim=-1).half()
    return {"norm_417_all": norm_half, "core_idx_per_style": core, "sub_raw417": sub_raw,
            "sub_scene": sub_scene, "k_sub": 8}


def test_rebuild_membership_reproduces_synthetic_old_bank_and_core180_counts():
    gen = torch.Generator().manual_seed(8123)
    raw = F.normalize(torch.randn(900, 417, generator=gen), dim=-1)
    gray = torch.randn(900, 384, 4, 4, generator=gen)
    bank = _old_bank_from_cpu_inputs(raw, gray)
    groups, evidence = reconstruct_memberships(bank, gray)
    assert [len(x) for x in groups] == [8] * 5
    assert sum(row["count"] for row in evidence["checks"]) == 900
    assert all(row["count"] > 0 for row in evidence["checks"])


def test_class_a3_profile_is_exactly_original_class_startpoint():
    gen = torch.Generator().manual_seed(99)
    z = torch.randn(3, 4, 16, 16, generator=gen)
    tid = torch.tensor([0, 2, 4])
    priors = {
        "P_Y": torch.eye(4), "P_C": torch.eye(4) * 0.5,
        "u_y": torch.tensor([1.0, 0.0, 0.0, 0.0]),
        "mu_low_1d": torch.randn(5, 1, 1, 1, generator=gen),
        "std_low_1d": torch.rand(5, 1, 1, 1, generator=gen) + 0.1,
        "mu_c": torch.randn(5, 4, 1, 1, generator=gen),
        "std_c": torch.rand(5, 4, 1, 1, generator=gen) + 0.1,
    }
    candidate = {key: value for key, value in priors.items()}
    candidate["counts"] = torch.ones(5, 8, dtype=torch.long)
    z_gray = torch.randn(3, 384, 16, 16, generator=gen)
    bank = {"sub_scene": torch.randn(5, 8, 384, generator=gen)}
    actual = make_draft_transform(candidate, mode="class")(z, tid, z_gray, bank, priors)
    expected = build_pcore_startpoint(z, tid, priors)
    assert torch.equal(actual, expected)


def test_k8_routed_broadcast_keeps_shape_and_equal_moments_match_class():
    gen = torch.Generator().manual_seed(44)
    z = torch.randn(3, 4, 32, 32, generator=gen)
    tid = torch.tensor([0, 2, 4])
    priors = {"P_Y": torch.eye(4), "P_C": torch.eye(4) * 0.5,
              "u_y": torch.tensor([1.0, 0.0, 0.0, 0.0]),
              "mu_low_1d": torch.randn(5, 1, 1, 1, generator=gen),
              "std_low_1d": torch.rand(5, 1, 1, 1, generator=gen) + 0.1,
              "mu_c": torch.randn(5, 4, 1, 1, generator=gen),
              "std_c": torch.rand(5, 4, 1, 1, generator=gen) + 0.1}
    candidate = {key: priors[key].unsqueeze(1).repeat(1, 8, *([1] * (priors[key].ndim - 1)))
                 for key in ("mu_low_1d", "std_low_1d", "mu_c", "std_c")}
    candidate.update({key: priors[key] for key in ("P_Y", "P_C", "u_y")})
    candidate["counts"] = torch.full((5, 8), 180, dtype=torch.long)
    gray = torch.randn(3, 384, 16, 16, generator=gen)
    bank = {"sub_scene": torch.randn(5, 8, 6144, generator=gen)}
    expected = build_pcore_startpoint(z, tid, priors)
    for mode in ("K8-hard", "K8-shrunk"):
        actual = make_draft_transform(candidate, mode=mode)(z, tid, gray, bank, priors)
        assert actual.shape == z.shape
        assert torch.equal(actual, expected)
