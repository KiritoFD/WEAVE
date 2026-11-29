import torch

from exp.sparse16_cleave.geometry import apply_budget, block_scores, make_gate, margin


def test_per_image_topk_and_batch_permutation():
    g = torch.randn(3, 4, 64, 64)
    a = make_gate(g, "block_energy")
    assert torch.equal(a[0], make_gate(g[:1], "block_energy")[0])
    assert int(a[0, 0].sum()) == 64 * 16
    p = torch.tensor([2, 0, 1])
    assert torch.equal(make_gate(g[p], "block_energy"), a[p])


def test_zero_gradient_does_not_create_motion_and_budget_holds():
    z = torch.randn(2, 4, 64, 64)
    assert torch.equal(apply_budget(z, z, torch.zeros_like(z), .08), z)
    out = apply_budget(z, z, torch.randn_like(z), .08)
    assert torch.all((out - z).square().flatten(1).mean(1).sqrt() <= .080001)


def test_fixed_step_ratio_retains_gradient_scale():
    g = torch.randn(1, 4, 64, 64)
    a = block_scores(g, "fixed_ratio")
    b = block_scores(3 * g, "fixed_ratio")
    assert torch.allclose(b, 3 * a, atol=1e-4)


def test_random_gate_is_task_seeded_and_independent():
    g = torch.ones(2, 4, 64, 64)
    a = make_gate(g, "random", task_seeds=[17, 29])
    b = make_gate(g, "random", task_seeds=[29, 17])
    assert torch.equal(a[0], b[1]) and torch.equal(a[1], b[0])
    assert not torch.equal(a[0], a[1])


def test_homogeneous_sqrt_risk_is_scale_invariant():
    g = torch.randn(1, 4, 64, 64)
    a = block_scores(g, "homogeneous")
    b = block_scores(3 * g, "homogeneous")
    assert torch.allclose(b, 3 * a, atol=1e-4)


def test_margin_sign_and_wrong_class():
    logits = torch.tensor([[0., 2., 1., 0., -1.]])
    assert margin(logits, torch.tensor([1])).item() > 0
    assert margin(logits, torch.tensor([0])).item() < 0
