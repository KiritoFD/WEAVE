"""Exact Haar boundaries and per-sample endpoint texture gradient contracts."""
import pytest
import torch
import torch.nn.functional as F

from exp.r4_recipe_tuning.objectives import endpoint_haar_loss, barycentric_endpoint_loss
from src.utils.structure import dwt2_haar


def test_original_haar_forward_and_gradient_exactly_match_legacy():
    generator = torch.Generator().manual_seed(103)
    pred = torch.randn(4, 3, 8, 8, generator=generator, requires_grad=True)
    target = torch.randn(pred.shape, generator=generator)
    expected = sum(w * F.l1_loss(a, b) for w, a, b in zip(
        (1.0, 1.0, 0.5), dwt2_haar(pred)[1:], dwt2_haar(target)[1:]))
    actual = endpoint_haar_loss(pred, target)
    assert torch.equal(actual, expected)
    assert torch.equal(torch.autograd.grad(actual, pred)[0], torch.autograd.grad(expected, pred)[0])


def test_haar_midpoint_mask_keeps_same_and_endpoint_gradients_unchanged():
    pred = torch.randn(4, 2, 8, 8, requires_grad=True)
    a, b = torch.randn_like(pred, requires_grad=True), torch.randn_like(pred, requires_grad=True)
    alpha = torch.tensor([0.0, 0.5, 1.0, 0.5])
    target = a.detach().lerp(b.detach(), alpha[:, None, None, None])
    loss = endpoint_haar_loss(pred, target, a, b, alpha, torch.tensor([1, 1, 1, 0]), mode="barycenter")
    grads = torch.autograd.grad(loss, (pred, a, b), allow_unused=True)
    baseline = endpoint_haar_loss(pred, target)
    base_grad = torch.autograd.grad(baseline, pred)[0]
    assert torch.equal(grads[0][[0, 2, 3]], base_grad[[0, 2, 3]])
    assert grads[1] is None and grads[2] is None
    assert torch.isfinite(grads[0]).all()


def test_per_sample_texture_barycenter_value_and_gradient_match_explicit_endpoints():
    pred = torch.randn(3, 9, 5, requires_grad=True)
    a, b = torch.randn_like(pred), torch.randn_like(pred)
    alpha = torch.tensor([0.2, 0.5, 0.8])
    loss_a = (pred.sort(1).values - a.sort(1).values).abs().mean((1, 2))
    loss_b = (pred.sort(1).values - b.sort(1).values).abs().mean((1, 2))
    actual = barycentric_endpoint_loss(loss_a, loss_b, alpha).mean()
    expected = sum((1 - alpha[i]) * (pred[i].sort(0).values - a[i].sort(0).values).abs().mean()
                   + alpha[i] * (pred[i].sort(0).values - b[i].sort(0).values).abs().mean()
                   for i in range(len(pred))) / len(pred)
    assert torch.allclose(actual, expected, atol=1e-7)
    assert torch.allclose(torch.autograd.grad(actual, pred)[0], torch.autograd.grad(expected, pred)[0], atol=1e-7)


def test_haar_refuses_incomplete_or_invalid_endpoint_contract():
    x = torch.randn(2, 1, 8, 8)
    with pytest.raises(ValueError, match="both endpoints"):
        endpoint_haar_loss(x, x, mode="barycenter")
    with pytest.raises(ValueError, match="alpha must"):
        endpoint_haar_loss(x, x, x, x, torch.tensor([float("nan"), 0.5]),
                           torch.ones(2, dtype=torch.bool), mode="barycenter")
