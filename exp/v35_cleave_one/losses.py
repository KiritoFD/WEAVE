"""V35 CLEAVE-One loss functions (Zero-DINO, Zero-CSD/CLIP/LPIPS in training):
1. PseudoHuber_0.05 flow matching loss.
2. Unsupervised / weak-positive InfoNCE + Attribute Reconstruction loss for Style Encoder.
3. Reference Swap Loss using differentiable S10 + frozen VGG-16 ONLY (3060-safe BF16 micro-chunk).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

from src.utils import decode_s10
from src.utils.protocol import load_vgg16_features_offline
from src.utils.runtime import bf16_autocast
from src.utils.structure import rgb_to_gray


def pseudo_huber_loss(pred: torch.Tensor, target: torch.Tensor, delta: float = 0.05) -> torch.Tensor:
    diff = pred.float() - target.float()
    d2 = delta * delta
    return (torch.sqrt(diff.square() + d2) - delta).mean()


def encoder_contrast_attr_loss(
    e1: torch.Tensor,
    e2: torch.Tensor,
    attr_pred1: torch.Tensor,
    attr_pred2: torch.Tensor,
    attr_gt1: torch.Tensor,
    attr_gt2: torch.Tensor,
    *,
    temp: float = 0.10,
    attr_weight: float = 0.50,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Weak-positive InfoNCE (same-artist / multi-crop pairs) + Oklab/Haar attribute reconstruction."""
    z1 = F.normalize(e1.float(), dim=-1)
    z2 = F.normalize(e2.float(), dim=-1)
    B = z1.shape[0]
    logits = (z1 @ z2.t()) / temp
    labels = torch.arange(B, device=z1.device)
    l_con = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
    l_attr = 0.5 * (
        F.smooth_l1_loss(attr_pred1.float(), attr_gt1.float(), beta=0.1)
        + F.smooth_l1_loss(attr_pred2.float(), attr_gt2.float(), beta=0.1)
    )
    loss = l_con + attr_weight * l_attr
    acc = float((logits.argmax(dim=-1) == labels).float().mean().item())
    return loss, {"l_contrast": float(l_con.item()), "l_attr": float(l_attr.item()), "con_acc": acc}


class FrozenVGGStyleCritic(nn.Module):
    """Frozen ImageNet VGG-16 style/content perceptual helper for Reference Swap training ONLY.
    Never uses DINO, CSD, CLIP, or LPIPS.
    """

    def __init__(self, device: str = "cuda"):
        super().__init__()
        vgg = load_vgg16_features_offline("cpu")
        self.s1 = vgg[:4].to(device).eval()     # relu1_2: 64
        self.s2 = vgg[4:9].to(device).eval()    # relu2_2: 128
        self.s3 = vgg[9:16].to(device).eval()   # relu3_3: 256
        self.s4_2 = vgg[16:21].to(device).eval()  # relu4_2: 512 (content)
        self.s4_3 = vgg[21:23].to(device).eval()  # relu4_3: 512 (style)
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def _feat_moments(self, f: torch.Tensor) -> torch.Tensor:
        m = f.mean(dim=(2, 3))
        s = f.std(dim=(2, 3), unbiased=False)
        return torch.cat([m, s], dim=-1)

    def style_vec(self, rgb01: torch.Tensor, *, size: int = 256) -> torch.Tensor:
        """Differentiable multi-scale VGG moment signature (1920-D, L2-normalized per block)."""
        x = rgb01
        if x.shape[-1] != size or x.shape[-2] != size:
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        x = (x - self.im_mean) / self.im_std
        with bf16_autocast(str(x.device)):
            f1 = self.s1(x)
            f2 = self.s2(f1)
            f3 = self.s3(f2)
            f4 = self.s4_3(self.s4_2(f3))
        parts = [
            F.normalize(self._feat_moments(f.float()), dim=-1)
            for f in (f1, f2, f3, f4)
        ]
        return torch.cat(parts, dim=-1) / 2.0  # unit-norm sum-of-4-layers weighting

    def gray_content_vec(self, rgb01: torch.Tensor) -> torch.Tensor:
        """Luminance relu4_2 8x8 spatial self-similarity matrix for swap content safety."""
        g = rgb_to_gray(rgb01.float())
        g = F.interpolate(g, size=(128, 128), mode="area").repeat(1, 3, 1, 1)
        x = (g - self.im_mean) / self.im_std
        with bf16_autocast(str(x.device)):
            f4 = self.s4_2(self.s3(self.s2(self.s1(x))))
        v = F.normalize(F.adaptive_avg_pool2d(f4.float(), 8).flatten(2), dim=1)
        return v.transpose(1, 2) @ v


def decode_s10_differentiable(s10_dec: nn.Module, z_scaled: torch.Tensor) -> torch.Tensor:
    """Differentiable S10 decoder wrapper via official src.utils.decode_s10 contract."""
    return decode_s10(
        s10_dec,
        z_scaled,
        batch=z_scaled.shape[0],
        dtype=torch.bfloat16,
        enable_grad=True,
        output_cpu=False,
    )


def reference_swap_loss(
    s10_dec: nn.Module,
    vgg_critic: FrozenVGGStyleCritic,
    z_hat_a: torch.Tensor,
    z_hat_b: torch.Tensor,
    rgb_ref_a: torch.Tensor,
    rgb_ref_b: torch.Tensor,
    rgb_content: torch.Tensor,
    *,
    margin: float = 0.08,
    direct_weight: float = 0.35,
    content_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Reference Swap Loss (Spec §1.3):
    Enforces d_s(x_hat_a, r_a) + m <= d_s(x_hat_a, r_b) (symmetric over A & B),
    plus direct VGG moment alignment and mild grayscale structure safety.
    """
    x_a = cp.checkpoint(lambda z: decode_s10_differentiable(s10_dec, z), z_hat_a, use_reentrant=False)
    x_b = cp.checkpoint(lambda z: decode_s10_differentiable(s10_dec, z), z_hat_b, use_reentrant=False)

    with torch.no_grad():
        va = vgg_critic.style_vec(rgb_ref_a.to(x_a.device).float())
        vb = vgg_critic.style_vec(rgb_ref_b.to(x_b.device).float())
        ca_gt = vgg_critic.gray_content_vec(rgb_content.to(x_a.device).float())

    v_xa = cp.checkpoint(vgg_critic.style_vec, x_a, use_reentrant=False)
    v_xb = cp.checkpoint(vgg_critic.style_vec, x_b, use_reentrant=False)

    # Cosine distance in [0, 2]
    d_aa = 1.0 - (v_xa * va).sum(dim=-1)
    d_ab = 1.0 - (v_xa * vb).sum(dim=-1)
    d_bb = 1.0 - (v_xb * vb).sum(dim=-1)
    d_ba = 1.0 - (v_xb * va).sum(dim=-1)

    l_rank = 0.5 * (F.relu(margin + d_aa - d_ab).mean() + F.relu(margin + d_bb - d_ba).mean())
    l_dir = 0.5 * (d_aa.mean() + d_bb.mean())

    ca = cp.checkpoint(vgg_critic.gray_content_vec, x_a, use_reentrant=False)
    cb = cp.checkpoint(vgg_critic.gray_content_vec, x_b, use_reentrant=False)
    l_cont = 0.5 * (F.l1_loss(ca, ca_gt) + F.l1_loss(cb, ca_gt))

    loss = l_rank + direct_weight * l_dir + content_weight * l_cont
    follow = 0.5 * ((d_aa < d_ab).float().mean().item() + (d_bb < d_ba).float().mean().item())
    return loss, {
        "l_swap_rank": float(l_rank.item()),
        "l_swap_dir": float(l_dir.item()),
        "l_swap_cont": float(l_cont.item()),
        "swap_follow": follow,
    }
