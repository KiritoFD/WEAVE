"""Shared P-Core training target augmentation and auxiliary image-space critic."""
from __future__ import annotations
import torch
import torch.nn.functional as F
from exp.v20.submode_patchswd import MultiScalePatchSWDExtractor, sliced_wasserstein_1d
from exp.v27_single.train_prism1plus import haar_signature
from src.model.student import PixelBridgeV28
from src.utils import decode_s10
from src.utils.runtime import bf16_autocast
from exp.v29_biglittle import SEED_V29
def _blur_or_drop_y16(y16: torch.Tensor, drop_prob: float = 0.40) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly drop or 3x3 blur y16_lcn with prob=drop_prob to block implicit brightness-edge source lock.

    Returns (y16_aug, keep_clean_mask).
    """
    B = y16.shape[0]
    dev = y16.device
    r = torch.rand(B, device=dev)
    drop_m = r < (0.5 * drop_prob)
    blur_m = (r >= 0.5 * drop_prob) & (r < drop_prob)
    y_blur = F.avg_pool2d(y16, kernel_size=3, stride=1, padding=1)
    y_out = torch.where(drop_m.view(B, 1, 1, 1), torch.zeros_like(y16), y16)
    y_out = torch.where(blur_m.view(B, 1, 1, 1), y_blur, y_out)
    # Mild jitter on remaining clean y16
    scale = (0.85 + 0.30 * torch.rand(B, 1, 1, 1, device=dev))
    y_out = (y_out * scale + 0.03 * torch.randn_like(y_out)).clamp(-1.1, 1.1)
    y_out = torch.where(drop_m.view(B, 1, 1, 1), torch.zeros_like(y_out), y_out)
    return y_out, (~drop_m) & (~blur_m)
def _pseudo_huber_velocity(pred_v: torch.Tensor, target_v: torch.Tensor, delta: float = 0.05) -> torch.Tensor:
    diff = pred_v.float() - target_v.float()
    return (torch.sqrt(diff.square().mean(dim=(1, 2, 3)) + delta * delta) - delta).mean()
class _HighTEndpointSWDCritic:
    """S10-BF16 Pixel critic for P3: ConvNeXt + VGG Patch-SWD + Oklab moments + Haar signature."""

    def __init__(self, device: str = "cuda", *, convnext_path=None, vgg16_path=None, s10_path=None,
                 need_decoder: bool = True):
        self.device = device
        self.need_decoder = bool(need_decoder)
        self.pixel = (PixelBridgeV28(device=device, s10_path=s10_path, vgg16_path=vgg16_path)
                      if self.need_decoder else None)
        self.swd = MultiScalePatchSWDExtractor(n_slices=64, seed=SEED_V29 + 303,
                                                convnext_path=convnext_path).to(device).eval().requires_grad_(False)

    def set_moment_scale(self, z_samples: torch.Tensor) -> None:
        if self.pixel is None:
            return
        with torch.no_grad():
            xx = torch.cat([
                self.pixel.encode(z_samples[i:i + 4].to(self.device).float(), False)[0]
                for i in range(0, len(z_samples), 4)
            ])
            self.pixel.scale = xx.std(0, unbiased=False).clamp_min(0.03)

    def loss(self, z1_hat: torch.Tensor, z1_tgt: torch.Tensor, proj: tuple[torch.Tensor, ...]) -> torch.Tensor:
        if self.pixel is None:
            raise RuntimeError("P image-space SWD was disabled for this optimizer update")
        B = len(z1_hat)
        rgb_p = decode_s10(self.pixel.decoder, z1_hat, dtype=torch.bfloat16, batch=B, enable_grad=True, output_cpu=False).clamp(0.0, 1.0)
        self.pixel.layers.clear()
        with bf16_autocast(self.device):
            cur_f = self.pixel.vgg(rgb_p.float(), multi_scale=False).float()
        cur_t = tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2) for x in self.pixel.layers)
        self.pixel.layers.clear()
        with bf16_autocast(self.device):
            cnx_cur = self.swd.extract_tokens(rgb_p)
        haar_p = haar_signature(rgb_p)

        with torch.no_grad():
            rgb_t = decode_s10(self.pixel.decoder, z1_tgt, dtype=torch.bfloat16, batch=B, enable_grad=False, output_cpu=False).clamp(0.0, 1.0)
            self.pixel.layers.clear()
            with bf16_autocast(self.device):
                tgt_f = self.pixel.vgg(rgb_t.float(), multi_scale=False).float()
            tgt_t = tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2) for x in self.pixel.layers)
            self.pixel.layers.clear()
            with bf16_autocast(self.device):
                cnx_tgt = self.swd.extract_tokens(rgb_t)
            haar_t = haar_signature(rgb_t)

        mom_l = F.smooth_l1_loss((cur_f - tgt_f) / self.pixel.scale, torch.zeros_like(cur_f), beta=0.20)
        vgg_swd = sum(((a @ p).sort(dim=1).values - (b @ p).sort(dim=1).values).abs().mean() for a, b, p in zip(cur_t, tgt_t, proj)) / len(proj)
        cnx_swd = (
            1.1 * sliced_wasserstein_1d(cnx_cur["rgb"].float(), cnx_tgt["rgb"].float(), self.swd.p_rgb)
            + 0.35 * sliced_wasserstein_1d(cnx_cur["s1"].float(), cnx_tgt["s1"].float(), self.swd.p_s1)
            + 0.45 * sliced_wasserstein_1d(cnx_cur["s2"].float(), cnx_tgt["s2"].float(), self.swd.p_s2)
            + 0.55 * sliced_wasserstein_1d(cnx_cur["s3"].float(), cnx_tgt["s3"].float(), self.swd.p_s3)
        ).mean()
        haar_l = F.l1_loss(haar_p, haar_t)
        return 0.25 * mom_l + 0.25 * vgg_swd + 0.32 * cnx_swd + 0.12 * haar_l


def r5_cold_start_muon_calibration(model: torch.nn.Module, *, init_sha256: str,
                                   control_recipe: dict) -> dict:
    """R5 seed42 uses a preregistered shape-RMS scale; it does not infer rates from endpoints."""
    from src.train.core.optim import make_cold_start_muon_calibration
    return make_cold_start_muon_calibration(
        model, core="P", control_arm="P00", init_sha256=init_sha256,
        control_recipe=control_recipe)
def _build_style_counts(batch_size: int) -> list[int]:
    """1.5x sampling weight for ER (0) and Uki (4) vs [Imp, Min, Roc] -> weights [1.5, 1, 1, 1, 1.5]."""
    weights = [1.5, 1.0, 1.0, 1.0, 1.5]
    raw = [batch_size * w / sum(weights) for w in weights]
    counts = [int(x) for x in raw]
    rem = batch_size - sum(counts)
    for i in (0, 4, 1, 2, 3):
        if rem <= 0:
            break
        counts[i] += 1
        rem -= 1
    return counts
