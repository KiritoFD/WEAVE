"""Frozen image-space losses and adversarial critics used by E-Core."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

from exp.v19.aniso_teacher import latent_lcn_cost
from exp.v20.submode_patchswd import MultiScalePatchSWDExtractor, load_convnext_tiny_offline, sliced_wasserstein_1d
from exp.v27_mainline.rollout_refine import FrozenVGG16Rollout
from exp.v28_unified import SEED_TRAIN
from src.model.student import PixelBridgeV28
from src.utils import decode_s10
from src.utils.runtime import bf16_autocast


class _SpectralProjHead(nn.Module):
    """Lightweight spectral-normed spatial+class-projection discriminator on a 64-ch projected map."""

    def __init__(self, in_ch: int = 64, width: int = 96, n_styles: int = 5):
        super().__init__()
        sn = torch.nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(in_ch, width, 3, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(width, width, 3, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.rf_conv = sn(nn.Conv2d(width, 1, 3, padding=1))
        self.embed = sn(nn.Embedding(n_styles, width))

    def forward(self, x: torch.Tensor, tid: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        rf = self.rf_conv(h).mean(dim=(1, 2, 3))
        proj = (self.embed(tid) * h.mean(dim=(2, 3))).sum(dim=1)
        return rf + proj


class ProjectedMultiScaleD(nn.Module):
    """Multi-scale Projected Discriminator over frozen VGG-16 + ConvNeXt-Tiny features (referee-free)."""

    _SPECS = (
        ("vgg_s2", 128, 32),
        ("vgg_s3", 256, 16),
        ("vgg_s4", 512, 16),
        ("cnx_s1", 96, 32),
        ("cnx_s2", 192, 16),
        ("cnx_s3", 384, 16),
    )

    def __init__(self, seed: int = SEED_TRAIN + 303, *, include_vgg: bool = True,
                 include_cnx: bool = True):
        super().__init__()
        self.specs = tuple(row for row in self._SPECS
                           if (include_vgg or not row[0].startswith("vgg_"))
                           and (include_cnx or not row[0].startswith("cnx_")))
        if not self.specs:
            raise ValueError("discriminator requires at least one active feature head")
        g = torch.Generator().manual_seed(seed)
        self.heads = nn.ModuleDict()
        for name, c_dim, _ in self.specs:
            q, _ = torch.linalg.qr(torch.randn(c_dim, 64, generator=g), mode="reduced")
            self.register_buffer(f"proj_{name}", q)
            self.heads[name] = _SpectralProjHead(64, 96, n_styles=5)

    def forward(self, feats: dict[str, torch.Tensor], tid: torch.Tensor) -> torch.Tensor:
        scores = []
        for name, _, size in self.specs:
            f = F.adaptive_avg_pool2d(feats[name].float(), size)
            proj = getattr(self, f"proj_{name}")
            p = torch.einsum("bchw,cd->bdhw", f, proj)
            scores.append(self.heads[name](p, tid))
        return torch.stack(scores, dim=0).mean(dim=0)


class _DuelPerceptualCritic:
    """Shared referee-free S10-BF16 pixel loss: ConvNeXt+VGG Patch-SWD + Oklab moments + TTO2 struct shield."""

    def __init__(self, v18_luma: dict, device: str = "cuda", *, precision: str = "bfloat16",
                 convnext_path: Path | None = None, vgg16_path: Path | None = None,
                 s10_path: Path | None = None, share_frozen_features: bool = False,
                 disable_patch_swd: bool = False, disable_moment_matching: bool = False,
                 disable_gss: bool = False, include_vgg_discriminator: bool = True,
                 include_cnx_discriminator: bool = True, disable_lcn: bool = False,
                 luma_projection: dict | None = None, include_pixel_vgg: bool = True):
        self.device = device
        if precision not in {"bfloat16", "float32"}:
            raise ValueError(f"unsupported critic precision: {precision}")
        self.precision = precision
        self.disable_patch_swd = bool(disable_patch_swd)
        self.disable_swd = self.disable_patch_swd  # Legacy internal alias; moments are controlled separately.
        self.disable_moment_matching = bool(disable_moment_matching)
        self.disable_gss = bool(disable_gss)
        self.disable_lcn = bool(disable_lcn)
        self.include_vgg_discriminator = bool(include_vgg_discriminator)
        self.include_cnx_discriminator = bool(include_cnx_discriminator)
        self.include_gss = not self.disable_gss
        self.include_pixel_vgg = bool(include_pixel_vgg)
        self.pixel = PixelBridgeV28(device=device, precision=precision,
                                    s10_path=s10_path, vgg16_path=vgg16_path,
                                    capture_tokens=not self.disable_patch_swd,
                                    include_vgg=self.include_pixel_vgg)
        self.vgg_ro = (FrozenVGG16Rollout(
            features=self.pixel.vgg if share_frozen_features else None
        ).to(device).eval().requires_grad_(False)
                       if include_vgg_discriminator or self.include_gss else None)
        if self.disable_patch_swd:
            if self.include_cnx_discriminator:
                self.cnext = load_convnext_tiny_offline(device, checkpoint_path=convnext_path)[:6]
                self.cnext.eval().requires_grad_(False)
                # This critic is a plain helper, not nn.Module; store device-local constants directly.
                self.cnx_mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
                self.cnx_std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
            else:
                self.cnext = None
                self.cnx_mean = self.cnx_std = None
            if self.vgg_ro is not None:
                if self.pixel.vgg is not None:
                    self.vgg_ro.s1 = self.pixel.vgg.s1
                    self.vgg_ro.s2 = self.pixel.vgg.s2
                    self.vgg_ro.s3 = self.pixel.vgg.s3
            self.swd_ext = None
        else:
            self.cnext = None
            self.swd_ext = MultiScalePatchSWDExtractor(n_slices=64, seed=SEED_TRAIN + 404,
                                                        convnext_path=convnext_path).to(device).eval().requires_grad_(False)
        if not self.disable_lcn:
            luma_projection = v18_luma if luma_projection is None else luma_projection
            self.w_luma = luma_projection["w"].to(device).float()
            self.b_luma = luma_projection["b"].to(device).float()

    def _autocast(self):
        if self.precision == "bfloat16":
            return bf16_autocast(self.device)
        return torch.autocast("cuda", enabled=False)

    def _decode_dtype(self):
        return torch.bfloat16 if self.precision == "bfloat16" else torch.float32

    def set_moment_scale(self, zs_samples: torch.Tensor) -> None:
        with torch.no_grad():
            if self.disable_moment_matching:
                return
            xx = torch.cat([
                self.pixel.encode(zs_samples[i:i + 4].to(self.device).float(), False)[0]
                for i in range(0, len(zs_samples), 4)
            ])
            self.pixel.scale = xx.std(0, unbiased=False).clamp_min(0.03)

    def _decode(self, z: torch.Tensor) -> torch.Tensor:
        return decode_s10(self.pixel.decoder, z, dtype=self._decode_dtype(), batch=len(z),
                          enable_grad=torch.is_grad_enabled(), output_cpu=False).clamp(0.0, 1.0)

    def extract_d_feats(self, rgb01: torch.Tensor) -> dict[str, torch.Tensor]:
        with self._autocast():
            if self.include_vgg_discriminator:
                _, f2, f3, f4 = self.vgg_ro.forward_style(rgb01)
                fgg = {"vgg_s2": f2, "vgg_s3": f3, "vgg_s4": f4}
            else:
                fgg = {}
            if self.include_cnx_discriminator:
                x = F.interpolate(rgb01.float(), size=(256, 256), mode="bilinear", align_corners=False)
                if self.disable_patch_swd:
                    x = (x - self.cnx_mean.to(x.device)) / self.cnx_std.to(x.device)
                    f1 = self.cnext[:2](x)
                    c2 = self.cnext[2:4](f1)
                    c3 = self.cnext[4:6](c2)
                else:
                    x = (x - self.swd_ext.im_mean) / self.swd_ext.im_std
                    f1 = self.swd_ext.s1(x)
                    c2 = self.swd_ext.s2(f1)
                    c3 = self.swd_ext.s3(c2)
                fcnx = {"cnx_s1": f1, "cnx_s2": c2, "cnx_s3": c3}
            else:
                fcnx = {}
        return {**fgg, **fcnx}

    def compute_pixel_and_struct(
        self,
        z_pred: torch.Tensor,
        z_tgt: torch.Tensor,
        z_src: torch.Tensor,
        same_mask: torch.Tensor,
        levels: torch.Tensor,
        proj: tuple[torch.Tensor, ...],
        *,
        sample_weights: torch.Tensor | None = None,
        disable_swd: bool | None = None,
        disable_patch_swd: bool | None = None,
        disable_gss: bool | None = None,
        return_real_rgb: bool = True,
        w_mom: float = 0.25,
        w_vgg_swd: float = 0.22,
        w_cnx_swd: float = 0.28,
        w_gss: float = 1.4,
        w_lcn: float = 1.6,
        style_scale: float = 1.0,
        r4_endpoint_a: torch.Tensor | None = None,
        r4_endpoint_b: torch.Tensor | None = None,
        r4_endpoint_sample: torch.Tensor | None = None,
        r4_alpha: torch.Tensor | None = None,
        r4_bary_mask: torch.Tensor | None = None,
        r4_rgb_target: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns total pixel/structure loss; optional R4 texture target is per-image endpoint barycenter."""
        B = len(z_pred)
        if r4_endpoint_sample is not None and r4_bary_mask is None:
            raise ValueError("R4 sampled endpoint requires an explicit active mask")
        disable_patch_swd = bool(self.disable_patch_swd if disable_patch_swd is None else disable_patch_swd)
        if disable_swd is not None:  # Legacy caller keyword now affects Patch-SWD only.
            disable_patch_swd = disable_patch_swd or bool(disable_swd)
        disable_swd = disable_patch_swd
        disable_gss = bool(self.disable_gss if disable_gss is None else disable_gss)
        rgb_pred = self._decode(z_pred)
        self.pixel.layers.clear()
        cur_f = None
        cur_t = ()
        if (not disable_swd or not self.disable_moment_matching) and self.pixel.vgg is not None:
            with self._autocast():
                cur_f = self.pixel.vgg(rgb_pred.float(), multi_scale=False).float()
            if not disable_swd:
                cur_t = tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2)
                              for x in self.pixel.layers)
        self.pixel.layers.clear()

        with self._autocast():
            cnx_cur = None if disable_swd or self.swd_ext is None else self.swd_ext.extract_tokens(rgb_pred)
            r42_cur = None if disable_gss else self.vgg_ro.forward_gray_r42(rgb_pred).float()
            if disable_swd:
                self.pixel.layers.clear()

        need_target_features = not disable_swd or not self.disable_moment_matching
        need_real_rgb = return_real_rgb or need_target_features
        with torch.no_grad():
            rgb_tgt = self._decode(z_tgt) if need_real_rgb else None
            if r4_rgb_target is not None:
                rgb_tgt = r4_rgb_target.to(device=rgb_tgt.device, dtype=rgb_tgt.dtype).clamp(0.0, 1.0)
                if rgb_tgt.ndim != 4 or rgb_tgt.shape[0] != B or rgb_tgt.shape[1] != 3:
                    raise ValueError("R4 raw RGB target must have shape [batch,3,height,width]")
            rgb_src = self._decode(z_src) if not disable_gss else None
            self.pixel.layers.clear()
            tgt_f = None
            tgt_t = ()
            if need_target_features and self.pixel.vgg is not None:
                with self._autocast():
                    tgt_f = self.pixel.vgg(rgb_tgt.float(), multi_scale=False).float()
                if not disable_swd:
                    tgt_t = tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2)
                                  for x in self.pixel.layers)
            self.pixel.layers.clear()
            with self._autocast():
                cnx_tgt = None if disable_swd or self.swd_ext is None else self.swd_ext.extract_tokens(rgb_tgt)
                r42_src = None if disable_gss else self.vgg_ro.forward_gray_r42(rgb_src).float()
            if disable_swd:
                self.pixel.layers.clear()
            rgb_a = rgb_b = None
            vgg_a = vgg_b = None
            tokens_a = tokens_b = None
            if r4_endpoint_sample is not None:
                if r4_endpoint_a is not None or r4_endpoint_b is not None or r4_alpha is not None:
                    raise ValueError("R4 sampled endpoint cannot be combined with barycenter endpoints")
                rgb_a = self._decode(r4_endpoint_sample)
                self.pixel.layers.clear()
                vgg_a = None
                if (not disable_swd or not self.disable_moment_matching) and self.pixel.vgg is not None:
                    with self._autocast():
                        vgg_a = self.pixel.vgg(rgb_a.float(), multi_scale=False).float()
                tok_a = (() if disable_swd else
                         tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2)
                               for x in self.pixel.layers))
                self.pixel.layers.clear()
                with self._autocast():
                    tok_cnx_a = None if disable_swd or self.swd_ext is None else self.swd_ext.extract_tokens(rgb_a)
                if disable_swd:
                    self.pixel.layers.clear()
                tokens_a = (tok_a, tok_cnx_a)
            elif r4_endpoint_a is not None or r4_endpoint_b is not None or r4_alpha is not None:
                if r4_endpoint_a is None or r4_endpoint_b is None or r4_alpha is None:
                    raise ValueError("R4 endpoint barycenter requires both endpoints and alpha")
                rgb_a = self._decode(r4_endpoint_a)
                rgb_b = self._decode(r4_endpoint_b)
                self.pixel.layers.clear()
                vgg_a = None
                if (not disable_swd or not self.disable_moment_matching) and self.pixel.vgg is not None:
                    with self._autocast():
                        vgg_a = self.pixel.vgg(rgb_a.float(), multi_scale=False).float()
                tok_a = (() if disable_swd else
                         tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2)
                               for x in self.pixel.layers))
                self.pixel.layers.clear()
                with self._autocast():
                    tok_cnx_a = None if disable_swd or self.swd_ext is None else self.swd_ext.extract_tokens(rgb_a)
                self.pixel.layers.clear()
                vgg_b = None
                if (not disable_swd or not self.disable_moment_matching) and self.pixel.vgg is not None:
                    with self._autocast():
                        vgg_b = self.pixel.vgg(rgb_b.float(), multi_scale=False).float()
                tok_b = (() if disable_swd else
                         tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2)
                               for x in self.pixel.layers))
                self.pixel.layers.clear()
                with self._autocast():
                    tok_cnx_b = None if disable_swd or self.swd_ext is None else self.swd_ext.extract_tokens(rgb_b)
                if disable_swd:
                    self.pixel.layers.clear()
                tokens_a = (tok_a, tok_cnx_a)
                tokens_b = (tok_b, tok_cnx_b)

        def texture_terms(target_features, target_tokens, target_cnx):
            if self.disable_moment_matching:
                mom = torch.zeros(B, device=rgb_pred.device, dtype=rgb_pred.dtype)
            elif target_features is not None:
                mom = F.smooth_l1_loss((cur_f - target_features) / self.pixel.scale,
                                       torch.zeros_like(cur_f), beta=0.20, reduction="none").mean(dim=1)
            else:
                mom = torch.zeros(B, device=rgb_pred.device, dtype=rgb_pred.dtype)
            if disable_swd:
                vgg_swd = cnx_swd = torch.zeros_like(mom)
            else:
                vgg_swd = sum(
                    ((a @ p).sort(dim=1).values - (b @ p).sort(dim=1).values).abs().mean(dim=(1, 2))
                    for a, b, p in zip(cur_t, target_tokens, proj)
                ) / len(proj)
                cnx_swd = (
                    1.1 * sliced_wasserstein_1d(cnx_cur["rgb"].float(), target_cnx["rgb"].float(), self.swd_ext.p_rgb)
                    + 0.35 * sliced_wasserstein_1d(cnx_cur["s1"].float(), target_cnx["s1"].float(), self.swd_ext.p_s1)
                    + 0.45 * sliced_wasserstein_1d(cnx_cur["s2"].float(), target_cnx["s2"].float(), self.swd_ext.p_s2)
                    + 0.55 * sliced_wasserstein_1d(cnx_cur["s3"].float(), target_cnx["s3"].float(), self.swd_ext.p_s3)
                )
            return mom, vgg_swd, cnx_swd

        if r4_endpoint_sample is not None:
            mom_orig, vgg_orig, cnx_orig = texture_terms(tgt_f, tgt_t, cnx_tgt)
            mom_a, vgg_a_ps, cnx_a = texture_terms(vgg_a, tokens_a[0], tokens_a[1])
            active = r4_bary_mask.to(device=rgb_pred.device, dtype=torch.bool).flatten()
            mom_ps = torch.where(active, mom_a, mom_orig)
            vgg_swd_ps = torch.where(active, vgg_a_ps, vgg_orig)
            cnx_swd_ps = torch.where(active, cnx_a, cnx_orig)
        elif r4_endpoint_a is None:
            mom_ps, vgg_swd_ps, cnx_swd_ps = texture_terms(tgt_f, tgt_t, cnx_tgt)
        else:
            mom_interp, vgg_interp, cnx_interp = texture_terms(tgt_f, tgt_t, cnx_tgt)
            mom_a, vgg_a_ps, cnx_a = texture_terms(vgg_a, tokens_a[0], tokens_a[1])
            mom_b, vgg_b_ps, cnx_b = texture_terms(vgg_b, tokens_b[0], tokens_b[1])
            bary_alpha = r4_alpha.to(device=rgb_pred.device, dtype=rgb_pred.dtype).flatten().clamp(0.0, 1.0)
            is_mid = (r4_bary_mask.to(device=bary_alpha.device).bool().flatten()
                      if r4_bary_mask is not None else bary_alpha > 0)
            def mix_bary(original, endpoint_a, endpoint_b):
                bary = (1.0 - bary_alpha) * endpoint_a + bary_alpha * endpoint_b
                return torch.where(is_mid, bary, original)
            mom_ps = mix_bary(mom_interp, mom_a, mom_b)
            vgg_swd_ps = mix_bary(vgg_interp, vgg_a_ps, vgg_b_ps)
            cnx_swd_ps = mix_bary(cnx_interp, cnx_a, cnx_b)

        # TTO2 structural lock strictly on cross-style tasks (weighted by active strength)
        cross_w = (~same_mask).float() * (levels > 0.15).float()
        if disable_gss:
            gss_ps = torch.zeros(B, device=rgb_pred.device, dtype=rgb_pred.dtype)
        else:
            a16 = F.normalize(F.adaptive_avg_pool2d(r42_cur, 16).flatten(2), dim=1)
            b16 = F.normalize(F.adaptive_avg_pool2d(r42_src, 16).flatten(2), dim=1)
            gss_ps = F.smooth_l1_loss(
                torch.bmm(a16.transpose(1, 2), a16), torch.bmm(b16.transpose(1, 2), b16), beta=0.05, reduction="none"
            ).mean(dim=(1, 2))
        lcn_ps = (torch.zeros_like(gss_ps) if self.disable_lcn else
                  latent_lcn_cost(z_pred, z_src, self.w_luma, self.b_luma))

        style_ps = float(style_scale) * (w_mom * mom_ps +
                                          (0.0 if disable_swd else w_vgg_swd * vgg_swd_ps + w_cnx_swd * cnx_swd_ps))
        if sample_weights is not None:
            style_ps = style_ps * sample_weights.to(style_ps.device, dtype=style_ps.dtype)
        lcn_coeff = (w_lcn.to(device=lcn_ps.device, dtype=lcn_ps.dtype).flatten()
                     if torch.is_tensor(w_lcn) else float(w_lcn))
        struct_ps = cross_w * (w_gss * gss_ps + lcn_coeff * lcn_ps)
        return (style_ps + struct_ps).mean(), rgb_pred, (rgb_tgt if return_real_rgb else None), (gss_ps * cross_w).mean().detach()

    def __init__(self, in_ch: int = 64, width: int = 96, n_styles: int = 5):
        super().__init__()
        sn = torch.nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(in_ch, width, 3, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(width, width, 3, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.rf_conv = sn(nn.Conv2d(width, 1, 3, padding=1))
        self.embed = sn(nn.Embedding(n_styles, width))

    def forward(self, x: torch.Tensor, tid: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        rf = self.rf_conv(h).mean(dim=(1, 2, 3))
        proj = (self.embed(tid) * h.mean(dim=(2, 3))).sum(dim=1)
        return rf + proj


class ProjectedMultiScaleD(nn.Module):
    """Multi-scale Projected Discriminator over frozen VGG-16 + ConvNeXt-Tiny features (referee-free)."""

    _SPECS = (
        ("vgg_s2", 128, 32),
        ("vgg_s3", 256, 16),
        ("vgg_s4", 512, 16),
        ("cnx_s1", 96, 32),
        ("cnx_s2", 192, 16),
        ("cnx_s3", 384, 16),
    )

    def __init__(self, seed: int = SEED_TRAIN + 303, *, include_vgg: bool = True,
                 include_cnx: bool = True):
        super().__init__()
        self.specs = tuple(row for row in self._SPECS
                           if (include_vgg or not row[0].startswith("vgg_"))
                           and (include_cnx or not row[0].startswith("cnx_")))
        if not self.specs:
            raise ValueError("discriminator requires at least one active feature head")
        g = torch.Generator().manual_seed(seed)
        self.heads = nn.ModuleDict()
        for name, c_dim, _ in self.specs:
            q, _ = torch.linalg.qr(torch.randn(c_dim, 64, generator=g), mode="reduced")
            self.register_buffer(f"proj_{name}", q)
            self.heads[name] = _SpectralProjHead(64, 96, n_styles=5)

    def forward(self, feats: dict[str, torch.Tensor], tid: torch.Tensor) -> torch.Tensor:
        scores = []
        for name, _, size in self.specs:
            f = F.adaptive_avg_pool2d(feats[name].float(), size)
            proj = getattr(self, f"proj_{name}")
            p = torch.einsum("bchw,cd->bdhw", f, proj)
            scores.append(self.heads[name](p, tid))
        return torch.stack(scores, dim=0).mean(dim=0)


class _DuelPerceptualCritic:
    """Shared referee-free S10-BF16 pixel loss: ConvNeXt+VGG Patch-SWD + Oklab moments + TTO2 struct shield."""

    def __init__(self, v18_luma: dict, device: str = "cuda", *, precision: str = "bfloat16",
                 convnext_path: Path | None = None, vgg16_path: Path | None = None,
                 s10_path: Path | None = None, share_frozen_features: bool = False,
                 disable_patch_swd: bool = False, disable_moment_matching: bool = False,
                 disable_gss: bool = False, include_vgg_discriminator: bool = True,
                 include_cnx_discriminator: bool = True, disable_lcn: bool = False,
                 luma_projection: dict | None = None, include_pixel_vgg: bool = True):
        self.device = device
        if precision not in {"bfloat16", "float32"}:
            raise ValueError(f"unsupported critic precision: {precision}")
        self.precision = precision
        self.disable_patch_swd = bool(disable_patch_swd)
        self.disable_swd = self.disable_patch_swd  # Legacy internal alias; moments are controlled separately.
        self.disable_moment_matching = bool(disable_moment_matching)
        self.disable_gss = bool(disable_gss)
        self.disable_lcn = bool(disable_lcn)
        self.include_vgg_discriminator = bool(include_vgg_discriminator)
        self.include_cnx_discriminator = bool(include_cnx_discriminator)
        self.include_gss = not self.disable_gss
        self.include_pixel_vgg = bool(include_pixel_vgg)
        self.pixel = PixelBridgeV28(device=device, precision=precision,
                                    s10_path=s10_path, vgg16_path=vgg16_path,
                                    capture_tokens=not self.disable_patch_swd,
                                    include_vgg=self.include_pixel_vgg)
        self.vgg_ro = (FrozenVGG16Rollout(
            features=self.pixel.vgg if share_frozen_features else None
        ).to(device).eval().requires_grad_(False)
                       if include_vgg_discriminator or self.include_gss else None)
        if self.disable_patch_swd:
            if self.include_cnx_discriminator:
                self.cnext = load_convnext_tiny_offline(device, checkpoint_path=convnext_path)[:6]
                self.cnext.eval().requires_grad_(False)
                # This critic is a plain helper, not nn.Module; store device-local constants directly.
                self.cnx_mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
                self.cnx_std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
            else:
                self.cnext = None
                self.cnx_mean = self.cnx_std = None
            if self.vgg_ro is not None:
                if self.pixel.vgg is not None:
                    self.vgg_ro.s1 = self.pixel.vgg.s1
                    self.vgg_ro.s2 = self.pixel.vgg.s2
                    self.vgg_ro.s3 = self.pixel.vgg.s3
            self.swd_ext = None
        else:
            self.cnext = None
            self.swd_ext = MultiScalePatchSWDExtractor(n_slices=64, seed=SEED_TRAIN + 404,
                                                        convnext_path=convnext_path).to(device).eval().requires_grad_(False)
        if not self.disable_lcn:
            luma_projection = v18_luma if luma_projection is None else luma_projection
            self.w_luma = luma_projection["w"].to(device).float()
            self.b_luma = luma_projection["b"].to(device).float()

    def _autocast(self):
        if self.precision == "bfloat16":
            return bf16_autocast(self.device)
        return torch.autocast("cuda", enabled=False)

    def _decode_dtype(self):
        return torch.bfloat16 if self.precision == "bfloat16" else torch.float32

    def set_moment_scale(self, zs_samples: torch.Tensor) -> None:
        with torch.no_grad():
            if self.disable_moment_matching:
                return
            xx = torch.cat([
                self.pixel.encode(zs_samples[i:i + 4].to(self.device).float(), False)[0]
                for i in range(0, len(zs_samples), 4)
            ])
            self.pixel.scale = xx.std(0, unbiased=False).clamp_min(0.03)

    def _decode(self, z: torch.Tensor) -> torch.Tensor:
        return decode_s10(self.pixel.decoder, z, dtype=self._decode_dtype(), batch=len(z),
                          enable_grad=torch.is_grad_enabled(), output_cpu=False).clamp(0.0, 1.0)

    def extract_d_feats(self, rgb01: torch.Tensor) -> dict[str, torch.Tensor]:
        with self._autocast():
            if self.include_vgg_discriminator:
                _, f2, f3, f4 = self.vgg_ro.forward_style(rgb01)
                fgg = {"vgg_s2": f2, "vgg_s3": f3, "vgg_s4": f4}
            else:
                fgg = {}
            if self.include_cnx_discriminator:
                x = F.interpolate(rgb01.float(), size=(256, 256), mode="bilinear", align_corners=False)
                if self.disable_patch_swd:
                    x = (x - self.cnx_mean.to(x.device)) / self.cnx_std.to(x.device)
                    f1 = self.cnext[:2](x)
                    c2 = self.cnext[2:4](f1)
                    c3 = self.cnext[4:6](c2)
                else:
                    x = (x - self.swd_ext.im_mean) / self.swd_ext.im_std
                    f1 = self.swd_ext.s1(x)
                    c2 = self.swd_ext.s2(f1)
                    c3 = self.swd_ext.s3(c2)
                fcnx = {"cnx_s1": f1, "cnx_s2": c2, "cnx_s3": c3}
            else:
                fcnx = {}
        return {**fgg, **fcnx}

    def compute_pixel_and_struct(
        self,
        z_pred: torch.Tensor,
        z_tgt: torch.Tensor,
        z_src: torch.Tensor,
        same_mask: torch.Tensor,
        levels: torch.Tensor,
        proj: tuple[torch.Tensor, ...],
        *,
        sample_weights: torch.Tensor | None = None,
        disable_swd: bool | None = None,
        disable_patch_swd: bool | None = None,
        disable_gss: bool | None = None,
        return_real_rgb: bool = True,
        w_mom: float = 0.25,
        w_vgg_swd: float = 0.22,
        w_cnx_swd: float = 0.28,
        w_gss: float = 1.4,
        w_lcn: float = 1.6,
        style_scale: float = 1.0,
        r4_endpoint_a: torch.Tensor | None = None,
        r4_endpoint_b: torch.Tensor | None = None,
        r4_endpoint_sample: torch.Tensor | None = None,
        r4_alpha: torch.Tensor | None = None,
        r4_bary_mask: torch.Tensor | None = None,
        r4_rgb_target: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns total pixel/structure loss; optional R4 texture target is per-image endpoint barycenter."""
        B = len(z_pred)
        if r4_endpoint_sample is not None and r4_bary_mask is None:
            raise ValueError("R4 sampled endpoint requires an explicit active mask")
        disable_patch_swd = bool(self.disable_patch_swd if disable_patch_swd is None else disable_patch_swd)
        if disable_swd is not None:  # Legacy caller keyword now affects Patch-SWD only.
            disable_patch_swd = disable_patch_swd or bool(disable_swd)
        disable_swd = disable_patch_swd
        disable_gss = bool(self.disable_gss if disable_gss is None else disable_gss)
        rgb_pred = self._decode(z_pred)
        self.pixel.layers.clear()
        cur_f = None
        cur_t = ()
        if (not disable_swd or not self.disable_moment_matching) and self.pixel.vgg is not None:
            with self._autocast():
                cur_f = self.pixel.vgg(rgb_pred.float(), multi_scale=False).float()
            if not disable_swd:
                cur_t = tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2)
                              for x in self.pixel.layers)
        self.pixel.layers.clear()

        with self._autocast():
            cnx_cur = None if disable_swd or self.swd_ext is None else self.swd_ext.extract_tokens(rgb_pred)
            r42_cur = None if disable_gss else self.vgg_ro.forward_gray_r42(rgb_pred).float()
            if disable_swd:
                self.pixel.layers.clear()

        need_target_features = not disable_swd or not self.disable_moment_matching
        need_real_rgb = return_real_rgb or need_target_features
        with torch.no_grad():
            rgb_tgt = self._decode(z_tgt) if need_real_rgb else None
            if r4_rgb_target is not None:
                rgb_tgt = r4_rgb_target.to(device=rgb_tgt.device, dtype=rgb_tgt.dtype).clamp(0.0, 1.0)
                if rgb_tgt.ndim != 4 or rgb_tgt.shape[0] != B or rgb_tgt.shape[1] != 3:
                    raise ValueError("R4 raw RGB target must have shape [batch,3,height,width]")
            rgb_src = self._decode(z_src) if not disable_gss else None
            self.pixel.layers.clear()
            tgt_f = None
            tgt_t = ()
            if need_target_features and self.pixel.vgg is not None:
                with self._autocast():
                    tgt_f = self.pixel.vgg(rgb_tgt.float(), multi_scale=False).float()
                if not disable_swd:
                    tgt_t = tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2)
                                  for x in self.pixel.layers)
            self.pixel.layers.clear()
            with self._autocast():
                cnx_tgt = None if disable_swd or self.swd_ext is None else self.swd_ext.extract_tokens(rgb_tgt)
                r42_src = None if disable_gss else self.vgg_ro.forward_gray_r42(rgb_src).float()
            if disable_swd:
                self.pixel.layers.clear()
            rgb_a = rgb_b = None
            vgg_a = vgg_b = None
            tokens_a = tokens_b = None
            if r4_endpoint_sample is not None:
                if r4_endpoint_a is not None or r4_endpoint_b is not None or r4_alpha is not None:
                    raise ValueError("R4 sampled endpoint cannot be combined with barycenter endpoints")
                rgb_a = self._decode(r4_endpoint_sample)
                self.pixel.layers.clear()
                vgg_a = None
                if (not disable_swd or not self.disable_moment_matching) and self.pixel.vgg is not None:
                    with self._autocast():
                        vgg_a = self.pixel.vgg(rgb_a.float(), multi_scale=False).float()
                tok_a = (() if disable_swd else
                         tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2)
                               for x in self.pixel.layers))
                self.pixel.layers.clear()
                with self._autocast():
                    tok_cnx_a = None if disable_swd or self.swd_ext is None else self.swd_ext.extract_tokens(rgb_a)
                if disable_swd:
                    self.pixel.layers.clear()
                tokens_a = (tok_a, tok_cnx_a)
            elif r4_endpoint_a is not None or r4_endpoint_b is not None or r4_alpha is not None:
                if r4_endpoint_a is None or r4_endpoint_b is None or r4_alpha is None:
                    raise ValueError("R4 endpoint barycenter requires both endpoints and alpha")
                rgb_a = self._decode(r4_endpoint_a)
                rgb_b = self._decode(r4_endpoint_b)
                self.pixel.layers.clear()
                vgg_a = None
                if (not disable_swd or not self.disable_moment_matching) and self.pixel.vgg is not None:
                    with self._autocast():
                        vgg_a = self.pixel.vgg(rgb_a.float(), multi_scale=False).float()
                tok_a = (() if disable_swd else
                         tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2)
                               for x in self.pixel.layers))
                self.pixel.layers.clear()
                with self._autocast():
                    tok_cnx_a = None if disable_swd or self.swd_ext is None else self.swd_ext.extract_tokens(rgb_a)
                self.pixel.layers.clear()
                vgg_b = None
                if (not disable_swd or not self.disable_moment_matching) and self.pixel.vgg is not None:
                    with self._autocast():
                        vgg_b = self.pixel.vgg(rgb_b.float(), multi_scale=False).float()
                tok_b = (() if disable_swd else
                         tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2)
                               for x in self.pixel.layers))
                self.pixel.layers.clear()
                with self._autocast():
                    tok_cnx_b = None if disable_swd or self.swd_ext is None else self.swd_ext.extract_tokens(rgb_b)
                if disable_swd:
                    self.pixel.layers.clear()
                tokens_a = (tok_a, tok_cnx_a)
                tokens_b = (tok_b, tok_cnx_b)

        def texture_terms(target_features, target_tokens, target_cnx):
            if self.disable_moment_matching:
                mom = torch.zeros(B, device=rgb_pred.device, dtype=rgb_pred.dtype)
            elif target_features is not None:
                mom = F.smooth_l1_loss((cur_f - target_features) / self.pixel.scale,
                                       torch.zeros_like(cur_f), beta=0.20, reduction="none").mean(dim=1)
            else:
                mom = torch.zeros(B, device=rgb_pred.device, dtype=rgb_pred.dtype)
            if disable_swd:
                vgg_swd = cnx_swd = torch.zeros_like(mom)
            else:
                vgg_swd = sum(
                    ((a @ p).sort(dim=1).values - (b @ p).sort(dim=1).values).abs().mean(dim=(1, 2))
                    for a, b, p in zip(cur_t, target_tokens, proj)
                ) / len(proj)
                cnx_swd = (
                    1.1 * sliced_wasserstein_1d(cnx_cur["rgb"].float(), target_cnx["rgb"].float(), self.swd_ext.p_rgb)
                    + 0.35 * sliced_wasserstein_1d(cnx_cur["s1"].float(), target_cnx["s1"].float(), self.swd_ext.p_s1)
                    + 0.45 * sliced_wasserstein_1d(cnx_cur["s2"].float(), target_cnx["s2"].float(), self.swd_ext.p_s2)
                    + 0.55 * sliced_wasserstein_1d(cnx_cur["s3"].float(), target_cnx["s3"].float(), self.swd_ext.p_s3)
                )
            return mom, vgg_swd, cnx_swd

        if r4_endpoint_sample is not None:
            mom_orig, vgg_orig, cnx_orig = texture_terms(tgt_f, tgt_t, cnx_tgt)
            mom_a, vgg_a_ps, cnx_a = texture_terms(vgg_a, tokens_a[0], tokens_a[1])
            active = r4_bary_mask.to(device=rgb_pred.device, dtype=torch.bool).flatten()
            mom_ps = torch.where(active, mom_a, mom_orig)
            vgg_swd_ps = torch.where(active, vgg_a_ps, vgg_orig)
            cnx_swd_ps = torch.where(active, cnx_a, cnx_orig)
        elif r4_endpoint_a is None:
            mom_ps, vgg_swd_ps, cnx_swd_ps = texture_terms(tgt_f, tgt_t, cnx_tgt)
        else:
            mom_interp, vgg_interp, cnx_interp = texture_terms(tgt_f, tgt_t, cnx_tgt)
            mom_a, vgg_a_ps, cnx_a = texture_terms(vgg_a, tokens_a[0], tokens_a[1])
            mom_b, vgg_b_ps, cnx_b = texture_terms(vgg_b, tokens_b[0], tokens_b[1])
            bary_alpha = r4_alpha.to(device=rgb_pred.device, dtype=rgb_pred.dtype).flatten().clamp(0.0, 1.0)
            is_mid = (r4_bary_mask.to(device=bary_alpha.device).bool().flatten()
                      if r4_bary_mask is not None else bary_alpha > 0)
            def mix_bary(original, endpoint_a, endpoint_b):
                bary = (1.0 - bary_alpha) * endpoint_a + bary_alpha * endpoint_b
                return torch.where(is_mid, bary, original)
            mom_ps = mix_bary(mom_interp, mom_a, mom_b)
            vgg_swd_ps = mix_bary(vgg_interp, vgg_a_ps, vgg_b_ps)
            cnx_swd_ps = mix_bary(cnx_interp, cnx_a, cnx_b)

        # TTO2 structural lock strictly on cross-style tasks (weighted by active strength)
        cross_w = (~same_mask).float() * (levels > 0.15).float()
        if disable_gss:
            gss_ps = torch.zeros(B, device=rgb_pred.device, dtype=rgb_pred.dtype)
        else:
            a16 = F.normalize(F.adaptive_avg_pool2d(r42_cur, 16).flatten(2), dim=1)
            b16 = F.normalize(F.adaptive_avg_pool2d(r42_src, 16).flatten(2), dim=1)
            gss_ps = F.smooth_l1_loss(
                torch.bmm(a16.transpose(1, 2), a16), torch.bmm(b16.transpose(1, 2), b16), beta=0.05, reduction="none"
            ).mean(dim=(1, 2))
        lcn_ps = (torch.zeros_like(gss_ps) if self.disable_lcn else
                  latent_lcn_cost(z_pred, z_src, self.w_luma, self.b_luma))

        style_ps = float(style_scale) * (w_mom * mom_ps +
                                          (0.0 if disable_swd else w_vgg_swd * vgg_swd_ps + w_cnx_swd * cnx_swd_ps))
        if sample_weights is not None:
            style_ps = style_ps * sample_weights.to(style_ps.device, dtype=style_ps.dtype)
        lcn_coeff = (w_lcn.to(device=lcn_ps.device, dtype=lcn_ps.dtype).flatten()
                     if torch.is_tensor(w_lcn) else float(w_lcn))
        struct_ps = cross_w * (w_gss * gss_ps + lcn_coeff * lcn_ps)
        return (style_ps + struct_ps).mean(), rgb_pred, (rgb_tgt if return_real_rgb else None), (gss_ps * cross_w).mean().detach()


class _SpectralProjHead(nn.Module):
    """Lightweight spectral-normed spatial+class-projection discriminator on a 64-ch projected map."""

    def __init__(self, in_ch: int = 64, width: int = 96, n_styles: int = 5):
        super().__init__()
        sn = torch.nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(in_ch, width, 3, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(width, width, 3, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.rf_conv = sn(nn.Conv2d(width, 1, 3, padding=1))
        self.embed = sn(nn.Embedding(n_styles, width))

    def forward(self, x: torch.Tensor, tid: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        rf = self.rf_conv(h).mean(dim=(1, 2, 3))
        proj = (self.embed(tid) * h.mean(dim=(2, 3))).sum(dim=1)
        return rf + proj


class ProjectedMultiScaleD(nn.Module):
    """Multi-scale Projected Discriminator over frozen VGG-16 + ConvNeXt-Tiny features (referee-free)."""

    _SPECS = (
        ("vgg_s2", 128, 32),
        ("vgg_s3", 256, 16),
        ("vgg_s4", 512, 16),
        ("cnx_s1", 96, 32),
        ("cnx_s2", 192, 16),
        ("cnx_s3", 384, 16),
    )

    def __init__(self, seed: int = SEED_TRAIN + 303, *, include_vgg: bool = True,
                 include_cnx: bool = True):
        super().__init__()
        self.specs = tuple(row for row in self._SPECS
                           if (include_vgg or not row[0].startswith("vgg_"))
                           and (include_cnx or not row[0].startswith("cnx_")))
        if not self.specs:
            raise ValueError("discriminator requires at least one active feature head")
        g = torch.Generator().manual_seed(seed)
        self.heads = nn.ModuleDict()
        for name, c_dim, _ in self.specs:
            q, _ = torch.linalg.qr(torch.randn(c_dim, 64, generator=g), mode="reduced")
            self.register_buffer(f"proj_{name}", q)
            self.heads[name] = _SpectralProjHead(64, 96, n_styles=5)

    def forward(self, feats: dict[str, torch.Tensor], tid: torch.Tensor) -> torch.Tensor:
        scores = []
        for name, _, size in self.specs:
            f = F.adaptive_avg_pool2d(feats[name].float(), size)
            proj = getattr(self, f"proj_{name}")
            p = torch.einsum("bchw,cd->bdhw", f, proj)
            scores.append(self.heads[name](p, tid))
        return torch.stack(scores, dim=0).mean(dim=0)


class _DuelPerceptualCritic:
    """Shared referee-free S10-BF16 pixel loss: ConvNeXt+VGG Patch-SWD + Oklab moments + TTO2 struct shield."""

    def __init__(self, v18_luma: dict, device: str = "cuda", *, precision: str = "bfloat16",
                 convnext_path: Path | None = None, vgg16_path: Path | None = None,
                 s10_path: Path | None = None, share_frozen_features: bool = False,
                 disable_patch_swd: bool = False, disable_moment_matching: bool = False,
                 disable_gss: bool = False, include_vgg_discriminator: bool = True,
                 include_cnx_discriminator: bool = True, disable_lcn: bool = False,
                 luma_projection: dict | None = None, include_pixel_vgg: bool = True):
        self.device = device
        if precision not in {"bfloat16", "float32"}:
            raise ValueError(f"unsupported critic precision: {precision}")
        self.precision = precision
        self.disable_patch_swd = bool(disable_patch_swd)
        self.disable_swd = self.disable_patch_swd  # Legacy internal alias; moments are controlled separately.
        self.disable_moment_matching = bool(disable_moment_matching)
        self.disable_gss = bool(disable_gss)
        self.disable_lcn = bool(disable_lcn)
        self.include_vgg_discriminator = bool(include_vgg_discriminator)
        self.include_cnx_discriminator = bool(include_cnx_discriminator)
        self.include_gss = not self.disable_gss
        self.include_pixel_vgg = bool(include_pixel_vgg)
        self.pixel = PixelBridgeV28(device=device, precision=precision,
                                    s10_path=s10_path, vgg16_path=vgg16_path,
                                    capture_tokens=not self.disable_patch_swd,
                                    include_vgg=self.include_pixel_vgg)
        self.vgg_ro = (FrozenVGG16Rollout(
            features=self.pixel.vgg if share_frozen_features else None
        ).to(device).eval().requires_grad_(False)
                       if include_vgg_discriminator or self.include_gss else None)
        if self.disable_patch_swd:
            if self.include_cnx_discriminator:
                self.cnext = load_convnext_tiny_offline(device, checkpoint_path=convnext_path)[:6]
                self.cnext.eval().requires_grad_(False)
                # This critic is a plain helper, not nn.Module; store device-local constants directly.
                self.cnx_mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
                self.cnx_std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
            else:
                self.cnext = None
                self.cnx_mean = self.cnx_std = None
            if self.vgg_ro is not None:
                if self.pixel.vgg is not None:
                    self.vgg_ro.s1 = self.pixel.vgg.s1
                    self.vgg_ro.s2 = self.pixel.vgg.s2
                    self.vgg_ro.s3 = self.pixel.vgg.s3
            self.swd_ext = None
        else:
            self.cnext = None
            self.swd_ext = MultiScalePatchSWDExtractor(n_slices=64, seed=SEED_TRAIN + 404,
                                                        convnext_path=convnext_path).to(device).eval().requires_grad_(False)
        if not self.disable_lcn:
            luma_projection = v18_luma if luma_projection is None else luma_projection
            self.w_luma = luma_projection["w"].to(device).float()
            self.b_luma = luma_projection["b"].to(device).float()

    def _autocast(self):
        if self.precision == "bfloat16":
            return bf16_autocast(self.device)
        return torch.autocast("cuda", enabled=False)

    def _decode_dtype(self):
        return torch.bfloat16 if self.precision == "bfloat16" else torch.float32

    def set_moment_scale(self, zs_samples: torch.Tensor) -> None:
        with torch.no_grad():
            if self.disable_moment_matching:
                return
            xx = torch.cat([
                self.pixel.encode(zs_samples[i:i + 4].to(self.device).float(), False)[0]
                for i in range(0, len(zs_samples), 4)
            ])
            self.pixel.scale = xx.std(0, unbiased=False).clamp_min(0.03)

    def _decode(self, z: torch.Tensor) -> torch.Tensor:
        return decode_s10(self.pixel.decoder, z, dtype=self._decode_dtype(), batch=len(z),
                          enable_grad=torch.is_grad_enabled(), output_cpu=False).clamp(0.0, 1.0)

    def extract_d_feats(self, rgb01: torch.Tensor) -> dict[str, torch.Tensor]:
        with self._autocast():
            if self.include_vgg_discriminator:
                _, f2, f3, f4 = self.vgg_ro.forward_style(rgb01)
                fgg = {"vgg_s2": f2, "vgg_s3": f3, "vgg_s4": f4}
            else:
                fgg = {}
            if self.include_cnx_discriminator:
                x = F.interpolate(rgb01.float(), size=(256, 256), mode="bilinear", align_corners=False)
                if self.disable_patch_swd:
                    x = (x - self.cnx_mean.to(x.device)) / self.cnx_std.to(x.device)
                    f1 = self.cnext[:2](x)
                    c2 = self.cnext[2:4](f1)
                    c3 = self.cnext[4:6](c2)
                else:
                    x = (x - self.swd_ext.im_mean) / self.swd_ext.im_std
                    f1 = self.swd_ext.s1(x)
                    c2 = self.swd_ext.s2(f1)
                    c3 = self.swd_ext.s3(c2)
                fcnx = {"cnx_s1": f1, "cnx_s2": c2, "cnx_s3": c3}
            else:
                fcnx = {}
        return {**fgg, **fcnx}

    def compute_pixel_and_struct(
        self,
        z_pred: torch.Tensor,
        z_tgt: torch.Tensor,
        z_src: torch.Tensor,
        same_mask: torch.Tensor,
        levels: torch.Tensor,
        proj: tuple[torch.Tensor, ...],
        *,
        sample_weights: torch.Tensor | None = None,
        disable_swd: bool | None = None,
        disable_patch_swd: bool | None = None,
        disable_gss: bool | None = None,
        return_real_rgb: bool = True,
        w_mom: float = 0.25,
        w_vgg_swd: float = 0.22,
        w_cnx_swd: float = 0.28,
        w_gss: float = 1.4,
        w_lcn: float = 1.6,
        style_scale: float = 1.0,
        r4_endpoint_a: torch.Tensor | None = None,
        r4_endpoint_b: torch.Tensor | None = None,
        r4_endpoint_sample: torch.Tensor | None = None,
        r4_alpha: torch.Tensor | None = None,
        r4_bary_mask: torch.Tensor | None = None,
        r4_rgb_target: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns total pixel/structure loss; optional R4 texture target is per-image endpoint barycenter."""
        B = len(z_pred)
        if r4_endpoint_sample is not None and r4_bary_mask is None:
            raise ValueError("R4 sampled endpoint requires an explicit active mask")
        disable_patch_swd = bool(self.disable_patch_swd if disable_patch_swd is None else disable_patch_swd)
        if disable_swd is not None:  # Legacy caller keyword now affects Patch-SWD only.
            disable_patch_swd = disable_patch_swd or bool(disable_swd)
        disable_swd = disable_patch_swd
        disable_gss = bool(self.disable_gss if disable_gss is None else disable_gss)
        rgb_pred = self._decode(z_pred)
        self.pixel.layers.clear()
        cur_f = None
        cur_t = ()
        if (not disable_swd or not self.disable_moment_matching) and self.pixel.vgg is not None:
            with self._autocast():
                cur_f = self.pixel.vgg(rgb_pred.float(), multi_scale=False).float()
            if not disable_swd:
                cur_t = tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2)
                              for x in self.pixel.layers)
        self.pixel.layers.clear()

        with self._autocast():
            cnx_cur = None if disable_swd or self.swd_ext is None else self.swd_ext.extract_tokens(rgb_pred)
            r42_cur = None if disable_gss else self.vgg_ro.forward_gray_r42(rgb_pred).float()
            if disable_swd:
                self.pixel.layers.clear()

        need_target_features = not disable_swd or not self.disable_moment_matching
        need_real_rgb = return_real_rgb or need_target_features
        with torch.no_grad():
            rgb_tgt = self._decode(z_tgt) if need_real_rgb else None
            if r4_rgb_target is not None:
                rgb_tgt = r4_rgb_target.to(device=rgb_tgt.device, dtype=rgb_tgt.dtype).clamp(0.0, 1.0)
                if rgb_tgt.ndim != 4 or rgb_tgt.shape[0] != B or rgb_tgt.shape[1] != 3:
                    raise ValueError("R4 raw RGB target must have shape [batch,3,height,width]")
            rgb_src = self._decode(z_src) if not disable_gss else None
            self.pixel.layers.clear()
            tgt_f = None
            tgt_t = ()
            if need_target_features and self.pixel.vgg is not None:
                with self._autocast():
                    tgt_f = self.pixel.vgg(rgb_tgt.float(), multi_scale=False).float()
                if not disable_swd:
                    tgt_t = tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2)
                                  for x in self.pixel.layers)
            self.pixel.layers.clear()
            with self._autocast():
                cnx_tgt = None if disable_swd or self.swd_ext is None else self.swd_ext.extract_tokens(rgb_tgt)
                r42_src = None if disable_gss else self.vgg_ro.forward_gray_r42(rgb_src).float()
            if disable_swd:
                self.pixel.layers.clear()
            rgb_a = rgb_b = None
            vgg_a = vgg_b = None
            tokens_a = tokens_b = None
            if r4_endpoint_sample is not None:
                if r4_endpoint_a is not None or r4_endpoint_b is not None or r4_alpha is not None:
                    raise ValueError("R4 sampled endpoint cannot be combined with barycenter endpoints")
                rgb_a = self._decode(r4_endpoint_sample)
                self.pixel.layers.clear()
                vgg_a = None
                if (not disable_swd or not self.disable_moment_matching) and self.pixel.vgg is not None:
                    with self._autocast():
                        vgg_a = self.pixel.vgg(rgb_a.float(), multi_scale=False).float()
                tok_a = (() if disable_swd else
                         tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2)
                               for x in self.pixel.layers))
                self.pixel.layers.clear()
                with self._autocast():
                    tok_cnx_a = None if disable_swd or self.swd_ext is None else self.swd_ext.extract_tokens(rgb_a)
                if disable_swd:
                    self.pixel.layers.clear()
                tokens_a = (tok_a, tok_cnx_a)
            elif r4_endpoint_a is not None or r4_endpoint_b is not None or r4_alpha is not None:
                if r4_endpoint_a is None or r4_endpoint_b is None or r4_alpha is None:
                    raise ValueError("R4 endpoint barycenter requires both endpoints and alpha")
                rgb_a = self._decode(r4_endpoint_a)
                rgb_b = self._decode(r4_endpoint_b)
                self.pixel.layers.clear()
                vgg_a = None
                if (not disable_swd or not self.disable_moment_matching) and self.pixel.vgg is not None:
                    with self._autocast():
                        vgg_a = self.pixel.vgg(rgb_a.float(), multi_scale=False).float()
                tok_a = (() if disable_swd else
                         tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2)
                               for x in self.pixel.layers))
                self.pixel.layers.clear()
                with self._autocast():
                    tok_cnx_a = None if disable_swd or self.swd_ext is None else self.swd_ext.extract_tokens(rgb_a)
                self.pixel.layers.clear()
                vgg_b = None
                if (not disable_swd or not self.disable_moment_matching) and self.pixel.vgg is not None:
                    with self._autocast():
                        vgg_b = self.pixel.vgg(rgb_b.float(), multi_scale=False).float()
                tok_b = (() if disable_swd else
                         tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2)
                               for x in self.pixel.layers))
                self.pixel.layers.clear()
                with self._autocast():
                    tok_cnx_b = None if disable_swd or self.swd_ext is None else self.swd_ext.extract_tokens(rgb_b)
                if disable_swd:
                    self.pixel.layers.clear()
                tokens_a = (tok_a, tok_cnx_a)
                tokens_b = (tok_b, tok_cnx_b)

        def texture_terms(target_features, target_tokens, target_cnx):
            if self.disable_moment_matching:
                mom = torch.zeros(B, device=rgb_pred.device, dtype=rgb_pred.dtype)
            elif target_features is not None:
                mom = F.smooth_l1_loss((cur_f - target_features) / self.pixel.scale,
                                       torch.zeros_like(cur_f), beta=0.20, reduction="none").mean(dim=1)
            else:
                mom = torch.zeros(B, device=rgb_pred.device, dtype=rgb_pred.dtype)
            if disable_swd:
                vgg_swd = cnx_swd = torch.zeros_like(mom)
            else:
                vgg_swd = sum(
                    ((a @ p).sort(dim=1).values - (b @ p).sort(dim=1).values).abs().mean(dim=(1, 2))
                    for a, b, p in zip(cur_t, target_tokens, proj)
                ) / len(proj)
                cnx_swd = (
                    1.1 * sliced_wasserstein_1d(cnx_cur["rgb"].float(), target_cnx["rgb"].float(), self.swd_ext.p_rgb)
                    + 0.35 * sliced_wasserstein_1d(cnx_cur["s1"].float(), target_cnx["s1"].float(), self.swd_ext.p_s1)
                    + 0.45 * sliced_wasserstein_1d(cnx_cur["s2"].float(), target_cnx["s2"].float(), self.swd_ext.p_s2)
                    + 0.55 * sliced_wasserstein_1d(cnx_cur["s3"].float(), target_cnx["s3"].float(), self.swd_ext.p_s3)
                )
            return mom, vgg_swd, cnx_swd

        if r4_endpoint_sample is not None:
            mom_orig, vgg_orig, cnx_orig = texture_terms(tgt_f, tgt_t, cnx_tgt)
            mom_a, vgg_a_ps, cnx_a = texture_terms(vgg_a, tokens_a[0], tokens_a[1])
            active = r4_bary_mask.to(device=rgb_pred.device, dtype=torch.bool).flatten()
            mom_ps = torch.where(active, mom_a, mom_orig)
            vgg_swd_ps = torch.where(active, vgg_a_ps, vgg_orig)
            cnx_swd_ps = torch.where(active, cnx_a, cnx_orig)
        elif r4_endpoint_a is None:
            mom_ps, vgg_swd_ps, cnx_swd_ps = texture_terms(tgt_f, tgt_t, cnx_tgt)
        else:
            mom_interp, vgg_interp, cnx_interp = texture_terms(tgt_f, tgt_t, cnx_tgt)
            mom_a, vgg_a_ps, cnx_a = texture_terms(vgg_a, tokens_a[0], tokens_a[1])
            mom_b, vgg_b_ps, cnx_b = texture_terms(vgg_b, tokens_b[0], tokens_b[1])
            bary_alpha = r4_alpha.to(device=rgb_pred.device, dtype=rgb_pred.dtype).flatten().clamp(0.0, 1.0)
            is_mid = (r4_bary_mask.to(device=bary_alpha.device).bool().flatten()
                      if r4_bary_mask is not None else bary_alpha > 0)
            def mix_bary(original, endpoint_a, endpoint_b):
                bary = (1.0 - bary_alpha) * endpoint_a + bary_alpha * endpoint_b
                return torch.where(is_mid, bary, original)
            mom_ps = mix_bary(mom_interp, mom_a, mom_b)
            vgg_swd_ps = mix_bary(vgg_interp, vgg_a_ps, vgg_b_ps)
            cnx_swd_ps = mix_bary(cnx_interp, cnx_a, cnx_b)

        # TTO2 structural lock strictly on cross-style tasks (weighted by active strength)
        cross_w = (~same_mask).float() * (levels > 0.15).float()
        if disable_gss:
            gss_ps = torch.zeros(B, device=rgb_pred.device, dtype=rgb_pred.dtype)
        else:
            a16 = F.normalize(F.adaptive_avg_pool2d(r42_cur, 16).flatten(2), dim=1)
            b16 = F.normalize(F.adaptive_avg_pool2d(r42_src, 16).flatten(2), dim=1)
            gss_ps = F.smooth_l1_loss(
                torch.bmm(a16.transpose(1, 2), a16), torch.bmm(b16.transpose(1, 2), b16), beta=0.05, reduction="none"
            ).mean(dim=(1, 2))
        lcn_ps = (torch.zeros_like(gss_ps) if self.disable_lcn else
                  latent_lcn_cost(z_pred, z_src, self.w_luma, self.b_luma))

        style_ps = float(style_scale) * (w_mom * mom_ps +
                                          (0.0 if disable_swd else w_vgg_swd * vgg_swd_ps + w_cnx_swd * cnx_swd_ps))
        if sample_weights is not None:
            style_ps = style_ps * sample_weights.to(style_ps.device, dtype=style_ps.dtype)
        lcn_coeff = (w_lcn.to(device=lcn_ps.device, dtype=lcn_ps.dtype).flatten()
                     if torch.is_tensor(w_lcn) else float(w_lcn))
        struct_ps = cross_w * (w_gss * gss_ps + lcn_coeff * lcn_ps)
        return (style_ps + struct_ps).mean(), rgb_pred, (rgb_tgt if return_real_rgb else None), (gss_ps * cross_w).mean().detach()
