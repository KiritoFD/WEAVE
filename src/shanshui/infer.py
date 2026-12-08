"""Lightweight batch=1 local Shan-shui inference engine (P-Core, optional E-Core / E->A3->P)."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

from exp.v20.slf_flow import project_latent_y16_lcn
from exp.v21.stiefel_ref_cache import stiefel_polar_quotient
from exp.v25.r14_e2e_benchmark import A0_ENC_CKPT, _SD_VAE_CFG, load_a0_encoder
from exp.v32_nodino.cnx_layout import ConvNeXtTinyStage3Extractor, match_cnx_k8_submode
from exp.v33_semantic_control.models import integrate_v33_trajectory
from exp.v35_final import build_pcore_startpoint
from exp.v35_final.common import load_pcore_v35, make_v35_schedule
from src.model.student import build_student_model
from src.shanshui import REPO, collect_images, resolve_repo_path
from src.utils import decode_s10, load_s10_decoder
from src.utils.runtime import sanitize_cuda_env
from src.utils.structure import rgb_to_structure_64

PRESET_DIR_REL = "Shanshui/test/content"
_SCENIC_LABELS = (
    ("beiyue", "北岳"),
    ("changjiang", "长江"),
    ("hengshan", "衡山"),
    ("huangshan", "黄山"),
    ("lusahn", "庐山"),
    ("lushan", "庐山"),
    ("taishan", "泰山"),
    ("yandangshan", "雁荡山"),
)


def _format_preset_title(idx: int, stem: str) -> str:
    low = stem.lower()
    for pref, zh in _SCENIC_LABELS:
        if low.startswith(pref):
            suffix = stem[len(pref):]
            return f"{idx:02d} · {zh} {suffix}"
    return f"{idx:02d} · {stem}"


def compute_pcore_params(strength: float) -> dict[str, float]:
    """Map unified [0, 1] knob strength cleanly onto V35 P-only schedule (tau0 + sv guidance)."""
    s = max(0.0, min(1.0, float(strength)))
    if s <= 0.0:
        return {"tau0": 1.0, "sv": 0.0, "ws": 1.0, "wc": 1.0, "wsp": 0.0, "rescale_phi": 0.0, "gamma": 1.0, "lscale": 1.0}
    sv = round(0.65 + 0.50 * s, 3)
    kw = make_v35_schedule(sv, ws_mul=1.0, wc_mul=1.2, dtau0=0.0)
    kw.pop("draft_lambda", None)
    # Match validated P-only regime: strength 0.44 -> tau0=0.55, 0.67 -> tau0=0.45, 0.89 -> tau0=0.35
    kw["tau0"] = round(max(0.25, min(0.75, 0.75 - 0.45 * s)), 3)
    kw["sv"] = sv
    return {k: float(v) for k, v in kw.items()}


def _postprocess_ink_wash_gray(img: Image.Image) -> Image.Image:
    """Desaturate ink_wash output to pure monochrome ink with clean paper-white stretch."""
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    lo, hi = np.percentile(gray, (2.0, 96.0))
    scaled = np.clip((gray - lo) / max(1.0, hi - lo), 0.0, 1.0)
    u8 = np.clip((scaled ** 1.12) * 255.0, 0.0, 255.0).round().astype(np.uint8)
    return Image.fromarray(np.stack([u8, u8, u8], axis=-1))


def _resolve_device(device: str) -> str:
    req = str(device or "auto").strip().lower()
    if req == "cpu":
        return "cpu"
    if req in {"cuda", "gpu"}:
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if req.startswith("cuda:"):
        return req if torch.cuda.is_available() else "cpu"
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _configure_cpu_runtime(cpu_threads: int | None = None) -> int:
    """Select an optimal intra-op thread count without cross-NUMA thrashing."""
    env_nt = os.environ.get("SHANSHUI_CPU_THREADS", "").strip()
    if cpu_threads is not None and int(cpu_threads) > 0:
        nt = int(cpu_threads)
    elif env_nt.isdigit() and int(env_nt) > 0:
        nt = int(env_nt)
    else:
        logical = os.cpu_count() or 8
        nt = min(32, max(4, logical // 2 if logical >= 8 else logical))
    torch.set_num_threads(nt)
    return nt


def _rgb512_from_pil(img: Image.Image) -> tuple[Image.Image, str]:
    rgb512 = img.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)
    sha = hashlib.sha256(rgb512.tobytes()).hexdigest()
    return rgb512, sha


class ShanshuiEngine:
    """Single-image (batch=1, 512x512) Shan-shui inference engine (GPU <1GB VRAM or tuned FP32 CPU)."""

    _LRU_CAP = 16

    def __init__(
        self,
        config_path: str | Path = "configs/training/shanshui_v35_swd_off.json",
        *,
        device: str = "auto",
        cpu_threads: int | None = None,
    ) -> None:
        sanitize_cuda_env()
        self.device = _resolve_device(device)
        self.is_cuda = self.device.startswith("cuda")
        self.cpu_threads = None if self.is_cuda else _configure_cpu_runtime(cpu_threads)
        if self.is_cuda:
            torch.cuda.set_device(self.device)
            torch.empty(1, device=self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

        out_dir = REPO / "runs/shanshui_v35"
        cfg: dict[str, Any] = {}
        if (REPO / config_path).is_file():
            import json
            cfg = json.loads((REPO / config_path).read_text(encoding="utf-8"))
            out_dir = resolve_repo_path(cfg["output_dir"])
            tiny_path = resolve_repo_path(cfg["assets"]["tiny_tensors"])
        else:
            tiny_path = REPO / "runs/v35_final/cache/v35_tiny_tensors.pt"

        cfg_styles = [str(s) for s in cfg.get("styles", [])]
        self.supports_multistyle = len(cfg_styles) == 3
        self.styles = cfg_styles if self.supports_multistyle else ["ink_wash", "light_crimson", "blue_green"]

        pcore_candidates = (
            [out_dir / "pcore" / "pcore_substyles_final.pt", out_dir / "pcore" / "pcore_shanshui_final.pt"]
            if self.supports_multistyle
            else [out_dir / "pcore" / "pcore_shanshui_final.pt"]
        )
        assets_candidates = (
            [out_dir / "cache" / "substyles_cache.pt", out_dir / "cache" / "shanshui_infer_assets.pt"]
            if self.supports_multistyle
            else [out_dir / "cache" / "shanshui_infer_assets.pt"]
        )
        ecore_candidates = (
            [out_dir / "ecore" / "ecore_substyles_final.pt", out_dir / "ecore" / "ecore_shanshui_final.pt"]
            if self.supports_multistyle
            else [out_dir / "ecore" / "ecore_shanshui_final.pt"]
        )

        pcore_path = next((p for p in pcore_candidates if p.is_file()), pcore_candidates[0])
        assets_path = next((p for p in assets_candidates if p.is_file()), assets_candidates[0])
        ecore_path = next((p for p in ecore_candidates if p.is_file()), ecore_candidates[0])
        if not pcore_path.is_file():
            raise FileNotFoundError(f"Missing P-Core checkpoint: {pcore_path}")
        if not assets_path.is_file():
            raise FileNotFoundError(f"Missing inference assets bundle: {assets_path}")

        assets = torch.load(assets_path, map_location="cpu", weights_only=False)
        tiny = torch.load(tiny_path, map_location="cpu", weights_only=False)

        self.tid_slot = int(assets.get("tid_slot", 0))
        self.tid_t = torch.tensor([self.tid_slot], dtype=torch.long, device=self.device)
        self.w_stiefel = tiny["W_stiefel_cnx"].to(self.device).float()
        self.w_luma = assets["luma_proj"]["w"].to(self.device).float()
        self.b_luma = assets["luma_proj"]["b"].to(self.device).float()
        self.a3_priors = {k: v.to(self.device).float() for k, v in assets["a3_priors"].items()}
        self.sh_bank = {k: v.to(self.device) for k, v in assets["shanshui_bank"].items()}

        if self.is_cuda:
            self.a0_dtype = torch.float16
            self.s10_dtype = torch.float16
            self.a0 = load_a0_encoder(self.device)
            self.s10 = load_s10_decoder(self.device, dtype=torch.float16)
        else:
            from diffusers import AutoencoderKL
            self.a0_dtype = torch.float32
            self.s10_dtype = torch.float32
            vae = AutoencoderKL.from_config(_SD_VAE_CFG).eval()
            vae.load_state_dict(torch.load(A0_ENC_CKPT, map_location="cpu", weights_only=False)["state_dict"], strict=False)
            for p in vae.parameters():
                p.requires_grad_(False)
            self.a0 = vae
            # S10 benefits significantly from channels_last on CPU (1.30s -> 0.94s); A0 stays contiguous (1.79s vs 2.09s).
            self.s10 = load_s10_decoder("cpu", dtype=torch.float32).to(memory_format=torch.channels_last)

        self.cnx = ConvNeXtTinyStage3Extractor(device=self.device).eval()
        self.pcore, _ = load_pcore_v35(pcore_path, device=self.device)
        if not self.is_cuda:
            self.pcore = self.pcore.to(memory_format=torch.channels_last)
        self.pcore_name = pcore_path.name

        self.ecore = None
        self.ec_raw_stats = None
        self.ec_priors = None
        self.ecore_path = ecore_path
        self._try_load_ecore()

        self.preset_cache_path = out_dir / "cache" / "preset_cache.pt"
        self._preset_cache: dict[str, dict[str, Any]] = {}
        self._preset_by_sha: dict[str, dict[str, Any]] = {}
        self._lru_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._load_preset_cache(self.preset_cache_path)
        self._lock = threading.Lock()

    def _load_preset_cache(self, path: Path) -> None:
        if not path.is_file():
            return
        payload = torch.load(path, map_location="cpu", weights_only=False)
        by_preset = payload.get("by_preset", {})
        self._preset_cache = dict(by_preset)
        self._preset_by_sha = {
            str(entry["sha256"]): entry for entry in self._preset_cache.values() if "sha256" in entry
        }

    def has_cached_preset(self, preset_id: str | None) -> bool:
        return bool(preset_id and preset_id in self._preset_cache)

    def _encode_features(self, rgb512: Image.Image) -> dict[str, Any]:
        arr = np.asarray(rgb512, dtype=np.float32) / 255.0
        xb = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        xb_a0 = xb.to(self.a0_dtype) * 2.0 - 1.0
        zb = (self.a0.encode(xb_a0).latent_dist.mean * 0.18215).float()
        y16 = project_latent_y16_lcn(zb, self.w_luma, self.b_luma)
        p16 = self.cnx.extract_gray_layout(xb)
        q32 = stiefel_polar_quotient(p16, self.w_stiefel)
        c64 = rgb_to_structure_64(xb).float()
        if self.supports_multistyle:
            u_by_style = {
                sk: match_cnx_k8_submode(p16, torch.tensor([idx], dtype=torch.long, device=self.device), self.sh_bank).cpu()
                for idx, sk in enumerate(self.styles)
            }
        else:
            u_by_style = {"_default": match_cnx_k8_submode(p16, self.tid_t, self.sh_bank).cpu()}
        return {
            "zb": zb.cpu(),
            "y16": y16.cpu(),
            "q32": q32.cpu(),
            "c64": c64.cpu(),
            "u_by_style": u_by_style,
        }

    @torch.inference_mode()
    def build_preset_cache(self, cache_path: Path | None = None) -> Path:
        """Pre-encode all preset scenic photos (zb, y16, q32, c64, K=8 submodes) into one compact cache."""
        target = Path(cache_path) if cache_path is not None else self.preset_cache_path
        target.parent.mkdir(parents=True, exist_ok=True)
        by_preset: dict[str, dict[str, Any]] = {}
        for item in self.available_presets():
            with Image.open(item["path"]) as im:
                rgb512, sha = _rgb512_from_pil(im)
            feats = self._encode_features(rgb512)
            feats["sha256"] = sha
            by_preset[item["id"]] = feats
        payload = {"styles": list(self.styles), "by_preset": by_preset}
        tmp = target.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        os.replace(tmp, target)
        self._load_preset_cache(target)
        return target

    def _try_load_ecore(self) -> bool:
        if self.ecore is not None:
            return True
        if not self.ecore_path.is_file():
            return False
        ck = torch.load(self.ecore_path, map_location="cpu", weights_only=False)
        raw_stats = ck["raw_stats"].to(self.device).float()
        ec_priors = {k: v.to(self.device).float() for k, v in ck["priors"].items()}
        ec = build_student_model(ck.get("arch", "unet"), raw_stats.shape[-1], device=self.device).eval().requires_grad_(False)
        ec.load_state_dict(ck["ema"], strict=True)
        self.ecore = ec
        self.ec_raw_stats = raw_stats
        self.ec_priors = ec_priors
        return True

    def available_presets(self) -> list[dict[str, Any]]:
        preset_root = REPO / PRESET_DIR_REL
        if not preset_root.is_dir():
            return []
        return [
            {
                "id": p.relative_to(preset_root).as_posix(),
                "title": _format_preset_title(idx, p.stem),
                "note": p.name,
                "path": str(p),
                "mtime": str(p.stat().st_mtime_ns),
            }
            for idx, p in enumerate(collect_images(preset_root), 1)
        ]

    def _resolve_tid(self, style: str) -> tuple[torch.Tensor, str]:
        """Resolve target style slot tensor (3-substyle tid when supported, else V35 single slot)."""
        style_key = style if style in self.styles else self.styles[0]
        if self.supports_multistyle:
            tid_val = self.styles.index(style_key)
            return torch.tensor([tid_val], dtype=torch.long, device=self.device), style_key
        return self.tid_t, style_key

    def _get_features(self, img: Image.Image | None, preset_id: str | None) -> tuple[dict[str, Any], str]:
        if preset_id and preset_id in self._preset_cache:
            return self._preset_cache[preset_id], "preset"
        if img is None:
            raise ValueError("Either img or a cached preset_id must be provided")
        rgb512, sha = _rgb512_from_pil(img)
        if sha in self._preset_by_sha:
            return self._preset_by_sha[sha], "preset"
        if sha in self._lru_cache:
            self._lru_cache.move_to_end(sha)
            return self._lru_cache[sha], "lru"
        feats = self._encode_features(rgb512)
        feats["sha256"] = sha
        self._lru_cache[sha] = feats
        if len(self._lru_cache) > self._LRU_CAP:
            self._lru_cache.popitem(last=False)
        return feats, "miss"

    @torch.inference_mode()
    def stylize(
        self,
        img: Image.Image | None = None,
        *,
        strength: float = 0.70,
        mode: str = "ep",
        style: str = "ink_wash",
        ink_gray: bool = False,
        lambda_val: float | None = None,
        steps: int = 6,
        seed: int = 42,
        preset_id: str | None = None,
    ) -> tuple[Image.Image, dict[str, Any]]:
        """Run 512x512 batch=1 Shan-shui stylization under lock and return PIL image + parameter metadata."""
        t0 = time.monotonic()
        with self._lock:
            has_e = self._try_load_ecore()
            if mode in {"ecore", "ep"} and not has_e:
                mode = "pcore"
            tid_t, resolved_style = self._resolve_tid(style)

            feats, cache_hit = self._get_features(img, preset_id)
            zb = feats["zb"].to(self.device)
            y16 = feats["y16"].to(self.device)
            q32 = feats["q32"].to(self.device)
            c64 = feats["c64"].to(self.device)
            u_map = feats["u_by_style"]
            u_src = u_map[resolved_style] if self.supports_multistyle else u_map.get("_default", next(iter(u_map.values())))
            u_st = u_src.to(self.device)

            gen = torch.Generator(device=self.device).manual_seed(int(seed))
            eps = torch.randn((1, 4, 64, 64), generator=gen, device=self.device, dtype=torch.float32)

            s_clamped = max(0.0, min(1.0, float(strength)))
            if mode == "ecore" and has_e:
                lam_used = round(1.30 * s_clamped, 3) if lambda_val is None else max(0.0, min(1.30, float(lambda_val)))
                lam_t = torch.full((1,), lam_used, device=self.device)
                zo = self.ecore(zb, c64, q32, tid_t, lam_t, self.ec_raw_stats, self.ec_priors, noise=eps)
                meta_sched: dict[str, Any] = {"sv": None, "tau0": None, "ws": None, "wc": None, "lambda": lam_used}
            elif mode == "ep" and has_e:
                if s_clamped <= 0.0:
                    zo = zb
                    meta_sched = {"sv": 0.0, "tau0": 1.0, "ws": 1.0, "wc": 1.0, "lambda": 0.0}
                else:
                    sv = round(0.50 + 0.75 * s_clamped, 3)
                    kw = make_v35_schedule(sv, ws_mul=1.0, wc_mul=1.2, dtau0=-0.05)
                    sched_lam = float(kw.pop("draft_lambda", 0.75))
                    lam_used = sched_lam if lambda_val is None else max(0.0, min(1.30, float(lambda_val)))
                    zd = self.ecore(zb, c64, q32, tid_t, torch.full((1,), lam_used, device=self.device), self.ec_raw_stats, self.ec_priors, noise=eps)
                    zs = build_pcore_startpoint(zd, tid_t, self.a3_priors, alpha_y=1.0, alpha_c=1.0)
                    zs_in = zs if self.is_cuda else zs.to(memory_format=torch.channels_last)
                    zo = integrate_v33_trajectory(self.pcore, zs_in, eps, y16, q32, tid_t, u_st, steps=int(steps), solver="dpm2m", **kw)
                    meta_sched = {"sv": sv, "tau0": kw["tau0"], "ws": kw["ws"], "wc": kw["wc"], "lambda": round(lam_used, 3)}
            else:
                mode = "pcore"
                sched = compute_pcore_params(s_clamped)
                if sched["tau0"] >= 1.0:
                    zo = zb
                else:
                    zs = build_pcore_startpoint(zb, tid_t, self.a3_priors, alpha_y=1.0, alpha_c=1.0)
                    zs_in = zs if self.is_cuda else zs.to(memory_format=torch.channels_last)
                    run_kw = {k: v for k, v in sched.items() if k != "sv"}
                    zo = integrate_v33_trajectory(self.pcore, zs_in, eps, y16, q32, tid_t, u_st, steps=int(steps), solver="dpm2m", **run_kw)
                meta_sched = {
                    "sv": sched["sv"],
                    "tau0": sched["tau0"],
                    "ws": sched["ws"],
                    "wc": sched["wc"],
                    "lambda": None,
                }

            zo_dec = zo if self.is_cuda else zo.contiguous(memory_format=torch.channels_last)
            out01 = decode_s10(self.s10, zo_dec, batch=1, dtype=self.s10_dtype, output_cpu=True).clamp(0.0, 1.0)[0]
            out_u8 = (out01.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
            out_img = Image.fromarray(out_u8)
            if ink_gray and resolved_style == "ink_wash" and s_clamped > 0.0:
                out_img = _postprocess_ink_wash_gray(out_img)
                ink_post = "gray_stretch"
            else:
                ink_post = "none"

        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
        vram_gb = round(torch.cuda.max_memory_allocated(self.device) / (1024 ** 3), 3) if self.is_cuda else 0.0
        return out_img, {
            "mode": mode,
            "style": resolved_style,
            "ink_gray": bool(ink_gray),
            "ink_postprocess": ink_post,
            "multistyle_active": self.supports_multistyle,
            "has_ecore": self.ecore is not None,
            "cache_hit": cache_hit,
            "device": self.device,
            "strength": round(float(strength), 3),
            "steps": int(steps),
            "seed": int(seed),
            "latency_ms": elapsed_ms,
            "peak_vram_gb": vram_gb,
            "resolution": "512x512",
            **meta_sched,
        }
