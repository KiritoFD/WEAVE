"""Direct HELIOS inference with adopted E00, P11, K1+2B and S10B assets."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from exp.deploy_v35.bundle import load_a0_encoder_from_file, load_s10b_from_file
from exp.deploy_v35.torch_opt import HoistedPCoreStep
from exp.v28_unified.student_models import build_student_model
from exp.v29_biglittle.pcore_model import PCoreSLFUNet
from exp.v32_nodino.cnx_layout import extract_cnx_q32
from src.model.conditioning import ConvNeXtTinyStage3Extractor
from src.eval.ablation.cfg_branches import branch_spec, combine, eval_branches
from src.model.blocks import project_latent_y16_lcn
from src.train.core.support.analytic import reconstruct_analytic_draft
from src.utils.structure import rgb_to_structure_64

ADOPTED_SHA256 = {
    "ecore": "08ee440630b796dc5c8b81f04bcbd461c3f9e5dae0d30b606dbcffef0c79af35",
    "pcore": "5a175f4e281185fad53d48ea95d824ef2e3a2095a7493fa5472c517e3492e1e0",
    "a0_encoder": "70715532435ad6c254d69c21090d08a22f33f63b242320da034bdadcbbff1eee",
    "s10_decoder": "ac0bf25007d28b2234aa6afcfeab3dd35242f5aef69f9ed49194a9a2ba83a58d",
    "k8_bank": "481851e86278161bc7b77de2c514646e0d9f0ca0f5184412072783de710ff43a",
    "a3_priors": "ae88d1423af9643dcaf779a46c848c2cecb6260f86021d776a79590667af0571",
    "convnext_tiny": "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d",
    "tiny_tensors": "0562a9ec95d89d13b05157e7e9783eff65a6b97b9c79b77fd05f0341e58bf755",
}
E_STRENGTHS = (0.30, 0.40, 0.50, 0.75, 0.90, 1.00)
P11_SCHEDULES = {
    0.75: {"lambda_e": 0.80, "tau0": 0.7933, "ws": 3.50, "wsp": 1.925,
           "rescale_phi": 0.0, "w_mul": 1.20, "gamma": 1.00},
    0.80: {"lambda_e": 0.90, "tau0": 0.7233, "ws": 3.50, "wsp": 1.925,
           "rescale_phi": 0.0, "w_mul": 1.20, "gamma": 1.00},
    0.85: {"lambda_e": 0.90, "tau0": 0.7483, "ws": 3.50, "wsp": 1.925,
           "rescale_phi": 0.0, "w_mul": 1.20, "gamma": 1.00},
    0.90: {"lambda_e": 0.90, "tau0": 0.6700, "ws": 3.169, "wsp": 1.783,
           "rescale_phi": 0.0, "w_mul": 1.20, "gamma": 1.00},
    0.95: {"lambda_e": 0.90, "tau0": 0.6316, "ws": 2.839, "wsp": 1.642,
           "rescale_phi": 0.0, "w_mul": 1.20, "gamma": 1.00},
    1.00: {"lambda_e": 0.95, "tau0": 0.5933, "ws": 2.508, "wsp": 1.500,
           "rescale_phi": 0.0, "w_mul": 1.20, "gamma": 1.00},
    1.10: {"lambda_e": 0.90, "tau0": 0.5203, "ws": 2.890, "wsp": 1.780,
           "rescale_phi": 0.0, "w_mul": 1.20, "gamma": 0.96},
    1.25: {"lambda_e": 0.95, "tau0": 0.4583, "ws": 3.610, "wsp": 2.320,
           "rescale_phi": 0.508, "w_mul": 1.20, "gamma": 0.84},
}
P_STRENGTHS = tuple(P11_SCHEDULES)
P11_CONTENT_GUIDANCE = 3.2196
SOLVER_STEPS = 6
SCALING_FACTOR = 0.18215


def inference_roles(mode: str) -> set[str]:
    if mode == "e":
        return {"ecore", "a0_encoder", "s10_decoder", "convnext_tiny", "tiny_tensors"}
    if mode == "p":
        return set(ADOPTED_SHA256)
    raise ValueError(f"mode must be 'e' or 'p', got {mode!r}")


def inference_plan(mode: str, strength: float | None) -> dict[str, float | int | str]:
    if mode == "e":
        selected = 0.75 if strength is None else float(strength)
        if selected not in E_STRENGTHS:
            raise ValueError(f"E strength must be one of {E_STRENGTHS}, got {selected}")
        return {"mode": mode, "strength": selected, "lambda_e": selected}
    if mode == "p":
        selected = 0.90 if strength is None else float(strength)
        if selected not in P11_SCHEDULES:
            raise ValueError(f"P11 strength must be one of {P_STRENGTHS}, got {selected}")
        return {"mode": mode, "strength": selected, **P11_SCHEDULES[selected],
                "wc": P11_CONTENT_GUIDANCE, "steps": SOLVER_STEPS, "branches": 2,
                "layout_scale": 0.0}
    raise ValueError(f"mode must be 'e' or 'p', got {mode!r}")


def p11_solver_schedule(plan: dict[str, float | int | str]) -> list[dict[str, float | bool]]:
    rows = []

    def weights(progress: float) -> tuple[float, float]:
        ramp = min(1.0, max(0.0, (progress - 0.35) / 0.35))
        ws = (float(plan["ws"]) - 0.6 * ramp) * float(plan["w_mul"])
        wsp = float(plan["wsp"]) * (0.4 + 0.6 * ramp) * float(plan["w_mul"])
        return ws, wsp

    for index in range(SOLVER_STEPS):
        p0, p1 = index / SOLVER_STEPS, (index + 1) / SOLVER_STEPS
        midpoint = 0.5 * (p0 + p1)
        ws0, wsp0 = weights(p0)
        wsm, wspm = weights(midpoint)
        tau0 = float(plan["tau0"])
        rows.append({"p0": p0, "dt": (p1 - p0) * (1.0 - tau0),
                     "t0": tau0 + p0 * (1.0 - tau0),
                     "pm": midpoint, "tm": tau0 + midpoint * (1.0 - tau0),
                     "ws0": ws0, "wc0": P11_CONTENT_GUIDANCE, "wsp0": wsp0,
                     "wsm": wsm, "wcm": P11_CONTENT_GUIDANCE, "wspm": wspm,
                     "need_midpoint": index == 0, "ratio_prev": 1.0 if index else 0.0})
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def i09_schedule() -> list[dict[str, float | bool]]:
    rows = []

    def weights(progress: float) -> tuple[float, float, float]:
        ramp = min(1.0, max(0.0, (progress - 0.35) / 0.35))
        ws = (I09["ws"] - 0.6 * ramp) * I09["w_mul"]
        wsp = I09["wsp"] * (0.4 + 0.6 * ramp) * I09["w_mul"]
        return ws, I09["wc"], wsp

    for index in range(I09["steps"]):
        p0, p1 = index / I09["steps"], (index + 1) / I09["steps"]
        midpoint = 0.5 * (p0 + p1)
        ws0, wc0, wsp0 = weights(p0)
        wsm, wcm, wspm = weights(midpoint)
        rows.append({"p0": p0, "dt": (p1 - p0) * (1.0 - I09["tau0"]),
                     "t0": I09["tau0"] + p0 * (1.0 - I09["tau0"]),
                     "pm": midpoint, "tm": I09["tau0"] + midpoint * (1.0 - I09["tau0"]),
                     "ws0": ws0, "wc0": wc0, "wsp0": wsp0,
                     "wsm": wsm, "wcm": wcm, "wspm": wspm,
                     "need_midpoint": index == 0,
                     "ratio_prev": 1.0 if index else 0.0})
    return rows


def load_rgb(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.size != (512, 512):
            image = image.resize((512, 512), Image.Resampling.BICUBIC)
        pixels = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).permute(2, 0, 1).contiguous().unsqueeze(0)


class HeliosPipeline:
    def __init__(self, weights: dict[str, Path], *, device: str = "cuda",
                 mode: str = "p", expected_sha256: dict[str, str] | None = None,
                 check_hashes: bool = True):
        self.mode = mode
        self.device = torch.device(device)
        self.weights = {name: Path(path) for name, path in weights.items()}
        required = inference_roles(mode)
        if set(self.weights) != required:
            raise ValueError(f"weight roles must equal {sorted(required)}")
        if check_hashes:
            expected = {name: ADOPTED_SHA256[name] if expected_sha256 is None
                        else expected_sha256[name] for name in required}
            for name, path in self.weights.items():
                if sha256_file(path) != expected[name]:
                    raise ValueError(f"adopted SHA-256 mismatch for {name}: {path}")

        self.a0 = load_a0_encoder_from_file(self.weights["a0_encoder"], str(self.device), dtype=torch.bfloat16)
        self.s10 = load_s10b_from_file(self.weights["s10_decoder"], str(self.device), dtype=torch.float16)
        self.cnx = ConvNeXtTinyStage3Extractor(device=str(self.device),
                                               checkpoint_path=str(self.weights["convnext_tiny"])).eval()
        self.cnx.requires_grad_(False)

        tiny = torch.load(self.weights["tiny_tensors"], map_location="cpu", weights_only=False)
        self.w_stiefel = tiny["W_stiefel_cnx"].to(self.device, dtype=torch.float32)
        self.pcore = None
        self.fast_pcore = None
        if mode == "p":
            self.w_luma = tiny["luma_proj"]["w"].to(self.device, dtype=torch.float32)
            self.b_luma = torch.as_tensor(tiny["luma_proj"]["b"], device=self.device, dtype=torch.float32)
            self.priors_a = {key: value.to(self.device, dtype=torch.float32)
                             for key, value in torch.load(self.weights["a3_priors"], map_location="cpu", weights_only=False).items()}
            bank = torch.load(self.weights["k8_bank"], map_location="cpu", weights_only=False)
            self.k1 = bank["sub_raw417"].to(self.device, dtype=torch.float32).mean(dim=1)
            if self.k1.shape != (5, 417):
                raise ValueError(f"K1 bank must have shape (5, 417), got {tuple(self.k1.shape)}")

        e = torch.load(self.weights["ecore"], map_location="cpu", weights_only=False)
        if e["step"] != 2800 or e["posthoc_beta"] != 0.994 or e["arch"] != "unet":
            raise ValueError("E-Core payload is not the adopted E00 step-2800 beta-0.994 UNet")
        self.raw_stats = e["raw_stats"].to(self.device, dtype=torch.float32)
        self.priors_ec = {key: value.to(self.device, dtype=torch.float32) for key, value in e["priors"].items()}
        self.ecore = build_student_model(e["arch"], self.raw_stats.shape[-1], device=str(self.device))
        contract = e["architecture_contract"]
        self.ecore.source_gate_mode = contract["source_gate_mode"]
        self.ecore.spatial_route = contract["spatial_route"]
        self.ecore.chroma_scale = contract["chroma_scale"]
        self.ecore.noise_scale = contract["noise_scale"]
        self.ecore.load_state_dict(e["ema"], strict=True)
        self.ecore.eval().requires_grad_(False)

        if mode == "p":
            p = torch.load(self.weights["pcore"], map_location="cpu", weights_only=False)
            if p["step"] != 3500 or p["posthoc_beta"] != 0.996:
                raise ValueError("P-Core payload is not the adopted P11 step-3500 beta-0.996 checkpoint")
            cfg = p["cfg"]
            if cfg["style_bank_mode"] != "k8" or cfg["drop_content_prob"] != 0.65:
                raise ValueError("P-Core training identity is not P11 dc65 K8")
            self.pcore = PCoreSLFUNet(base_dim=cfg["base_dim"], u_dim=cfg["u_dim"], cond_dim=cfg["cond_dim"],
                                      use_gamma=True, normalize_u=True,
                                      y16_input=cfg.get("y16_input", True), q32_input=cfg.get("q32_input", True),
                                      source32_adapter=cfg.get("source32_adapter", False),
                                      source32_input=cfg.get("source32_input", True)).to(self.device)
            self.pcore.load_state_dict(p["ema"], strict=True)
            self.pcore.eval().requires_grad_(False)
            self.fast_pcore = HoistedPCoreStep(self.pcore, dtype=torch.float32).to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def encode_conditions(self, rgb01: torch.Tensor) -> dict[str, torch.Tensor]:
        rgb = rgb01.to(self.device, dtype=torch.float32).clamp(0.0, 1.0)
        x = (rgb * 2.0 - 1.0).to(torch.bfloat16)
        z = self.a0.encode(x).latent_dist.mean.float() * SCALING_FACTOR
        c64 = rgb_to_structure_64(rgb)
        gray = self.cnx.extract_gray_layout(rgb)
        q32 = extract_cnx_q32(gray, self.w_stiefel)
        source = {"rgb": rgb, "z": z, "c64": c64, "q32": q32}
        if self.mode == "p":
            source["y16"] = project_latent_y16_lcn(z, self.w_luma, self.b_luma)
        return source

    @torch.inference_mode()
    def infer(self, rgb01: torch.Tensor, target_style: int | torch.Tensor,
              *, strength: float | None = None, noise: torch.Tensor | None = None) -> torch.Tensor:
        plan = inference_plan(self.mode, strength)
        source = self.encode_conditions(rgb01)
        batch = source["z"].shape[0]
        tid = torch.as_tensor(target_style, device=self.device, dtype=torch.long).reshape(-1)
        if tid.numel() == 1:
            tid = tid.expand(batch)
        if tid.shape != (batch,) or bool(((tid < 0) | (tid > 4)).any()):
            raise ValueError("target_style must contain one ID in [0,4] per input image")
        eps = torch.randn_like(source["z"]) if noise is None else noise.to(self.device, dtype=torch.float32)
        if eps.shape != source["z"].shape:
            raise ValueError(f"noise must match latent shape {tuple(source['z'].shape)}")

        lambda_e = torch.full((batch,), float(plan["lambda_e"]), device=self.device, dtype=torch.float32)
        ze = self.ecore(source["z"], source["c64"], source["q32"], tid, lambda_e,
                        self.raw_stats, self.priors_ec, noise=eps)
        if self.mode == "p":
            start = reconstruct_analytic_draft(ze, tid, self.priors_a, mode="A3")
            tau0 = float(plan["tau0"])
            z = (1.0 - tau0) * eps + tau0 * start
            style = self.k1[tid]
            spec = branch_spec("2b_nostruct", 0.0, batch, self.device)

            def velocity(at: torch.Tensor, t: float, ws: float, wc: float, wsp: float) -> torch.Tensor:
                fields = eval_branches(self.fast_pcore, at, t, source["y16"], source["q32"], tid,
                                       style, float(plan["gamma"]), spec, batch, self.device)
                value = combine(fields, "2b_nostruct", wc, ws, wsp)
                phi = float(plan["rescale_phi"])
                if phi:
                    ref_std = fields[0].flatten(1).std(1).view(batch, 1, 1, 1).clamp_min(1e-4)
                    value_std = value.flatten(1).std(1).view(batch, 1, 1, 1).clamp_min(1e-4)
                    value = phi * value * (ref_std / value_std) + (1.0 - phi) * value
                return value

            previous = None
            for row in p11_solver_schedule(plan):
                v1 = velocity(z, row["t0"], row["ws0"], row["wc0"], row["wsp0"])
                if row["need_midpoint"]:
                    vm = velocity(z + 0.5 * row["dt"] * v1, row["tm"],
                                  row["wsm"], row["wcm"], row["wspm"])
                    z = z + row["dt"] * vm
                elif previous is None:
                    z = z + row["dt"] * v1
                else:
                    z = z + row["dt"] * (v1 + 0.5 * row["ratio_prev"] * (v1 - previous))
                previous = v1
        else:
            z = ze
        # decode_s10 contract: divide the scaled latent once; the checkpoint owns one PQC.
        z_unscaled = (z / SCALING_FACTOR).to(torch.float16)
        rgb = self.s10(z_unscaled).float().mul(0.5).add(0.5).clamp(0.0, 1.0)
        if not torch.isfinite(rgb).all():
            raise FloatingPointError("HELIOS output contains non-finite RGB values")
        return rgb
