"""Frozen CLEAVE endpoints, R1 corrector, protocol writer and isolated evaluation."""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from exp.v18 import tasks_and_sources
from exp.v27_single.bare_q32 import load_cache
from exp.v32_nodino.build_cnx_assets import build_or_load_cnx_assets
from exp.v32_nodino.cnx_layout import match_cnx_k8_submode
from exp.v35_final import OUT as V35_OUT, RawWriterV35, build_pcore_startpoint
from exp.v35_final.common import load_v32_ecore_and_priors, make_v35_schedule, load_pcore_v35
from exp.v20.slf_flow import project_latent_y16_lcn
from src.infer import load_critic
from src.model import canonicalizer
from src.utils import decode_s10, load_s10_decoder
from src.utils.protocol import EVAL_SEED, pick_wrong_cross_tid

from .geometry import apply_budget, make_gate, margin, rms


class Sparse16Engine:
    def __init__(self, root: Path, device: str = "cuda"):
        self.root, self.device = root, device
        self.tasks, self.z_src, cache = tasks_and_sources()
        assert len(self.tasks) == 750
        self.tid = torch.tensor([t["target_style_id"] for t in self.tasks])
        self.sid = torch.tensor([t["source_style_id"] for t in self.tasks])
        self.task_ids = [t["task_id"] for t in self.tasks]
        assert cache["task_ids"] == self.task_ids
        self.eps = torch.randn(self.z_src.shape, generator=torch.Generator().manual_seed(EVAL_SEED))
        structs = torch.load(root / "runs/v18/cache/test750_struct_cache.pt", map_location="cpu", weights_only=False)
        self.c64 = structs["c_64"].float()
        self.assets = build_or_load_cnx_assets(device="cpu")
        self.q32 = self.assets["stiefel"]["test750"]["q32"].float()
        self.bank = self.assets["bank"]
        v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
        self.y16 = project_latent_y16_lcn(self.z_src, v18["luma_proj"]["w"].float(), v18["luma_proj"]["b"].float())
        self.ecore, self.raw_stats, self.priors_ec, self.priors_a = load_v32_ecore_and_priors(device=device)
        self.r1 = load_critic(device).eval().requires_grad_(False)
        self.dec = load_s10_decoder(device)
        self.infer_batch = 32
        self.groups: dict[float, torch.Tensor] = {}
        self._route_prior = None
        self._class_prior = None

    @torch.no_grad()
    def endpoints(self) -> dict[str, torch.Tensor]:
        result = {}
        for lam in (.40, .50, .55, .60, .65, .70, .75, .90, 1.00):
            result[f"E{int(lam * 100):02d}"] = self.endpoint(lam)
        return result

    @torch.no_grad()
    def endpoint(self, lam: float) -> torch.Tensor:
        out = []
        for st in range(0, 750, self.infer_batch):
            sl = slice(st, min(st + self.infer_batch, 750))
            ti = self.tid[sl].to(self.device)
            z = self.ecore(self.z_src[sl].to(self.device), self.c64[sl].to(self.device),
                           self.q32[sl].to(self.device), ti,
                           torch.full((len(ti),), float(lam), device=self.device), self.raw_stats,
                           self.priors_ec, noise=self.eps[sl].to(self.device))
            out.append(z.cpu())
        return torch.cat(out)

    @torch.no_grad()
    def endpoint_a3(self, lam: float) -> torch.Tensor:
        z = self.endpoint(lam)
        out = []
        for st in range(0, 750, 64):
            sl = slice(st, min(st+64, 750))
            out.append(build_pcore_startpoint(z[sl].to(self.device), self.tid[sl].to(self.device),
                                              self.priors_a).cpu())
        return torch.cat(out)

    @torch.no_grad()
    def b4_start(self) -> torch.Tensor:
        from src.infer import InferSpec, build
        spec = InferSpec(ckpt=self.root / "runs/v6/P1_B4_distill50/P1_B4_distill50.pt",
                         kind="direct", canon_mode="c1_gentle")
        model = build(spec, self.device)
        outs = []
        canon = canonicalizer(self.device)
        for st in range(0, 750, self.infer_batch):
            sl = slice(st, min(st + self.infer_batch, 750))
            z = self.z_src[sl].to(self.device).float()
            result = model(z, self.sid[sl].to(self.device), self.tid[sl].to(self.device), self.tasks[sl])
            outs.append(result["final"].cpu())
        del model
        return torch.cat(outs)

    def cached_endpoint(self, arm: str) -> torch.Tensor:
        raw = V35_OUT / "raw" / arm
        meta = json.loads((raw / "meta.json").read_text(encoding="utf-8"))
        ids = [tid for b in meta["batches"] for tid in b["ids"]]
        if ids != self.task_ids or meta["n_tasks"] != 750:
            raise ValueError(f"cached endpoint task contract mismatch: {arm}")
        chunks = [torch.load(raw / b["file"], map_location="cpu", weights_only=False)["z_final"].float()
                  for b in meta["batches"]]
        z = torch.cat(chunks)
        if list(z.shape) != [750, 4, 64, 64]:
            raise ValueError(f"cached latent shape mismatch: {arm}: {tuple(z.shape)}")
        return z

    @torch.no_grad()
    def p_frontier(self) -> dict[str, torch.Tensor]:
        report = json.loads((self.root / "runs/v35_final/p8_final_report.json").read_text())
        ckpt = Path(report["locked_ckpt"])
        if not ckpt.exists():
            ckpt = self.root / "runs/v34_frontier/stage_c/C2_44m_q32/C2_44m_q32_final.pt"
        pcore, _ = load_pcore_v35(ckpt, weight_key=report["locked_weight"], device=self.device)
        cfg = report["final_schedule_cfg"]
        result = {}
        for s in (.60, .65, .72):
            zz = []
            for st in range(0, 750, 32):
                sl = slice(st, min(st + 32, 750)); n = sl.stop - st
                tid = self.tid[sl].to(self.device)
                sched = make_v35_schedule(s, ws_mul=cfg["ws_mul"], wc_mul=cfg["wc_mul"], dtau0=cfg["dtau0"])
                draft_l = torch.full((n,), float(sched["draft_lambda"]), device=self.device)
                ze = self.ecore(self.z_src[sl].to(self.device), self.c64[sl].to(self.device), self.q32[sl].to(self.device), tid,
                                draft_l, self.raw_stats, self.priors_ec, noise=self.eps[sl].to(self.device))
                ze = build_pcore_startpoint(ze, tid, self.priors_a, alpha_y=cfg["alpha_y"], alpha_c=cfg["alpha_c"])
                sigma = torch.full((n,), float(sched["tau0"]), device=self.device)
                from exp.v33_semantic_control.models import integrate_v33_trajectory
                route = match_cnx_k8_submode(self.assets["stiefel"]["test750"]["cnx_gray"][sl].to(self.device), tid, self.bank)
                eps = self.eps[sl].to(self.device)
                z = integrate_v33_trajectory(
                    pcore, ze, eps, self.y16[sl].to(self.device), self.q32[sl].to(self.device), tid, route,
                    tau0=sigma, ws=float(sched["ws"]), wc=float(sched["wc"]),
                    wsp=float(sched["wsp"]), rescale_phi=float(sched["rescale_phi"]),
                    gamma=float(sched["gamma"]), lscale=float(sched["lscale"]),
                    steps=int(cfg["steps"]), solver="dpm2m")
                zz.append(z.cpu())
            result[f"P{int(s*100):02d}"] = torch.cat(zz)
        del pcore
        return result

    def route_ids(self) -> tuple[torch.Tensor, torch.Tensor]:
        route, sims = [], []
        for st in range(0, 750, 32):
            sl = slice(st, min(st + 32, 750))
            gray = self.assets["stiefel"]["test750"]["cnx_gray"][sl].float()
            tids = self.tid[sl]
            sc = F.normalize(F.avg_pool2d(gray, 4).flatten(1), dim=-1)
            bank = self.bank["sub_scene"].float()[tids]
            sim = torch.einsum("bd,bkd->bk", sc, bank)
            route.append(sim.argmax(1)); sims.append(sim)
        return torch.cat(route), torch.cat(sims)

    def _route_for_target(self, tids: torch.Tensor, offset: int, n: int) -> torch.Tensor:
        gray = self.assets["stiefel"]["test750"]["cnx_gray"][offset:offset+n].to(self.device).float()
        scene = F.normalize(F.avg_pool2d(gray,4).flatten(1),dim=-1)
        bank = self.bank["sub_scene"].to(self.device).float()[tids]
        return torch.einsum("bd,bkd->bk",scene,bank).argmax(1)

    def _build_route_priors(self):
        train=load_cache("runs/v18/cache/ccf_pool_cache.pt")["train"]
        z=train["z"].float();sid=train["sid"].long();gray=train["dino_16"].float()
        bank=self.bank["sub_scene"].float(); route_parts=[]
        for st in range(0,len(z),64):
            sl=slice(st,min(st+64,len(z)))
            scene=F.normalize(F.avg_pool2d(gray[sl],4).flatten(1),dim=-1)
            route_parts.append(torch.einsum("bd,bkd->bk",scene,bank[sid[sl]]).argmax(1))
        route_train=torch.cat(route_parts)
        per_style=[]
        for t in range(5):
            per_style.append(torch.stack([
                z[(sid==t)&(route_train==k)].mean(0) if ((sid==t)&(route_train==k)).any()
                else z[sid==t].mean(0) for k in range(8)]))
        self._route_prior=torch.stack(per_style).cpu()
        self._class_prior=torch.stack([z[sid==t].mean(0) for t in range(5)]).cpu()
        self._fixed_route,_=self.route_ids()

    def correct_batch(self, z0: torch.Tensor, tid: torch.Tensor, sid: torch.Tensor,
                      mode: str, dose: float, steps: int, *, fraction: float = .25, wrong: bool = False,
                      fixed_mask: bool = False, feather: str = "nearest", block: int = 4) -> tuple[torch.Tensor, list[dict]]:
        z0, z = z0.to(self.device).float(), z0.to(self.device).float()
        tid, sid = tid.to(self.device), sid.to(self.device)
        objective_tid = pick_wrong_cross_tid(sid, tid) if wrong else tid
        trace = []
        held_mask = None
        d = float(dose) / max(steps, 1)
        if mode in {"dense", "pixel_energy", "block_energy", "fixed_ratio", "original_quadratic", "homogeneous", "c64", "negative", "gaussian", "shuffle", "random", "dcfree", "affinefree", "ll2", "tangent", "e_tangent", "macro_parallel", "route_stat", "class_stat", "r1_route", "r1_class"}:
            gate_mode = mode
        else:
            raise ValueError(f"unsupported correction mode: {mode}")
        for _ in range(steps):
            x = z.detach().requires_grad_(True)
            logits = self.r1(x.float()).float()
            value = margin(logits, objective_tid)
            g = torch.autograd.grad(value.sum(), x, create_graph=False)[0]
            if mode == "negative":
                g = -g
            if mode in {"dcfree", "affinefree", "ll2"}:
                g = self.r1(x.float()).float()
                value = margin(g, objective_tid)
                g = torch.autograd.grad(value.sum(), x, create_graph=False)[0]
            if mode == "tangent":
                tangent = self._endpoint_tangent[self._batch_offset:self._batch_offset+len(z)].to(self.device).float()
                coef = (g*tangent).flatten(1).sum(1)/(tangent.square().flatten(1).sum(1)+1e-8)
                g = g - coef.view(-1,1,1,1)*tangent
            if mode == "e_tangent":
                g = self._endpoint_tangent[self._batch_offset:self._batch_offset+len(z)].to(self.device).float()
            if mode == "macro_parallel":
                macro = self._a3_direction[self._batch_offset:self._batch_offset+len(z)].to(self.device).float()
                coef = (g*macro).flatten(1).sum(1)/(macro.square().flatten(1).sum(1)+1e-8)
                g = coef.view(-1,1,1,1)*macro
            if mode in {"route_stat", "class_stat", "r1_route", "r1_class"}:
                if self._route_prior is None:
                    self._build_route_priors()
                route=self._fixed_route[self._batch_offset:self._batch_offset+len(z)].to(self.device)
                if wrong:
                    route=self._route_for_target(objective_tid,self._batch_offset,len(z))
                if mode in {"route_stat","r1_route"}:
                    proto=self._route_prior.to(self.device)[objective_tid,route]
                else:
                    proto=self._class_prior.to(self.device)[objective_tid]
                stat=proto.to(x.dtype)-x
                if mode in {"r1_route","r1_class"}:
                    g=g/rms(g).view(-1,1,1,1).clamp_min(1e-8)+.5*stat/rms(stat).view(-1,1,1,1).clamp_min(1e-8)
                else:
                    g=stat
            if mode == "gaussian":
                noise = []
                for i in range(len(z)):
                    gen = torch.Generator().manual_seed(EVAL_SEED + self._batch_offset + i)
                    noise.append(torch.randn(z.shape[1:], generator=gen))
                g = torch.stack(noise).to(self.device)
            if mode == "shuffle":
                objective_tid = torch.roll(objective_tid, shifts=1, dims=0)
                q = self.r1(x.float()).float()
                g = torch.autograd.grad(margin(q, objective_tid).sum(), x, create_graph=False)[0]
            if mode in {"negative", "gaussian"}:
                gate = torch.ones((len(z), 1, 64, 64), device=self.device)
            elif held_mask is not None:
                gate = held_mask
            elif mode in {"dcfree", "affinefree", "ll2"}:
                gate = torch.ones((len(z),1,64,64),device=self.device)
            elif mode in {"tangent", "e_tangent", "macro_parallel"}:
                gate = torch.ones((len(z),1,64,64),device=self.device)
            elif mode in {"route_stat","class_stat","r1_route","r1_class"}:
                gate = torch.ones((len(z),1,64,64),device=self.device)
            else:
                c64 = None
                if mode in {"c64", "source_c64"}:
                    c64 = self.c64[self._batch_offset:self._batch_offset+len(z)].to(self.device)
                    gate_mode = "homogeneous"
                seeds = [EVAL_SEED + int(hashlib.sha256(self.task_ids[self._batch_offset+i].encode()).hexdigest()[:8], 16)
                         for i in range(len(z))]
                gate = make_gate(g, gate_mode, fraction=fraction, feather=feather, c64=c64,
                                 task_seeds=seeds, block=block)
                if fixed_mask:
                    held_mask = gate
            proposal = gate * g
            before = z
            z = apply_budget(z, z0, proposal, d, total_dose=abs(float(dose)))
            if mode in {"dcfree", "affinefree", "ll2"}:
                py = self.priors_a["P_Y"].to(self.device).float()
                uy = self.priors_a["u_y"].to(self.device).float()
                delta = z - z0
                lum = torch.einsum("c,bchw->bhw", uy, delta).unsqueeze(1)
                low = F.avg_pool2d(lum, kernel_size=8, stride=8)
                low = F.interpolate(low, size=(64,64), mode="nearest")
                if mode == "dcfree":
                    low = low - low.mean((2,3), keepdim=True)
                elif mode == "affinefree":
                    base = torch.einsum("c,bchw->bhw", uy, z0).unsqueeze(1)
                    base = F.avg_pool2d(base, 8, 8)
                    base = base - base.mean((2,3), keepdim=True)
                    low0 = F.avg_pool2d(low, 8, 8)
                    coef = (low0*base).sum((2,3),keepdim=True)/(base.square().sum((2,3),keepdim=True)+1e-8)
                    shape = low0 - coef*base
                    low = F.interpolate(shape, size=(64,64), mode="nearest")
                elif mode == "ll2":
                    pass
                remove = torch.einsum("c,bchw->bchw", uy, low)
                z = z - remove
                disp = z-z0
                cap = abs(float(dose))
                fac = (cap/rms(disp).clamp_min(1e-12)).clamp(max=1).view(-1,1,1,1)
                z = (z0+disp*fac).detach()
            trace.append({"margin": value.detach().cpu().tolist(), "grad_rms": rms(g).cpu().tolist(),
                          "step_rms": rms(z-before).cpu().tolist(), "disp_rms": rms(z-z0).cpu().tolist(),
                          "support": gate.flatten(1).sum(1).cpu().tolist()})
        return z.cpu(), trace

    def write_and_measure(self, name: str, z: torch.Tensor, metadata: dict[str, Any]) -> dict[str, Any]:
        arm = f"Sparse16_{name}"
        root = self.root / "runs/sparse16_cleave_16h"
        raw_dir = root / "raw" / arm
        measured = root / "measured" / arm / "eval.json"
        if (raw_dir / "meta.json").exists() and not measured.exists():
            import subprocess, sys
            measured.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, "-u", "-m", "src.eval.measure", "--raw", str(raw_dir),
                            "--out", str(measured.parent), "--device", self.device, "--no-png"],
                           cwd=self.root, check=True)
            self.dec = load_s10_decoder(self.device)
            return json.loads(measured.read_text())["summary"]
        if measured.exists():
            return json.loads(measured.read_text())["summary"]
        writer = RawWriterV35(arm, raw_root=root / "raw", device=self.device)
        for st in range(0, 750, 8):
            sl = slice(st, min(st+8, 750))
            zz = z[sl].to(self.device).float()
            rgb = decode_s10(self.dec, zz, batch=len(zz), output_cpu=True).clamp(0, 1)
            writer.append([t["task_id"] for t in self.tasks[sl]], rgb, z_final=zz)
        writer.finalize(metadata=metadata)
        del self.dec
        torch.cuda.empty_cache()
        import subprocess, sys
        measured.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-u", "-m", "src.eval.measure", "--raw", str(raw_dir),
                        "--out", str(measured.parent), "--device", self.device, "--no-png"],
                       cwd=self.root, check=True)
        payload = json.loads(measured.read_text())
        summary = payload["summary"]
        (measured.parent / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        self.dec = load_s10_decoder(self.device)
        return summary

    def run_correction(self, name: str, z0: torch.Tensor, *, mode: str, dose: float,
                       steps: int = 1, fraction: float = .25, wrong: bool = False,
                       fixed_mask: bool = False, feather: str = "nearest", block: int = 4) -> dict[str, Any]:
        p = self.root / "runs/sparse16_cleave_16h/latents" / f"{name}.pt"
        trace_path = self.root / "runs/sparse16_cleave_16h/traces" / f"{name}.json"
        if p.exists():
            z = torch.load(p, map_location="cpu", weights_only=False)
        else:
            zs, traces = [], []
            for st in range(0, 750, 16):
                self._batch_offset = st
                sl = slice(st, min(st+16, 750))
                out, trace = self.correct_batch(z0[sl], self.tid[sl], self.sid[sl], mode, dose, steps,
                                                fraction=fraction, wrong=wrong, fixed_mask=fixed_mask,
                                                feather=feather, block=block)
                zs.append(out); traces.append({"start": st, "trace": trace})
            z = torch.cat(zs)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".pt.tmp"); torch.save(z.float(), tmp); tmp.replace(p)
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace_path.write_text(json.dumps(traces), encoding="utf-8")
        return self.write_and_measure(name, z, {"mode": mode, "dose": dose, "steps": steps,
                                               "wrong": wrong, "fraction": fraction,
                                               "feather": feather, "block":block,"seed": EVAL_SEED})


def cache_endpoints(engine: Sparse16Engine) -> dict[str, dict]:
    root = engine.root / "runs/sparse16_cleave_16h"
    (root / "latents").mkdir(parents=True, exist_ok=True)
    ep = root / "latents/endpoints.pt"
    if ep.exists():
        endpoints = torch.load(ep, map_location="cpu", weights_only=False)
    else:
        endpoints = {}
    if "EA50" not in endpoints or "EA75" not in endpoints:
        for lam in (.40, .50, .55, .60, .65, .70, .75, .90, 1.00):
            key = f"E{int(lam*100):02d}"
            raw_dir = V35_OUT / "raw" / f"P9_E_A0_l{int(lam*100):03d}"
            if key not in endpoints:
                endpoints[key] = (engine.cached_endpoint(raw_dir.name) if (raw_dir / "meta.json").exists()
                                  else engine.endpoint(lam))
        for lam in (.50, .75):
            key = f"EA{int(lam*100):02d}"
            endpoints[key] = engine.endpoint_a3(lam)
    if "B4" not in endpoints:
        endpoints["B4"] = engine.b4_start()
    for key, lam in (("E40", .40), ("E60", .60)):
        if key not in endpoints:
            endpoints[key] = engine.endpoint(lam)
    engine._endpoint_tangent = endpoints["E60"] - endpoints["E40"]
    if "EA75" not in endpoints:
        endpoints["EA75"] = engine.endpoint_a3(.75)
    endpoints["EA50"] = endpoints.get("EA50", engine.endpoint_a3(.50))
    engine._a3_direction = endpoints["EA75"] - endpoints["E75"]
    tmp = ep.with_suffix(".pt.tmp"); torch.save(endpoints, tmp); tmp.replace(ep)
    for key in ("P60", "P65", "P72"):
        if key not in endpoints:
            endpoints[key] = engine.cached_endpoint(f"P8_CLEAVE_Final_s{int(key[1:]):03d}")
    tmp = ep.with_suffix(".pt.tmp"); torch.save(endpoints, tmp); tmp.replace(ep)
    result = {}
    for name, z in endpoints.items():
        if name.startswith("E") or name.startswith("EA") or name == "B4":
            if name.startswith("EA"):
                result[name] = engine.write_and_measure(name, z, {"start":name,"kind":"frozen_endpoint"})
                continue
            source_arm = f"P9_E_A0_l{int(name[1:]):03d}"
            summary = V35_OUT / "measured" / source_arm / "summary_v34.json"
            if summary.exists():
                result[name] = json.loads(summary.read_text(encoding="utf-8"))
            else:
                result[name] = engine.write_and_measure(name, z, {"start": name, "kind": "frozen_endpoint"})
        elif name.startswith("P"):
            arm = f"P8_CLEAVE_Final_s{int(name[1:]):03d}"
            p = V35_OUT / "measured" / arm / "summary_v34.json"
            if p.exists():
                result[name] = json.loads(p.read_text())
    return {"latents": endpoints, "summaries": result}

