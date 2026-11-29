"""Single-process 16-hour resume queue; every completed arm is a full test750."""
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import torch

from .engine import Sparse16Engine, cache_endpoints


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def job_list():
    jobs = []
    # P0: frozen endpoints, calibrated startpoint, direction-specific controls.
    for name, mode, dose, steps, wrong, fixed in [
        ("P0_E50_POS", "dense", .06, 1, False, False),
        ("P0_E50_NEG", "negative", .06, 1, False, False),
        ("P0_E50_RANDOM", "gaussian", .06, 1, False, False),
        ("P0_E50_WRONG", "dense", .06, 1, True, False),
        ("P0_E50_SHUFFLE", "shuffle", .06, 1, False, False),
        ("P0_E50_ENERGY", "pixel_energy", .06, 1, False, False),
        ("P0_E75_POS", "dense", .06, 1, False, False),
        ("P0_E75_RANDOM", "gaussian", .06, 1, False, False),
        ("P0_E75_WRONG", "dense", .06, 1, True, False),
    ]:
        start = "E75" if "E75" in name else "E50"
        jobs.append(dict(name=name, start=start, mode=mode, dose=dose, steps=steps, wrong=wrong, fixed=fixed))
    # P1 core: dose x dense/energy x two starts, followed by K sweep.
    for start in ("E50", "E75"):
        for gate in ("dense", "pixel_energy"):
            for dose in (.04, .08, .12, .18):
                jobs.append(dict(name=f"P1_{start}_{gate}_D{int(dose*100):02d}_K4", start=start,
                                 mode=gate, fraction=.25 if gate == "pixel_energy" else 1., dose=dose,
                                 steps=4, wrong=False, fixed=False))
    for k, gate in ((1,"dense"),(2,"dense"),(8,"dense")):
        jobs.append(dict(name=f"P1_E50_D08_K{k}", start="E50", mode=gate, fraction=1., dose=.08,
                         steps=k, wrong=False, fixed=False))
    # P0 A3 calibrated startpoints; separate evidence from latent corrections.
    for start in ("EA50", "EA75"):
        jobs.append(dict(name=f"P0_{start}_BASE", start=start, mode="dense", fraction=1., dose=0.,
                         steps=1, wrong=False, fixed=False))
    # Continuous dose response at three draft strengths; arm-level only, fixed for all 750.
    for start in ("E40", "E60", "E75"):
        for dose in (.04,.08,.12,.18):
            jobs.append(dict(name=f"P5_{start}_D{int(dose*100):02d}_DENSE", start=start,
                             mode="dense",fraction=1.,dose=dose,steps=4,wrong=False,fixed=False))
    # K sweep at the style-active E75 point, and a pixel-sparse comparison.
    for gate, frac in (("dense",1.),("pixel_energy",.25)):
        for k in (1,2,8):
            jobs.append(dict(name=f"P1_E75_{gate}_D12_K{k}",start="E75",mode=gate,
                             fraction=frac,dose=.12,steps=k,wrong=False,fixed=False))
    # E50/E75 matched-displacement endpoints, not per-task referee selection.
    for start, gate_a, gate_b, dose in (
        ("E50","dense","pixel_energy",.12),
        ("E75","dense","pixel_energy",.18),
        ("E50","block_energy","homogeneous",.08),
        ("E50","homogeneous","c64",.08),
    ):
        jobs.append(dict(name=f"MATCH_{start}_{gate_a}_{gate_b}_D{int(dose*100):02d}",
                         start=start, mode="ray_match", mode_a=gate_a, mode_b=gate_b,
                         fraction=.25 if gate_a != "dense" else 1., dose=dose,
                         steps=4,wrong=False,fixed=False))
    # P3 small structural trust-region comparison around the best tested E75 dose.
    for name, mode in (("C2_LUMA_LL", "ll2"), ("C4_DCFREE_LL", "dcfree"), ("C5_AFFINEFREE_LL", "affinefree")):
        jobs.append(dict(name=f"P3_E75_{name}", start="E75", mode=mode, fraction=1., dose=.12,
                         steps=4, wrong=False, fixed=False))
    for start, dose in (("E50",.08),("E75",.12)):
        jobs.append(dict(name=f"P4_{start}_GRAD_MINUS_E_TANGENT",start=start,mode="tangent",
                         fraction=1.,dose=dose,steps=1,wrong=False,fixed=False))
    for name,mode,start,dose in (("E_DIRECTION","e_tangent","E75",.12),
                                 ("A3_MACRO","macro_parallel","EA75",.12)):
        jobs.append(dict(name=f"P4_{start}_{name}",start=start,mode=mode,fraction=1.,dose=dose,
                         steps=1,wrong=False,fixed=False))
    # P2 mandatory causal sequence: block/random, old and homogeneous risk, source/C64, feather.
    for name, mode, feather in [
        ("G2_BLOCK_ENERGY", "block_energy", "nearest"), ("G3_BLOCK_RANDOM", "random", "nearest"),
        ("G6_ORIGINAL_QUADRATIC", "original_quadratic", "nearest"), ("G6F_FIXED_RATIO", "fixed_ratio", "nearest"),
        ("G6H_HOMOGENEOUS", "homogeneous", "nearest"), ("G6C_C64", "c64", "nearest"),
        ("G6B_BILINEAR", "homogeneous", "bilinear"), ("G6G_GAUSSIAN", "homogeneous", "gaussian"),
    ]:
        jobs.append(dict(name=f"P2_{name}", start="E50", mode=mode, feather=feather, dose=.08,
                         fraction=.25, steps=4, wrong=False, fixed=False))
    # Remaining registered dose/frequency controls; unique names and full test750 only.
    for start in ("E40","E60"):
        for gate,frac in (("dense",1.),("pixel_energy",.25)):
            for dose in (.04,.08,.12,.18):
                jobs.append(dict(name=f"EXT_{start}_{gate}_D{int(dose*100):02d}_K4",start=start,
                                 mode=gate,fraction=frac,dose=dose,steps=4,wrong=False,fixed=False))
    for start in ("E50","E75"):
        for gate,frac in (("dense",1.),("pixel_energy",.25)):
            for dose in (.04,.08,.12,.18):
                for k in (1,2,8):
                    jobs.append(dict(name=f"EXT_{start}_{gate}_D{int(dose*100):02d}_K{k}",start=start,
                                     mode=gate,fraction=frac,dose=dose,steps=k,wrong=False,fixed=False))
    for start in ("E50","E75"):
        for block in (2,8):
            for frac in (.125,.50):
                jobs.append(dict(name=f"EXT_{start}_BLOCK{block}_P{int(frac*100):02d}_D12",start=start,
                                 mode="block_energy",block=block,fraction=frac,dose=.12,steps=4,wrong=False,fixed=False))
                jobs.append(dict(name=f"EXT_{start}_BLOCK{block}_RANDOM_P{int(frac*100):02d}_D12",start=start,
                                 mode="random",block=block,fraction=frac,dose=.12,steps=4,wrong=False,fixed=False))
    for start in ("E75",):
        for dose in (.12,.18):
            jobs.append(dict(name=f"EXT_{start}_POS_D{int(dose*100):02d}",start=start,mode="dense",fraction=1.,dose=dose,steps=1,wrong=False,fixed=False))
            jobs.append(dict(name=f"EXT_{start}_WRONG_D{int(dose*100):02d}",start=start,mode="dense",fraction=1.,dose=dose,steps=1,wrong=True,fixed=False))
            jobs.append(dict(name=f"EXT_{start}_GAUSS_D{int(dose*100):02d}",start=start,mode="gaussian",fraction=1.,dose=dose,steps=1,wrong=False,fixed=False))
    # Fixed source-route statistics are built only from the train split and the saved K8 router.
    for start,dose in (("E50",.08),("E75",.12)):
        for mode in ("route_stat","class_stat","r1_route","r1_class"):
            jobs.append(dict(name=f"P4_{start}_{mode}",start=start,mode=mode,fraction=1.,dose=dose,
                             steps=1,wrong=False,fixed=False))
    for start in ("EA50","EA75"):
        jobs.append(dict(name=f"P4_{start}_R1",start=start,mode="dense",fraction=1.,dose=.08 if start=="EA50" else .12,
                         steps=1,wrong=False,fixed=False))
    # P2b/P3/P4/P5/P6 dynamically scheduled after full P0/P1/P2 arm timing and metrics.
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=16)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[2]
    out = root / "runs/sparse16_cleave_16h"
    out.mkdir(parents=True, exist_ok=True)
    state_path, log_path = out / "state.json", out / "queue.jsonl"
    state = json.loads(state_path.read_text()) if args.resume and state_path.exists() else {
        "started_unix": time.time(), "deadline_unix": time.time() + args.hours*3600,
        "gpu": torch.cuda.get_device_name(0), "gpu_total_gib": round(torch.cuda.get_device_properties(0).total_memory/2**30,2),
        "status": "running", "completed": {}, "failed": {}, "active": None,
    }
    state["status"] = "running"
    state.pop("error", None)
    state.pop("traceback", None)
    atomic_json(state_path, state)
    eng = Sparse16Engine(root, args.device)
    endpoints = None
    try:
        t0 = time.time()
        endpoints = cache_endpoints(eng)
        state["preflight_endpoints_sec"] = round(time.time()-t0, 2)
        state["endpoints"] = {k: v for k,v in endpoints["summaries"].items()}
        state["endpoint_refs"] = {k: str(v) for k, v in {
            "E40": "runs/v35_final/raw/P9_E_A0_l040",
            "E50": "runs/v35_final/raw/P9_E_A0_l050",
            "E55": "runs/v35_final/raw/P9_E_A0_l055",
            "E60": "runs/v35_final/raw/P9_E_A0_l060",
            "E65": "runs/v35_final/raw/P9_E_A0_l065",
            "E70": "runs/v35_final/raw/P9_E_A0_l070",
            "E75": "runs/v35_final/raw/P9_E_A0_l075",
            "E90": "runs/v35_final/raw/P9_E_A0_l090",
            "E100": "runs/v35_final/raw/P9_E_A0_l100",
            "B4": "runs/v6/P1_B4_distill50/P1_B4_distill50.pt",
            "P60": "runs/v35_final/raw/P8_CLEAVE_Final_s060",
            "P65": "runs/v35_final/raw/P8_CLEAVE_Final_s065",
            "P72": "runs/v35_final/raw/P8_CLEAVE_Final_s072",
        }.items()}
        atomic_json(state_path, state)
        fresh = cache_endpoints(eng)
        endpoints = fresh
        state["endpoints"].update({k:v for k,v in fresh["summaries"].items() if k.startswith("EA")})
        for job in job_list():
            if job["name"] in state["completed"]:
                continue
            (out / "latents").mkdir(parents=True, exist_ok=True)
            latent_path = out / "latents" / f"{job['name']}.pt"
            measured_path = out / "measured" / f"Sparse16_{job['name']}" / "eval.json"
            if latent_path.exists() and measured_path.exists():
                payload = json.loads(measured_path.read_text(encoding="utf-8"))
                result = payload["summary"]
                state["completed"][job["name"]] = {"summary": result, "elapsed_sec": 0., "job": job, "recovered": True}
                atomic_json(state_path, state)
                continue
            if time.time() >= state["deadline_unix"] - 600:
                state["status"] = "hard_deadline_reached"
                break
            state["active"] = job
            atomic_json(state_path, state)
            arm_t0 = time.time()
            start = endpoints["latents"][job["start"]]
            if job["mode"] == "ray_match":
                import torch
                from exp.sparse16_cleave.geometry import rms
                a_name = f"{job['name']}_A"
                b_name = f"{job['name']}_B"
                a_path = out / "latents" / f"{a_name}.pt"
                b_path = out / "latents" / f"{b_name}.pt"
                if not a_path.exists():
                    eng.run_correction(a_name,start,mode=job["mode_a"],dose=job["dose"],steps=job["steps"],
                                       fraction=job["fraction"] if job["mode_a"]!="dense" else 1.)
                if not b_path.exists():
                    eng.run_correction(b_name,start,mode=job["mode_b"],dose=job["dose"],steps=job["steps"],
                                       fraction=job["fraction"] if job["mode_b"]!="dense" else 1.)
                za=torch.load(a_path,map_location="cpu",weights_only=False);zb=torch.load(b_path,map_location="cpu",weights_only=False)
                da=za-start;db=zb-start
                ra=rms(da);rb=rms(db);rstar=torch.minimum(ra,rb)
                fa=(rstar/ra.clamp_min(1e-12)).view(-1,1,1,1);fb=(rstar/rb.clamp_min(1e-12)).view(-1,1,1,1)
                result={"ray_match":True,"rstar_mean":float(rstar.mean()),
                        "shrink_a_mean":float(fa.mean()),"shrink_b_mean":float(fb.mean()),
                        "a":eng.write_and_measure(f"{job['name']}_RAY_A",start+da*fa,{**job,"ray_match":True,"side":"A"}),
                        "b":eng.write_and_measure(f"{job['name']}_RAY_B",start+db*fb,{**job,"ray_match":True,"side":"B"})}
            elif job["dose"] == 0:
                result = eng.write_and_measure(job["name"], start, {"start":job["start"],"dose":0,"kind":"frozen_endpoint"})
            else:
                result=eng.run_correction(job["name"],start,mode=job["mode"],dose=job["dose"],
                                      steps=job["steps"],wrong=job["wrong"],fixed_mask=job["fixed"],
                                      feather=job.get("feather","nearest"), fraction=job.get("fraction",1.),
                                      block=job.get("block",4))
            elapsed=time.time()-arm_t0
            state["completed"][job["name"]]={"summary":result,"elapsed_sec":round(elapsed,2),"job":job}
            state["active"]=None
            with log_path.open("a",encoding="utf-8") as f: f.write(json.dumps({"job":job,"summary":result,"elapsed_sec":round(elapsed,2)})+"\n")
            atomic_json(state_path,state)
            print("ARM_DONE",job["name"],json.dumps(result.get("cross600",{}),ensure_ascii=False),flush=True)
        if state["status"] == "running": state["status"]="scheduled_core_complete"
    except Exception as exc:
        state["status"]="error"; state["error"]=repr(exc); state["traceback"]=traceback.format_exc()
        raise
    finally:
        state["active"]=None;state["updated_unix"]=time.time();atomic_json(state_path,state)


if __name__ == "__main__": main()
