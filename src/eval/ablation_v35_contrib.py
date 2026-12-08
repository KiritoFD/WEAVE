from __future__ import annotations

import argparse
import gc
import shutil
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exp.deploy_v35 import P8_LOCKED_CFG
from exp.deploy_v35.eval_gate import _eval_eps_750, paired_cluster_bootstrap
from exp.deploy_v35.parity import load_rgb01_from_rel
from exp.deploy_v35.pipeline import _precompute_dpm2m_schedule, make_optimized_pipeline
from exp.v32_nodino.cnx_layout import match_cnx_k8_submode
from exp.v34_frontier.stage_a_startpoint import reconstruct_analytic_draft
from exp.v35_final.common import make_v35_schedule
from src.eval.runner import run_measure_batch_subprocess
from src.utils.raw_io import PNGWriter, raw_dir_to_png
from src.utils.runtime import read_json, save_json, utc

CHUNKS = [
    ("c1_anchors_e", [
        {"name": "e_full_l075", "kind": "e", "knob": 0.75, "anchor": None, "desc": "Full E-Core (lam=0.75)"},
        {"name": "e_no_q32_l075", "kind": "e", "knob": 0.75, "drop_q32": True, "anchor": "e_full_l075", "desc": "E-Core drop Q32"},
        {"name": "e_no_c64_l075", "kind": "e", "knob": 0.75, "drop_c64": True, "anchor": "e_full_l075", "desc": "E-Core drop C64"},
        {"name": "full_s085", "kind": "p", "knob": 0.85, "anchor": None, "desc": "Full CLEAVE (s=0.85)"},
        {"name": "full_s100", "kind": "p", "knob": 1.00, "anchor": None, "desc": "Full CLEAVE (s=1.00)"},
        {"name": "full_s150", "kind": "p", "knob": 1.50, "anchor": None, "desc": "Full CLEAVE (s=1.50)"},
    ]),
    ("c2_start_a3", [
        {"name": "start_raw_s100", "kind": "p", "knob": 1.00, "start_mode": "raw", "anchor": "full_s100", "desc": "Start raw z_s (no E, no A3)"},
        {"name": "start_raw_a3_s100", "kind": "p", "knob": 1.00, "start_mode": "raw_a3", "anchor": "full_s100", "desc": "Start raw z_s + A3 (no E)"},
        {"name": "start_e_a0_s100", "kind": "p", "knob": 1.00, "start_mode": "e_a0", "anchor": "full_s100", "desc": "Start E draft only (no A3)"},
        {"name": "start_e_a1_luma_s100", "kind": "p", "knob": 1.00, "start_mode": "e_a1", "anchor": "full_s100", "desc": "Start E + A1 (L_low only)"},
        {"name": "start_e_a2_chroma_s100", "kind": "p", "knob": 1.00, "start_mode": "e_a2", "anchor": "full_s100", "desc": "Start E + A2 (P_C only)"},
    ]),
    ("c3_proto_cond", [
        {"name": "proto_k1_s100", "kind": "p", "knob": 1.00, "proto_mode": "k1_mean", "anchor": "full_s100", "desc": "K=1 class mean (s=1.00)"},
        {"name": "proto_zero_s100", "kind": "p", "knob": 1.00, "proto_mode": "zero", "anchor": "full_s100", "desc": "u_style=0 tid only (s=1.00)"},
        {"name": "proto_k1_s150", "kind": "p", "knob": 1.50, "proto_mode": "k1_mean", "anchor": "full_s150", "desc": "K=1 class mean (s=1.50)"},
        {"name": "proto_zero_s150", "kind": "p", "knob": 1.50, "proto_mode": "zero", "anchor": "full_s150", "desc": "u_style=0 tid only (s=1.50)"},
        {"name": "cond_no_q32_s100", "kind": "p", "knob": 1.00, "drop_q32": True, "anchor": "full_s100", "desc": "Drop Q32 keep Y16 (s=1.00)"},
        {"name": "cond_no_y16_s100", "kind": "p", "knob": 1.00, "drop_y16": True, "anchor": "full_s100", "desc": "Drop Y16 keep Q32 (s=1.00)"},
        {"name": "cond_no_struct_s100", "kind": "p", "knob": 1.00, "drop_struct": True, "anchor": "full_s100", "desc": "Drop Q32 & Y16 lscale=0 (s=1.00)"},
    ]),
    ("c4_cfg", [
        {"name": "cfg_1b_s100", "kind": "p", "knob": 1.00, "cfg_mode": "1b", "anchor": "full_s100", "desc": "1B cond only v_sc (s=1.00)"},
        {"name": "cfg_2b_joint_s100", "kind": "p", "knob": 1.00, "cfg_mode": "2b_joint", "anchor": "full_s100", "desc": "2B joint CFG (s=1.00)"},
        {"name": "cfg_3b_nowsp_s100", "kind": "p", "knob": 1.00, "cfg_mode": "3b_nowsp", "anchor": "full_s100", "desc": "3B CFG drop wsp (s=1.00)"},
        {"name": "cfg_1b_s150", "kind": "p", "knob": 1.50, "cfg_mode": "1b", "anchor": "full_s150", "desc": "1B cond only v_sc (s=1.50)"},
        {"name": "cfg_2b_joint_s150", "kind": "p", "knob": 1.50, "cfg_mode": "2b_joint", "anchor": "full_s150", "desc": "2B joint CFG (s=1.50)"},
        {"name": "cfg_3b_nowsp_s150", "kind": "p", "knob": 1.50, "cfg_mode": "3b_nowsp", "anchor": "full_s150", "desc": "3B CFG drop wsp (s=1.50)"},
        {"name": "cfg_nophi_s150", "kind": "p", "knob": 1.50, "no_phi": True, "anchor": "full_s150", "desc": "4B CFG drop rescale_phi=0 (s=1.50)"},
    ]),
]


@torch.inference_mode()
def integrate_ablation(pipe, ze, eps, y16, q32, tid, u_style, *, tau0, ws, wc, wsp,
                       rescale_phi, gamma, lscale, steps=6, cfg_mode="4b"):
    B, dev = eps.shape[0], pipe.device
    t_eff = float(tau0)
    z = (1.0 - t_eff) * eps + t_eff * ze
    f0 = torch.zeros(B, dtype=torch.bool, device=dev)
    f1 = torch.ones(B, dtype=torch.bool, device=dev)
    ls = torch.full((B,), float(lscale), device=dev)
    ls0 = torch.zeros(B, device=dev)
    ds4 = torch.cat([f0, f0, f1, f1], 0)
    dc4 = torch.cat([f0, f1, f0, f1], 0)
    lsc4 = torch.cat([ls, ls0, ls, ls0], 0)
    wsp_eff = 0.0 if cfg_mode == "3b_nowsp" else wsp
    sched = _precompute_dpm2m_schedule(steps, t_eff, ws, wc, wsp_eff, startup="midpoint")
    gc1, bc1, gc2, bc2, cb4 = pipe.fast_pcore.prepare_traj(
        y16, q32, tid, u_style, ds4, dc4, lsc4, float(gamma))
    pcore_fn = pipe._get_callable("pcore", B, pipe.fast_pcore)

    def _eval(zz, tv):
        return pcore_fn(zz, torch.full((B,), tv, device=dev, dtype=torch.float32),
                        cb4, gc1, bc1, gc2, bc2).chunk(4, 0)

    def _comb(v_sc, v_s0, v_0c, v_00, rwc, rws, rwsp):
        if cfg_mode == "1b":
            v = v_sc
        elif cfg_mode == "2b_joint":
            v = v_00 + rws * (v_sc - v_00)
        else:
            v = v_00 + rwc * (v_0c - v_00) + rws * (v_sc - v_0c) + rwsp * (v_s0 - v_00)
        if rescale_phi > 0.0 and cfg_mode != "1b":
            sr = v_sc.flatten(1).std(1).view(B, 1, 1, 1).clamp_min(1e-4)
            sv = v.flatten(1).std(1).view(B, 1, 1, 1).clamp_min(1e-4)
            v = rescale_phi * v * (sr / sv) + (1.0 - rescale_phi) * v
        return v

    prev_v = None
    for row in sched:
        v1 = _comb(*_eval(z, row["t0"]), row["wc0"], row["ws0"], row["wsp0"])
        dt = row["dt"]
        if not row["need_midpoint"] and prev_v is not None:
            z = z + dt * (v1 + 0.5 * row["ratio_prev"] * (v1 - prev_v))
        elif row["need_midpoint"]:
            v2 = _comb(*_eval(z + 0.5 * dt * v1, row["tm"]),
                       row["wcm"], row["wsm"], row["wspm"])
            z = z + dt * v2
        else:
            z = z + dt * v1
        prev_v = v1
    return z


@torch.inference_mode()
def precompute_source_cache(pipe, sources, batch_size=8):
    t0, cache = time.time(), {}
    rels = [s["source_rel_path"] for s in sources]
    for s in range(0, len(rels), batch_size):
        sl = rels[s:s + batch_size]
        rgb = torch.stack([load_rgb01_from_rel(r) for r in sl]).to(pipe.device)
        feats = pipe.prepare_source(rgb, need_y16=True)
        for i, r in enumerate(sl):
            cache[r] = {k: v[i].detach().cpu() for k, v in feats.items()}
    print(f"[cache] {len(cache)} sources in {time.time() - t0:.1f}s", flush=True)
    return cache


@torch.inference_mode()
def generate_arm(pipe, arm, tasks, eps_750, src_cache, png_root, batch_size=8):
    name = arm["name"]
    legacy = png_root.parent / "raw" / name
    if (legacy / "meta.json").exists():
        print(f"[convert {name}] legacy raw -> PNG", flush=True)
        raw_dir_to_png(legacy, png_root, remove_raw=True)
    arm_png = png_root / name
    if (arm_png / "meta.json").exists():
        print(f"[gen {name}] cached PNG exists", flush=True)
        return arm_png
    t0 = time.time()
    writer = PNGWriter(name, png_root, kind=f"cleave_{arm['kind']}", expected_tasks=len(tasks))
    dev, kind, knob = pipe.device, arm["kind"], float(arm["knob"])
    for s in range(0, len(tasks), batch_size):
        sl = tasks[s:s + batch_size]
        z_s = torch.stack([src_cache[t["source_rel_path"]]["z_s"] for t in sl]).to(dev)
        c64 = torch.stack([src_cache[t["source_rel_path"]]["c64"] for t in sl]).to(dev)
        g16 = torch.stack([src_cache[t["source_rel_path"]]["g16"] for t in sl]).to(dev)
        q16 = torch.stack([src_cache[t["source_rel_path"]]["q16"] for t in sl]).to(dev)
        y16 = torch.stack([src_cache[t["source_rel_path"]]["y16"] for t in sl]).to(dev)
        tid = torch.tensor([int(t["target_style_id"]) for t in sl], dtype=torch.long, device=dev)
        eps = eps_750[s:s + len(sl)].to(dev)
        if kind == "e":
            c_in = torch.zeros_like(c64) if arm.get("drop_c64") else c64
            q_in = torch.zeros_like(q16) if arm.get("drop_q32") else q16
            rgb_out = pipe._decode_s10(pipe._run_ecore(z_s, c_in, q_in, tid, knob, eps))
        else:
            kw = make_v35_schedule(knob, ws_mul=P8_LOCKED_CFG["ws_mul"],
                                   wc_mul=P8_LOCKED_CFG["wc_mul"], dtau0=P8_LOCKED_CFG["dtau0"])
            lam = float(kw.pop("draft_lambda", 0.75))
            pm = arm.get("proto_mode", "k8")
            if pm == "k8":
                u_st = match_cnx_k8_submode(g16, tid, pipe.cnx_bank)
            elif pm == "k1_mean":
                u_st = pipe.sub_raw417[tid].mean(dim=1)
            else:
                u_st = torch.zeros((len(sl), pipe.sub_raw417.shape[-1]), device=dev, dtype=torch.float32)
            sm = arm.get("start_mode", "e_a3")
            if sm == "raw":
                ze_s = z_s
            elif sm == "raw_a3":
                ze_s = reconstruct_analytic_draft(z_s, tid, pipe.priors_a, mode="A3")
            else:
                ze = pipe._run_ecore(z_s, c64, q16, tid, lam, eps)
                ze_s = reconstruct_analytic_draft(
                    ze, tid, pipe.priors_a,
                    mode={"e_a0": "A0", "e_a1": "A1", "e_a2": "A2", "e_a3": "A3"}[sm])
            q_in = torch.zeros_like(q16) if arm.get("drop_q32") else q16
            y_in = torch.zeros_like(y16) if arm.get("drop_y16") else y16
            lsc = 0.0 if arm.get("drop_struct") else float(kw["lscale"])
            zo = integrate_ablation(
                pipe, ze_s, eps, y_in, q_in, tid, u_st,
                tau0=float(kw["tau0"]), ws=float(kw["ws"]), wc=float(kw["wc"]),
                wsp=float(kw["wsp"]), rescale_phi=(0.0 if arm.get("no_phi") else float(kw["rescale_phi"])),
                gamma=float(kw["gamma"]), lscale=lsc, steps=6, cfg_mode=arm.get("cfg_mode", "4b"))
            rgb_out = pipe._decode_s10(zo)
        writer.append([t["task_id"] for t in sl], rgb_out)
    writer.finish(arm=name, desc=arm["desc"], utc=utc())
    print(f"[gen {name}] {len(tasks)} tasks in {time.time() - t0:.1f}s", flush=True)
    return arm_png


def update_summary(out_dir, all_arms):
    meas_root, summaries, paired = out_dir / "measured", {}, {}
    for arm in all_arms:
        name = arm["name"]
        ej = meas_root / name / "eval.json"
        if not ej.exists():
            continue
        rows = read_json(ej)["rows"]
        cr = [r for r in rows if bool(r["is_cross"])]
        sm = [r for r in rows if not bool(r["is_cross"])]
        summaries[name] = {
            "desc": arm["desc"], "anchor": arm["anchor"], "n_rows": len(rows),
            "cross600": {
                "dino_c": sum(r["dino_c"] for r in cr) / len(cr),
                "dino_s": sum(r["dino_s"] for r in cr) / len(cr),
                "csd_top1": sum(r["target_top1"] for r in cr) / len(cr),
                "lpips": sum(r["lpips"] for r in cr) / len(cr),
            },
            "same150": {
                "dino_c": sum(r["dino_c"] for r in sm) / len(sm),
                "csd_top1": sum(r["target_top1"] for r in sm) / len(sm),
            },
        }
    for arm in all_arms:
        name, anc = arm["name"], arm["anchor"]
        if anc and name in summaries and anc in summaries and summaries[name]["n_rows"] == 750:
            paired[name] = {"anchor": anc, "boot": paired_cluster_bootstrap(
                meas_root / name / "eval.json", meas_root / anc / "eval.json")}
    rep = {"utc": utc(), "n_done": len(summaries), "n_total": len(all_arms),
           "summaries": summaries, "paired_vs_anchor": paired}
    save_json(out_dir / "ablation_summary.json", rep)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "ablation_v35_contrib_3060"))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--referee-batch", type=int, default=32)
    ap.add_argument("--compile-mode", default="reduce-overhead")
    ap.add_argument("--keep-png", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    png_root, meas_root = out_dir / "png", out_dir / "measured"
    out_dir.mkdir(parents=True, exist_ok=True)
    tj = read_json(ROOT / "eval_protocol/tasks_750.json")
    tasks = tj["tasks"][:8] if args.smoke else tj["tasks"]
    sources = ([s for s in tj["sources"] if s["source_rel_path"] in {t["source_rel_path"] for t in tasks}]
               if args.smoke else tj["sources"])
    eps_750 = _eval_eps_750(len(tj["tasks"]))[:len(tasks)]
    all_arms = [a for _, arms in CHUNKS for a in arms]
    chunks_run = ([("smoke", [CHUNKS[0][1][0], CHUNKS[0][1][4], CHUNKS[1][1][0],
                              CHUNKS[2][1][0], CHUNKS[3][1][1]])]
                  if args.smoke else CHUNKS)
    print(f"[config] batch={args.batch_size} referee={args.referee_batch} "
          f"compile={args.compile_mode or 'off'} keep_png={args.keep_png}", flush=True)
    src_cache, t0 = None, time.time()
    for cname, arms in chunks_run:
        pending = [a for a in arms if not (meas_root / a["name"] / "eval.json").exists()]
        if not pending:
            continue
        print(f"\n=== [{cname}] gen {len(pending)} arms ({(time.time() - t0) / 60:.1f}m) ===", flush=True)
        pipe = make_optimized_pipeline(
            bundle_dir=ROOT / "deploy_bundle_v35", load_pcore=True,
            compile_mode=args.compile_mode, compile_batches=(args.batch_size,))
        pipe.compile_mode = ""
        if src_cache is None:
            src_cache = precompute_source_cache(pipe, sources, batch_size=8)
        pipe.compile_mode = args.compile_mode
        items = [(generate_arm(pipe, a, tasks, eps_750, src_cache, png_root, args.batch_size),
                  meas_root / a["name"], a["name"]) for a in pending]
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        if args.smoke:
            print("[smoke] PASS!", flush=True)
            shutil.rmtree(out_dir, ignore_errors=True)
            return
        run_measure_batch_subprocess(items, device="cuda", write_png=False,
                                     micro_batch=args.referee_batch)
        if not args.keep_png:
            for rdir, mdir, _ in items:
                if (mdir / "eval.json").exists():
                    shutil.rmtree(rdir / "images", ignore_errors=True)
        rep = update_summary(out_dir, all_arms)
        print(f"=== [{cname}] DONE {rep['n_done']}/{rep['n_total']} ({(time.time() - t0) / 60:.1f}m) ===", flush=True)
        for a in pending:
            s = rep["summaries"][a["name"]]["cross600"]
            print(f"  {a['name']:24s} C={s['dino_c']:.4f} S={s['dino_s']:.4f} "
                  f"Top1={s['csd_top1'] * 100:5.2f}% LPIPS={s['lpips']:.4f}", flush=True)
    print(f"\nALL DONE in {(time.time() - t0) / 60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
