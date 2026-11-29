"""Serial 3060 continuation for reconstructed F1 inputs and fresh evaluation.

Historical F1 summaries/raw remain read-only. The original generator is reused
with explicit runtime paths and a verified C2 checkpoint; its spec builder is
disabled. Each GPU stage runs in a separate process under a single tmux worker.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from .common import ROOT, read, sha, write

BASE = ROOT / "runs/paper_evidence_r3/f1/rebuilt_v1"
SESSION = "cleave-r3-f1-rebuilt"
CORE_ARMS = ([f"F1_CLEAVE_E_l{x}" for x in ("050", "075", "100")]
             + [f"F1_CLEAVE_PE_{x}" for x in ("s060", "s085", "s100", "s150", "s100_wrong")]
             + [f"F1_CLEAVE_One_{x}" for x in ("t35", "t50", "t65", "t50_wrong")])
C2 = ROOT / "runs/v34_frontier/stage_c/C2_44m_q32/C2_44m_q32_final.pt"
CORE_C2_SHA = "50bcbb4fbc3daf527a0349d2e68b604914c216fae3ac9746b2a49efb3c36ad4c"


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _safe_base(value):
    base = Path(value).resolve()
    allowed = (ROOT / "runs/paper_evidence_r3/f1").resolve()
    if allowed not in base.parents or base.name != "rebuilt_v1":
        raise ValueError("Fresh F1 worker must use runs/paper_evidence_r3/f1/rebuilt_v1")
    return base


def _environment():
    env = os.environ.copy()
    env.update(PYTHONPATH=str(ROOT), PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", WEAVE_ASSET_ROOT=str(ROOT.parent),
               WEAVE_EVAL_CACHE_ROOT=str(ROOT.parent / "eval_cache"),
               TORCH_HOME=str(ROOT.parent / "eval_cache/torch"))
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env.pop("PYTORCH_ALLOC_CONF", None)
    return env


def _spec(base):
    import torch
    path = base / "artist_holdout_750_spec.pt"
    spec = torch.load(path, map_location="cpu", weights_only=False)
    tasks = spec["tasks"]
    if len(tasks) != 750 or len({t["task_id"] for t in tasks}) != 750:
        raise ValueError("Fresh reconstructed F1 spec requires 750 exact tasks")
    if len({t["source_pos"] for t in tasks}) != 150 or len({t["source_artist"] for t in tasks}) != 38:
        raise ValueError("Fresh F1 requires 150 sources and 38 artist clusters")
    return spec


def _raw_complete(path, ids):
    meta = path / "meta.json"
    if not meta.is_file():
        return False
    data = read(meta)
    actual = [tid for batch in data.get("batches", []) for tid in batch["ids"]]
    if data.get("n_tasks") != 750 or actual != ids or any(not (path / b["file"]).is_file() for b in data["batches"]):
        raise ValueError(f"Incomplete or mismatched existing fresh raw output: {path}")
    return True


def _install_legacy(base):
    """Redirect only this process; refuse original builder and unsafe P8 paths."""
    from exp.paper_audit import f1_artist_holdout as legacy
    spec = _spec(base)
    legacy.F1_DIR = base
    legacy.SPEC_PATH = base / "artist_holdout_750_spec.pt"

    def existing_spec(*, device="cuda"):
        return spec

    legacy.build_or_load_artist_holdout_spec = existing_spec
    original_load = legacy.load_pcore_v35

    def exact_c2(_path, *, weight_key="ema", device="cuda"):
        if weight_key != "ema" or sha(C2) != CORE_C2_SHA:
            raise ValueError("Locked fresh F1 C2 checkpoint or weight key changed")
        return original_load(C2, weight_key=weight_key, device=device)

    legacy.load_pcore_v35 = exact_c2
    return legacy, spec


def _core_generate(base):
    from src.utils.raw_io import RawWriter
    import torch
    legacy, spec = _install_legacy(base)
    ids = [t["task_id"] for t in spec["tasks"]]
    for arm in CORE_ARMS:
        _raw_complete(base / "raw" / arm, ids)
    started = time.monotonic()
    progress_file = base / "generation_progress.json"
    state = {"sequence": 0}

    class ProgressWriter(RawWriter):
        def append(self, task_ids, rgb01, z_final=None):
            super().append(task_ids, rgb01, z_final=z_final)
            state["sequence"] += 1
            done = sum(750 for arm in CORE_ARMS if (base / "raw" / arm / "meta.json").is_file()) + self.n
            elapsed = time.monotonic() - started
            row = {"phase": "generate", "arm": self.arm_name, "arm_completed": self.n,
                   "arm_total": 750, "total_arms": 12, "completed_images": done,
                   "sequence": state["sequence"], "elapsed_monotonic_seconds": elapsed,
                   "sec_per_image": elapsed / max(1, done), "eta_seconds": elapsed / max(1, done) * max(0, 9000 - done),
                   "utc": _now(), "peak_vram_gb": torch.cuda.max_memory_allocated() / 1024**3}
            write(progress_file, row)
            if self.n == len(task_ids) or self.n % 100 < len(task_ids) or self.n == 750:
                print("F1_GENERATE", json.dumps(row), flush=True)

    legacy.RawWriter = ProgressWriter
    legacy.generate_f1_arms("cuda")
    for arm in CORE_ARMS:
        if not _raw_complete(base / "raw" / arm, ids):
            raise ValueError(f"Missing generated arm {arm}")
    write(base / "generation_complete.json", {"status": "complete", "arms": CORE_ARMS,
          "n_images": 9000, "spec_sha256": sha(base / "artist_holdout_750_spec.pt"),
          "elapsed_monotonic_seconds": time.monotonic() - started})


def _core_measure(base):
    legacy, spec = _install_legacy(base)
    legacy.measure_f1_worker("cuda")
    expected = {t["task_id"] for t in spec["tasks"]}
    records = []
    for arm in CORE_ARMS:
        path = base / "measured" / arm / "eval.json"
        data = read(path)
        rows = data["rows"]
        if len(rows) != 750 or {r["task_id"] for r in rows} != expected or not all(r["is_cross"] for r in rows):
            raise ValueError(f"Incomplete fresh evaluation: {arm}")
        if any(not 0 <= int(row["tgt_style_id"]) < 5 for row in rows):
            raise ValueError(f"Invalid native fresh score rows: {arm}")
        records.append({"arm": arm, "eval_sha256": sha(path), "n_total": 750})
    write(base / "measurement_complete.json", {"status": "complete", "scope": "reconstructed fresh F1 evaluation",
          "reference_bank": "Fresh spec original RGB features; never mixed with historical summary",
          "spec_sha256": sha(base / "artist_holdout_750_spec.pt"), "arms": records})


def external_preflight(base):
    """Check known exact runner/weight paths only; no download or broad search."""
    sg = ROOT.parent / "StyleGallery_src/StyleGallery-main"
    required = [sg / "pipeline.py", ROOT / "docs/baseline/StyleGallery/batch_stylegallery_fast.py",
                sg / "pretrained_models/runwayml_stable-diffusion-v1-5/model_index.json",
                sg / "pretrained_models/runwayml_stable-diffusion-v1-5/unet/diffusion_pytorch_model.bin",
                sg / "pretrained_models/lcm-lora-sd1.5/lcm-lora-sdv1-5/pytorch_lora_weights.safetensors",
                sg / "pretrained_models/facebook/dinov2-base/config.json"]
    dependencies = {name: importlib.util.find_spec(name) is not None for name in ("diffusers", "transformers", "sklearn")}
    report = {"StyleGallery": {"repo": str(sg), "required": {str(p): p.is_file() for p in required},
                               "dependencies": dependencies}}
    report["StyleGallery"]["ready"] = all(report["StyleGallery"]["required"].values()) and all(dependencies.values())
    for name, directory in (("StyTr2", ROOT.parent / "StyTr2"), ("AesPA", ROOT.parent / "AesPA-Net")):
        report[name] = {"checked_exact_repo": str(directory), "repo_present": directory.is_dir(),
                        "ready": False, "reason": "No reviewed frozen F1 runner/weight command registered; continue core first"}
    write(base / "external_preflight.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def _instance_scores(base):
    """Add actual-reference cosine scores without changing native eval.json."""
    import numpy as np
    import torch
    from PIL import Image
    from .scoring import _features, _load_referee
    spec = _spec(base)
    byid = {t["task_id"]: (i, t) for i, t in enumerate(spec["tasks"])}
    state = _load_referee("cuda")
    ref_dino = spec["ref_dino_original"].float()
    ref_csd = spec["ref_csd_original"].float()
    if tuple(ref_dino.shape)[0] != 150 or tuple(ref_csd.shape)[0] != 150:
        raise ValueError("Fresh original-RGB instance reference bank must be flattened STYLES x 30")
    from .f1_reference_contract import _canonical_rgb
    refs_doc = read(ROOT / "eval_protocol/references_v1.json")["references"]
    indexed_refs = [r for style in ("Early_Renaissance", "Impressionism", "Minimalism", "Rococo", "Ukiyo_e")
                    for r in refs_doc[style]]
    evaluator = {str(Path(__file__).relative_to(ROOT)): sha(Path(__file__)),
                 "scoring.py": sha(Path(__file__).with_name("scoring.py"))}
    for arm in CORE_ARMS:
        raw = base / "raw" / arm
        original = base / "measured" / arm / "eval.json"
        out = original.with_name("eval_instance_fresh.json")
        if out.is_file():
            continue
        data = read(original)
        rows = {r["task_id"]: dict(r) for r in data["rows"]}
        for batch in read(raw / "meta.json")["batches"]:
            pl = torch.load(raw / batch["file"], map_location="cpu", weights_only=False)
            images = [Image.fromarray(a) for a in pl["rgb_u8"].permute(0, 2, 3, 1).numpy()]
            df, cf, _ = _features(images, state, batch=4)
            for i, task_id in enumerate(pl["ids"]):
                index, task = byid[task_id]
                requested_target = (task["target_style_id"] + (2 if arm.endswith("wrong") else 0)) % 5
                ref_index = requested_target * 30 + index % 30
                ref_record = indexed_refs[ref_index]
                ref_row = {"ref_original_sha256": ref_record["sha256"], "ref_id": ref_record["stem"],
                           "evaluator_code_sha256": evaluator}
                ref_path = ROOT / ref_record["rel_path"]
                canonical = _canonical_rgb(ref_path)
                with Image.open(ref_path) as ref_image:
                    original_rgb = np.asarray(ref_image.convert("RGB"))
                ref_row["reference_canonical_pixel_sha256"] = hashlib.sha256(canonical.tobytes()).hexdigest()
                ref_row["reference_original_rgb_sha256"] = hashlib.sha256(original_rgb.tobytes()).hexdigest()
                row = rows[task_id]
                row.update(ref_original_sha256=ref_row["ref_original_sha256"], ref_id=ref_row["ref_id"],
                           ref_index=ref_index, reference_contract="references_v1_original_rgb_150_flat",
                           expected_correct_ref_index=task["target_style_id"] * 30 + index % 30,
                           actual_run_ref_index=ref_index,
                           instance_scope="actual_requested_wrong_reference" if arm.endswith("wrong") else "correct_requested_reference",
                           reference_canonical_pixel_sha256=ref_row["reference_canonical_pixel_sha256"],
                           reference_original_rgb_sha256=ref_row["reference_original_rgb_sha256"],
                           evaluator_code_sha256=evaluator)
                if arm.endswith("wrong"):
                    wrong_target = (task["target_style_id"] + 2) % 5
                    row["run_target_style_id"] = wrong_target
                    row["run_target_style"] = ("Early_Renaissance", "Impressionism", "Minimalism", "Rococo", "Ukiyo_e")[wrong_target]
                row.update(inst_dino_s=float(df[i] @ ref_dino[ref_index].numpy()),
                           inst_csd=float(cf[i] @ ref_csd[ref_index].numpy()))
        data.update(rows=[rows[t["task_id"]] for t in spec["tasks"]],
                    fresh_original_eval_sha256=sha(original), scope="reconstructed fresh F1 instance scores")
        write(out, data)
        print("F1_INSTANCE_COMPLETE", arm, flush=True)


def _repair_lpips(base):
    import torch
    import lpips
    from .lpips_repair import _lpips_values, _model_sha, preflight_arm, repair_arm, validate_spec
    spec = validate_spec(base / "artist_holdout_750_spec.pt")
    arms = []
    for arm in CORE_ARMS:
        inputs = preflight_arm(spec, base, arm)
        path = inputs.eval_path.with_name("eval_lpips_v2.json")
        if path.is_file():
            from .f1_statistics import lpips_contract
            checked = lpips_contract(path.resolve(), sha(path), spec)
            if checked["status"] != "valid":
                raise ValueError(f"Existing fresh LPIPS v2 invalid: {arm}: {checked['reason']}")
        else:
            arms.append((arm, inputs))
    if not arms:
        write(base / "lpips_v2_complete.json", {"status": "complete", "all_arms": CORE_ARMS, "reused_validated": True})
        return
    if torch.cuda.device_count() < 1:
        raise RuntimeError("LPIPS v2 repair requires the 3060 CUDA device")
    model = lpips.LPIPS(net="alex", verbose=False).eval().cuda()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    started = time.monotonic()
    out = []
    model_hash = _model_sha(model)
    identity = _lpips_values(model, spec.source_u8[:1], spec.source_u8[:1], "cuda")[0]
    if abs(identity) > 1e-6:
        raise ValueError(f"Identity LPIPS sanity failed: {identity}")
    for arm, inputs in arms:
        result = repair_arm(spec, inputs, model, device="cuda", batch_size=4,
                            model_sha=model_hash, identity_lpips=identity)
        out.append({"arm": arm, "path": str(result), "sha256": sha(result)})
        print("F1_LPIPS", json.dumps({"arm": arm, "completed_arms": len(out), "total_arms": len(arms),
              "sequence": len(out), "elapsed_monotonic_seconds": time.monotonic() - started}), flush=True)
    write(base / "lpips_v2_complete.json", {"status": "complete", "arms": out, "all_arms": CORE_ARMS,
          "elapsed_monotonic_seconds": time.monotonic() - started,
          "scope": "Fresh original RGB/output pairs; versioned rows only; old eval.json preserved"})


def _worker(phase, base):
    if phase == "generate":
        _core_generate(base)
    elif phase == "measure":
        _core_measure(base)
    elif phase == "lpips":
        _repair_lpips(base)
    elif phase == "instances":
        _instance_scores(base)
    elif phase == "external":
        if importlib.util.find_spec("exp.paper_evidence.f1_sg") is None:
            raise RuntimeError("F1 SG worker is not synced; run the core-only queue first")
        subprocess.run([sys.executable, "-u", "-m", "exp.paper_evidence.f1_sg", "--base", str(base),
                        "--repo", str(ROOT.parent / "StyleGallery_src/StyleGallery-main"), "--run"], check=True)


def _run_queue(base, *, core_only=False):
    import fcntl
    base.mkdir(parents=True, exist_ok=True)
    lock = (base / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    env = _environment()
    spec = base / "artist_holdout_750_spec.pt"
    audit = base / "artist_holdout_audit.json"
    stages = []
    if not (base / "rebuild_provenance.json").is_file():
        stages.append(("rebuild", ["exp.paper_evidence.f1_rebuild", "--out", str(base), "--batch", "8"]))
    if not (base / "f1_reference_contract.provenance.json").is_file():
        stages.append(("export", ["exp.paper_evidence.f1_reference_contract", "--spec", str(spec), "--audit", str(audit), "--out-dir", str(base)]))
    stages += [
        ("generate", ["exp.paper_evidence.f1_continuation", "--base", str(base), "--worker", "generate"]),
        ("measure", ["exp.paper_evidence.f1_continuation", "--base", str(base), "--worker", "measure"]),
        ("instances", ["exp.paper_evidence.f1_continuation", "--base", str(base), "--worker", "instances"]),
        ("lpips", ["exp.paper_evidence.f1_continuation", "--base", str(base), "--worker", "lpips"]),
    ]
    if not core_only:
        stages += [("external", ["exp.paper_evidence.f1_continuation", "--base", str(base), "--worker", "external"])]
    state = {"state": "running", "scope": "reconstructed fresh F1; independent from historical F1 summary", "pid": os.getpid(), "stages": {}}
    status_path = base / "queue_status.json"
    old = read(status_path) if status_path.is_file() else {}
    failed = False
    for name, command in stages:
        if old.get("stages", {}).get(name, {}).get("status") == "complete":
            state["stages"][name] = old["stages"][name]
            continue
        state.update(current=name, updated_utc=_now())
        state["stages"][name] = {"status": "running", "started_utc": _now()}
        write(status_path, state)
        print("F1_STAGE_START", name, flush=True)
        with (base / (name + ".log")).open("a", encoding="utf-8") as stream:
            p = subprocess.Popen([sys.executable, "-u", "-m", *command], cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            state["stages"][name]["pid"] = p.pid
            write(status_path, state)
            code = p.wait()
        state["stages"][name].update(status="complete" if code == 0 else "failed", exit_code=code, finished_utc=_now())
        write(status_path, state)
        print("F1_STAGE_FINISH", name, code, flush=True)
        if code and name in ("rebuild", "export", "generate", "measure", "instances", "lpips"):
            failed = True
            break
    state.update(state="failed" if failed else "finished", current=None, updated_utc=_now())
    write(status_path, state)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=BASE)
    ap.add_argument("--launch", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--core-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Verify CPU inputs and show the fixed queue; no GPU model initialization")
    ap.add_argument("--worker", choices=("generate", "measure", "instances", "lpips", "external"))
    a = ap.parse_args()
    base = _safe_base(a.base)
    if a.dry_run:
        from .f1_rebuild import DEFAULT_CACHE, RECOVERY, input_contract
        input_contract(RECOVERY / "candidate_selection_I_original_inputs_3060.json",
                       ROOT / "runs/paper_audit/f1_summary.json", RECOVERY / "candidate_I_source_hashes.json",
                       DEFAULT_CACHE, base)
        if sha(C2) != CORE_C2_SHA:
            raise ValueError("C2 checkpoint hash differs from the locked P8 model")
        print(json.dumps({"state": "ready_no_gpu", "base": str(base), "stages": ["rebuild", "export", "generate", "measure", "instances", "lpips"],
                          "arms": CORE_ARMS, "n_images": 9000, "c2_sha256": CORE_C2_SHA}, indent=2))
    elif a.preflight:
        external_preflight(base)
    elif a.worker:
        _worker(a.worker, base)
    elif a.launch:
        if subprocess.run(["tmux", "has-session", "-t", SESSION], capture_output=True).returncode == 0:
            raise SystemExit("Existing F1 tmux; inspect instead of duplicating")
        busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
        if busy.strip():
            raise SystemExit("GPU compute processes exist: " + busy.strip())
        base.mkdir(parents=True, exist_ok=True)
        args = [sys.executable, "-u", "-m", "exp.paper_evidence.f1_continuation", "--base", str(base)]
        if a.core_only:
            args.append("--core-only")
        cmd = shlex.join(args) + " > " + shlex.quote(str(base / "queue.log")) + " 2>&1"
        subprocess.run(["tmux", "new-session", "-d", "-s", SESSION, "-c", str(ROOT), cmd], env=_environment(), check=True)
        print("LAUNCHED", SESSION, flush=True)
    else:
        _run_queue(base, core_only=a.core_only)


if __name__ == "__main__":
    main()
