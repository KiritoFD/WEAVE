"""Focused 3060 real-RGB timing for V36; reuse all existing E/P measurements.

``--inspect`` is CPU-only. ``--measure`` runs only after F1 GPU stages finish,
using the exact F1 source/reference PNG pixels also supplied to its baselines.
It times resident host float32 RGB -> host float32 RGB, including H2D/D2H.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gc
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np

from .common import ROOT, read, sha, write

BASE = ROOT / "runs/paper_evidence_r3/f1/rebuilt_v1"
BUNDLE = ROOT / "runs/deploy_bundle_v35"
SPEED = ROOT / "runs/paper_evidence_r3/s3/speed"
WARMUP, REPETITIONS, BATCHES = 6, 25, (1, 4)
S3_FILES = tuple(f"{variant}_{mode}_b{batch}.json"
                 for variant in ("optimized", "a0trt")
                 for mode in ("e_l075", "p_s072") for batch in BATCHES)


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def timing_summary(values):
    a = [float(x) for x in values]
    if not a:
        return {"n": 0}
    if not all(np.isfinite(x) and x >= 0 for x in a):
        raise ValueError("Timing samples must be finite and nonnegative")
    return {"n": len(a), "mean_seconds": statistics.fmean(a),
            "p50_seconds": float(np.percentile(a, 50)),
            "p95_seconds": float(np.percentile(a, 95)),
            "max_seconds": max(a), "total_seconds": sum(a)}


def _mapped_path(recorded):
    """Map only an explicit WEAVE-relative path; never search by filename."""
    path = Path(recorded)
    if path.is_file():
        return path
    normalized = str(recorded).replace("\\", "/")
    if "/WEAVE/" in normalized:
        return ROOT / normalized.split("/WEAVE/", 1)[1]
    return path


def _subset(base):
    manifest = base / "sg_fresh_manifest.csv"
    preprocess = base / "sg_fresh_preprocess_manifest.json"
    receipt = read(preprocess)
    if sha(manifest) != receipt["manifest_sha256"]:
        raise ValueError("F1 RGB manifest differs from its materialization receipt")
    with manifest.open(encoding="utf-8", newline="") as stream:
        all_rows = list(csv.DictReader(stream))
    if len(all_rows) != 750 or len({x["task_id"] for x in all_rows}) != 750:
        raise ValueError("Expected the complete fresh F1 750-task manifest")
    # Input-only fixed selection: first five different artists, all five targets.
    source_ids, artists = [], set()
    for row in all_rows:
        if row["artist_id"] not in artists:
            artists.add(row["artist_id"])
            source_ids.append(row["source_id"])
        if len(source_ids) == 5:
            break
    selected = [x for x in all_rows if x["source_id"] in source_ids]
    by_path = {x["path"]: x for kind in ("source_pngs", "reference_pngs")
               for x in receipt[kind]}
    records = []
    for row in selected:
        task_index = int(row["original_task_index"])
        item = {"task_id": row["task_id"], "task_index": task_index,
                "source_pos": task_index // 5, "source_id": row["source_id"], "source_artist": row["artist_id"],
                "target_style_id": int(row["target_style_id"]), "ref_id": row["ref_id"],
                "ref_index": int(row["ref_index"])}
        if task_index % 5 != item["target_style_id"]:
            raise ValueError("F1 task order no longer matches source_pos*5+target_style_id")
        for kind, column in (("source", "source_path"), ("reference", "style_paths")):
            entry = by_path[row[column]]
            if entry["png_sha256"] != row["source_png_sha256" if kind == "source" else "ref_png_sha256"]:
                raise ValueError("F1 PNG hash receipts disagree")
            item[kind] = {"path": str(_mapped_path(row[column])),
                          "png_sha256": entry["png_sha256"],
                          "pixel_sha256": entry["pixel_sha256"],
                          "original_sha256": entry["raw_sha256"],
                          "preprocess": entry["preprocess"]}
        records.append(item)
    if len(records) != 25 or len({x["source_artist"] for x in records}) != 5:
        raise ValueError("Need five fixed distinct artists x five target movements")
    return records, {"manifest_sha256": sha(manifest), "preprocess_sha256": sha(preprocess),
                     "spec_sha256": receipt["identity_provenance"]["spec"]["sha256"],
                     "selection": "first five distinct artists in frozen F1 order; all five targets; no scores read"}


def _baseline_receipts(base):
    result = {"S3_E_P_reused": {}}
    for name in S3_FILES:
        path = SPEED / name
        result["S3_E_P_reused"][name] = {
            "path": str(path), "present": path.is_file(),
            **({"sha256": sha(path), "record": read(path)} if path.is_file() else {})}
    execution = base / "sg_artist750/execution.jsonl"
    if execution.is_file():
        rows = [json.loads(line) for line in execution.read_text(encoding="utf-8").splitlines() if line.strip()]
        successful = [r for r in rows if r.get("success") is True and r.get("returncode") == 0]
        unique = {r["task_id"]: r for r in successful}
        result["StyleGallery"] = {"execution_sha256": sha(execution), "attempt_rows": len(rows),
            "successful_unique_tasks": len(unique), "failed_attempt_rows": len(rows) - len(successful),
            "complete750": len(unique) == 750,
            "per_task_seconds": timing_summary([r["cold_wall_s"] for r in unique.values()]),
            "peak_vram_mib_max": max((r.get("peak_device_memory_MiB_nvidia_smi") or 0 for r in successful), default=None),
            "scope": "persistent runner per-task wall: PNG preparation, matching, LCM28x3 optimization, PNG save; shared model initialization excluded; caches enabled"}
    for method, name in (("StyTr2", "stytr2_progress.json"), ("AesPA", "aespa_progress.json")):
        progress = base / name
        score = base / "measured_unified" / ("F1_" + method) / "eval.json"
        provenance = score.with_name("eval.provenance.json")
        meta = base / "raw" / ("F1_" + method) / "meta.json"
        if progress.is_file():
            result[method] = {"progress_sha256": sha(progress), "record": read(progress),
                "raw_meta_sha256": sha(meta) if meta.is_file() else None,
                "unified_score_sha256": sha(score) if score.is_file() else None,
                "unified_provenance_sha256": sha(provenance) if provenance.is_file() else None,
                "scope": "actual F1 runner cumulative seconds/image including PNG read/preprocess/model/raw output write; shared initialization excluded; per-task P50/P95 not recorded"}
    return result


def inspect(base=BASE):
    base = Path(base)
    records, contracts = _subset(base)
    files = {"v36_checkpoint": ROOT / "runs/v36_art_foundation/checkpoints/v36_main_p2_final.pt",
             "v36_priors": ROOT / "runs/v36_art_foundation/cache/v36_seen_train_priors.pt",
             "source_a0": ROOT / "runs/a0/a0_encoder_only.pt",
             "v32_q32_v18_luma": BUNDLE / "tiny_tensors.pt",
             "sd0_config": ROOT / "deliver/checkpoints/sd0_vae/config.json",
             "s10": ROOT / "deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt"}
    assets = {key: {"path": str(path), "present": path.is_file(),
                    **({"bytes": path.stat().st_size, "sha256": sha(path)} if path.is_file() else {})}
              for key, path in files.items()}
    rebuild = read(base / "rebuild_provenance.json")
    original_a0 = rebuild["contract"]["inputs"]["a0"]
    assets["source_a0"]["f1_rebuild_input_sha256"] = original_a0["sha256"]
    assets["source_a0"]["matches_f1_rebuild_input"] = assets["source_a0"].get("sha256") == original_a0["sha256"]
    for record in records:
        for kind in ("source", "reference"):
            entry = record[kind]
            path = Path(entry["path"])
            entry["present"] = path.is_file()
            entry["sha256_verified"] = path.is_file() and sha(path) == entry["png_sha256"]
    return {"schema": "v36_real_rgb_efficiency_n1_v2", "created_utc": _now(),
            "hardware_scope": "RTX3060 only; existing S3 E/P timing receipts reused without rerunning",
            "contracts": contracts, "sample": records, "assets": assets,
            "same_hardware_receipts": _baseline_receipts(base),
            "cross_method_speed_claim": "not supported: external baselines include PNG preparation/output and use different runner boundaries; report their measured scopes separately, do not compute cross-model speedup from these heterogeneous receipts",
            "input_rgb_ready": all(r[k]["sha256_verified"] for r in records for k in ("source", "reference")),
            "models_present": all(assets[key]["present"] for key in files),
            "model_contracts_verified": assets["source_a0"]["matches_f1_rebuild_input"],
            "source_a0_weight_contract": {"checkpoint": str(files["source_a0"]),
                "loader": "exp.v25.r14_e2e_benchmark.load_a0_encoder reads A0_ENC_CKPT at runs/a0/a0_encoder_only.pt; loads state_dict, casts model half like production E-Core path",
                "F1_path": "f1_rebuild._features and f1_artist_holdout.build_or_load_artist_holdout_spec call load_a0_encoder(...).float(); this benchmark follows that FP16-rounded-weight->FP32 compute contract"},
            "measure_contract": {"batches": list(BATCHES), "warmup": WARMUP, "repetitions": REPETITIONS,
                "scope": "resident host float32 source/reference RGB512 -> host float32 output RGB512; synchronized wall including H2D/D2H; disk/PIL/host batching/RNG generation excluded",
                "reference_modes": ["fresh_reference: both RGB inputs re-encoded every call", "cached_reference: source RGB every call; exact task-mapped original references encoded once then indexed by ref_index; construction measured separately"],
                "source": "F1 formula: A0 FP16-rounded weights cast to FP32, V32 Stiefel Q32, V18 luminance Y16; no source cache",
                "reference": "V36 formula: SD0 FP16 encoder, BF16-autocast stat1561 rounded FP16 then FP32, FP32 style MLP",
                "inference": "V36 P2, Reference-A3 I2, tau0=.50, steps6, wj3.8, wc1.6, gamma=.85; S10 FP16 decode",
                "quality_boundary": "new RGB recomputation timing; batch/precision rounding can differ from frozen F1 latent caches; no new quality claim"}}


def _load_images(records):
    import torch
    from PIL import Image
    images = []
    started = time.monotonic()
    for record in records:
        row = dict(record)
        for kind in ("source", "reference"):
            path = Path(record[kind]["path"])
            if sha(path) != record[kind]["png_sha256"]:
                raise ValueError(f"Changed {kind} PNG: {path}")
            with Image.open(path) as image:
                rgb = np.array(image.convert("RGB"), dtype=np.uint8)
            if rgb.shape != (512, 512, 3) or hashlib.sha256(rgb.tobytes()).hexdigest() != record[kind]["pixel_sha256"]:
                raise ValueError(f"Changed {kind} pixels: {path}")
            row[kind + "_tensor"] = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.)
        images.append(row)
    return images, time.monotonic() - started


class V36RGB:
    """The F1 V36 computation with fresh RGB encoders and explicit reference cache."""

    def __init__(self):
        import torch
        from exp.v25.r14_e2e_benchmark import load_a0_encoder
        from exp.v32_nodino.cnx_layout import ConvNeXtTinyStage3Extractor
        from exp.v35_cleave_one.prepare_data import _load_sd_vae_encoder
        from exp.v35_cleave_one.style_features import ConvNeXtExplicitAndPatchBackbone
        from exp.v36_art_foundation.eval_v36 import load_v36_models
        from src.utils import load_s10_decoder
        self.source_encoder = load_a0_encoder("cuda").float()
        # Only .encode() is used. Avoid retaining unused original decoder weights.
        self.source_encoder.decoder = None
        self.reference_encoder = _load_sd_vae_encoder("cuda")
        self.reference_encoder.decoder = None
        self.gray = ConvNeXtTinyStage3Extractor("cuda").eval()
        self.style_backbone = ConvNeXtExplicitAndPatchBackbone("cuda").eval()
        self.pcore, self.style_mlp, self.priors = load_v36_models(
            ROOT / "runs/v36_art_foundation/checkpoints/v36_main_p2_final.pt", "cuda")
        self.s10 = load_s10_decoder("cuda")
        self.tiny = torch.load(BUNDLE / "tiny_tensors.pt", map_location="cuda", weights_only=False)
        # Deployment serialization stores the luma bias as a Python scalar.
        self.tiny["luma_proj"] = {key: torch.as_tensor(value, device="cuda").float()
                                  for key, value in self.tiny["luma_proj"].items()}
        self.flow_calls = self.conditioned_examples = 0
        self.source_calls = self.reference_calls = self.style_calls = self.decoder_calls = 0
        self.hook = self.pcore.register_forward_hook(self._count_flow)

    def _count_flow(self, module, args, output):
        self.flow_calls += 1
        self.conditioned_examples += int(args[0].shape[0])

    def counters(self):
        return {key: getattr(self, key) for key in ("flow_calls", "conditioned_examples", "source_calls", "reference_calls", "style_calls", "decoder_calls")}

    def reference(self, rgb):
        from exp.v35_cleave_one.prepare_data import _encode_rgb_scaled
        from src.utils.runtime import bf16_autocast
        self.reference_calls += 1
        z_ref = _encode_rgb_scaled(self.reference_encoder, rgb).float()
        with bf16_autocast("cuda"):
            stat = self.style_backbone.extract_stat_1561(rgb).float().half().float()
        self.style_calls += 1
        return z_ref, self.style_mlp(stat)

    def run(self, source, reference, noise, *, reference_cache=None, events=None):
        import torch
        from exp.v20.slf_flow import project_latent_y16_lcn
        from exp.v32_nodino.cnx_layout import extract_cnx_q32
        from exp.v36_art_foundation.eval_v36 import reconstruct_reference_a3, sample_v36_ode
        from src.utils import decode_s10

        def stage(name, function):
            if events is None:
                return function()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            value = function()
            end.record()
            events[name] = start, end
            return value

        x, eps = stage("h2d_source_noise", lambda: (source.to("cuda"), noise.to("cuda")))
        self.source_calls += 1
        z = stage("source_a0", lambda: (self.source_encoder.encode(x * 2 - 1).latent_dist.mean * .18215).float())
        q32 = stage("source_q32", lambda: extract_cnx_q32(self.gray.extract_gray_layout(x), self.tiny["W_stiefel_cnx"]))
        y16 = stage("source_y16", lambda: project_latent_y16_lcn(z, self.tiny["luma_proj"]["w"], self.tiny["luma_proj"]["b"]))
        if reference_cache is None:
            ref = stage("h2d_reference", lambda: reference.to("cuda"))
            z_ref, embedding = stage("reference_encode_stat_mlp", lambda: self.reference(ref))
        else:
            z_ref, embedding = reference_cache
        start = stage("reference_a3", lambda: reconstruct_reference_a3(z, z_ref, self.priors, mode="I2"))
        z_out = stage("v36_flow", lambda: sample_v36_ode(self.pcore, start, y16, q32, embedding, eps,
                           tau0=.5, steps=6, wj=3.8, wc=1.6, device="cuda"))
        self.decoder_calls += 1
        rgb = stage("s10", lambda: decode_s10(self.s10, z_out, batch=source.shape[0], output_cpu=False))
        return stage("d2h_output", lambda: rgb.cpu())


def _batches(images, batch_size, source_noise):
    import torch
    groups = []
    for repetition in range(1 + WARMUP + REPETITIONS):
        rows = [images[(repetition * batch_size + j) % len(images)] for j in range(batch_size)]
        groups.append({"source": torch.stack([r["source_tensor"] for r in rows]),
                       "reference": torch.stack([r["reference_tensor"] for r in rows]),
                       "ref_indices": [r["ref_index"] for r in rows],
                       "noise": torch.stack([source_noise[r["source_pos"]] for r in rows]),
                       "task_ids": [r["task_id"] for r in rows]})
    return groups


def _timed_v36(pipeline, groups, batch_size, mode, reference_cache):
    import torch

    def call(group, events=None):
        cache = None
        if reference_cache is not None:
            indices = torch.tensor([reference_cache["index_to_row"][idx] for idx in group["ref_indices"]], device="cuda")
            cache = reference_cache["z"][indices], reference_cache["e"][indices]
        return pipeline.run(group["source"], group["reference"], group["noise"], reference_cache=cache, events=events)

    torch.cuda.synchronize()
    started = time.monotonic()
    first = call(groups[0])
    torch.cuda.synchronize()
    first_call_seconds = time.monotonic() - started
    if tuple(first.shape) != (batch_size, 3, 512, 512) or not torch.isfinite(first).all() or first.min() < 0 or first.max() > 1:
        raise ValueError("Real RGB output shape/range/finite check failed")
    output_sha = hashlib.sha256(first.numpy().tobytes()).hexdigest()
    del first
    for group in groups[1:1 + WARMUP]:
        call(group)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = pipeline.counters()
    samples, stages = [], {}
    for group in groups[1 + WARMUP:]:
        torch.cuda.synchronize()
        started = time.monotonic()
        rgb = call(group)
        torch.cuda.synchronize()
        samples.append(time.monotonic() - started)
        del rgb
    after = pipeline.counters()
    counters = {key: after[key] - before[key] for key in before}
    expected = batch_size * REPETITIONS
    if counters["flow_calls"] != REPETITIONS * 6 or counters["conditioned_examples"] != expected * 18:
        raise ValueError(f"Unexpected actual V36 NFE: {counters}")
    # Keep diagnostic event instrumentation outside the reported wall samples.
    for group in groups[-3:]:
        events = {}
        rgb = call(group, events)
        torch.cuda.synchronize()
        for name, (begin, end) in events.items():
            stages.setdefault(name, []).append(begin.elapsed_time(end) / 1000.)
        del rgb
    return {"batch": batch_size, "reference_mode": mode, "warmup_calls": WARMUP,
            "measured_calls": REPETITIONS, "first_configuration_call_seconds": first_call_seconds,
            "first_output_sha256": output_sha,
            "per_call_seconds": timing_summary(samples),
            "per_image_seconds": timing_summary([x / batch_size for x in samples]),
            "gpu_stage_per_call_seconds": {key: timing_summary(val) for key, val in stages.items()},
            "stage_boundary": "three extra CUDA-event diagnostic calls after the wall timing panel; uninstrumented total is synchronized host wall; stage intervals are not independent wall benchmarks",
            "observed_calls_during_measured_repetitions": counters,
            "actual_pcore_nfe_per_call": counters["flow_calls"] / REPETITIONS,
            "actual_condition_evals_per_image": counters["conditioned_examples"] / expected,
            "nfe_definition": "Observed PCore module forward-hook invocations (6 steps); each invocation batches the three CFG branches, so 18 conditioned examples/image. V36 sample_v36_ode uses Euler at step zero then AB2, not midpoint startup.",
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
            "measured_task_ids": [g["task_ids"] for g in groups[1 + WARMUP:]],
            "measured_reference_indices": [g["ref_indices"] for g in groups[1 + WARMUP:]],
            "measured_unique_source_target_pairs": len({tid for g in groups[1 + WARMUP:] for tid in g["task_ids"]}),
            "task_id_scope": "Exact source and task-mapped reference preserved in fresh and cached modes"}


def measure(base=BASE, *, allow_cpu_followthrough=False):
    """Only V36 is measured; E/P and external timings are read-only receipts."""
    import fcntl
    import torch
    base = Path(base).resolve()
    out = base / "efficiency_n1.json"
    if out.exists():
        raise FileExistsError(f"Preserving completed timing receipt: {out}")
    # Retain both guards until exit, including the gap between GPU stages.
    lock_names = ("queue.lock",) if allow_cpu_followthrough else ("followthrough.lock", "queue.lock")
    guards = [(base / name).open("a") for name in lock_names]
    for guard in guards:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    worker_state = read(base / "followthrough_status.json")
    gpu_stages = ("unified_core", "stytr2_generate", "stytr2_unified", "aespa_generate",
                  "aespa_unified", "sg_generate", "sg_unified")
    gpu_done = all(worker_state.get("stages", {}).get(name, {}).get("status") == "complete"
                   for name in gpu_stages)
    if worker_state.get("state") != "complete" and not (allow_cpu_followthrough and gpu_done):
        raise RuntimeError("F1 followthrough has not finished; keep its serial GPU work untouched")
    busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    if busy:
        raise RuntimeError("Existing CUDA worker is active: " + busy)
    result = inspect(base)
    if not result["input_rgb_ready"] or not result["models_present"] or not result["model_contracts_verified"]:
        raise ValueError("V36 exact RGB inputs or model prerequisites need recovery before launch")
    images, io_seconds = _load_images(result["sample"])
    result.update(status="running", started_utc=_now(), input_read_preprocess_seconds=io_seconds,
                  hardware=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True).strip(),
                  measurements={})
    partial = out.with_suffix(".partial.json")
    write(partial, result)
    torch.cuda.synchronize()
    started = time.monotonic()
    pipeline = V36RGB()
    torch.cuda.synchronize()
    result["model_load_seconds"] = time.monotonic() - started
    result["precision_runtime"] = {"torch": torch.__version__, "cuda": torch.version.cuda,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn": torch.backends.cudnn.allow_tf32}
    with torch.inference_mode():
        from src.utils.protocol import EVAL_SEED
        source_noise = torch.randn((150, 4, 64, 64), generator=torch.Generator().manual_seed(EVAL_SEED))
        task_mapping = [{"task_id": x["task_id"], "source_pos": x["source_pos"],
                         "target_style_id": x["target_style_id"]} for x in result["sample"]]
        noise_contract = {"seed": EVAL_SEED, "shape": list(source_noise.shape),
                          "scope": "same CPU EVAL_SEED and 150 source-position noise tensors as formal F1; each source noise reused over its five target movements",
                          "source_position_map_sha256": hashlib.sha256(json.dumps(task_mapping,
                              sort_keys=True, separators=(",", ":")).encode()).hexdigest()}
        result["noise_contract"] = noise_contract
        reference_rows = {}
        for row in images:
            reference_rows.setdefault(row["ref_index"], row)
        torch.cuda.synchronize()
        cache_started = time.monotonic()
        cache_indices = sorted(reference_rows)
        cache_z, cache_e = [], []
        for index in cache_indices:
            z, e = pipeline.reference(reference_rows[index]["reference_tensor"].unsqueeze(0).to("cuda"))
            cache_z.append(z)
            cache_e.append(e)
        cached_references = {"index_to_row": {idx: pos for pos, idx in enumerate(cache_indices)},
                             "z": torch.cat(cache_z), "e": torch.cat(cache_e)}
        torch.cuda.synchronize()
        result["reference_cache_build"] = {"unique_references": len(cache_indices),
            "elapsed_seconds": time.monotonic() - cache_started,
            "refs": [{"ref_index": index, "ref_id": reference_rows[index]["ref_id"],
                      "sha256": reference_rows[index]["reference"]["png_sha256"],
                      "pixel_sha256": reference_rows[index]["reference"]["pixel_sha256"]}
                     for index in cache_indices],
            "description": "Exact fixed F1 task references encoded once into GPU cache; the original ref_index mapping is preserved."}
        for batch_size in BATCHES:
            groups = _batches(images, batch_size, source_noise)
            for mode, cache in (("fresh_reference", None), ("cached_reference", cached_references)):
                key = f"V36_One_t50_{mode}_b{batch_size}"
                result["measurements"][key] = _timed_v36(pipeline, groups, batch_size, mode, cache)
                write(partial, result)
                print("TIMED", key, json.dumps(result["measurements"][key]["per_image_seconds"]), flush=True)
            del groups
    pipeline.hook.remove()
    del pipeline
    gc.collect()
    torch.cuda.empty_cache()
    result.update(status="complete", completed_utc=_now(), same_hardware_receipts=_baseline_receipts(base))
    write(out, result)
    write(out.with_name("efficiency_n1.provenance.json"), {
        "status": "complete", "output_sha256": sha(out), "code_sha256": sha(Path(__file__)),
        "input_contract": result["contracts"], "scope": "new V36 RGB timing only; prior S3 E/P and F1 baseline timings reused"})
    partial.unlink(missing_ok=True)
    for guard in reversed(guards):
        guard.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inspect", action="store_true")
    mode.add_argument("--measure", action="store_true")
    parser.add_argument("--allow-cpu-followthrough", action="store_true",
                        help="Use the GPU lock after all seven F1 GPU stages complete; CPU statistics may continue")
    args = parser.parse_args()
    result = inspect(args.base) if args.inspect else measure(args.base, allow_cpu_followthrough=args.allow_cpu_followthrough)
    print(json.dumps(result if args.inspect else {"status": result["status"], "measurements": list(result["measurements"])},
                     indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
