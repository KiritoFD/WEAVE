"""Serial, resumable N0/N1 visual judging on the 3060; never reuse old F2 votes.

The CPU entry point validates frozen inputs/runtime. The queued entry waits for
F1 and its report before acquiring the GPU lock and starting one llama-server.
Only a judge that passes the predeclared control gate can score formal pairs.
"""
from __future__ import annotations

import argparse
import base64
import csv
from collections import Counter, defaultdict
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import shlex
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np

from .common import ROOT, read, sha, write

BASE = ROOT / "runs/paper_evidence_r3/n1_3060"
F1 = ROOT / "runs/paper_evidence_r3/f1/rebuilt_v1"
SESSION = "cleave-r3-n1-3060"
SEED = 20261130
AXES = ("overall_winner", "style_winner", "content_winner", "repainting_winner",
        "cleanliness_winner", "leakage_winner")
GATE = {"json_valid_min": .95, "identical_tie_min": .75,
        "target_correct_min": .75, "structure_correct_min": .75,
        "position_consistency_min": .75, "decisive_x_bias_max": .25}
PREPROCESS = "PIL RGB; direct BICUBIC512 if needed; lossless PNG; identical for all methods"
PROMPT = """You are an independent art critic comparing anonymous style-transfer outputs.
Images are ordered: 1 Content Source; 2 {reference_role}; 3 Candidate X; 4 Candidate Y.
The requested movement is {target_style}.
Judge content by scene, objects, counts, geometry and layout of Image 1.
Judge style by brushwork, contours, stroke rhythm, paint texture, tonal masses,
light organization and palette; a color filter alone is not faithful repainting.
Judge repainting by coherent artistic re-synthesis rather than unchanged source edges.
Judge cleanliness by coherent forms without blotches, tiling or noise.
Judge absence of layout leakage by whether reference objects/composition are copied
into the source scene. TIE is appropriate when there is no visible difference.
{reference_instruction}
Do not identify models, infer authorship, or use method names. Evaluate visible images.
Return only compact JSON with these keys, each winner exactly X, Y, or TIE:
overall_winner, style_winner, content_winner, repainting_winner,
cleanliness_winner, leakage_winner; and reason, a short explanation under 60 words.
"""
EXPECTED_MISSING_INPUTS = {
    ("VC4", "Early_Renaissance/Early_Renaissance__domenico-ghirlandaio_the-nativity-1/Rococo",
     "candidate_b", "docs/performance/images/baselines_D5_512/jpg/seedream/Early_Renaissance_Early_Renaissance__domenico-ghirlandaio_the-nativity-1_to_Rococo.jpg"),
    ("VC4", "Early_Renaissance/Early_Renaissance__domenico-veneziano_not-detected-269819/Ukiyo_e",
     "candidate_b", "docs/performance/images/baselines_D5_512/jpg/seedream/Early_Renaissance_Early_Renaissance__domenico-veneziano_not-detected-269819_to_Ukiyo_e.jpg"),
    ("VC4", "Rococo/Rococo__benjamin-west_the-angel-of-the-lord-announcing-the-resurrection-1805/Ukiyo_e",
     "candidate_b", "docs/performance/images/baselines_D5_512/jpg/seedream/Rococo_Rococo__benjamin-west_the-angel-of-the-lord-announcing-the-resurrection-1805_to_Ukiyo_e.jpg"),
    ("VC4", "Ukiyo_e/Ukiyo_e__utagawa-kunisada_not_detected_240333/Impressionism",
     "candidate_b", "docs/performance/images/baselines_D5_512/jpg/seedream/Ukiyo_e_Ukiyo_e__utagawa-kunisada_not_detected_240333_to_Impressionism.jpg"),
}


def _missing_identity(pair, role, item):
    text = str(item.get("path", "")).replace("\\", "/")
    relative = text.split("/WEAVE/", 1)[1] if "/WEAVE/" in text else ""
    return pair["pair_id"], pair["task_id"], role, relative


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def append(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def parse_reply(text):
    require(isinstance(text, str), "Judge content is not text")
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip()).strip()
    value = json.loads(cleaned)
    require(isinstance(value, dict) and set(value) == set(AXES) | {"reason"},
            "Response has missing/extra rubric fields")
    require(all(value[axis] in ("X", "Y", "TIE") for axis in AXES), "Invalid winner enumeration")
    require(isinstance(value["reason"], str) and 0 < len(value["reason"]) <= 1200,
            "Response reason missing/too long")
    return value


def normalize_votes(parsed, order):
    mapping = {"X": "A" if order == 0 else "B", "Y": "B" if order == 0 else "A", "TIE": "TIE"}
    return {axis: mapping[parsed[axis]] for axis in AXES}


def validate_runtime(path):
    runtime = read(path)
    require(runtime.get("schema") == "n1_vlm_runtime_v1", "Unsupported runtime manifest")
    files = runtime.get("files", [])
    require(len(files) >= 2, "Need model and FP16 vision file identities")
    from . import vlm_assets, vlm_fallback
    catalog = {module.REPO_ID: module for module in (vlm_assets, vlm_fallback)}
    model = catalog.get(runtime.get("model_id"))
    require(model is not None and runtime.get("model_revision") == model.REVISION,
            "Runtime model/revision is outside the pinned primary and planned fallback")
    expected_files = {item["sha256"] for item in model.FILES.values()}
    require(expected_files.issubset({item["sha256"] for item in files}),
            "Runtime must use its pinned Q4_K_M and FP16 vision hashes")
    for item in files:
        file = Path(item["path"])
        expected_hash = item.get("sha256", item.get("expected_sha256"))
        require(file.is_file() and expected_hash and sha(file) == expected_hash
                and item.get("verified", True), f"Runtime asset differs: {file}")
    server = runtime["server"]
    command = server["command"]
    require(isinstance(command, list) and command and all(isinstance(a, str) for a in command),
            "Server command must be an explicit argument list")
    require("--host" in command and command[command.index("--host") + 1] == "127.0.0.1",
            "llama-server must bind only to loopback")
    require("--parallel" in command and int(command[command.index("--parallel") + 1]) == 1,
            "N1 requires one serial llama-server slot")
    require("--ctx-size" in command and int(command[command.index("--ctx-size") + 1]) <= 8192,
            "Uncalibrated llama-server context length")
    require("--mmproj" in command, "FP16 vision projector must be explicit")
    binary = Path(server.get("binary_path", command[0]))
    require(binary.is_file() and sha(binary) == server["binary_sha256"], "llama-server binary differs")
    loader_path = server.get("loader_path")
    if loader_path:
        loader = Path(loader_path)
        require(loader.is_file() and sha(loader) == server.get("loader_sha256"),
                "Isolated server loader differs")
    require(server["url"].startswith("http://127.0.0.1:"), "Judge must bind to local loopback")
    generation = runtime["generation"]
    require(generation["temperature"] == 0 and generation["seed"] == SEED
            and generation["image_side"] == 512 and generation.get("parallel_requests") == 1
            and 0 < generation["max_tokens"] <= 512,
            "Unreviewed generation/raster settings")
    return runtime


def pair_identity(pair):
    return pair["pair_id"], pair["task_id"]


def validate_manifest(path, *, strict=False, allow_expected_missing=False):
    data = read(path)
    require(data.get("schema") == "n1_vlm_inputs_v1", "Unsupported visual input manifest")
    pairs, calibration = data.get("pairs", []), data.get("calibrations", [])
    require(len(pairs) == 420 and len({pair_identity(p) for p in pairs}) == 420,
            "Formal manifest must freeze 420 unique task-pairs / 840 calls")
    groups = Counter(p["pair_id"] for p in pairs)
    require(len(groups) == 7 and set(groups.values()) == {60}, "Need seven complete 60-task comparisons")
    require(Counter(p["track"] for p in pairs) == {"C": 240, "I": 60, "H-C": 60, "H-I": 60},
            "Formal track coverage must be C480/I120/H240 calls")
    require(len(calibration) == 12 and len({pair_identity(p) for p in calibration}) == 12,
            "Need 12 independent calibration pairs / 24 calls")
    require(not ({p["task_id"] for p in pairs} & {p["task_id"] for p in calibration}),
            "Calibration task IDs overlap formal tasks")
    require(Counter(p["calibration_kind"] for p in calibration)
            == {"identical": 4, "target": 4, "structure": 4}, "N0 control balance changed")
    for pair in calibration:
        expect = pair["expected"]
        require(expect["axis"] in AXES and expect["winner"] in ("A", "B", "TIE"),
                "Invalid expected control outcome")
    missing = []
    for pair in pairs + calibration:
        require(pair["track"] in ("C", "I", "H-C", "H-I"), "Unknown evaluation track")
        require(set(pair["images"]) == {"source", "reference", "candidate_a", "candidate_b"},
                "Pair must contain source/reference/X/Y images")
        for role, item in pair["images"].items():
            if not item.get("resolved"):
                identity = _missing_identity(pair, role, item)
                allowed = allow_expected_missing and identity in EXPECTED_MISSING_INPUTS
                missing.append({"pair_id": pair["pair_id"], "task_id": pair["task_id"], "role": role,
                                "path": item.get("path"), "recovery_source": item.get("recovery_source"),
                                "preverified_missing": allowed})
                continue
            image = Path(item["path"])
            if strict:
                require(image.is_file() and sha(image) == item["sha256"], f"Frozen image differs: {image}")
    if strict:
        unexpected = [item for item in missing if not item.get("preverified_missing")]
        require(not unexpected, f"Visual inputs incomplete outside frozen allowlist: {len(unexpected)} unresolved records")
    return data, missing


def freeze_protocol(base, manifest, runtime_path, *, calibration_only=False):
    data, missing = validate_manifest(manifest, strict=not calibration_only,
                                       allow_expected_missing=not calibration_only)
    runtime = validate_runtime(runtime_path)
    contract = {"schema": "n1_vlm_protocol_v1", "manifest_sha256": sha(manifest),
                "runtime_sha256": sha(runtime_path), "runtime": runtime,
                "prompt": PROMPT, "axes": list(AXES), "gate": GATE, "seed": SEED,
                "preprocess": PREPROCESS, "formal_calls": 840, "calibration_calls": 24,
                "preverified_missing_inputs": sorted([list(item) for item in EXPECTED_MISSING_INPUTS]),
                "missing_input_policy": "Preserve all 420 fixed task-pairs; skip both positions only for four exact preverified VC4 Seedream RGB gaps; no replacement or retries.",
                "max_attempts_per_call": 3, "source_bootstrap_draws": 4000,
                "code_sha256": sha(Path(__file__))}
    contract["protocol_hash"] = digest(contract)
    path = base / "protocol.json"
    if path.is_file():
        require(read(path) == contract, "Existing protocol changed; use a new independently versioned run")
    else:
        write(path, contract)
    return data, runtime, contract, missing


def image_uri(item):
    from PIL import Image
    path = Path(item["path"])
    require(item.get("resolved") and path.is_file() and sha(path) == item["sha256"],
            f"Judge input missing/changed: {path}")
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        original_size = rgb.size
        if rgb.size != (512, 512):
            rgb = rgb.resize((512, 512), Image.Resampling.BICUBIC)
        pixel_sha = hashlib.sha256(rgb.tobytes()).hexdigest()
        out = io.BytesIO()
        rgb.save(out, format="PNG", compress_level=1)
    encoded = out.getvalue()
    return "data:image/png;base64," + base64.b64encode(encoded).decode(), {
        "original_file_sha256": item["sha256"], "original_size": list(original_size),
        "rgb512_hwc_sha256": pixel_sha, "request_png_sha256": hashlib.sha256(encoded).hexdigest()}


def validate_pair_images(pairs):
    checked = {}
    for pair in pairs:
        for item in pair["images"].values():
            path = Path(item["path"])
            require(item.get("resolved") and path.is_file(), f"Image not materialized: {path}")
            if str(path) not in checked:
                checked[str(path)] = sha(path)
            require(checked[str(path)] == item["sha256"], f"Image changed after freezing: {path}")


def request_body(pair, order, runtime):
    instance = pair["track"] in ("I", "H-I")
    prompt = PROMPT.format(target_style=pair["target_style"],
        reference_role="the exact original Style Reference" if instance else "independent examples of the target movement",
        reference_instruction=("Compare each output with the exact reference's visual painting language, without requiring copied subjects."
                               if instance else "Examples define the movement, not a particular input instance. Do not reward copying their subjects or composition."))
    roles = ["source", "reference", "candidate_a", "candidate_b"]
    if order:
        roles[-2:] = ["candidate_b", "candidate_a"]
    images, identities = [], []
    generation = runtime["generation"]
    labels = ["Image 1: Content Source", "Image 2: Style Reference",
              "Image 3: Candidate X", "Image 4: Candidate Y"]
    for index, role in enumerate(roles):
        uri, identity = image_uri(pair["images"][role])
        if generation.get("image_labels"):
            images.append({"type": "text", "text": labels[index]})
        images.append({"type": "image_url", "image_url": {"url": uri}})
        identities.append(identity)
    body = {"model": runtime.get("model_id", "qwen3-vl-8b-instruct"),
            "messages": [{"role": "user", "content": images + [{"type": "text", "text": prompt}]}],
            "temperature": 0, "seed": SEED, "max_tokens": generation["max_tokens"],
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False}}
    if "cache_prompt" in generation:
        body["cache_prompt"] = generation["cache_prompt"]
    return body, {"prompt": prompt, "image_order": roles, "images": identities,
                  "generation": generation, "serialized_body_sha256": digest(body)}


def api_request(url, body, timeout):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    payload = json.dumps(body, ensure_ascii=False).encode()
    request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=payload,
                                     headers={"Content-Type": "application/json"})
    with opener.open(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    return data, data["choices"][0]["message"]["content"]


class GpuMemoryMonitor:
    """Sample device memory independently of llama.cpp's CUDA allocator."""

    def __init__(self, output, baseline_used_mib, total_mib, interval_ms=200):
        self.output = Path(output)
        self.baseline_used_mib = baseline_used_mib
        self.total_mib = total_mib
        self.interval_ms = interval_ms
        self.phase = "server_startup"
        self.stop_event = threading.Event()
        self.samples = []
        self.process = None
        self.thread = None

    def start(self):
        command = ["nvidia-smi", f"--loop-ms={self.interval_ms}",
                   "--query-gpu=timestamp,memory.used,memory.total", "--format=csv,noheader,nounits"]
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                        text=True, bufsize=1)
        self.thread = threading.Thread(target=self._read, name="n1-gpu-memory", daemon=True)
        self.thread.start()

    def _read(self):
        assert self.process is not None and self.process.stdout is not None
        for line in self.process.stdout:
            if self.stop_event.is_set():
                break
            try:
                stamp, used, total = next(csv.reader([line], skipinitialspace=True))
                record = {"timestamp": stamp, "used_mib": int(used), "total_mib": int(total),
                          "phase": self.phase}
                self.samples.append(record)
                append(self.output, record)
            except (ValueError, csv.Error):
                continue

    def set_phase(self, phase):
        self.phase = phase

    def stop(self):
        self.stop_event.set()
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.thread is not None:
            self.thread.join(timeout=5)

    def snapshot(self):
        by_phase = {}
        for phase in ("server_startup", "N0", "N1_FORMAL"):
            values = [row["used_mib"] for row in self.samples if row["phase"] == phase]
            by_phase[phase] = {"n_samples": len(values), "peak_used_mib": max(values) if values else None}
        return {"schema": "n1_gpu_memory_samples_v1", "interval_ms": self.interval_ms,
                "sample_count": len(self.samples), "baseline_used_mib": self.baseline_used_mib,
                "total_mib": self.total_mib,
                "peak_used_mib": max((row["used_mib"] for row in self.samples), default=None),
                "by_phase": by_phase, "samples_path": str(self.output)}


def run_pairs(base, pairs, runtime, protocol, phase):
    result_path, attempts_path = base / (phase + "_pairs.jsonl"), base / (phase + "_attempts.jsonl")
    prior = records(result_path)
    known = {r["request_key"]: r for r in prior}
    require(len(known) == len(prior) and all(r["protocol_hash"] == protocol["protocol_hash"] for r in prior),
            "Duplicate results or mixed judge protocol")
    attempts = Counter(r["request_key"] for r in records(attempts_path))
    work = [(p, order) for p in pairs for order in (0, 1)]
    expected_keys = {digest([protocol["protocol_hash"], *pair_identity(p), order]) for p, order in work}
    require(set(known).issubset(expected_keys), "Saved votes contain unknown manifest task/order keys")
    random.Random(SEED).shuffle(work)
    begun = time.monotonic()
    durations = []
    skipped = []
    if phase == "formal":
        for pair in pairs:
            missing = [(role, image) for role, image in pair["images"].items()
                       if not image.get("resolved")]
            if not missing:
                continue
            require(all(_missing_identity(pair, role, image) in EXPECTED_MISSING_INPUTS
                        for role, image in missing), "Unexpected unresolved input; refusing to skip formal pair")
            skipped.append(pair)
        missing_path = base / "missing_inputs.jsonl"
        existing_missing = {(item["pair_id"], item["task_id"], item["order"])
                            for item in records(missing_path)}
        for pair in skipped:
            for order in (0, 1):
                identity = (pair["pair_id"], pair["task_id"], order)
                if identity not in existing_missing:
                    append(missing_path, {"protocol_hash": protocol["protocol_hash"],
                        "pair_id": pair["pair_id"], "task_id": pair["task_id"], "order": order,
                        "status": "not_requested_preverified_missing_rgb", "retries": 0,
                        "missing_input_roles": [role for role, image in pair["images"].items()
                                                 if not image.get("resolved")], "completed_utc": now()})
    skipped_keys = {pair_identity(pair) for pair in skipped}
    for pair, order in work:
        key = digest([protocol["protocol_hash"], *pair_identity(pair), order])
        if pair_identity(pair) in skipped_keys:
            continue
        if key in known:
            continue
        identity = {"protocol_hash": protocol["protocol_hash"], "request_key": key,
                    "pair_id": pair["pair_id"], "task_id": pair["task_id"],
                    "source_id": pair["source_id"], "source_artist": pair.get("source_artist"),
                    "track": pair["track"], "order": order, "layer": pair.get("layer")}
        while attempts[key] < 3:
            started = time.monotonic()
            attempt = {**identity, "attempt": attempts[key] + 1, "started_utc": now()}
            api_started = None
            try:
                body, provenance = request_body(pair, order, runtime)
                attempt["request"] = provenance
                api_started = time.monotonic()
                raw, text = api_request(runtime["server"]["url"], body,
                                        runtime["generation"].get("timeout_seconds", 180))
                api_elapsed = time.monotonic() - api_started
                attempt.update(response=raw, response_text=text)
                parse_started = time.monotonic()
                parsed = parse_reply(text)
                attempt.update(status="valid", http_api_seconds=api_elapsed,
                               elapsed_seconds=time.monotonic() - started,
                               local_parse_seconds=time.monotonic() - parse_started)
                append(attempts_path, attempt)
                result = {**identity, "raw": parsed, "votes": normalize_votes(parsed, order),
                          "elapsed_seconds": attempt["elapsed_seconds"], "completed_utc": now(),
                          "request": provenance}
                append(result_path, result)
                known[key] = result
                durations.append(result["elapsed_seconds"])
                break
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                attempt.update(status="failed", error=str(error), elapsed_seconds=time.monotonic() - started)
                if api_started is not None:
                    attempt["http_api_seconds"] = time.monotonic() - api_started
                append(attempts_path, attempt)
                attempts[key] += 1
                print("N1_REQUEST_FAILED", pair["pair_id"], pair["task_id"], order, str(error), flush=True)
        recent = statistics.fmean(durations[-20:]) if durations else None
        write(base / "progress.json", {"phase": phase, "completed_valid_calls": len(known),
              "expected_calls": len(work), "last_pair_id": pair["pair_id"], "updated_utc": now(),
              "elapsed_seconds_this_run": time.monotonic() - begun,
              "recent_seconds_per_call": recent,
              "eta_seconds": recent * (len(work) - len(known)) if recent is not None else None})
        if len(known) % 10 == 0:
            print("N1_PROGRESS", phase, len(known), "/", len(work), flush=True)
    return list(known.values())


def paired_groups(rows):
    groups = defaultdict(dict)
    for row in rows:
        group = groups[(row["pair_id"], row["task_id"])]
        require(row["order"] not in group, "Duplicate position vote")
        group[row["order"]] = row
    return groups


def calibration_summary(pairs, rows, attempted=None):
    groups = paired_groups(rows)
    controls = defaultdict(list)
    for pair in pairs:
        key = pair_identity(pair)
        expected = pair["expected"]
        for row in groups.get(key, {}).values():
            controls[pair["calibration_kind"]].append(row["votes"][expected["axis"]] == expected["winner"])
    complete = [group for group in groups.values() if set(group) == {0, 1}]
    consistency = statistics.fmean(g[0]["votes"]["overall_winner"] == g[1]["votes"]["overall_winner"]
                                  for g in complete) if complete else 0.
    decisive = [r["raw"]["overall_winner"] for r in rows if r["raw"]["overall_winner"] != "TIE"]
    bias = abs(decisive.count("X") / len(decisive) - .5) if decisive else 0.
    rates = {kind: statistics.fmean(controls[kind]) if controls[kind] else 0.
             for kind in ("identical", "target", "structure")}
    checks = {"json_valid": len(rows) / 24 >= GATE["json_valid_min"],
              "identical_tie": rates["identical"] >= GATE["identical_tie_min"],
              "target_correct": rates["target"] >= GATE["target_correct_min"],
              "structure_correct": rates["structure"] >= GATE["structure_correct_min"],
              "position_consistency": consistency >= GATE["position_consistency_min"],
              "position_bias": bias <= GATE["decisive_x_bias_max"]}
    first_attempts = [r for r in (attempted or []) if r.get("attempt") == 1]
    first_valid_rate = (sum(r.get("status") == "valid" and r.get("response_text") is not None
                            for r in first_attempts) / 24.)
    checks["first_response_json_valid"] = first_valid_rate >= GATE["json_valid_min"]
    timings = [r["elapsed_seconds"] for r in rows]
    return {"schema": "n1_vlm_calibration_v1", "status": "pass" if all(checks.values()) else "reject",
            "gate": GATE, "checks": checks, "n_valid_calls": len(rows), "n_expected_calls": 24,
            "control_rates": rates, "control_valid_counts": {k: len(v) for k, v in controls.items()},
            "first_response_json_valid_rate": first_valid_rate,
            "total_attempts": len(attempted) if attempted is not None else len(rows),
            "complete_two_position_pairs": len(complete), "position_consistency": consistency,
            "decisive_x_bias": bias,
            "seconds_per_call": {"mean": statistics.fmean(timings), "p50": float(np.median(timings)),
                                 "p95": float(np.percentile(timings, 95))} if timings else None,
            "formal_gate": "No formal judging on calibration failure; no prompt changes to remove negative results"}


def cluster_ci(values, labels, *, macro=False):
    values = np.asarray(values, dtype=float)
    names, inverse = np.unique(np.asarray(labels, dtype=str), return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=values)
    draws = np.random.default_rng(SEED).integers(0, len(names), size=(4000, len(names)))
    sampled = ((sums / counts)[draws].mean(1) if macro else sums[draws].sum(1) / counts[draws].sum(1))
    point = float((sums / counts).mean()) if macro else float(values.mean())
    return {"mean": point, "ci95": np.percentile(sampled, [2.5, 97.5]).tolist(),
            "n_clusters": len(names), "bootstrap_draws": 4000,
            "weighting": "equal artists" if macro else "equal task-pairs"}


def summarize(pairs, rows, missing_pairs=None):
    missing_pairs = set(missing_pairs or ())
    groups = paired_groups(rows)
    by_comparison = defaultdict(list)
    for pair in pairs:
        by_comparison[pair["pair_id"]].append(pair)
    result = {}
    for comparison, selected in by_comparison.items():
        valid = [(p, groups[pair_identity(p)]) for p in selected
                 if set(groups.get(pair_identity(p), {})) == {0, 1}]
        excluded = [p for p in selected if pair_identity(p) in missing_pairs]
        block = {"expected_pairs": len(selected), "valid_two_position_pairs": len(valid),
                 "preverified_missing_input_pairs": len(excluded),
                 "requested_two_position_pairs": len(selected) - len(excluded),
                 "missing_pair_task_ids": [p["task_id"] for p in selected
                    if set(groups.get(pair_identity(p), {})) != {0, 1}], "axes": {}}
        for axis in AXES:
            score = lambda v: 1. if v == "A" else 0. if v == "B" else .5
            values = [statistics.fmean(score(g[o]["votes"][axis]) for o in (0, 1)) for _, g in valid]
            if not values:
                block["axes"][axis] = {"status": "missing"}
                continue
            sources = [p["source_id"] for p, _ in valid]
            axis_result = {"source_cluster": cluster_ci(values, sources),
                "position_consistency": statistics.fmean(g[0]["votes"][axis] == g[1]["votes"][axis] for _, g in valid),
                "opposite_position_winner_fraction": statistics.fmean(
                    {g[0]["votes"][axis], g[1]["votes"][axis]} == {"A", "B"} for _, g in valid),
                "tie_call_fraction": statistics.fmean(g[o]["votes"][axis] == "TIE" for _, g in valid for o in (0, 1))}
            if selected[0]["track"].startswith("H"):
                artists = [p["source_artist"] for p, _ in valid]
                axis_result.update(artist_cluster=cluster_ci(values, artists),
                                   artist_macro=cluster_ci(values, artists, macro=True))
            block["axes"][axis] = axis_result
        result[comparison] = block
    complete = len(rows) == 840 and not missing_pairs and len(result) == 7 and all(
        block["valid_two_position_pairs"] == 60 for block in result.values())
    return {"schema": "n1_vlm_summary_v1", "status": "complete" if complete else "partial",
            "n_expected_calls": 840, "n_valid_calls": len(rows),
            "n_preverified_missing_calls": 2 * len(missing_pairs),
            "n_requested_calls": 840 - 2 * len(missing_pairs),
            "preverified_missing_pairs": [list(x) for x in sorted(missing_pairs)],
            "comparisons": result,
            "protocol": "Both positions averaged within task; source-cluster bootstrap; TIE=.5; 4000 draws",
            "judge_boundary": "Automated visual judge, not human evaluation; old 27B F2 votes excluded"}


def wait_f1(base):
    import fcntl
    write(base / "queue_status.json", {"state": "waiting_for_f1", "pid": os.getpid(), "updated_utc": now()})
    with (F1 / "followthrough.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
    follow = read(F1 / "followthrough_status.json")
    require(follow.get("state") == "complete", "F1 followthrough is incomplete; preserve work and fix its failed stage")
    # F1's independent CPU report may still be reading rows after the GPU queue.
    points = ROOT / "docs/performance/data/r3_f1_points.json"
    figures = ROOT / "docs/performance/figures/r3_f1_pareto.svg"
    while not all(p.is_file() for p in (F1 / "report/f1_report.json", points, figures)):
        write(base / "queue_status.json", {"state": "waiting_for_f1_report", "pid": os.getpid(), "updated_utc": now()})
        time.sleep(15)
    report = read(F1 / "report/f1_report.json")
    require(report.get("status") == "complete", "F1 independent acceptance report is not complete")
    require(points.is_file() and figures.is_file(), "F1 paired report/independent Pareto artifacts are incomplete")


def wait_preparation(base, manifest, runtime_path, *, calibration_only=False):
    """Keep the queued CPU worker alive while independent downloads finish."""
    while True:
        reasons = []
        if not manifest.is_file():
            reasons.append("formal_manifest_not_yet_written")
        else:
            try:
                data, missing = validate_manifest(manifest, strict=not calibration_only,
                                                  allow_expected_missing=not calibration_only)
                validate_pair_images(data["calibrations"])
            except (OSError, ValueError, KeyError, TypeError) as error:
                reasons.append(str(error))
        if not runtime_path.is_file():
            reasons.append("runtime_manifest_not_yet_written")
        else:
            runtime = read(runtime_path)
            for item in runtime.get("files", []):
                path = Path(item["path"])
                if not path.is_file() or (item.get("bytes") and path.stat().st_size != item["bytes"]):
                    reasons.append("asset_incomplete:" + path.name)
            if runtime.get("all_assets_ready") is False:
                reasons.append("runtime_assets_not_verified")
            if not runtime.get("server", {}).get("command"):
                reasons.append("server_command_not_verified")
        if not reasons:
            return
        write(base / "queue_status.json", {"state": "waiting_for_preparation", "pid": os.getpid(),
                                          "reasons": reasons, "updated_utc": now(), "GPU_initialized": False})
        time.sleep(30)


def serve_and_run(base, manifest, runtime_path, *, calibration_only=False, wait=False, wait_report=False):
    import fcntl
    base.mkdir(parents=True, exist_ok=True)
    guard = (base / "worker.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if wait:
        wait_f1(base)
        wait_preparation(base, manifest, runtime_path, calibration_only=calibration_only)
    data, runtime, protocol, missing = freeze_protocol(base, manifest, runtime_path,
                                                      calibration_only=calibration_only)
    validate_pair_images(data["calibrations"])
    if not calibration_only:
        validate_manifest(manifest, strict=True, allow_expected_missing=True)
    gpu_lock = (F1 / "queue.lock").open("a")
    fcntl.flock(gpu_lock, fcntl.LOCK_EX)
    busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    require(not busy, "GPU is owned by another process: " + busy)
    server = runtime["server"]
    env = os.environ.copy()
    env.update(server.get("env", {}))
    env["CUDA_VISIBLE_DEVICES"] = "0"
    log = (base / "llama_server.log").open("a", encoding="utf-8")
    baseline = next(csv.reader([subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True).strip()], skipinitialspace=True))
    gpu_monitor = GpuMemoryMonitor(base / "gpu_memory_samples.jsonl", int(baseline[0]), int(baseline[1]))
    gpu_monitor.start()
    process = None
    try:
        process = subprocess.Popen(server["command"], cwd=server.get("cwd", ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
        write(base / "queue_status.json", {"state": "server_starting", "pid": os.getpid(),
                                          "server_pid": process.pid, "updated_utc": now()})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            require(process.poll() is None, "llama-server exited during startup; inspect llama_server.log")
            try:
                with opener.open(server["url"] + "/health", timeout=5) as response:
                    if response.status == 200:
                        break
            except (OSError, urllib.error.URLError):
                pass
            time.sleep(5)
        else:
            raise RuntimeError("llama-server health timeout")
        gpu_monitor.set_phase("N0")
        calibration = run_pairs(base, data["calibrations"], runtime, protocol, "n0")
        gate = calibration_summary(data["calibrations"], calibration, records(base / "n0_attempts.jsonl"))
        gate["generation_config"] = runtime["generation"]
        gate["server_config"] = {k: v for k, v in server.items() if k != "command"}
        gate["binary_sha256"] = server["binary_sha256"]
        gate["model_hashes"] = {x["role"]: x["sha256"] for x in runtime["files"]}
        gate["gpu_memory_monitor"] = gpu_monitor.snapshot()
        gate.update(protocol_hash=protocol["protocol_hash"], completed_utc=now())
        write(base / "n0_calibration.json", gate)
        require(gate["status"] == "pass", "N0 failed its frozen control gate; formal judging not started")
        if not calibration_only:
            if wait_report:
                wait_f1(base)
            gpu_monitor.set_phase("N1_FORMAL")
            judged = run_pairs(base, data["pairs"], runtime, protocol, "formal")
            missing_pairs = {pair_identity(pair) for pair in data["pairs"]
                if any(_missing_identity(pair, role, image) in EXPECTED_MISSING_INPUTS
                       for role, image in pair["images"].items() if not image.get("resolved"))}
            result = summarize(data["pairs"], judged, missing_pairs)
            result.update(protocol_hash=protocol["protocol_hash"], completed_utc=now())
            write(base / "n1_summary.json", result)
        write(base / "queue_status.json", {"state": "calibrated" if calibration_only else result["status"],
                                          "pid": os.getpid(), "updated_utc": now()})
    except Exception as error:
        write(base / "queue_status.json", {"state": "failed", "pid": os.getpid(), "error": str(error), "updated_utc": now()})
        raise
    finally:
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        gpu_monitor.stop()
        write(base / "gpu_memory_summary.json", gpu_monitor.snapshot())
        if (base / "n0_calibration.json").is_file():
            gate = read(base / "n0_calibration.json")
            gate["gpu_memory_monitor"] = gpu_monitor.snapshot()
            write(base / "n0_calibration.json", gate)
        log.close()
        gpu_lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--manifest", type=Path, default=BASE / "inputs_manifest.json")
    parser.add_argument("--runtime", type=Path, default=BASE / "runtime.json")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--calibration-only", action="store_true")
    parser.add_argument("--wait-report", action="store_true",
                        help="Run N0 while CPU F1 report finishes; gate formal requests on completed F1 report")
    args = parser.parse_args()
    args.base.mkdir(parents=True, exist_ok=True)
    if args.preflight:
        data, missing = validate_manifest(args.manifest)
        runtime = validate_runtime(args.runtime) if args.runtime.is_file() else None
        report = {"state": "ready_cpu" if not missing and runtime else "partial_preparation",
                  "formal_pairs": len(data["pairs"]), "formal_calls": 2 * len(data["pairs"]),
                  "calibration_calls": 2 * len(data["calibrations"]), "missing_images": missing,
                  "runtime_ready": runtime is not None, "GPU_initialized": False}
        write(args.base / "preflight.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.launch:
        require(subprocess.run(["tmux", "has-session", "-t", SESSION], capture_output=True).returncode != 0,
                "Existing N1 tmux; inspect rather than duplicate")
        command = [sys.executable, "-u", "-m", "exp.paper_evidence.n1_vlm", "--base", str(args.base),
                   "--manifest", str(args.manifest), "--runtime", str(args.runtime)]
        if args.wait:
            command.append("--wait")
        if args.calibration_only:
            command.append("--calibration-only")
        if args.wait_report:
            command.append("--wait-report")
        shell = shlex.join(command) + " > " + shlex.quote(str(args.base / "queue.log")) + " 2>&1"
        subprocess.run(["tmux", "new-session", "-d", "-s", SESSION, "-c", str(ROOT), shell], check=True)
        print("QUEUED", SESSION, flush=True)
    else:
        serve_and_run(args.base, args.manifest, args.runtime,
                      calibration_only=args.calibration_only, wait=args.wait, wait_report=args.wait_report)


if __name__ == "__main__":
    main()
