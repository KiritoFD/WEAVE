"""Blind single-image scoring: separate 1-10 style and content ratings."""
from __future__ import annotations

import argparse
from collections import defaultdict
import random
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

from .common import ROOT, read, sha, write
from . import n1_vlm as judge

SESSION = "cleave-r3-vlm-score10"
MODE = "single_candidate_separate_style_content_10_point_ratings"
AXES = ("style_score", "content_score")
PROMPT = """You are evaluating one anonymous image-to-image style transfer.
You see exactly three images, each clearly labelled:
Image 1: CONTENT SOURCE. Use only to judge preservation of its depicted scene.
Image 2: STYLE REFERENCE. Use only to judge the requested painting style.
Image 3: CANDIDATE OUTPUT. Score this output by itself. Do not compare with any unseen or previously scored candidate.
Requested style: {target_style}.

Give two independent integer ratings from 1 to 10.
style_score: fidelity to the style reference's brushwork, line quality, texture, tonal organization, and palette. 1 means no visible style transfer; 5 means mixed or partial style cues; 10 means a coherent, strong match. Do not reward copied subject matter.
content_score: preservation of the source's scene, objects, counts, geometry, and layout. 1 means the source scene is mostly lost; 5 means recognizable with major changes; 10 means source content is faithfully preserved. Do not reward similarity to the style reference's subject.
Score dimensions independently. A high score on one must not raise the other. Use the full scale when warranted; do not default to ties or middle scores. Do not infer a method or model identity.
Return only JSON with integer keys style_score and content_score, plus reason under 60 words."""


def parse_scores(text):
    import json
    value = json.loads(text.strip())
    if not isinstance(value, dict) or set(value) != set(AXES) | {"reason"}:
        raise ValueError("Expected style_score, content_score and reason")
    for axis in AXES:
        score = value[axis]
        if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 10:
            raise ValueError(axis + " must be an integer from 1 to 10")
    if not isinstance(value["reason"], str) or not value["reason"].strip() or len(value["reason"]) > 1200:
        raise ValueError("reason must be nonempty text under 1200 characters")
    return value


def make_work(data):
    work = []
    for pair in data["pairs"]:
        for role, candidate in (("candidate_a", "A"), ("candidate_b", "B")):
            output = pair["images"][role]
            if output.get("resolved"):
                work.append({"pair_id": pair["pair_id"], "task_id": pair["task_id"],
                    "source_id": pair["source_id"], "source_artist": pair.get("source_artist"),
                    "track": pair["track"], "target_style": pair["target_style"],
                    "candidate": candidate, "candidate_role": role,
                    "source": pair["images"]["source"], "reference": pair["images"]["reference"],
                    "output": output})
    return work


def request_body(item, runtime):
    from .n1_vlm import image_uri
    content, identities = [], {}
    for role, label in (("source", "Image 1: CONTENT SOURCE"),
                        ("reference", "Image 2: STYLE REFERENCE"),
                        ("output", "Image 3: CANDIDATE OUTPUT")):
        uri, identity = image_uri(item[role])
        content.extend(({"type": "text", "text": label},
                        {"type": "image_url", "image_url": {"url": uri}}))
        identities[role] = identity
    prompt = PROMPT.format(target_style=item["target_style"])
    body = {"model": runtime["model_id"],
        "messages": [{"role": "user", "content": content + [{"type": "text", "text": prompt}]}],
        "temperature": 0, "seed": judge.SEED, "max_tokens": 192,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False}
    return body, {"prompt": prompt, "image_order": ["source", "reference", "output"],
                  "image_hashes": identities, "body_sha256": judge.digest(body)}


def rate_one(item, runtime):
    body, provenance = request_body(item, runtime)
    raw, text = judge.api_request(runtime["server"]["url"], body,
                                  runtime["generation"].get("timeout_seconds", 180))
    return parse_scores(text), raw, provenance


def summarize(work, rows):
    indexed = {(row["pair_id"], row["task_id"], row["candidate"]): row for row in rows}
    result = {}
    for pair_id in sorted({item["pair_id"] for item in work}):
        result[pair_id] = {}
        for candidate in ("A", "B"):
            selected = [(item, indexed[(item["pair_id"], item["task_id"], candidate)]) for item in work
                        if item["pair_id"] == pair_id and item["candidate"] == candidate
                        and (item["pair_id"], item["task_id"], candidate) in indexed]
            by_style = {}
            for style in sorted({item["target_style"] for item, _ in selected}):
                subset = [(item, row) for item, row in selected if item["target_style"] == style]
                by_style[style] = _stats(subset)
            result[pair_id][candidate] = {"overall": _stats(selected), "by_target_style": by_style}
    return {"schema": "n1_score10_summary_v1", "mode": MODE,
        "status": "complete" if len(rows) == len(work) else "partial",
        "n_expected_images": len(work), "n_valid_ratings": len(rows),
        "n_failed_images": len(work) - len(rows), "comparisons": result,
        "scoring_boundary": "Single-candidate 1-10 style/content ratings; N0 rejected; exploratory results"}


def _stats(items):
    block = {"n_images": len(items), "axes": {}}
    for axis in AXES:
        values = [row[axis] for _, row in items]
        clusters = [item["source_id"] for item, _ in items]
        block["axes"][axis] = {"mean": statistics.fmean(values),
            "median": statistics.median(values), "sd": statistics.pstdev(values),
            "source_cluster_ci95": judge.cluster_ci(values, clusters)}
    return block


def append_row(path, row):
    judge.append(path, row)


def run(base):
    import fcntl
    base = Path(base)
    data = read(base / "inputs_manifest.json")
    runtime = judge.validate_runtime(base / "runtime.json")
    work = make_work(data)
    judge.require(len(work) == 836, "Frozen manifest must yield 836 available candidate images")
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(runtime["server"]["url"] + "/health", timeout=10) as response:
        judge.require(response.status == 200, "Persistent VLM service is not healthy")
    source = base / "inputs_manifest.json"
    protocol = {"schema": "n1_score10_protocol_v1", "mode": MODE,
        "manifest_sha256": sha(source), "runtime_sha256": sha(base / "runtime.json"),
        "prompt": PROMPT, "axes": list(AXES), "scale": {"min": 1, "max": 10, "integer": True},
        "images_per_request": ["content source", "style reference", "one candidate output"],
        "requests": len(work), "calibration_status": "N0 rejected; user-requested separate score protocol",
        "code_sha256": sha(Path(__file__))}
    protocol["protocol_hash"] = judge.digest(protocol)
    protocol_path = base / "score10_protocol.json"
    if protocol_path.exists():
        judge.require(read(protocol_path) == protocol, "Protocol changed; use a new output directory")
    else:
        write(protocol_path, protocol)
    output, attempts_path = base / "score10_ratings.jsonl", base / "score10_attempts.jsonl"
    saved = judge.records(output)
    known = {row["request_key"]: row for row in saved}
    judge.require(len(known) == len(saved), "Duplicate score key")
    work_keys = [(judge.digest([protocol["protocol_hash"], item["pair_id"], item["task_id"], item["candidate"]]), item)
                 for item in work]
    judge.require(set(known).issubset({key for key, _ in work_keys}), "Unknown score key")
    attempt_counts = defaultdict(int)
    for row in judge.records(attempts_path):
        attempt_counts[row["request_key"]] += 1
    random.Random(judge.SEED).shuffle(work_keys)
    write(base / "score10_status.json", {"state": "running", "started_utc": judge.now(),
        "expected_images": len(work), "completed": len(known), "protocol_hash": protocol["protocol_hash"]})
    for key, item in work_keys:
        if key in known:
            continue
        for attempt_number in range(attempt_counts[key] + 1, 4):
            record = {"protocol_hash": protocol["protocol_hash"], "request_key": key,
                "pair_id": item["pair_id"], "task_id": item["task_id"],
                "source_id": item["source_id"], "source_artist": item.get("source_artist"),
                "track": item["track"], "target_style": item["target_style"],
                "candidate": item["candidate"], "attempt": attempt_number, "started_utc": judge.now()}
            started = time.monotonic()
            try:
                scores, raw, provenance = rate_one(item, runtime)
                row = {k: record[k] for k in ("protocol_hash", "request_key", "pair_id", "task_id", "source_id",
                    "source_artist", "track", "target_style", "candidate")}
                row.update(scores, completed_utc=judge.now(), elapsed_seconds=time.monotonic() - started,
                           request=provenance)
                record.update(status="valid", response=raw, request=provenance,
                              elapsed_seconds=time.monotonic() - started)
                append_row(output, row)
                append_row(attempts_path, record)
                known[key] = row
                break
            except Exception as error:
                record.update(status="failed", error=str(error), elapsed_seconds=time.monotonic() - started)
                append_row(attempts_path, record)
        write(base / "score10_progress.json", {"phase": MODE, "completed_valid_images": len(known),
            "expected_images": len(work), "last_pair": item["pair_id"], "last_task": item["task_id"],
            "updated_utc": judge.now(), "remaining": len(work) - len(known)})
        if len(known) % 10 == 0:
            print("SCORE10_PROGRESS", len(known), "/", len(work), flush=True)
    result = summarize(work, list(known.values()))
    result.update(protocol_hash=protocol["protocol_hash"], completed_utc=judge.now(), calibration_accepted=False)
    write(base / "score10_summary.json", result)
    write(base / "score10_status.json", {"state": result["status"], "completed": len(known),
        "expected_images": len(work), "finished_utc": judge.now(), "protocol_hash": protocol["protocol_hash"]})
    render(base, result)


def finalize(base):
    base = Path(base)
    data = read(base / "inputs_manifest.json")
    work = make_work(data)
    ratings = judge.records(base / "score10_ratings.jsonl")
    protocol = read(base / "score10_protocol.json")
    known = {row["request_key"]: row for row in ratings}
    expected = {judge.digest([protocol["protocol_hash"], item["pair_id"], item["task_id"], item["candidate"]])
                for item in work}
    judge.require(set(known).issubset(expected), "Found ratings outside frozen 10-point work list")
    judge.require(len(known) == len(ratings), "Duplicate rating request key")
    judge.require(len(known) == len(work), f"Ratings incomplete: {len(known)}/{len(work)}")
    result = summarize(work, ratings)
    result.update(protocol_hash=protocol["protocol_hash"], completed_utc=judge.now(), calibration_accepted=False,
                  finalized_from_saved_ratings=True)
    write(base / "score10_summary.json", result)
    write(base / "score10_status.json", {"state": result["status"], "completed": len(ratings),
        "expected_images": len(work), "finished_utc": judge.now(), "protocol_hash": protocol["protocol_hash"],
        "finalized_from_saved_ratings": True})
    render(base, result)
    print("SCORE10_FINALIZED", result["status"], len(ratings), "/", len(work), flush=True)


def render(base, result):
    lines = ["# Single-image 10-point visual ratings", "",
        "Each request contains source, style reference, and one candidate output.",
        "Style and content are rated separately on integer 1-10 scales.",
        "N0 rejected this model; results are exploratory and not validated blind preference evidence.",
        "", f"Status: {result['status']} ({result['n_valid_ratings']}/{result['n_expected_images']} images)",
        "", "| Comparison | Candidate | Images | Style mean (CI95) | Content mean (CI95) |", "|---|---|---:|---:|---:|"]
    for pair_id, candidates in result["comparisons"].items():
        for candidate, block in candidates.items():
            cells = []
            for axis in AXES:
                stat = block["overall"]["axes"][axis]
                ci = stat["source_cluster_ci95"]["ci95"]
                cells.append(f"{stat['mean']:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]")
            lines.append(f"| {pair_id} | {candidate} | {block['overall']['n_images']} | {cells[0]} | {cells[1]} |")
    (base / "SCORE10_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def launch(base, source):
    base.mkdir(parents=True, exist_ok=True)
    for name in ("inputs_manifest.json", "runtime.json"):
        origin, target = source / name, base / name
        judge.require(origin.is_file(), "Missing " + str(origin))
        if target.exists():
            judge.require(sha(target) == sha(origin), "Frozen input differs: " + name)
        else:
            import shutil
            shutil.copyfile(origin, target)
    socket = Path("/run/weave-tmux-0/r3-n1.sock")
    judge.require(subprocess.run(["tmux", "-S", str(socket), "has-session", "-t", SESSION],
                                 capture_output=True).returncode != 0, "Score10 worker already running")
    command = [sys.executable, "-u", "-m", "exp.paper_evidence.n1_score10", "--base", str(base)]
    shell = shlex.join(command) + " > " + shlex.quote(str(base / "score10_worker.log")) + " 2>&1"
    subprocess.run(["tmux", "-S", str(socket), "new-session", "-d", "-s", SESSION,
                    "-c", str(ROOT), shell], check=True)
    write(base / "score10_launch.json", {"session": SESSION, "socket": str(socket),
        "command": command, "launched_utc": judge.now(), "mode": MODE})
    print("SCORE10_QUEUED", SESSION, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    args = parser.parse_args()
    if args.launch:
        parser.error("--source is required with --launch") if args.source is None else launch(args.base, args.source)
    elif args.finalize_only:
        finalize(args.base)
    else:
        run(args.base)
