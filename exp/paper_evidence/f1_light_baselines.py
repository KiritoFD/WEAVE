"""Frozen StyTr2 on all 750 fresh F1 tasks, using the exact SG input PNGs.

Run preflight on CPU, then generation and scoring in separate serial processes.
Weights/repository setup is CPU/network only. Generation never selects sources,
changes references, or loads a referee model. No Torch environment is changed.
"""
from __future__ import annotations

import argparse
import ast
import csv
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .common import ROOT, read, sha, write

BASE = ROOT / "runs/paper_evidence_r3/f1/rebuilt_v1"
REPO = ROOT / "_ref/StyTR-2"
WEIGHTS = ROOT / "weights_local/stytr2"
COMMIT = "c11ea32913d16dbf2f9a1f82ac077dbf90f143c6"
ARM = "F1_StyTr2"
STYLES = ("Early_Renaissance", "Impressionism", "Minimalism", "Rococo", "Ukiyo_e")
DRIVE_IDS = {
    "vgg_normalised.pth": "1BinnwM5AmIcVubr16tPTqxMjUCE8iu5M",
    "embedding_iter_160000.pth": "1C3xzTOWx8dUXXybxZwmjijZN8SrC3e4B",
    "decoder_iter_160000.pth": "1fIIVMTA_tPuaAAFtqizr6sd1XV7CX6F9",
    "transformer_iter_160000.pth": "1dnobsaLeE889T_LncCkAA2RkqzwsfHYy",
}
CODE_FILES = ("models/StyTR.py", "models/transformer.py", "function.py", "test.py", "readme.md")
# The official checkpoints below were downloaded from the four README links.
# Freeze their bytes here after state_dict validation; no third-party mirrors.
WEIGHT_SHA = {
    "vgg_normalised.pth": "804ca2835ecf7539f0cd2a7ac3c18ce81e6f8468969ae7117ac0c148d286bb4a",
    "embedding_iter_160000.pth": "f56cb10d331e980654469c80715da5d9eac5e8455f8ed1df41b7141e0612d53a",
    "decoder_iter_160000.pth": "57133e62081041cfc8c16d921071832837844f69a01b1705c7511faa2d2b9eee",
    "transformer_iter_160000.pth": "45316082fd7359864cb08bac63b7c8f278f881763ae6fd97416610c2cdca4e67",
}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def assets(repo=REPO, weights=WEIGHTS):
    """Verify the official source revision and downloaded official checkpoints."""
    repo, weights = Path(repo).resolve(), Path(weights).resolve()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    _require(revision == COMMIT, f"StyTr2 source must be official commit {COMMIT}, got {revision}")
    code = {}
    for relative in CODE_FILES:
        path = repo / relative
        content = subprocess.check_output(["git", "show", f"{COMMIT}:{relative}"], cwd=repo)
        checked_out = path.read_bytes()
        _require(checked_out.replace(b"\r\n", b"\n") == content.replace(b"\r\n", b"\n"),
                 f"Official StyTr2 source changed: {path}")
        code[relative] = sha(path)
    checkpoints = {}
    for filename, drive_id in DRIVE_IDS.items():
        path = weights / filename
        _require(path.is_file() and path.stat().st_size > 100_000, f"Missing official StyTr2 checkpoint: {path}")
        checkpoints[filename] = {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size,
                                 "official_url": f"https://drive.google.com/file/d/{drive_id}/view"}
        if filename in WEIGHT_SHA:
            _require(checkpoints[filename]["sha256"] == WEIGHT_SHA[filename], f"Official checkpoint SHA differs: {filename}")
    receipt_path = weights / "official_weights.json"
    if receipt_path.is_file():
        receipt = read(receipt_path)
        _require(receipt.get("repo_commit") == COMMIT, "Weight receipt source revision differs")
        for filename, item in checkpoints.items():
            _require(receipt["weights"][filename]["sha256"] == item["sha256"], f"Frozen StyTr2 weight bytes changed: {filename}")
    else:
        raise FileNotFoundError(f"Official StyTr2 weight provenance missing: {receipt_path}; run --setup-assets")
    return {"repo": str(repo), "repo_commit": revision, "source_sha256": code,
            "weights": checkpoints, "receipt_sha256": sha(receipt_path),
            "inference": "official decoder(transformer(embedding(style),None,embedding(content),None,None)); eval FP32",
            "input_preprocess": "exact shared canonical RGB512 PNG; ToTensor RGB01; no extra crop/resize",
            "output": "clamp RGB01, round255 uint8 lossless raw; no JPEG", "batch": 1}


def _exclusive_gpu(base):
    """Prevent an external worker starting during the live core/SG queue."""
    import fcntl
    lock = (Path(base) / "queue.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError("Fresh F1 core queue still owns queue.lock; defer StyTr2")
    busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    if busy:
        lock.close()
        raise RuntimeError("GPU has compute workers; defer StyTr2: " + busy)
    return lock


def setup_assets(repo=REPO, weights=WEIGHTS):
    """Download only the official public code/weights, then link legacy paths."""
    repo, weights = Path(repo), Path(weights)
    if not repo.exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/diyiiyiii/StyTR-2.git", str(repo)], check=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    _require(revision == COMMIT, f"Unexpected official StyTr2 revision: {revision}")
    weights.mkdir(parents=True, exist_ok=True)
    import gdown
    downloaded = {}
    for filename, drive_id in DRIVE_IDS.items():
        path = weights / filename
        if not path.exists():
            temp = path.with_suffix(path.suffix + ".download")
            result = gdown.download(id=drive_id, output=str(temp), quiet=False)
            _require(result is not None and temp.stat().st_size > 100_000, f"Official checkpoint download failed: {filename}")
            import torch
            payload = torch.load(temp, map_location="cpu", weights_only=False)
            _require(isinstance(payload, dict) and payload and all(hasattr(v, "shape") for v in payload.values()),
                     f"Downloaded checkpoint is not a tensor state_dict: {filename}")
            temp.replace(path)
        downloaded[filename] = {"sha256": sha(path), "bytes": path.stat().st_size,
                                "official_url": f"https://drive.google.com/file/d/{drive_id}/view"}
        legacy = repo / "experiments" / filename
        legacy.parent.mkdir(parents=True, exist_ok=True)
        if not legacy.exists():
            legacy.symlink_to(path.resolve())
        _require(sha(legacy) == downloaded[filename]["sha256"], f"Legacy StyTr2 weight link differs: {legacy}")
    receipt_path = weights / "official_weights.json"
    receipt = {"repo": "https://github.com/diyiiyiii/StyTR-2", "repo_commit": COMMIT,
               "weights": downloaded, "recorded_utc": _now()}
    if receipt_path.exists():
        old = read(receipt_path)
        _require(old["weights"] == downloaded and old["repo_commit"] == COMMIT, "Existing official weight receipt differs")
    else:
        write(receipt_path, receipt)
    return assets(repo, weights)


def input_contract(base=BASE):
    """Validate the SG canonical PNGs against immutable fresh spec and ref mapping."""
    import torch
    from PIL import Image
    import numpy as np
    base = Path(base).resolve()
    spec_path = base / "artist_holdout_750_spec.pt"
    manifest_path = base / "sg_fresh_manifest.csv"
    prep_path = base / "sg_fresh_preprocess_manifest.json"
    details_path = base / "f1_reference_contract.jsonl"
    for path in (spec_path, manifest_path, prep_path, details_path):
        _require(path.is_file(), f"Missing completed fresh F1 canonical input: {path}")
    spec = torch.load(spec_path, map_location="cpu", weights_only=False)
    tasks = spec["tasks"]
    _require(len(tasks) == 750 and len({t["task_id"] for t in tasks}) == 750
             and len({t["source_pos"] for t in tasks}) == 150 and len({t["source_artist"] for t in tasks}) == 38,
             "Fresh F1 must retain 750 tasks, 150 sources and 38 artists")
    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    details = [json.loads(line) for line in details_path.read_text(encoding="utf-8").splitlines() if line]
    prep = read(prep_path)
    _require(prep.get("manifest_sha256") == sha(manifest_path)
             and prep.get("identity_provenance", {}).get("spec", {}).get("sha256") == sha(spec_path),
             "Canonical PNG manifest provenance/spec hash mismatch")
    _require(len(rows) == len(details) == 750, "Expected complete fresh F1 source/ref manifest")
    checked = {}
    for index, (task, row, detail) in enumerate(zip(tasks, rows, details)):
        _require(task.get("is_cross") is True and row["task_id"] == detail["task_id"] == task["task_id"]
                 and int(row["original_task_index"]) == index and int(detail["source_pos"]) == task["source_pos"],
                 f"F1 task order/source mismatch: {index}")
        ref_index = task["target_style_id"] * 30 + index % 30
        _require(int(row["ref_index"]) == int(detail["ref_index"]) == ref_index
                 and row["ref_id"] == detail["ref_id"]
                 and row["ref_original_sha256"] == detail["ref_original_sha256"]
                 and row["target_style"] == task["target_style"] and int(row["is_cross"]) == 1,
                 f"F1 actual original-reference mapping mismatch: {task['task_id']}")
        for field, task_field in (("source_id", "source_stem"), ("artist_id", "source_artist"),
                                  ("source_style", "source_style"), ("target_style_id", "target_style_id")):
            _require(str(row[field]) == str(task[task_field]), f"F1 PNG manifest {field} mismatch: {task['task_id']}")
        for column, hash_key, pixel_sha in (("source_path", "source_png_sha256", detail["spec_rgb512_sha256"]),
                                            ("style_paths", "ref_png_sha256", detail["canonical_rgb_sha256"])):
            path = Path(row[column])
            if str(path) not in checked:
                _require(path.is_file() and sha(path) == row[hash_key], f"Frozen canonical PNG bytes changed: {path}")
                with Image.open(path) as image:
                    _require(image.mode == "RGB" and image.size == (512, 512) and image.format == "PNG",
                             f"Canonical PNG must be RGB512: {path}")
                    actual_pixel_sha = hashlib.sha256(np.asarray(image).tobytes()).hexdigest()
                _require(actual_pixel_sha == pixel_sha, f"Canonical PNG pixel hash mismatch: {path}")
                checked[str(path)] = {"sha256": row[hash_key], "pixel_sha256": pixel_sha}
            else:
                _require(checked[str(path)] == {"sha256": row[hash_key], "pixel_sha256": pixel_sha},
                         f"A shared PNG changed identity across tasks: {path}")
    contract = {"spec_sha256": sha(spec_path), "manifest_sha256": sha(manifest_path),
                "preprocess_sha256": sha(prep_path), "reference_details_sha256": sha(details_path),
                "n_tasks": 750, "n_sources": 150, "n_artists": 38,
                "canonical_pngs": checked, "task_ids_sha256": hashlib.sha256("\n".join(t["task_id"] for t in tasks).encode()).hexdigest()}
    return spec, rows, details, contract


def _official_transformer(repo):
    """Remove only the two unused hardcoded CUDA assignments; keep model AST."""
    import torch
    function_path = Path(repo) / "function.py"
    loader = importlib.util.spec_from_file_location("function", function_path)
    module = importlib.util.module_from_spec(loader)
    sys.modules["function"] = module
    loader.loader.exec_module(module)
    path = Path(repo) / "models/transformer.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    kept = []
    removed = 0
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "device" for t in node.targets):
            removed += 1
            continue
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Subscript)
                and isinstance(t.value, ast.Attribute) and t.value.attr == "environ" for t in node.targets):
            removed += 1
            continue
        kept.append(node)
    _require(removed == 2, "Official StyTr2 hardcoded-device lines changed")
    namespace = {"__name__": "f1_stytr2_transformer", "__file__": str(path)}
    exec(compile(ast.Module(body=kept, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["Transformer"]()


def load_model(repo=REPO, weights=WEIGHTS, device="cuda"):
    import torch
    from torch import nn
    transformer = _official_transformer(repo)
    path = Path(repo) / "models/StyTR.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    decoder_node = next(n for n in tree.body if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == "decoder" for t in n.targets))
    embed_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PatchEmbed")
    namespace = {"torch": torch, "nn": nn, "to_2tuple": lambda x: (x, x) if isinstance(x, int) else x}
    exec(compile(ast.Module(body=[embed_node, decoder_node], type_ignores=[]), str(path), "exec"), namespace)
    embedding, decoder = namespace["PatchEmbed"](), namespace["decoder"]
    for model, filename in ((embedding, "embedding_iter_160000.pth"), (decoder, "decoder_iter_160000.pth"),
                             (transformer, "transformer_iter_160000.pth")):
        model.load_state_dict(torch.load(Path(weights) / filename, map_location="cpu", weights_only=False), strict=True)
        model.to(device).eval().requires_grad_(False)

    class Inference(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding, self.transformer, self.decoder = embedding, transformer, decoder

        def forward(self, content, style):
            return self.decoder(self.transformer(self.embedding(style), None, self.embedding(content), None, None))

    return Inference().eval()


def _resume_raw(raw, ids, contract):
    import torch
    meta_path = raw / "meta.json"
    if meta_path.exists():
        meta = read(meta_path)
        _require(meta.get("contract") == contract and meta.get("decoder") == "StyTr2", "Existing StyTr2 raw contract changed")
        entries = meta["batches"]
    else:
        entries, offset = [], 0
        for path in sorted(raw.glob("batch_*.pt")):
            payload = torch.load(path, map_location="cpu", weights_only=False)
            group = payload["ids"]
            _require(path.name == f"batch_{offset:05d}.pt" and group == ids[offset:offset + len(group)], "Interrupted raw batch IDs/order mismatch")
            entries.append({"offset": offset, "file": path.name, "ids": group})
            offset += len(group)
    actual = [tid for entry in entries for tid in entry["ids"]]
    _require(actual == ids[:len(actual)] and len(actual) == len(set(actual)), "Existing raw task ID coverage/order mismatch")
    for entry in entries:
        path = raw / entry["file"]
        payload = torch.load(path, map_location="cpu", weights_only=False)
        pixels = payload["rgb_u8"]
        _require(payload["ids"] == entry["ids"] and tuple(pixels.shape) == (len(entry["ids"]), 3, 512, 512)
                 and pixels.dtype == torch.uint8, "Existing raw pixel contract mismatch")
    return entries, len(actual)


def generate(base=BASE, repo=REPO, weights=WEIGHTS):
    import torch
    import numpy as np
    from PIL import Image
    from src.utils.raw_io import RawWriter
    spec, rows, details, inputs = input_contract(base)
    official = assets(repo, weights)
    contract = {"schema": "f1_stytr2_frozen_generation_v1", "inputs": inputs, "official": official,
                "method": "StyTr2", "scope": "fresh F1 recovered selection; 750 all cross tasks", "seed": 42}
    base = Path(base)
    raw = base / "raw" / ARM
    raw.mkdir(parents=True, exist_ok=True)
    config_path = raw / "generation_contract.json"
    if config_path.exists():
        _require(read(config_path) == contract, "StyTr2 generation resume contract differs")
    else:
        _require(not list(raw.glob("batch_*.pt")), "Raw shards exist without frozen generation contract")
        write(config_path, contract)
    ids = [t["task_id"] for t in spec["tasks"]]
    entries, start = _resume_raw(raw, ids, contract)
    if start == 750 and (raw / "meta.json").is_file():
        return read(raw / "meta.json")
    lock = _exclusive_gpu(base)
    torch.manual_seed(42)
    model = load_model(repo, weights, "cuda")
    writer = RawWriter(ARM, base / "raw", kind="f1_artist_holdout", expected_tasks=750)
    writer.batches, writer.n = entries, start
    begun = time.monotonic()
    with torch.inference_mode():
        for index in range(start, 750):
            row = rows[index]
            pair = []
            for field in ("source_path", "style_paths"):
                with Image.open(row[field]) as image:
                    pair.append(torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float().unsqueeze(0).cuda() / 255.)
            output = model(*pair)
            _require(tuple(output.shape) == (1, 3, 512, 512) and torch.isfinite(output).all(), "StyTr2 produced invalid RGB output")
            writer.append([ids[index]], output.clamp(0, 1))
            done = index + 1
            if done % 10 == 0 or done == 750:
                sec = (time.monotonic() - begun) / max(1, done - start)
                progress = {"arm": ARM, "completed": done, "total": 750, "sec_per_image": sec,
                            "eta_seconds": sec * (750 - done), "utc": _now(),
                            "peak_vram_gb": torch.cuda.max_memory_allocated() / 1024**3}
                write(base / "stytr2_progress.json", progress)
                print("F1_STYTR2", json.dumps(progress), flush=True)
    writer.finish(decoder="StyTr2", contract=contract)
    lock.close()
    return read(raw / "meta.json")


def score(base=BASE, *, batch=4):
    import numpy as np
    import torch
    from PIL import Image
    from src.utils.features import FeatureStack
    from .f1_shared_protocol import feature_contract, validate_features, validate_output_u8
    spec, rows, details, inputs = input_contract(base)
    base = Path(base)
    raw = base / "raw" / ARM
    meta = read(raw / "meta.json")
    ids = [t["task_id"] for t in spec["tasks"]]
    _, n = _resume_raw(raw, ids, meta["contract"])
    _require(n == 750, "Cannot score incomplete StyTr2 output")
    dest = base / "measured" / ARM
    output = dest / "eval.json"
    eval_contract = {"input": inputs, "raw_meta_sha256": sha(raw / "meta.json"),
                     "generation_contract_sha256": sha(raw / "generation_contract.json"),
                     "raw_batches": [{"file": e["file"], "sha256": sha(raw / e["file"])} for e in meta["batches"]]}
    if output.exists():
        old = read(output)
        _require(old.get("inputs") == eval_contract and len(old.get("rows", [])) == 750, "Existing StyTr2 eval differs")
        return old
    lock = _exclusive_gpu(base)
    stack = FeatureStack("cuda")
    shared = feature_contract(stack, spec)
    identity = float(stack.lpips_vs(spec["src_u8"][:1], spec["src_u8"][:1].float() / 255., batch=1)[0])
    _require(abs(identity) <= 1e-6, f"Identity LPIPS failed: {identity}")
    proto = np.asarray(stack.csd_prototypes)
    ref_dino = [r.float().numpy() for r in spec["ref_dino"]]
    src_dino, src_csd = spec["src_dino"].float().numpy(), spec["src_csd"].float().numpy()
    ref_clip = spec["ref_clip"].float().numpy()
    inst_dino, inst_csd = spec["ref_dino_original"].float().numpy(), spec["ref_csd_original"].float().numpy()
    scorer = {"f1_light_baselines.py": sha(Path(__file__)), "features.py": sha(ROOT / "src/utils/features.py"),
              "local_eval_refs.py": sha(ROOT / "src/utils/_local_eval_refs.py")}
    results = []
    for start in range(0, 750, batch):
        u8 = torch.cat([torch.load(raw / meta["batches"][i]["file"], map_location="cpu", weights_only=False)["rgb_u8"]
                        for i in range(start, min(start + batch, 750))])
        features = stack.extract([Image.fromarray(x.permute(1, 2, 0).numpy()) for x in u8], batch=batch)
        validate_output_u8(u8)
        validate_features(features, len(u8))
        dino, csd, clip = features["dino"].float().cpu().numpy(), features["csd"], features["clip"].float().cpu().numpy()
        scores = csd @ proto.T
        group = spec["tasks"][start:start + len(u8)]
        src = torch.stack([spec["src_u8"][t["source_pos"]] for t in group])
        perceptual = stack.lpips_vs(u8, src.float() / 255., batch=batch).cpu().tolist()
        for j, task in enumerate(group):
            target, pos = task["target_style_id"], task["source_pos"]
            detail = details[start + j]
            idx = int(detail["ref_index"])
            style_scores = [float((dino[j] @ bank.T).max()) for bank in ref_dino]
            pred = int(scores[j].argmax())
            results.append(dict(task_id=task["task_id"], src_stem=task["source_stem"], src_artist=task["source_artist"],
                src_style=task["source_style"], tgt_style=task["target_style"], src_style_id=5, tgt_style_id=target, is_cross=True,
                pred_class=pred, style_scores_5=style_scores, clip_scores_5=(clip[j] @ ref_clip.T).tolist(),
                csd_scores_5=scores[j].tolist(), dino_c=float(dino[j] @ src_dino[pos]), dino_s=style_scores[target],
                target_top1=int(pred == target), target_margin=float(scores[j, target] - np.delete(scores[j], target).max()),
                dT=float(scores[j, target] - src_csd[pos] @ proto[target]), lpips=float(perceptual[j]),
                ref_index=idx, ref_id=detail["ref_id"], ref_original_sha256=detail["ref_original_sha256"],
                inst_dino_s=float(dino[j] @ inst_dino[idx]), inst_csd=float(csd[j] @ inst_csd[idx]),
                output_pixel_sha256=hashlib.sha256(u8[j].contiguous().numpy().tobytes()).hexdigest(),
                evaluator_code_sha256=scorer, evaluator_hash=shared["evaluator_hash"]))
        print("F1_STYTR2_SCORE", len(results), "/750", flush=True)
    result = {"schema": "f1_fresh_stytr2_eval_v1", "n_total": 750, "n_cross": 750, "n_same": 0,
              "inputs": eval_contract, "rows": results, "identity_lpips": identity,
              "lpips_contract": "Native fresh RGB01 output/source -> [-1,1] Alex LPIPS; truthful StyTr2 raw decoder; not LPIPS-v2 repair provenance",
              "scorer": scorer, "shared_feature_contract": shared,
              "scope": "fresh reconstructed F1 selection; not historical F1 reproduction"}
    write(output, result)
    write(dest / "score_provenance.json", {"status": "complete", "eval_sha256": sha(output), "inputs": eval_contract,
                                           "scorer": scorer, "n_tasks": 750, "identity_lpips": identity, "utc": _now()})
    lock.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--method", choices=("stytr2",), default="stytr2")
    parser.add_argument("--batch", type=int, default=4, help="Referee microbatch; generation remains official batch one")
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("setup-assets", "preflight", "generate", "score", "run"):
        modes.add_argument("--" + mode, action="store_true")
    args = parser.parse_args()
    if args.setup_assets:
        print(json.dumps(setup_assets(args.repo, args.weights), indent=2))
    elif args.preflight:
        _, _, _, contract = input_contract(args.base)
        print(json.dumps({"status": "ready_no_gpu", "inputs": contract, "assets": assets(args.repo, args.weights)}, indent=2))
    elif args.generate:
        generate(args.base, args.repo, args.weights)
    elif args.score:
        score(args.base, batch=args.batch)
    else:
        # Separate processes release generation CUDA context before referees load.
        for phase in ("generate", "score"):
            subprocess.run([sys.executable, "-u", "-m", "exp.paper_evidence.f1_light_baselines", "--base", str(args.base),
                            "--repo", str(args.repo), "--weights", str(args.weights), "--method", args.method,
                            "--batch", str(args.batch), "--" + phase], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
