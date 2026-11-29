"""Score preserved baseline JPEGs on the frozen canonical source/referee caches.

No generation or source selection occurs. Missing canonical images are recorded,
never replaced. Results use a new archived-JPEG scoring contract; old aggregate
scores and original images remain unchanged. Resume validates the full manifest.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import posixpath
from pathlib import Path
from pathlib import PurePosixPath, PureWindowsPath
import subprocess
import sys
import time
import shlex
import shutil

import numpy as np

from .common import ROOT, read, sha, write

BASE = ROOT / "runs/paper_evidence_r3/s1/baseline_rescore"
IMAGES = ROOT / "docs/performance/images/baselines_D5_512/jpg"
METHODS = {"StyleShot": "styleshot", "StyTr2": "stytr2", "AesPA": "aespa"}
SOURCE_CACHE = ROOT / "runs/v6_r2/cache/tasks750_source_features.pt"
TASKS_PATH = ROOT / "eval_protocol/tasks_750.json"
REF_FEATURES = ROOT / "eval_protocol/cache/references_v1_features.pt"
SESSION = "cleave-r3-baseline-rescore"
REMOTE_HOST = os.environ.get("WEAVE_3060_SFTP_HOST", "100.115.18.62")
_DEFAULT_3060_DRIVE = "I" + ":"
REMOTE_WINDOWS_REPO = PureWindowsPath(os.environ.get(
    "WEAVE_3060_WINDOWS_REPO", f"{_DEFAULT_3060_DRIVE}/Latent_Style/WEAVE"))
REMOTE_POSIX_REPO = PurePosixPath(os.environ.get(
    "WEAVE_3060_POSIX_REPO", str(PurePosixPath("/") / "mnt" / "i" / "Latent_Style" / "WEAVE")))


def image_path(directory, task):
    if Path(directory).name == "styleshot":
        name = (f"{task['source_style']}__{task['target_style']}__"
                f"{task['source_stem']}_to_{task['target_style']}.jpg")
    else:
        name = f"{task['source_style']}__{task['source_stem']}__to__{task['target_style']}.jpg"
    return Path(directory) / name


def manifest(method, image_root=IMAGES):
    tasks = read(TASKS_PATH)["tasks"]
    if len(tasks) != 750 or len({t["task_id"] for t in tasks}) != 750:
        raise ValueError("Expected canonical unique test750")
    directory = image_root / METHODS[method]
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    images, missing = [], []
    for index, task in enumerate(tasks):
        path = image_path(directory, task)
        if path.is_file():
            images.append({"task_id": task["task_id"], "original_task_index": index,
                           "file": path.name, "sha256": sha(path)})
        else:
            missing.append(task["task_id"])
    expected_names = {r["file"] for r in images}
    extras = sorted(p.name for p in directory.glob("*.jpg") if p.name not in expected_names)
    if extras:
        raise ValueError(f"{method}: unrecognized archived images: {extras[:3]}")
    if not images:
        raise ValueError(f"{method}: no canonical images")
    return directory, tasks, images, missing


def contract(method, images, missing):
    import paths
    import torch
    from src.utils import _local_eval_refs as refs
    import tools.pseudo_gt.matching as matching
    inputs = (TASKS_PATH, SOURCE_CACHE, REF_FEATURES,
              ROOT / "eval_protocol/references_v1.json",
              paths.asset_root() / "pseudo_gt_24h/csd_proto.pt",
              refs.csd_model.weights_path())
    def input_label(path):
        try:
            return path.relative_to(ROOT).as_posix()
        except ValueError:
            return str(path)

    return {"schema": "r3_archived_baseline_rgb_v1", "method": method,
            "dataset": "canonical development test750; Cross600 primary, Same150 separate",
            "inputs": {input_label(p): sha(p) for p in inputs},
            "images": images, "missing_task_ids": missing,
            "evaluation": "Preserved RGB512 JPEG pixels; C/LPIPS vs frozen raw source cache; frozen DINO bank max excluding identical source stem; CSD class prototypes; Alex LPIPS RGB01 to [-1,1]; grayscale SSIM data_range255",
            "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in (
                Path(__file__), Path(refs.__file__), Path(refs.csd_model.__file__),
                Path(matching.__file__), Path(__file__).with_name("scoring.py"))},
            "torch": torch.__version__, "csd_fp16": os.environ.get("WEAVE_CSD_FP16", "0")}


def summarize(rows):
    from .scoring import _cluster_ci
    return {split: {metric: _cluster_ci([r[metric] for r in group],
                                       [r["src_stem"] for r in group])
                    for metric in ("dino_c", "dino_s", "target_top1", "lpips", "gray_ssim")}
            for split, group in (("Cross600", [r for r in rows if r["is_cross"]]),
                                 ("Same150", [r for r in rows if not r["is_cross"]])) if group}


def _validate_resume_contract(old, new, rows, expected, directory):
    """Permit an exact archive-manifest expansion and scorer-only code update."""
    old_base, new_base = dict(old), dict(new)
    old_images, new_images = old_base.pop("images"), new_base.pop("images")
    old_missing, new_missing = old_base.pop("missing_task_ids"), new_base.pop("missing_task_ids")
    old_code, new_code = old_base.pop("code_sha256"), new_base.pop("code_sha256")
    if old_base != new_base:
        raise ValueError("Contract changed outside task coverage or scorer source")
    old_by_id = {item["task_id"]: item for item in old_images}
    new_by_id = {item["task_id"]: item for item in new_images}
    if not set(old_by_id).issubset(new_by_id) or any(new_by_id[tid] != item for tid, item in old_by_id.items()):
        raise ValueError("Previous image manifest is not an exact subset of current files")
    if set(new_missing) - set(old_missing):
        raise ValueError("Current input lost previously available images")
    changed = [key for key in old_code if old_code.get(key) != new_code.get(key)]
    if set(changed) != {"exp/paper_evidence/baseline_rescore.py"}:
        raise ValueError(f"Unexpected scorer/code changes while resuming: {changed}")
    from PIL import Image
    for row in rows:
        tid = row["task_id"]
        if tid not in old_by_id or tid not in expected or row["output_sha256"] != expected[tid]["sha256"]:
            raise ValueError(f"Previously scored row does not match image manifests: {tid}")
        with Image.open(directory / expected[tid]["file"]) as im:
            if im.size != (512, 512):
                raise ValueError(f"Previously scored image was not canonical 512: {tid}/{im.size}")
    return {"kind": "verified_manifest_expansion_and_scorer_only_change",
            "old_code_sha256": old_code["exp/paper_evidence/baseline_rescore.py"],
            "new_code_sha256": new_code["exp/paper_evidence/baseline_rescore.py"],
            "old_image_count": len(old_by_id), "new_image_count": len(new_by_id),
            "preserved_rows": len(rows), "preserved_shas_match": True,
            "preserved_images_already_canonical_512": True}


def run(methods, *, batch_size=4, image_root=IMAGES):
    import fcntl
    import torch
    from PIL import Image
    from skimage.metrics import structural_similarity
    from .scoring import _features, _load_referee
    BASE.mkdir(parents=True, exist_ok=True)
    lock = (BASE / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = torch.load(SOURCE_CACHE, map_location="cpu", weights_only=False)
    refs = read(ROOT / "eval_protocol/references_v1.json")["references"]
    state = None
    for method in methods:
        directory, tasks, images, missing = manifest(method, image_root)
        frozen = contract(method, images, missing)
        dest = BASE / method
        config, output = dest / "contract.json", dest / "eval.json"
        task_map = {t["task_id"]: t for t in tasks}
        rows = read(output)["rows"] if output.is_file() else []
        by_id = {r["task_id"]: r for r in rows}
        expected = {r["task_id"]: r for r in images}
        migration = None
        if config.is_file() and read(config) != frozen:
            if not rows:
                config.unlink()
                if output.is_file():
                    output.unlink()
            else:
                migration = _validate_resume_contract(read(config), frozen, rows, expected, directory)
                write(dest / "contract.json.previous", read(config))
                with (dest / "contract_history.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(migration, ensure_ascii=False) + "\n")
        write(config, frozen)
        if len(rows) != len(by_id) or not set(by_id).issubset(expected):
            raise ValueError(f"{method}: invalid resume task IDs")
        for tid, row in by_id.items():
            if row["output_sha256"] != expected[tid]["sha256"]:
                raise ValueError(f"{method}: resume image hash mismatch")
        pending = [r for r in images if r["task_id"] not in by_id]
        if pending and state is None:
            state = _load_referee("cuda")
            raw01 = source["raw_rgb"][tasks[0]["source_stem"]].unsqueeze(0).float().cuda()
            if raw01.min() < 0 or raw01.max() > 1:
                raise ValueError("Frozen source cache must be RGB01")
            with torch.inference_mode():
                identity = state[2](state[5](raw01), state[5](raw01)).item()
            if not np.isfinite(identity) or abs(identity) > 1e-6:
                raise ValueError(f"Identity LPIPS failed: {identity}")
        started = time.monotonic()
        for start in range(0, len(pending), batch_size):
            records = pending[start:start + batch_size]
            group = [task_map[r["task_id"]] for r in records]
            pils = []
            resize_count = 0
            for record in records:
                with Image.open(directory / record["file"]) as im:
                    rgb = im.convert("RGB")
                    original_size = rgb.size
                    resize_count += int(original_size != (512, 512))
                    # Evaluator V2 canonicalizes every D5-512 output and source
                    # with direct PIL BICUBIC resize; preserve the source JPEG.
                    rgb = rgb.resize((512, 512), Image.Resampling.BICUBIC)
                    pils.append((rgb.copy(), original_size))
            original_sizes = [size for _, size in pils]
            pils = [im for im, _ in pils]
            dino, csd, scores = _features(pils, state, batch=batch_size)
            generated = torch.stack([torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1)
                                     for im in pils]).float().div(255).cuda()
            raw_rgb = torch.stack([source["raw_rgb"][t["source_stem"]] for t in group]).float()
            if not torch.isfinite(raw_rgb).all() or raw_rgb.min() < 0 or raw_rgb.max() > 1:
                raise ValueError("Source RGB outside frozen RGB01 range")
            with torch.inference_mode():
                perceptual = state[2](state[5](generated), state[5](raw_rgb.cuda())).flatten().cpu().tolist()
            for i, (record, task) in enumerate(zip(records, group)):
                sid, target = task["source_style_id"], task["target_style_id"]
                bank = state[6][target].detach().cpu().numpy()
                keep = [j for j, r in enumerate(refs[task["target_style"]])
                        if r["stem"] != task["source_stem"]]
                raw_u8 = (raw_rgb[i].permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype("uint8")
                source_gray = np.asarray(Image.fromarray(raw_u8).convert("L"))
                pred = int(scores[i].argmax())
                row = {"task_id": task["task_id"], "src_stem": task["source_stem"],
                       "src_style": task["source_style"], "tgt_style": task["target_style"],
                       "src_style_id": sid, "tgt_style_id": target, "is_cross": task["is_cross"],
                       "original_task_index": record["original_task_index"],
                       "output_sha256": record["sha256"], "output_file": record["file"],
                       "original_size": list(original_sizes[i]), "scored_size": [512, 512],
                       "input_resize": original_sizes[i] != (512, 512),
                       "scoring_source_tensor_sha256": hashlib.sha256(
                           raw_rgb[i].contiguous().numpy().tobytes()).hexdigest(),
                       "pred_class": pred, "csd_scores_5": scores[i].astype(float).tolist(),
                       "dino_c": float(dino[i] @ source["raw_dino"][task["source_stem"]]),
                       "dino_s": float(np.max(dino[i] @ bank[keep].T)),
                       "target_top1": int(pred == target), "lpips": float(perceptual[i]),
                       "gray_ssim": float(structural_similarity(source_gray,
                             np.asarray(pils[i].convert("L")), data_range=255))}
                if not all(np.isfinite(row[m]) for m in ("dino_c", "dino_s", "lpips", "gray_ssim")):
                    raise ValueError(f"Nonfinite metric: {method}/{task['task_id']}")
                by_id[row["task_id"]] = row
            ordered = [by_id[r["task_id"]] for r in images if r["task_id"] in by_id]
            write(output, {"n_total": len(ordered), "n_cross": sum(r["is_cross"] for r in ordered),
                           "n_same": sum(not r["is_cross"] for r in ordered), "rows": ordered,
                           "contract_sha256": sha(config), "missing_task_ids": missing})
            count = min(start + batch_size, len(pending))
            elapsed = time.monotonic() - started
            progress = {"utc": dt.datetime.now(dt.timezone.utc).isoformat(), "method": method,
                        "completed": len(ordered), "expected_existing": len(images), "missing": len(missing),
                        "batch_resized_images": resize_count,
                        "sec_per_image": elapsed / count, "eta_seconds": elapsed / count * (len(pending) - count)}
            write(BASE / "progress.json", progress)
            if start == 0 or count % 100 < batch_size or count == len(pending):
                print(progress, flush=True)
        final = read(output)
        if final["n_total"] != len(images):
            raise ValueError(f"{method}: score coverage incomplete")
        write(dest / "summary.json", {"method": method, "contract_sha256": sha(config),
                                      "eval_sha256": sha(output), "n_total": final["n_total"],
                                      "missing_task_ids": missing, "metrics": summarize(final["rows"]),
                                      "resume_contract_migration": migration})
        print(f"COMPLETE {method}: {final['n_total']} existing images; {len(missing)} missing", flush=True)
    write(BASE / "status.json", {"status": "complete", "methods": methods,
                                "utc": dt.datetime.now(dt.timezone.utc).isoformat()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", nargs="+", choices=list(METHODS), default=["StyleShot", "StyTr2", "AesPA"])
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--images", type=Path, default=IMAGES)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        for method in args.method:
            _, tasks, images, missing = manifest(method, args.images)
            chosen = {r["task_id"] for r in images}
            print(method, len(images), "cross", sum(t["is_cross"] for t in tasks if t["task_id"] in chosen),
                  "missing", len(missing), flush=True)
        return
    if args.launch:
        import paramiko
        BASE.mkdir(parents=True, exist_ok=True)
        image_arg = args.images.resolve().relative_to(ROOT).as_posix()
        child = shlex.join([os.environ.get("WEAVE_3060_PYTHON", "python3"), "-u", "-m", "exp.paper_evidence.baseline_rescore",
                            "--batch", str(args.batch), "--method", *args.method, "--images", image_arg])
        log = posixpath.join(BASE.relative_to(ROOT).as_posix(), "worker.log")
        remote_eval_cache = posixpath.join(str(REMOTE_POSIX_REPO), "eval_cache")
        worker = (
            "export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 "
            "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
            f"WEAVE_ASSET_ROOT={shlex.quote(str(REMOTE_POSIX_REPO.parent))} "
            f"WEAVE_EVAL_CACHE_ROOT={shlex.quote(remote_eval_cache)} "
            f"TORCH_HOME={shlex.quote(posixpath.join(remote_eval_cache, 'torch'))}; "
            "unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF; " + child + " > " + shlex.quote(log) +
            " 2>&1; rc=$?; echo $rc > runs/paper_evidence_r3/s1/baseline_rescore/exit_code; exec bash")
        script = (
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            f"cd {shlex.quote(str(REMOTE_POSIX_REPO))}\n"
            f"SESSION={shlex.quote(SESSION)}\n"
            "if tmux has-session -t \"$SESSION\" 2>/dev/null; then echo 'Existing baseline rescore session' >&2; exit 2; fi\n"
            "mapfile -t PIDS < <(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^$/d')\n"
            "if ((${#PIDS[@]})); then printf 'GPU has compute PIDs: %s\\n' \"${PIDS[*]}\" >&2; exit 3; fi\n"
            "mapfile -t WORKERS < <(pgrep -af 'exp\\.paper_evidence\\.baseline_rescore' | grep -v grep || true)\n"
            "if ((${#WORKERS[@]})); then printf 'Existing baseline worker: %s\\n' \"${WORKERS[*]}\" >&2; exit 4; fi\n"
            f"tmux new-session -d -s \"$SESSION\" -c \"$PWD\" {shlex.quote(worker)}\n"
            "tmux list-sessions\n")
        remote_posix = posixpath.join(str(REMOTE_POSIX_REPO),
                                      "runs/paper_evidence_r3/s1/baseline_rescore/start_worker.sh")
        client = paramiko.SSHClient()
        client.load_system_host_keys()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        client.connect(REMOTE_HOST, username=os.environ.get("WEAVE_3060_SFTP_USER", "Administrator"),
                       key_filename=str(Path.home() / ".ssh" / "id_ed25519"), timeout=15)
        try:
            with client.open_sftp() as sftp:
                remote_script = str(REMOTE_WINDOWS_REPO / "runs" / "paper_evidence_r3" / "s1" /
                                    "baseline_rescore" / "start_worker.sh").replace("\\", "/")
                with sftp.open(remote_script, "wb") as stream:
                    stream.write(script.encode("utf-8"))
        finally:
            client.close()
        wsl_exe = os.environ.get(
            "WEAVE_3060_WSL_EXE",
            str(Path(os.environ.get("WINDIR", str(Path.home().anchor / Path("Windows")))) /
                "System32" / "wsl.exe"))
        distro = os.environ.get("WEAVE_3060_WSL_DISTRO", "Ubuntu-22.04")
        result = subprocess.run(["ssh", "3060", wsl_exe, "-d", distro, "--exec", "bash", remote_posix],
                                capture_output=True, text=True, timeout=60)
        print(result.stdout, end="", flush=True)
        if result.returncode:
            print(result.stderr, file=sys.stderr, flush=True)
            raise SystemExit(result.returncode)
        print("LAUNCHED", SESSION, flush=True)
        return
    run(args.method, batch_size=args.batch, image_root=args.images)


if __name__ == "__main__":
    main()
