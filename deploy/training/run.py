"""Serial, resumable E-SWD objective trial isolated from the mainline."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from .snapshot import ROOT, activate, digest, freeze, sha, verify, write

BASE = ROOT / "runs/deploy_3060/e_swd"
ARCHIVE = Path(__file__).with_name("snapshots") / "e_swd_source_v2.tar.gz"

def prepare(source):
    source = Path(source).resolve()
    if not source.exists() and ARCHIVE.exists():
        record = json.loads(ARCHIVE.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        if sha(ARCHIVE) != record["archive_sha256"]: raise ValueError("Source archive checksum differs")
        source.mkdir(parents=True)
        with tarfile.open(ARCHIVE) as handle:
            for item in handle.getmembers():
                path = (source / item.name).resolve()
                if not path.is_relative_to(source) or not item.isfile(): raise ValueError("Invalid source archive member")
            handle.extractall(source, filter="data")
    result = verify(source) if source.exists() else freeze(source)
    if not ARCHIVE.exists():
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        with ARCHIVE.open("wb") as stream:
            import gzip
            with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode="w") as handle:
                    for relative in sorted([row["path"] for row in result["files"]] + ["manifest.json"]):
                        path = source / relative; info = handle.gettarinfo(str(path), arcname=relative)
                        info.uid = info.gid = info.mtime = 0; info.uname = info.gname = ""
                        with path.open("rb") as content: handle.addfile(info, content)
        write(ARCHIVE.with_suffix(".manifest.json"), {"archive_sha256": sha(ARCHIVE),
            "tree_sha256": result["tree_sha256"], "files": len(result["files"]), "snapshot_manifest": result})
    return result

def preflight(args, config):
    result = prepare(args.source)
    paths = {name: ROOT / relative for name, relative in config["assets"].items()}
    paths.update(vgg=args.vgg.resolve(), cnx_weights=args.bundle / "convnext_tiny.pth",
                 s10=args.bundle / "s10b_decoder.pt", tasks=ROOT / "eval_protocol/tasks_750.json")
    receipt = {}
    for name, path in paths.items():
        if not path.is_file(): raise FileNotFoundError(f"Missing {name}: {path}")
        receipt[name] = {"bytes": path.stat().st_size, "sha256": sha(path)}
    if receipt["teacher"]["sha256"] != config["teacher_sha256"]: raise ValueError("Pinned teacher bytes differ")
    expected = json.loads((ROOT / "eval_protocol/tasks_750.json").read_text())["tasks"]
    if len(expected) != 750 or len({x["task_id"] for x in expected}) != 750: raise ValueError("Canonical Test750 invalid")
    code = {path.name: sha(path) for path in Path(__file__).parent.glob("*.py")}
    contract = {"snapshot_tree_sha256": result["tree_sha256"], "config_sha256": digest(config),
                "source_sha256": code, "assets": receipt, "same_bypass": False,
                "single_variable": "w_vgg_swd/w_cnx_swd zero versus original; moments and six-head D retained"}
    output = args.out / "protocol.json"
    if output.exists() and json.loads(output.read_text()) != contract: raise ValueError("Output protocol changed; choose new --out")
    write(output, contract); return contract

@__import__("contextlib").contextmanager
def lock_gpu(wait):
    import fcntl
    path = ROOT / "runs/paper_evidence_r3/f1/queue.lock"; path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        print("WAIT_GPU_LOCK", flush=True)
        fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
        if busy: raise RuntimeError("Unowned GPU work exists: " + busy)
        yield

def report(args, config):
    import numpy as np
    tasks = json.loads((ROOT / "eval_protocol/tasks_750.json").read_text())["tasks"]
    ids = [t["task_id"] for t in tasks]; result = {}
    training = [json.loads((args.out / "training" / arm / "report.json").read_text()) for arm in ("swd_on", "swd_off")]
    for key in ("init_sha256", "step_zero_file_sha256", "provenance", "samples_sha256"):
        if training[0][key] != training[1][key]: raise ValueError("Pair training mismatch: " + key)
    sources = sorted({t["source_stem"] for t in tasks}); index = {x: i for i, x in enumerate(sources)}
    rng = np.random.default_rng(20261201); draws = rng.integers(len(sources), size=(2000, len(sources)))
    for level in config["eval_levels"]:
        saved = [json.loads((args.out / "measured" / f"{arm}_l{round(level * 100):03d}" / "eval.json").read_text()) for arm in ("swd_on", "swd_off")]
        for data in saved:
            if [r["task_id"] for r in data["rows"]] != ids or (data["n_total"], data["n_cross"], data["n_same"]) != (750,600,150):
                raise ValueError("Incomplete/reordered 750 evaluation")
            for row, task in zip(data["rows"], tasks):
                if (bool(row["is_cross"]) != bool(task["is_cross"]) or row["src_style_id"] != task["source_style_id"]
                        or row["tgt_style_id"] != task["target_style_id"]):
                    raise ValueError("Evaluation source/target labels differ")
        metrics = {}
        for metric, key, is_cross in [(x, x, True) for x in ("dino_c", "dino_s", "target_top1", "lpips")] + [("same150_top1", "target_top1", False)]:
            groups = [[] for _ in sources]
            for i, task in enumerate(tasks):
                if bool(task["is_cross"]) == is_cross: groups[index[task["source_stem"]]].append(float(saved[1]["rows"][i][key])-float(saved[0]["rows"][i][key]))
            values = np.array([np.mean(x) for x in groups]); boot = values[draws].mean(1)
            if not np.isfinite(values).all(): raise ValueError("Nonfinite paired metric")
            metrics[metric] = {"off_minus_on": values.mean().item(), "source_bootstrap_95ci": np.quantile(boot,[.025,.975]).tolist()}
        result[str(level)] = metrics
    write(args.out / "results.json", {"status": "complete", "comparison": "SWD off minus on",
            "levels": result, "training_pair": training, "scope": "new matched scratch pair; not replacement acceptance against production"})

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("prepare","preflight","smoke","train","generate","measure","report","queue"))
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--source", type=Path, default=BASE / "source_v2")
    parser.add_argument("--out", type=Path, default=BASE / "pair_v1")
    parser.add_argument("--bundle", type=Path, required=True); parser.add_argument("--vgg", type=Path, required=True)
    parser.add_argument("--arm", choices=("swd_on","swd_off")); parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wait-lock", action="store_true")
    args = parser.parse_args(); args.out = args.out.resolve(); args.bundle = args.bundle.resolve(); args.vgg = args.vgg.resolve()
    config = json.loads(args.config.read_text(encoding="utf-8-sig")); args.out.mkdir(parents=True, exist_ok=True)
    if config["effective_batch"] % config["micro"] or config["pixel_micro"] > config["micro"]: raise ValueError("Invalid microbatch")
    if args.stage == "prepare":
        print(json.dumps(prepare(args.source), ensure_ascii=False)); return
    provenance = preflight(args, config)
    if args.stage == "preflight": print(json.dumps(provenance)); return
    if args.stage == "queue":
        with lock_gpu(args.wait_lock):
            for stage, arm in [("smoke",x) for x in ("swd_on","swd_off")] + [(s,x) for x in ("swd_on","swd_off") for s in ("train","generate","measure")] + [("report",None)]:
                write(args.out / "status.json", {"state": "running", "stage": stage, "arm": arm})
                cmd = [sys.executable,"-u","-m","deploy.training.run","--stage",stage,"--config",str(args.config),"--source",str(args.source),
                       "--out",str(args.out),"--bundle",str(args.bundle),"--vgg",str(args.vgg)]
                if arm: cmd += ["--arm",arm]
                if args.resume: cmd += ["--resume"]
                try: subprocess.run(cmd,cwd=ROOT,check=True)
                except Exception as error:
                    write(args.out / "status.json", {"state":"failed","stage":stage,"arm":arm,"error":str(error)}); raise
            write(args.out / "status.json",{"state":"complete"})
        return
    if args.stage in ("generate", "measure"):
        if not args.arm: parser.error("--arm required")
        for level in config["eval_levels"]:
            subprocess.run([sys.executable, "-u", "-m", "deploy.training.evaluate", "--stage", args.stage,
                            "--out", str(args.out), "--bundle", str(args.bundle), "--arm", args.arm,
                            "--level", str(level)], cwd=ROOT, check=True)
        return
    if args.stage == "report":
        report(args, config); return
    activate(args.source)
    if args.stage in ("smoke","train"):
        if not args.arm: parser.error("--arm required")
        from .engine import train
        train(config,args.arm,args.out,args.bundle,args.vgg,provenance,smoke=args.stage=="smoke",resume=args.resume)

if __name__ == "__main__": main()
