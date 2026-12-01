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
ARCHIVE = Path(__file__).with_name("snapshots") / "cleave_e_pixel_ablation_v1.tar.gz"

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
    if not ARCHIVE.exists() or json.loads(ARCHIVE.with_suffix(".manifest.json").read_text(encoding="utf-8"))["tree_sha256"] != result["tree_sha256"]:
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

def preflight(args, config, arms):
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
                "disable_pixel_level": bool(config.get("disable_pixel_level", False)),
                "arms": list(arms), "objective_arms": {arm: config["objective_arms"][arm] for arm in arms},
                "design": "matched leave-one-objective-out versus RGB-no-SWD baseline; exact G/D step0 and sample/noise hashes required"}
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
    arms = tuple(config["default_arms"])
    training = {arm: json.loads((args.out / "training" / arm / "report.json").read_text()) for arm in arms}
    baseline = "rgb_no_swd"
    if baseline not in training:
        raise ValueError("Ablation report requires the full RGB no-SWD baseline")
    control = training[baseline]
    for arm, report in training.items():
        for key in ("init_sha256", "step_zero_file_sha256", "provenance", "samples_sha256"):
            if report[key] != control[key]: raise ValueError(f"Matched-arm contract differs for {arm}: {key}")
        expected_rgb = arm != "latent_only"
        if report["rgb_decoder_used_during_training"] is not expected_rgb:
            raise ValueError(f"Decoder-use contract differs for {arm}")
        if report["disable_pixel_level"] is (arm != "latent_only"):
            raise ValueError(f"Pixel-level objective contract differs for {arm}")
    sources = sorted({t["source_stem"] for t in tasks}); index = {x: i for i, x in enumerate(sources)}
    rng = np.random.default_rng(20261201); draws = rng.integers(len(sources), size=(2000, len(sources)))
    for level in config["eval_levels"]:
        saved = {arm: json.loads((args.out / "measured" / f"{arm}_l{round(level * 100):03d}" / "eval.json").read_text())
                 for arm in arms}
        for arm, data in saved.items():
            if [r["task_id"] for r in data["rows"]] != ids or (data["n_total"], data["n_cross"], data["n_same"]) != (750,600,150):
                raise ValueError(f"Incomplete/reordered 750 evaluation for {arm}")
            for row, task in zip(data["rows"], tasks):
                if (bool(row["is_cross"]) != bool(task["is_cross"]) or row["src_style_id"] != task["source_style_id"]
                        or row["tgt_style_id"] != task["target_style_id"]):
                    raise ValueError(f"Evaluation source/target labels differ for {arm}")
        absolute = {}
        for arm, data in saved.items():
            absolute[arm] = {
                subset: {metric: values[metric] for metric in ("dino_c", "dino_s", "target_top1", "lpips")}
                for subset, values in (("cross600", data["summary"]["cross600"]["means"]),
                                       ("same150", data["summary"]["same150"]["means"]))}
        comparisons = {}
        for arm in arms:
            if arm == baseline: continue
            metrics = {}
            for metric, key, is_cross in [(x, x, True) for x in ("dino_c", "dino_s", "target_top1", "lpips")] + [("same150_top1", "target_top1", False)]:
                groups = [[] for _ in sources]
                for i, task in enumerate(tasks):
                    if bool(task["is_cross"]) == is_cross:
                        groups[index[task["source_stem"]]].append(
                            float(saved[arm]["rows"][i][key]) - float(saved[baseline]["rows"][i][key]))
                values = np.array([np.mean(x) for x in groups]); boot = values[draws].mean(1)
                if not np.isfinite(values).all(): raise ValueError("Nonfinite paired metric")
                metrics[metric] = {"candidate_minus_rgb_no_swd": values.mean().item(),
                                   "source_bootstrap_95ci": np.quantile(boot,[.025,.975]).tolist()}
            comparisons[arm] = metrics
        result[str(level)] = comparisons
    write(args.out / "results.json", {"status": "complete", "baseline": baseline,
            "absolute_metrics": absolute, "matched_leave_one_out": result, "training": training,
            "scope": "all arms are matched leave-one-out objectives with SWD disabled; source-cluster CI excludes training-seed variance"})

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("prepare","preflight","smoke","train","generate","measure","report","queue"))
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--source", type=Path, default=BASE / "pixel_ablation_source_v1")
    parser.add_argument("--out", type=Path, default=BASE / "pixel_ablation_v1")
    parser.add_argument("--bundle", type=Path, required=True); parser.add_argument("--vgg", type=Path, required=True)
    choices = ("rgb_no_swd", "no_gan", "no_gss", "no_moments", "latent_only")
    parser.add_argument("--arm", choices=choices); parser.add_argument("--resume", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=choices, default=None)
    parser.add_argument("--disable-pixel-level", action="store_true")
    parser.add_argument("--wait-lock", action="store_true")
    args = parser.parse_args(); args.out = args.out.resolve(); args.bundle = args.bundle.resolve(); args.vgg = args.vgg.resolve()
    config = json.loads(args.config.read_text(encoding="utf-8-sig")); args.out.mkdir(parents=True, exist_ok=True)
    if args.disable_pixel_level:
        config["disable_pixel_level"] = True
    if config.get("disable_pixel_level", False):
        if args.arm and args.arm != "latent_only":
            parser.error("--disable-pixel-level cannot be combined with an RGB arm")
        arms = list(args.arms) if args.arms else ["latent_only"]
        if any(a != "latent_only" for a in arms):
            parser.error("--disable-pixel-level only allows latent_only")
    else:
        arms = list(args.arms) if args.arms else list(config["default_arms"])
    if config["effective_batch"] % config["micro"] or config["pixel_micro"] > config["micro"]: raise ValueError("Invalid microbatch")
    if args.stage == "prepare":
        print(json.dumps(prepare(args.source), ensure_ascii=False)); return
    provenance = preflight(args, config, arms)
    if args.stage == "preflight": print(json.dumps(provenance)); return
    if args.stage == "queue":
        with lock_gpu(args.wait_lock):
            steps = [("smoke", x) for x in arms] + [(s, x) for x in arms for s in ("train", "generate", "measure")]
            if set(arms) == set(config["default_arms"]):
                steps.append(("report", None))
            for stage, arm in steps:
                write(args.out / "status.json", {"state": "running", "stage": stage, "arm": arm})
                cmd = [sys.executable,"-u","-m","deploy.training.run","--stage",stage,"--config",str(args.config),"--source",str(args.source),
                       "--out",str(args.out),"--bundle",str(args.bundle),"--vgg",str(args.vgg)]
                if config.get("disable_pixel_level", False): cmd += ["--disable-pixel-level"]
                if args.arms: cmd += ["--arms", *arms]
                if arm: cmd += ["--arm",arm]
                if args.resume: cmd += ["--resume"]
                try: subprocess.run(cmd,cwd=ROOT,check=True)
                except Exception as error:
                    write(args.out / "status.json", {"state":"failed","stage":stage,"arm":arm,"error":str(error)}); raise
            if arms == ["latent_only"]:
                summary = {str(lv): json.loads((args.out / "measured" / f"latent_only_l{round(lv * 100):03d}" / "eval.json").read_text())["summary"]
                           for lv in config["eval_levels"]}
                train_rep = json.loads((args.out / "training" / "latent_only" / "report.json").read_text())
                write(args.out / "results.json", {"status": "complete", "arm": "latent_only", "levels": summary, "training": train_rep})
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
