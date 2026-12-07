"""Freeze the original A source and declare independent trained-E Test750 batches."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tarfile
import zipfile


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_frozen(source, destination, expected):
    assert sha(source) == expected, source
    if destination.exists():
        assert sha(destination) == expected, destination
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def stage(args):
    base, root = args.base.resolve(), args.release.resolve()
    assert root != base and root.parent == base.parent
    original = json.loads((base / "source_manifest.json").read_text(encoding="utf-8"))
    manifest = dict(original)
    for name, expected in original.items():
        source, target = base / name, root / name
        assert source.resolve().is_relative_to(base) and target.resolve().is_relative_to(root), name
        copy_frozen(source, target, expected)
    with zipfile.ZipFile(args.payload) as archive:
        for item in archive.infolist():
            assert item.filename.startswith("src/eval/ablation/trained/")
            destination = root / item.filename
            assert destination.resolve().is_relative_to(root), item.filename
            content = archive.read(item)
            digest = hashlib.sha256(content).hexdigest()
            if destination.exists():
                assert sha(destination) == digest, destination
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(content)
            manifest[item.filename] = digest
    checkpoints = root / "runs/ablation_e_checkpoints_20261207"
    with tarfile.open(args.checkpoint_tar) as archive:
        for item in archive.getmembers():
            destination = checkpoints / item.name
            assert item.isfile() and destination.resolve().is_relative_to(checkpoints), item.name
            content = archive.extractfile(item).read()
            digest = hashlib.sha256(content).hexdigest()
            if destination.exists():
                assert sha(destination) == digest, destination
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(content)
    root.mkdir(parents=True, exist_ok=True)
    (root / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (root / "installation_receipt.json").write_text(json.dumps({
        "original_source_files": len(original), "frozen_source_files": len(manifest),
        "original_manifest_sha256": sha(base / "source_manifest.json"),
        "trained_payload_sha256": sha(args.payload), "checkpoint_tar_sha256": sha(args.checkpoint_tar),
    }, indent=2), encoding="utf-8")
    print(f"STAGED source_files={len(manifest)} {root}")


def request(args):
    root, assets = args.release.resolve(), args.asset_root.resolve()
    bundle = root / "runs/deploy_bundle_v35"
    production = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    referee = {name: sha(root / name) for name in (
        "runs/v6_r2/cache/tasks750_source_features.pt", "eval_protocol/cache/references_v1_features.pt",
        "tools/12h/csd_model.py", "tools/pseudo_gt/matching.py",
        "tools/legacy_utils/compute_dino_metrics.py", "tools/legacy_utils/run_evaluation.py")}
    weight_files = [assets / "pseudo_gt_24h/csd_proto.pt",
        assets / "eval_cache/hf/models--tomg-group-umd--CSD-ViT-L/snapshots/5bc26a6fb0487f3f00a2a7313135103a005b1b67/pytorch_model.bin",
        Path.home() / ".cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth",
        Path(importlib.util.find_spec("lpips").origin).parent / "weights/v0.1/alex.pth"]
    for name in ("facebook--dinov2-small", "openai--clip-vit-base-patch32"):
        repo = assets / "eval_cache/hf/hub" / f"models--{name}"
        snapshots = list((repo / "snapshots").iterdir())
        assert snapshots, repo
        if name.startswith("facebook"):
            assert len(snapshots) == 1, "original DINO loader takes the first snapshot"
        weight_files += [p for snapshot in snapshots for p in snapshot.rglob("*") if p.is_file()]
        weight_files += [p for p in (repo / "refs").rglob("*") if p.is_file()]
    referee.update({str(p): sha(p) for p in weight_files})
    checkpoint_root = root / "runs/ablation_e_checkpoints_20261207"
    items = []
    families = {"B1": ("full", "swd_off", "nogan", "nogan_swd_off"),
                "B2": ("vgg_only", "cnx_only", "lcn_off")}
    for variant in families[args.family]:
        arm = f"{args.family}_{variant}_seed{args.seed}"
        training_path = checkpoint_root / f"{arm}.json"
        training = json.loads(training_path.read_text(encoding="utf-8"))
        status = json.loads((checkpoint_root / arm / "status.json").read_text(encoding="utf-8"))
        assert status["status"] == "TRAINED" and status["cores"]["E"]["updates"] == 2800
        assert training["seed"] == args.seed and training["e"]["paired_rng"]
        for weight in ("online", "fixed_994"):
            path = checkpoint_root / arm / "e/ecore" / arm / f"{weight}.pt"
            items.append({"name": f"{arm}_{weight}", "path": path.relative_to(root).as_posix(),
                "sha256": sha(path), "weight_type": weight, "step": 2800, "seed": args.seed,
                "training_request": training_path.relative_to(root).as_posix(),
                "training_request_sha256": sha(training_path)})
    payload = {"schema_version": 1, "component": "E", "production_bundle": "runs/deploy_bundle_v35",
        "production_manifest_sha256": sha(bundle / "manifest.json"),
        "production_assets": {name: item["sha256"] for name, item in production["assets"].items()},
        "output_dir": str(args.output_dir), "checkpoints": items,
        "batch_size": 8, "referee_batch": 16, "compile_mode": "reduce-overhead",
        "referee_files": referee, "referee_csd_fp16": False}
    destination = root / f"requests/trained_e_{args.family.lower()}_seed{args.seed}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, indent=2, ensure_ascii=False)
    if destination.exists():
        assert destination.read_text(encoding="utf-8") == content, destination
    else:
        destination.write_text(content, encoding="utf-8")
    individual = destination.with_suffix("")
    individual.mkdir(parents=True, exist_ok=True)
    for item in items:
        single = {**payload, "checkpoints": [item], "output_dir": str(args.output_dir / item["name"])}
        content = json.dumps(single, indent=2, ensure_ascii=False)
        target = individual / f"{item['name']}.json"
        if target.exists():
            assert target.read_text(encoding="utf-8") == content, target
        else:
            target.write_text(content, encoding="utf-8")
    print(f"REQUEST checkpoints={len(items)} arms={len(items)*5} referee_files={len(referee)} {destination}")


parser = argparse.ArgumentParser(description=__doc__)
commands = parser.add_subparsers(dest="command", required=True)
copy = commands.add_parser("stage")
for name in ("base", "release", "payload", "checkpoint-tar"):
    copy.add_argument(f"--{name}", type=Path, required=True)
build = commands.add_parser("request")
for name in ("release", "asset-root", "output-dir"):
    build.add_argument(f"--{name}", type=Path, required=True)
build.add_argument("--family", choices=("B1", "B2"), default="B1")
build.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
arguments = parser.parse_args()
stage(arguments) if arguments.command == "stage" else request(arguments)
