"""Build the minimal L-drive HELIOS package from committed source and verified assets."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

from .download import HF_MODELS

STYLES = ("Early_Renaissance", "Impressionism", "Minimalism", "Rococo", "Ukiyo_e")
EXPECTED = {
    "E00": ("runs/bundle_P00/ecore.pt", 44_596_946,
            "08ee440630b796dc5c8b81f04bcbd461c3f9e5dae0d30b606dbcffef0c79af35"),
    "A0": ("runs/a0/a0_encoder_only.pt", 136_691_814,
           "70715532435ad6c254d69c21090d08a22f33f63b242320da034bdadcbbff1eee"),
    "S10B": ("deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt", 42_682_134,
             "ac0bf25007d28b2234aa6afcfeab3dd35242f5aef69f9ed49194a9a2ba83a58d"),
    "K8": ("runs/bundle_P00/k8_bank.pt", 5_552_862,
           "481851e86278161bc7b77de2c514646e0d9f0ca0f5184412072783de710ff43a"),
    "A3": ("runs/bundle_P00/a3_priors.pt", 3_208,
           "ae88d1423af9643dcaf779a46c848c2cecb6260f86021d776a79590667af0571"),
    "tiny_tensors": ("runs/v35_final/cache/v35_tiny_tensors.pt", 51_117,
                     "0562a9ec95d89d13b05157e7e9783eff65a6b97b9c79b77fd05f0341e58bf755"),
    "final_cnx": ("runs/v35_final/cache/final_cnx_assets.pt", 93_538_335,
                  "ce2c49dc4741a55c06b7efbf5ca6d1b4da21c27701f739f4af1452ae4618575a"),
    "v18_train": ("runs/v18/cache/ccf_pool_cache.pt", 1_426_688_822,
                  "1da54ebb4f084818487aebe894430808aba74766c7fb16943ed3aa0f1ad1fdd2"),
    "v18_test750": ("runs/v18/cache/test750_struct_cache.pt", 172_033_574,
                    "533cddc93fafcddb8783f962e9f702b3345316a5cc0c57b8e6e2a2d69e898dea"),
    "E_teacher": ("runs/v28_unified/pools/pool_V22_clean.pt", 491_649_830,
                  "d572da4987763ffba68b1afcc6fb373f67e4348829ac5131b559158a2213f591"),
    "P_pool_c": ("deliver/checkpoints/helios_training_inputs/pool_c_p11_min.pt", 39_957_731,
                 "0dc3186c1bbbd39c6f3201fd7a474a0731308dcd94d57b462ba72d62aa86f875"),
    "reference_features": ("eval_protocol/cache/references_v1_features.pt", 244_917,
                           "2cbbd306b4b59ba5922a85b6336a83ab1d82baaab6e5274d4007e2751394e5bc"),
}
P11 = (178_215_700, "5a175f4e281185fad53d48ea95d824ef2e3a2095a7493fa5472c517e3492e1e0")
CSD_PROTOTYPE = (24_761, "915cf398d57daf8f26d6f8b5bf050e620e51bafe829d6672a364d68569e80a93")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_pid(value: str) -> str:
    return Path(value.replace("\\", "/")).stem.split("__")[-1].casefold()


def copy_verified(source: Path, destination: Path, size: int, digest: str) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.stat().st_size != size or sha256_file(source) != digest:
        raise ValueError(f"fixed asset identity mismatch: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def extract_committed_source(repo: Path, destination: Path) -> str:
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                            cwd=repo, check=True, capture_output=True, text=True).stdout
    if status.strip():
        raise RuntimeError("commit tracked source changes before packaging; builder exports HEAD only")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True,
                            capture_output=True, text=True).stdout.strip()
    process = subprocess.Popen(["git", "archive", "--format=tar", "HEAD"], cwd=repo, stdout=subprocess.PIPE)
    assert process.stdout is not None
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
        for member in archive:
            rel = PurePosixPath(member.name)
            if rel.is_absolute() or ".." in rel.parts or rel.as_posix() == ".agent_goal.md":
                continue
            archive.extract(member, destination, filter="data")
    if process.wait() != 0:
        raise RuntimeError("git archive failed")
    return commit


def store_image(source: Path, payload: Path, content: dict[str, dict], stored_rel: str | None = None) -> tuple[str, str]:
    if not source.is_file():
        raise FileNotFoundError(source)
    digest = sha256_file(source)
    rel = stored_rel or f"assets/source_images/sha256/{digest}.jpg"
    target = payload / rel
    if digest not in content:
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)
        content[digest] = {"path": rel, "bytes": source.stat().st_size}
    elif content[digest]["bytes"] != source.stat().st_size:
        raise ValueError(f"SHA collision with differing sizes: {source}")
    return digest, rel


def image_closure(repo: Path, raw_root: Path, payload: Path) -> dict:
    import torch

    raw_manifest_path = raw_root.parent / "wikiart_new_512_manifest.json"
    raw_manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8-sig"))["files"]
    wiki_rows = [json.loads(line) for line in
                 (repo / "weights_local/wikiart_new_512/manifest.jsonl").read_text(encoding="utf-8-sig").splitlines()
                 if line]
    wiki_by_key = {}
    for row in wiki_rows:
        wiki_by_key.setdefault((STYLES.index(row["style"]), canonical_pid(row["filename"])), row)
    d5_by_key = {}
    for sid, style in enumerate(STYLES):
        for path in sorted((repo / "datasets/distinct5_512/train" / style).iterdir()):
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                d5_by_key.setdefault((sid, canonical_pid(path.name)), path)

    cache = torch.load(repo / "runs/v18/cache/ccf_pool_cache.pt", map_location="cpu", weights_only=False, mmap=True)
    content: dict[str, dict] = {}
    rows = []
    for split in ("train", "holdout"):
        ids, sids = cache[split]["ids"], cache[split]["sid"].tolist()
        for index, (cache_id, sid) in enumerate(zip(ids, sids)):
            key = (int(sid), canonical_pid(cache_id))
            if cache_id.startswith("d5__"):
                source = d5_by_key.get(key)
                origin = "curated_d5"
                source_rel = source.relative_to(repo).as_posix() if source else ""
                source_identity = cache_id.removeprefix("d5__")
            elif key in d5_by_key:
                source = d5_by_key[key]
                origin = "curated_d5_identity_alias"
                source_rel = source.relative_to(repo).as_posix()
                source_identity = cache_id
            else:
                row = wiki_by_key.get(key)
                if row is None:
                    source = d5_by_key.get(key)
                    origin = "curated_d5_alias"
                    source_rel = source.relative_to(repo).as_posix() if source else ""
                    source_identity = cache_id
                else:
                    sub = "train/train" if row.get("provenance") == "official_train" else "test/test"
                    numeric_rel = f"{sub}/{row['id']}.jpg"
                    metadata = raw_manifest[numeric_rel]
                    source = raw_root / numeric_rel
                    if source.stat().st_size != metadata["bytes"] or sha256_file(source) != metadata["sha256"]:
                        raise ValueError(f"raw WikiArt identity mismatch: {numeric_rel}")
                    origin = "wikiart_numeric_source"
                    source_rel = numeric_rel
                    source_identity = row["filename"]
            if source is None:
                raise FileNotFoundError(f"unmapped V18 cache row: {split}[{index}] {cache_id}")
            digest, stored = store_image(source, payload, content)
            rows.append({"split": split, "row": index, "style_id": int(sid), "cache_id": cache_id,
                         "origin": origin, "source_identity": source_identity, "source_rel": source_rel, "sha256": digest,
                         "stored_path": stored})
    if len(rows) != 4700 or sum(row["split"] == "train" for row in rows) != 4400:
        raise ValueError(f"V18 source closure must be 4,400+300 rows, got {len(rows)}")

    tasks = json.loads((repo / "eval_protocol/tasks_750.json").read_text(encoding="utf-8"))["sources"]
    test_rows = []
    for task in tasks:
        rel = Path(task["source_rel_path"])
        source = repo / rel
        if sha256_file(source) in content:
            raise ValueError(f"Test750 source content overlaps a fitted or holdout image: {rel}")
        digest, stored = store_image(source, payload, content, rel.as_posix())
        if digest != task["source_sha256"]:
            raise ValueError(f"Test750 source SHA mismatch: {rel}")
        test_rows.append({"source_path": rel.as_posix(), "sha256": digest, "stored_path": stored})
    if len({row["source_path"] for row in test_rows}) != 150:
        raise ValueError("Test750 source manifest must resolve to 150 unique files")

    refs = json.loads((repo / "eval_protocol/references_v1.json").read_text(encoding="utf-8"))["references"]
    ref_rows = []
    for style, images in refs.items():
        for row in images:
            source = repo / row["rel_path"]
            digest, stored = store_image(source, payload, content)
            ref_rows.append({"style": style, "style_id": row["style_id"], "stem": row["stem"],
                             "source_path": row["rel_path"], "current_sha256": digest,
                             "frozen_sha256": row["sha256"], "frozen_bytes_match": digest == row["sha256"],
                             "stored_path": stored})
    if len(ref_rows) != 150:
        raise ValueError("frozen reference map must have 150 rows")
    index = {"schema": "helios_package_source_images_v1", "deduplication": "sha256 content store",
             "training_rows": 4700, "training_unique_contents": len({r["sha256"] for r in rows}),
             "test750_sources": len(test_rows), "reference_images": len(ref_rows),
             "reference_frozen_sha_matches": sum(r["frozen_bytes_match"] for r in ref_rows),
             "reference_current_rgb_drift": sum(not r["frozen_bytes_match"] for r in ref_rows),
             "unique_image_files": len(content), "content_files": content,
             "training_mapping": rows, "test750_mapping": test_rows, "reference_mapping": ref_rows}
    target = payload / "assets/source_image_index.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return index


def write_package_manifest(package: Path) -> list[dict]:
    rows = []
    for path in sorted(p for p in package.rglob("*") if p.is_file()
                       and p.relative_to(package).as_posix() != "manifests/package_files.jsonl"):
        rel = path.relative_to(package).as_posix()
        role = "source_code" if rel.startswith("payload/") else "bootstrap_tool" if rel.endswith((".py", ".ps1")) else "package_metadata"
        if "source_images/sha256/" in rel:
            role = "training_or_evaluation_image"
        elif rel.startswith("payload/runs/") or rel.startswith("payload/deliver/") or rel.startswith("payload/models/"):
            role = "fixed_training_or_inference_asset"
        rows.append({"path": rel, "bytes": path.stat().st_size, "sha256": sha256_file(path), "role": role})
    manifest = package / "manifests/package_files.jsonl"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    return rows


def create_zip(package: Path, archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive_path.with_suffix(archive_path.suffix + ".partial")
    with zipfile.ZipFile(temporary, "w", allowZip64=True) as output:
        for path in sorted(p for p in package.rglob("*") if p.is_file()):
            rel = path.relative_to(package).as_posix()
            compression = zipfile.ZIP_STORED if path.suffix.lower() in {".pt", ".pth", ".bin", ".safetensors", ".jpg", ".jpeg", ".png"} else zipfile.ZIP_DEFLATED
            output.write(path, rel, compress_type=compression, compresslevel=1 if compression == zipfile.ZIP_DEFLATED else None)
    temporary.replace(archive_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--p11", type=Path, default=Path(os.environ.get("WEAVE_ASSET_ROOT", ".")) /
                        "models/adopted/P11/pcore_submitted_recipe_5a175f4e.pt")
    parser.add_argument("--csd-prototype", type=Path,
                        default=Path(os.environ.get("WEAVE_CSD_PROTOTYPE", Path.cwd().parent / "pseudo_gt_24h/csd_proto.pt")))
    parser.add_argument("--wikiart-raw-root", required=True, type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    repo, package = args.repo_root.resolve(), args.package_root.resolve()
    if package.exists() and any(package.iterdir()):
        raise FileExistsError(f"package staging must be empty: {package}")
    package.mkdir(parents=True, exist_ok=True)
    payload = package / "payload"
    commit = extract_committed_source(repo, payload)
    source_images = image_closure(repo, args.wikiart_raw_root.resolve(), payload)

    p11_size, p11_sha = P11
    copy_verified(args.p11.resolve(), payload / "models/adopted/P11/pcore_submitted_recipe_5a175f4e.pt",
                  p11_size, p11_sha)
    assets = {}
    for name, (relative, size, digest) in EXPECTED.items():
        source = repo / relative
        destination = payload / relative
        copy_verified(source, destination, size, digest)
        assets[name] = {"path": f"payload/{relative}", "bytes": size, "sha256": digest,
                        "source": relative}
    assets["P11"] = {"path": "payload/models/adopted/P11/pcore_submitted_recipe_5a175f4e.pt",
                     "bytes": p11_size, "sha256": p11_sha,
                     "source": "WEAVE_ASSET_ROOT/models/adopted/P11/pcore_submitted_recipe_5a175f4e.pt"}
    csd_size, csd_sha = CSD_PROTOTYPE
    copy_verified(args.csd_prototype.resolve(), payload / "pseudo_gt_24h/csd_proto.pt", csd_size, csd_sha)
    assets["CSD_prototype"] = {"path": "payload/pseudo_gt_24h/csd_proto.pt", "bytes": csd_size,
                               "sha256": csd_sha, "source": "verified WEAVE CSD style prototypes"}
    asset_doc = {"schema": "helios_final_package_assets_v1", "source_commit": commit,
                 "models": assets, "public_dependencies": {
                     "ConvNeXt-Tiny": {"sha256": "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d", "download": "python DOWNLOAD_EXTERNAL_ASSETS.py --profile runtime"},
                     "VGG16": {"sha256": "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0", "download": "python DOWNLOAD_EXTERNAL_ASSETS.py --profile runtime"},
                     "DINOv2-small/CLIP/CSD": {"pinned_revisions": {k: v[1] for k, v in HF_MODELS.items()}, "download": "python DOWNLOAD_EXTERNAL_ASSETS.py --profile full-evaluation"}},
                 "source_images": {key: source_images[key] for key in ("training_rows", "training_unique_contents", "test750_sources", "reference_images", "reference_frozen_sha_matches", "reference_current_rgb_drift", "unique_image_files")}}
    (package / "manifests/ASSETS.json").parent.mkdir(parents=True, exist_ok=True)
    (package / "manifests/ASSETS.json").write_text(json.dumps(asset_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    guide = payload / "docs/training/STANDALONE_BACKUP.md"
    if not guide.is_file():
        raise FileNotFoundError(guide)
    shutil.copy2(guide, package / "README_STANDALONE.md")
    shutil.copy2(payload / "src/infra/standalone/download.py", package / "DOWNLOAD_EXTERNAL_ASSETS.py")
    # Package-level verifier is added by the source module in the same directory.
    verifier = payload / "src/infra/standalone/verify.py"
    shutil.copy2(verifier, package / "verify_package.py")
    rows = write_package_manifest(package)
    create_zip(package, args.archive.resolve())
    sidecar = args.archive.resolve().with_suffix(args.archive.suffix + ".sha256")
    sidecar.write_text(f"{sha256_file(args.archive.resolve())}  {args.archive.name}\n", encoding="ascii")
    print(json.dumps({"status": "PACKAGE_BUILT", "source_commit": commit,
                      "package_root": str(package), "archive": str(args.archive.resolve()),
                      "archive_bytes": args.archive.resolve().stat().st_size,
                      "archive_sha256": sha256_file(args.archive.resolve()), "manifest_files": len(rows),
                      "manifest_bytes": sum(row["bytes"] for row in rows),
                      "source_images": asset_doc["source_images"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
