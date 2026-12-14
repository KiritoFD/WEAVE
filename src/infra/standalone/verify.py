"""Verify every file and identity in an unpacked HELIOS standalone package."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

EXPECTED_MODELS = {
    "E00": "08ee440630b796dc5c8b81f04bcbd461c3f9e5dae0d30b606dbcffef0c79af35",
    "P11": "5a175f4e281185fad53d48ea95d824ef2e3a2095a7493fa5472c517e3492e1e0",
    "A0": "70715532435ad6c254d69c21090d08a22f33f63b242320da034bdadcbbff1eee",
    "S10B": "ac0bf25007d28b2234aa6afcfeab3dd35242f5aef69f9ed49194a9a2ba83a58d",
    "K8": "481851e86278161bc7b77de2c514646e0d9f0ca0f5184412072783de710ff43a",
    "A3": "ae88d1423af9643dcaf779a46c848c2cecb6260f86021d776a79590667af0571",
    "tiny_tensors": "0562a9ec95d89d13b05157e7e9783eff65a6b97b9c79b77fd05f0341e58bf755",
    "final_cnx": "ce2c49dc4741a55c06b7efbf5ca6d1b4da21c27701f739f4af1452ae4618575a",
    "v18_train": "1da54ebb4f084818487aebe894430808aba74766c7fb16943ed3aa0f1ad1fdd2",
    "v18_test750": "533cddc93fafcddb8783f962e9f702b3345316a5cc0c57b8e6e2a2d69e898dea",
    "E_teacher": "d572da4987763ffba68b1afcc6fb373f67e4348829ac5131b559158a2213f591",
    "P_pool_c": "0dc3186c1bbbd39c6f3201fd7a474a0731308dcd94d57b462ba72d62aa86f875",
    "reference_features": "2cbbd306b4b59ba5922a85b6336a83ab1d82baaab6e5274d4007e2751394e5bc",
    "CSD_prototype": "915cf398d57daf8f26d6f8b5bf050e620e51bafe829d6672a364d68569e80a93",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_package(root: Path) -> dict:
    root = root.resolve()
    manifest = root / "manifests/package_files.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8-sig").splitlines() if line]
    expected = {row["path"]: row for row in rows}
    if len(expected) != len(rows) or "manifests/package_files.jsonl" in expected:
        raise ValueError("package manifest contains duplicates or itself")
    actual = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()
              and path.relative_to(root).parts[0] != "external_assets"
              and "__pycache__" not in path.parts and path.suffix != ".pyc"
              and path.relative_to(root).as_posix() != "manifests/package_files.jsonl"}
    if actual != set(expected):
        raise ValueError(f"package file set mismatch: missing={len(set(expected)-actual)} extra={len(actual-set(expected))}")
    for rel, row in expected.items():
        path = root / rel
        if path.stat().st_size != row["bytes"] or sha256_file(path) != row["sha256"]:
            raise ValueError(f"package file integrity mismatch: {rel}")

    asset_doc = json.loads((root / "manifests/ASSETS.json").read_text(encoding="utf-8"))
    if asset_doc["schema"] != "helios_final_package_assets_v1":
        raise ValueError("unsupported package asset schema")
    for name, digest in EXPECTED_MODELS.items():
        row = asset_doc["models"][name]
        path = root / row["path"]
        if not path.is_file() or path.stat().st_size != row["bytes"] or sha256_file(path) != digest:
            raise ValueError(f"adopted/fixed asset identity mismatch: {name}")
    source_index_path = root / "payload/assets/source_image_index.json"
    source_index = json.loads(source_index_path.read_text(encoding="utf-8"))
    if (source_index["training_rows"] != 4700 or source_index["test750_sources"] != 150
            or source_index["reference_images"] != 150 or source_index["reference_frozen_sha_matches"] != 29
            or source_index["reference_current_rgb_drift"] != 121
            or source_index["training_unique_contents"] != 4696):
        raise ValueError("packaged source/evaluation identity counts differ from the verified closure")
    training_rows = source_index["training_mapping"]
    row_keys = [(row["split"], row["row"]) for row in training_rows]
    if len(row_keys) != 4700 or len(set(row_keys)) != 4700:
        raise ValueError("training source row identities are incomplete or duplicated")
    for split, count in (("train", 4400), ("holdout", 300)):
        selected = [row for row in training_rows if row["split"] == split]
        if len(selected) != count or [row["row"] for row in selected] != list(range(count)):
            raise ValueError(f"{split} source identity order/count mismatch")
        if any(sum(row["style_id"] == style for row in selected) != (880 if split == "train" else 60)
               for style in range(5)):
            raise ValueError(f"{split} source style counts differ from the adopted 5-style split")
    content = source_index["content_files"]
    if len(content) != source_index["unique_image_files"]:
        raise ValueError("deduplicated image count mismatch")
    for digest, row in content.items():
        path = root / "payload" / row["path"]
        if ("source_images/sha256/" in row["path"] and path.name != f"{digest}.jpg") or path.stat().st_size != row["bytes"] or sha256_file(path) != digest:
            raise ValueError(f"source image content mismatch: {digest}")
    if len({row["stored_path"] for row in training_rows}) != source_index["training_unique_contents"]:
        raise ValueError("training image duplicates were not content-deduplicated")

    for filename, core in (("e_core_scratch.json", "E"), ("p_core_scratch.json", "P")):
        request = json.loads((root / f"payload/configs/helios/{filename}").read_text(encoding="utf-8"))
        if request["scratch"] is not True or request["cores"] != [core]:
            raise ValueError(f"invalid scratch request contract: {filename}")
        if "shared_init_dir" in request or "init_from_weights" in request.get(core.lower(), {}):
            raise ValueError(f"scratch request depends on an existing initializer: {filename}")
    if (root / "payload/datasets/wikiart_new_512").exists():
        raise ValueError("full 10,545-image WikiArt tree must not be packaged")
    if not (root / "payload/icme2027/submission/methods/final_configuration.json").is_file():
        raise FileNotFoundError("frozen submission candidate is absent")
    return {"status": "PACKAGE_OK", "source_commit": asset_doc["source_commit"],
            "files": len(rows), "manifest_bytes": sum(row["bytes"] for row in rows),
            "unique_source_images": len(content), "train_cache_rows": 4700,
            "test750_sources": 150, "reference_images": 150,
            "reference_sha_matches": 29, "reference_rgb_drift": 121}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package_root", nargs="?", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(json.dumps(verify_package(args.package_root), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
