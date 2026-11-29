"""CPU checks for exact N1 file recovery, independent of model quality."""
import hashlib
import io
import tarfile

import pytest

from exp.paper_evidence import n1_recovery as recovery


def _bundle(tmp_path, records):
    package = tmp_path / "package.tgz"
    with tarfile.open(package, "w:gz") as archive:
        for name, data in records.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    rows = [{"relative_path": name, "method": "fixture", "task_id": "f1_0068",
             "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
            for name, data in records.items()]
    recovery.write(tmp_path / "external_rgb_transfer.json", {
        "bundle": {"name": package.name, "sha256": recovery.sha(package)},
        "files": rows, "missing_originals": [], "missing_counts": {}})


def test_external_bundle_preserves_exact_bytes_and_detects_existing(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    monkeypatch.setattr(recovery, "ROOT", root)
    relative, pixels = "docs/baseline/images/exact.png", b"same original file bytes"
    _bundle(tmp_path, {relative: pixels})
    result = recovery.apply_external(tmp_path)
    assert result["n_verified"] == 1
    assert (root / relative).read_bytes() == pixels
    again = recovery.apply_external(tmp_path)
    assert again["files"][0]["action"] == "existing_exact"


def test_external_bundle_rejects_parent_path_before_writing(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    monkeypatch.setattr(recovery, "ROOT", root)
    _bundle(tmp_path, {"../outside.png": b"invalid"})
    with pytest.raises(ValueError, match="unsafe"):
        recovery.apply_external(tmp_path)
    assert not (tmp_path / "outside.png").exists()
