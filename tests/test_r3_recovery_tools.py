"""Regression checks for original F1 schema and commit-scoped synchronization."""
import ast
import copy
import subprocess
from pathlib import Path

import pytest

from exp.paper_evidence import f1_reference_contract as exporter
from exp.paper_evidence import baseline_rescore
from exp.paper_evidence import sync_3060
from exp.paper_evidence import sync_baseline_images_3060 as transfer


def test_reference_exporter_accepts_original_tasks_without_cross_flag():
    records, tasks = [], []
    for source in range(150):
        artist = f"artist-{source % 38}"
        records.append(dict(path=f"/original/source_{source}.jpg", art_slug=artist,
                            artist=artist, style="Symbolism"))
        for target, style in enumerate(exporter.STYLES):
            tasks.append(dict(task_id=f"f1_{source * 5 + target:04d}", source_pos=source,
                              source_stem=f"art_ho_{source:03d}__{artist}__source_{source}",
                              source_artist=artist, source_style="Symbolism", source_style_id=5,
                              target_style_id=target, target_style=style))
    refs = {style: [dict(style=style, style_id=target) for _ in range(30)]
            for target, style in enumerate(exporter.STYLES)}
    blob = dict(selected_records=records, tasks=tasks)
    actual, indexed = exporter._validate_spec_tasks(blob, refs)
    assert actual == tasks and len(indexed) == 150
    corrupt = copy.deepcopy(blob)
    corrupt["tasks"][0]["is_cross"] = False
    with pytest.raises(ValueError, match="not cross-movement"):
        exporter._validate_spec_tasks(corrupt, refs)
    # WSL uses Python 3.10; newer local Python must not hide parser incompatibility.
    ast.parse(Path(exporter.__file__).read_text(), feature_version=(3, 10))


def test_sync_reads_revision_bytes_despite_dirty_worktree(tmp_path, monkeypatch):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path)

    git("init", "-q")
    rel = "exp/paper_evidence/fixture.py"
    file = tmp_path / rel
    file.parent.mkdir(parents=True)
    original = b"committed = True\n"
    file.write_bytes(original)
    git("add", rel)
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
        "commit", "-qm", "fixture")
    commit = git("rev-parse", "HEAD").decode().strip()
    file.write_bytes(b"uncommitted = True\n")
    monkeypatch.setattr(sync_3060, "ROOT", tmp_path)
    assert sync_3060._commit_files(commit) == [rel]
    assert sync_3060._committed_bytes(commit, rel) == original


def test_archived_baseline_filename_rules_match_all_saved_outputs():
    import json
    from pathlib import Path

    tasks = json.loads(baseline_rescore.TASKS_PATH.read_text(encoding="utf-8-sig"))["tasks"]
    counts = {"StyleShot": 745, "StyTr2": 750, "AesPA": 750}
    for method, expected in counts.items():
        directory, canonical, rows, missing = baseline_rescore.manifest(method)
        assert len(rows) == expected
        assert len(missing) == 750 - expected
        assert all((directory / baseline_rescore.image_path(directory, task).name).is_file()
                   for task in canonical if task["task_id"] not in set(missing))
        if method == "StyleShot":
            assert len({task["source_stem"] for task in tasks if task["task_id"] in set(missing)}) == 1


def test_upload_creates_missing_image_root_before_method_directory():
    class RemoteDirectories:
        paths = {"I:/Latent_Style/WEAVE/docs/performance"}

        def stat(self, path):
            if path not in self.paths:
                raise FileNotFoundError(path)

        def mkdir(self, path):
            assert path.rsplit("/", 1)[0] in self.paths
            self.paths.add(path)

    remote = RemoteDirectories()
    transfer._mkdirs(remote, transfer.REMOTE_ROOT)
    transfer._mkdirs(remote, transfer.REMOTE_ROOT + "/styleshot")
    assert transfer.REMOTE_ROOT + "/styleshot" in remote.paths
