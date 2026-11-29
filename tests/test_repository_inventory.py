"""Repository exploration must stay bounded and reveal ignored active source."""
import importlib.util
import json
from pathlib import Path
import subprocess


SOURCE = Path(__file__).resolve().parents[1] / "scripts/maintenance/inventory.py"
spec = importlib.util.spec_from_file_location("repository_inventory", SOURCE)
inventory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory)


def test_inventory_excludes_assets_and_marks_ignored_sources(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "inventory@example.invalid"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Inventory Test"], cwd=tmp_path, check=True)
    for name, text in {".gitignore": "exp/hidden/\n", "src/main.py": "pass\n",
                       "src/README.md": "[missing](missing.md)\n",
                       "exp/hidden/not_backed_up.py": "x = 1\n",
                       "exp/hidden/runs/large_asset.py": "ignored\n",
                       "docs/archive/cold.md": "historical\n"}.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore", "src"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "fixture"], cwd=tmp_path, check=True)
    (tmp_path / "src/main.py").write_text("pass\npass\n", encoding="utf-8")
    report = inventory.inventory(tmp_path, line_limit=1, directory_limit=1)
    assert report["ignored_untracked_sources"] == ["exp/hidden/not_backed_up.py"]
    assert not any("large_asset" in value for value in report["ignored_untracked_sources"])
    assert report["oversized_files"][0]["path"] == "src/main.py"
    assert report["oversized_files"][0]["dirty"] is True
    assert report["missing_readme_links"] == [{"source": "src/README.md", "target": "missing.md"}]
    assert "docs/archive" in report["excluded_directories"]
    assert report["crowded_directories"][0]["directory"] == "src"
    assert not (tmp_path / "inventory.json").exists()
    json.dumps(report)
