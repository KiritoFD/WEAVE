"""Inventory maintained code/document structure without traversing model or data assets."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[2]
SCOPES = ("src", "exp", "tests", "docs", "scripts")
TEXT_SUFFIXES = {".py", ".md", ".rst", ".ps1", ".sh", ".bat", ".cmd",
                 ".json", ".toml", ".ini", ".yaml", ".yml", ".tex", ".bib"}
EXCLUDED_NAMES = {".git", "__pycache__", "node_modules", ".venv", "venv",
                  "datasets", "data", "runs", "archives", "archive", "weights",
                  "weights_local", "checkpoints", "images", "figures", "cache",
                  ".pytest_cache", ".ruff_cache"}
PINNED = ("tools/vae_suite/decoder_prune.py", "tools/v6/", "tools/v6_next/",
          "tools/v7/", "tools/v7r/", "tools/v5/route_c.py", "tools/pseudo_gt/",
          "tools/12h/csd_model.py", "tools/evaluation_v2/features.py", "tools/eval_fast.py")
LINK = re.compile(r"(?<!!)\[[^]\n]+\]\(([^)]+)\)")
FENCE = re.compile(r"```.*?```", re.DOTALL)


def _git(root: Path, *args: str, data: bytes | None = None, allowed=(0,)) -> bytes:
    result = subprocess.run(["git", *args], cwd=root, input=data, capture_output=True)
    if result.returncode not in allowed:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace").strip())
    return result.stdout


def _paths(data: bytes) -> set[str]:
    return {item.decode("utf-8", errors="surrogateescape") for item in data.split(b"\0") if item}


def _is_link(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def discover(root: Path) -> tuple[set[str], list[str]]:
    """Walk only maintained directories; junctions and asset directories are pruned."""
    found, skipped = set(), []
    for name in SCOPES:
        base = root / name
        if not base.is_dir() or _is_link(base):
            continue
        for current, directories, filenames in os.walk(base, followlinks=False):
            parent = Path(current)
            retained = []
            for directory in sorted(directories):
                path = parent / directory
                if directory in EXCLUDED_NAMES or _is_link(path):
                    skipped.append(path.relative_to(root).as_posix())
                else:
                    retained.append(directory)
            directories[:] = retained
            for filename in filenames:
                path = parent / filename
                if not _is_link(path):
                    found.add(path.relative_to(root).as_posix())
    return found, sorted(skipped)


def _missing_links(root: Path, relative: str, text: str) -> list[dict]:
    missing = []
    for raw in LINK.findall(FENCE.sub("", text)):
        target = raw.strip()
        if target.startswith("<") and target.endswith(">"):
            target = target[1:-1]
        else:
            target = target.split(" ", 1)[0]
        if not target or target.startswith("#") or urlsplit(target).scheme:
            continue
        target = unquote(target.split("#", 1)[0])
        if target and not (root / relative).parent.joinpath(target).exists():
            missing.append({"source": relative, "target": target})
    return missing


def inventory(root: Path = ROOT, *, line_limit: int = 1500, directory_limit: int = 5) -> dict:
    root = root.resolve()
    tracked = _paths(_git(root, "ls-files", "--cached", "-z"))
    dirty = _paths(_git(root, "diff", "--name-only", "-z")) | _paths(
        _git(root, "diff", "--cached", "--name-only", "-z"))
    discovered, skipped = discover(root)
    untracked = discovered - tracked
    source_files = {path for path in discovered if Path(path).suffix.lower() in TEXT_SUFFIXES}
    root_docs = {path for path in tracked if "/" not in path and Path(path).suffix.lower() in TEXT_SUFFIXES}
    source_files.update(path for path in root_docs if (root / path).is_file() and not _is_link(root / path))
    candidates = sorted(source_files & untracked)
    ignored = _paths(_git(root, "check-ignore", "--stdin", "-z",
                         data=b"\0".join(path.encode("utf-8") for path in candidates),
                         allowed=(0, 1))) if candidates else set()
    frozen_path = root / "exp/r4_recipe_tuning/sync_manifest.json"
    frozen = set(json.loads(frozen_path.read_text(encoding="utf-8-sig"))) if frozen_path.is_file() else set()
    directories, readmes, duplicate_hashes = defaultdict(list), [], defaultdict(list)
    large, oversized, missing, unreadable, python_modules = [], [], [], [], []
    for relative in sorted(source_files):
        path = root / relative
        directories[path.parent.relative_to(root).as_posix()].append(relative)
        if path.stat().st_size > 2 * 1024 * 1024:
            large.append(relative)
            continue
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeError:
            unreadable.append(relative)
            continue
        lines = len(text.splitlines())
        if path.suffix.lower() == ".py":
            python_modules.append({"path": relative, "lines": lines, "dirty": relative in dirty,
                                   "frozen_in_running_manifest": relative in frozen})
        if lines > line_limit:
            oversized.append({"path": relative, "lines": lines, "dirty": relative in dirty,
                              "kind": "evidence_or_config" if path.suffix.lower() in {".json", ".yaml", ".yml"} else "code_or_document",
                              "frozen_in_running_manifest": relative in frozen})
        if path.suffix.lower() in {".md", ".py"} and len(text.strip()) >= 120:
            duplicate_hashes[hashlib.sha256(text.encode("utf-8")).hexdigest()].append(relative)
        if path.name.lower() == "readme.md":
            readmes.append(relative)
            missing.extend(_missing_links(root, relative, text))
    crowded = [{"directory": directory, "files": len(paths),
                "python_files": sum(path.endswith(".py") for path in paths),
                "dirty_files": sum(path in dirty for path in paths),
                "frozen_files": sum(path in frozen for path in paths)}
               for directory, paths in directories.items() if len(paths) > directory_limit]
    scratch = sorted(path for path in discovered if Path(path).suffix.lower() in
                     {".tmp", ".bak", ".orig", ".rej", ".swp"} or Path(path).name.endswith("~"))
    return {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "head": _git(root, "rev-parse", "HEAD").decode().strip(),
        "scope": list(SCOPES), "line_limit": line_limit, "directory_limit": directory_limit,
        "policy": "Source/config text and README navigation only; no asset traversal or deletion.",
        "counts": {"tracked_repository_paths": len(tracked), "discovered_files": len(discovered),
                   "source_config_document_files": len(source_files), "source_directories": len(directories),
                   "untracked_source_files": len(source_files & untracked),
                   "ignored_untracked_source_files": len(ignored), "readme_files_checked": len(readmes),
                   "readme_missing_relative_links": len(missing), "oversized_text_files": len(oversized),
                   "oversized_code_or_documents": sum(item["kind"] == "code_or_document" for item in oversized),
                   "python_source_files": len(python_modules),
                   "crowded_directories": len(crowded), "scratch_files": len(scratch)},
        "oversized_files": sorted(oversized, key=lambda row: (-row["lines"], row["path"])),
        "largest_python_modules": sorted(python_modules, key=lambda row: (-row["lines"], row["path"]))[:20],
        "crowded_directories": sorted(crowded, key=lambda row: (-row["files"], row["directory"])),
        "ignored_untracked_sources": sorted(ignored),
        "missing_readme_links": sorted(missing, key=lambda row: (row["source"], row["target"])),
        "duplicate_text_groups": sorted([paths for paths in duplicate_hashes.values() if len(paths) > 1]),
        "scratch_files": scratch, "excluded_directories": skipped,
        "pinned_tracked_paths": sorted(path for path in tracked if path.startswith(PINNED)),
        "ignored_frozen_dependencies": sorted(ignored & frozen),
        "text_files_over_2mib_not_read": large, "non_utf8_files_not_read": unreadable,
        "limitations": ["Crowding is a triage signal, not permission to split historical code.",
                        "Missing links include external-machine assets absent locally.",
                        "No filesystem usage, model identity or remote execution audit is performed."],
    }


def markdown(report: dict) -> str:
    lines = ["# Repository structure inventory", "",
             f"Observed UTC: {report['observed_at_utc']} · HEAD `{report['head']}`", "",
             report["policy"], "", "| Count | Value |", "|---|---:|"]
    lines.extend(f"| {key} | {value} |" for key, value in report["counts"].items())
    lines += ["", "## Files above configured limit", "",
              "Evidence JSON length is not a code-refactoring target.", "",
              "| Path | Kind | Lines | Dirty | Frozen manifest |", "|---|---|---:|---|---|"]
    lines.extend(f"| `{row['path']}` | {row['kind']} | {row['lines']} | {row['dirty']} | {row['frozen_in_running_manifest']} |"
                 for row in report["oversized_files"][:15])
    lines += ["", "## Largest Python modules (triage only)", "",
              "| Path | Lines | Dirty | Frozen manifest |", "|---|---:|---|---|"]
    lines.extend(f"| `{row['path']}` | {row['lines']} | {row['dirty']} | {row['frozen_in_running_manifest']} |"
                 for row in report["largest_python_modules"][:10])
    lines += ["", "## Crowded directories", "",
              "| Directory | Text files | Python | Dirty | Frozen |", "|---|---:|---:|---:|---:|"]
    lines.extend(f"| `{row['directory']}` | {row['files']} | {row['python_files']} | {row['dirty_files']} | {row['frozen_files']} |"
                 for row in report["crowded_directories"][:15])
    for title, key in (("Ignored untracked sources", "ignored_untracked_sources"),
                       ("Scratch files", "scratch_files")):
        lines += ["", f"## {title}", ""]
        lines.extend(f"- `{item}`" for item in report[key][:20])
    lines += ["", "## Missing README links (first 20)", ""]
    lines.extend(f"- `{row['source']}` → `{row['target']}`" for row in report["missing_readme_links"][:20])
    lines += ["", "## Limits", ""] + [f"- {item}" for item in report["limitations"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    parser.add_argument("--line-limit", type=int, default=1500)
    parser.add_argument("--directory-limit", type=int, default=5)
    parser.add_argument("--output", type=Path, help="Write to a new path; stdout is the default.")
    args = parser.parse_args()
    if args.line_limit < 1 or args.directory_limit < 1:
        parser.error("limits must be positive")
    result = inventory(args.root, line_limit=args.line_limit, directory_limit=args.directory_limit)
    text = markdown(result) if args.format == "markdown" else json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
