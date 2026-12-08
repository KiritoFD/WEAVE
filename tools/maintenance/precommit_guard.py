"""Fast staged-source checks for the model and training refactor."""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIMIT = 1500
REFACTOR_AREAS = ("src/model/", "src/train/", "train.py", "exp/r4_recipe_tuning/")
DOCS_REQUIRED = (
    "docs/archive/historical/operations/1130/README.md",
    "docs/archive/historical/operations/1130/ARCHITECTURE.md",
    "docs/archive/historical/operations/1130/MIGRATION.md",
)
DIRECTORIES = (
    "src/model",
    "src/model/legacy",
    "src/train",
    "src/train/queue",
    "src/train/core",
    "src/train/core/support",
    "src/train/core/inference",
    "src/train/core/evaluation",
    "src/train/core/training",
    "exp/r4_recipe_tuning",
    "exp/r4_recipe_tuning/continuation",
    "exp/r4_recipe_tuning/continuation/deploy",
    "exp/r4_recipe_tuning/continuation/manifests",
    "exp/r4_recipe_tuning/continuation/runtime",
    "exp/r4_recipe_tuning/continuation/tests",
    "exp/r4_recipe_tuning/tests",
)


def check() -> list[str]:
    result = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    staged = [item.decode("utf-8") for item in result.stdout.split(b"\0") if item]
    errors: list[str] = []
    if any(path.startswith(REFACTOR_AREAS) for path in staged):
        missing_docs = [
            path for path in DOCS_REQUIRED
            if path not in staged and subprocess.run(
                ["git", "cat-file", "-e", f"HEAD:{path}"], cwd=ROOT, capture_output=True
            ).returncode != 0
        ]
        if missing_docs:
            errors.append(f"missing refactor documentation: {missing_docs}")

    for name in staged:
        if not name.endswith(".py"):
            continue
        content = subprocess.run(
            ["git", "show", f":{name}"], cwd=ROOT, check=True, capture_output=True
        ).stdout
        if len(content.splitlines()) > LIMIT:
            errors.append(f"{name} exceeds {LIMIT} lines")
        try:
            ast.parse(content, filename=name)
        except SyntaxError as exc:
            errors.append(f"{name}:{exc.lineno}: {exc.msg}")

    if any(path.startswith(REFACTOR_AREAS) for path in staged):
        for relative in DIRECTORIES:
            directory = ROOT / relative
            if directory.is_dir():
                count = sum(child.is_file() for child in directory.iterdir())
                if count > 10:
                    errors.append(f"{relative} contains {count} direct files (limit 10)")
    return errors


def main() -> int:
    errors = check()
    if errors:
        print("Pre-commit refactor guard failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    print("Pre-commit refactor guard passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
