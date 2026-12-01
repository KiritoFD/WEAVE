"""Write a SHA-256 manifest for R4.1 code files to verify after remote sync."""
from __future__ import annotations

import json
import ast
from pathlib import Path

from exp.r4_recipe_tuning.checkpoint import sha256_file
from src.utils.runtime import REPO


FILES = (
    "exp/r4_recipe_tuning/__init__.py",
    "exp/r4_recipe_tuning/config.py",
    "exp/r4_recipe_tuning/conditioning.py",
    "exp/r4_recipe_tuning/schedule.py",
    "exp/r4_recipe_tuning/objectives.py",
    "exp/r4_recipe_tuning/optim.py",
    "exp/r4_recipe_tuning/checkpoint.py",
    "exp/r4_recipe_tuning/runtime/__init__.py",
    "exp/r4_recipe_tuning/runtime/assets.py",
    "exp/r4_recipe_tuning/runtime/inference.py",
    "exp/r4_recipe_tuning/runtime/queue.py",
    "exp/r4_recipe_tuning/runtime/evaluation.py",
    "exp/r4_recipe_tuning/run_4090.sh",
    "exp/r4_recipe_tuning/sync_4090.ps1",
    "exp/r4_recipe_tuning/continuation/manifests/write_sync_manifest.py",
    "exp/r4_recipe_tuning/continuation/train.py",
    "exp/r4_recipe_tuning/continuation/runtime/readiness.py",
    "exp/r4_recipe_tuning/continuation/deploy/deployment.py",
    "exp/r4_recipe_tuning/continuation/tests/test_train.py",
    "src/train/train.py",
    "src/train/parser.py",
    "src/train/config.py",
    "src/train/queue/config.py",
    "src/train/args.py",
    "exp/v34_frontier/train_common.py",
    "exp/v34_frontier/__init__.py",
    "exp/v35_final/common.py",
    "exp/v35_final/__init__.py",
    "exp/v32_nodino/train_ecore_nodino.py",
    "exp/v29_biglittle/__init__.py",
    "exp/v28_unified/train_duel.py",
    # Referee is invoked as a module string in a process-isolated runner.
    "src/eval/measure.py",
    # Flat imports added through sys.path in the pinned legacy interfaces.
    "tools/12h/csd_model.py",
    "docs/system/optimization/training/r4_config.json",
    "docs/system/optimization/training/r4_original.json",
    "docs/system/optimization/training/R4_1_IMPLEMENTATION.md",
    "docs/system/README.md",
    "exp/r4_recipe_tuning/tests/test_core.py",
    "exp/r4_recipe_tuning/tests/test_queue.py",
    "exp/r4_recipe_tuning/tests/test_conditioning.py",
    "exp/r4_recipe_tuning/tests/test_pcore.py",
    "tests/test_r4_ecore.py",
)


def write_manifest(root: Path = REPO, *, extra_files: tuple[str, ...] = (),
                   output: Path | None = None) -> Path:
    # Include the full in-repository Python import closure of the launch/runtime
    # roots. The 4090 checkout is a frozen snapshot without git, so verifying
    # only the top-level trainer files can silently mix incompatible helpers.
    roots = {Path(item).as_posix() for item in (*FILES, *extra_files)}
    missing = [relative for relative in roots if not (root / relative).is_file()]
    if missing:
        raise FileNotFoundError(f"sync manifest sources missing: {missing}")

    def module_path(module: str) -> str | None:
        if not module:
            return None
        rel = Path(*module.split("."))
        file_path = root / rel.with_suffix(".py")
        package_path = root / rel / "__init__.py"
        if file_path.is_file():
            return file_path.relative_to(root).as_posix()
        if package_path.is_file():
            return package_path.relative_to(root).as_posix()
        # These directories deliberately retain flat imports for historical
        # checkpoint compatibility. Prefer direct package resolution above.
        for search_dir in ("tools/legacy_root", "tools/12h", "tools/trt"):
            candidate = root / search_dir / rel.with_suffix(".py")
            if candidate.is_file():
                return candidate.relative_to(root).as_posix()
        return None

    pending = list(roots)
    while pending:
        relative = pending.pop()
        if not relative.endswith(".py"):
            continue
        source_path = root / relative
        try:
            tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=relative)
        except (SyntaxError, UnicodeDecodeError) as exc:
            raise RuntimeError(f"cannot audit Python source dependency {relative}: {exc}") from exc
        package = relative.removesuffix("/__init__.py").replace("/", ".")
        if relative.endswith("/__init__.py"):
            current_package = package
        else:
            current_package = package.rpartition(".")[0]
        imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    prefix = current_package.split(".")
                    prefix = prefix[: len(prefix) - node.level + 1]
                    base = ".".join([*prefix, base]).strip(".")
                    if not base:
                        raise RuntimeError(f"cannot resolve relative import in {relative}: {node}")
                    # `from . import sibling` has no node.module. Resolve each
                    # sibling package/module explicitly; otherwise a frozen
                    # source snapshot may omit the code that Python imports.
                    if node.module is None:
                        for alias in node.names:
                            if alias.name != "*":
                                imports.add(".".join(filter(None, (base, alias.name))))
                if base:
                    imports.add(base)
                for alias in node.names:
                    if alias.name != "*":
                        imports.add(".".join(filter(None, (base, alias.name))))
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and isinstance(node.func.value, ast.Name) and node.func.value.id == "importlib"
                  and node.func.attr == "import_module" and node.args
                  and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                imports.add(node.args[0].value)
        for module in imports:
            dependency = module_path(module)
            if dependency and dependency not in roots:
                roots.add(dependency)
                pending.append(dependency)
            # Importing a.b.c also executes a/__init__.py and b/__init__.py.
            for count in range(1, len(module.split("."))):
                package_init = Path(*module.split(".")[:count]) / "__init__.py"
                if (root / package_init).is_file() and package_init.as_posix() not in roots:
                    roots.add(package_init.as_posix())
                    pending.append(package_init.as_posix())

    missing = [relative for relative in roots if not (root / relative).is_file()]
    if missing:
        raise FileNotFoundError(f"sync manifest sources missing: {missing}")
    rows = {relative: sha256_file(root / relative) for relative in FILES}
    rows.update({relative: sha256_file(root / relative) for relative in sorted(roots - set(FILES))})
    out = output or root / "exp/r4_recipe_tuning/continuation/manifests/source_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    print(write_manifest())
