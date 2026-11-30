"""Freeze committed inference sources and assemble a checksum-verified deploy bundle.

All source inputs come from Git objects at one immutable revision. The mutable
working tree is never copied into the frozen runtime or release package.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FROZEN = Path("runs/deploy_3060/frozen")
DEFAULT_BUNDLE = Path("runs/deploy_bundle_v35")
DEFAULT_PACKAGE = Path("runs/deploy_3060/package")
DEFAULT_ROOTS = (
    "exp.deploy_v35.pipeline",
    "exp.deploy_v35.eval_gate",
    "exp.deploy_v35.parity",
    "src.eval.measure",
    "src.eval.runner",
    "src.utils.raw_io",
)
PACKAGE_SOURCES = (
    "deploy/__init__.py",
    "deploy/runtime.py",
    "deploy/infer.py",
    "deploy/optimize.py",
    "deploy/package.py",
    "deploy/run_3060.sh",
    "deploy/README.md",
    "deploy/configs/baseline.json",
    "deploy/configs/nchw.json",
    "deploy/configs/compile_s10.json",
    "deploy/configs/compile_ps.json",
    "deploy/configs/compile_all.json",
    "deploy/configs/graphs.json",
)
ACCEPTANCE_SCHEMA = "cleave_deploy_3060_acceptance_v1"


def _git(revision: str, *args: str) -> bytes:
    proc = subprocess.run(
        ["git", "-C", str(ROOT), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return proc.stdout


def _revision(revision: str) -> str:
    return _git(revision, "rev-parse", "--verify", f"{revision}^{{commit}}").decode().strip()


def _tracked_python(rev: str) -> set[str]:
    raw = _git(rev, "ls-tree", "-r", "--name-only", rev)
    return {p for p in raw.decode().splitlines() if p.endswith(".py")}


def _module_path(module: str, tracked: set[str]) -> str | None:
    if not module:
        return None
    stem = module.replace(".", "/")
    if stem + ".py" in tracked:
        return stem + ".py"
    if stem + "/__init__.py" in tracked:
        return stem + "/__init__.py"
    # The repository's CSD compatibility adapter adds tools/12h to sys.path
    # and imports csd_model as a legacy top-level module.
    if "." not in module:
        for legacy_dir in ("tools/12h", "tools/legacy_root", "tools/legacy_utils"):
            candidate = f"{legacy_dir}/{module}.py"
            if candidate in tracked:
                return candidate
    return None


def _module_name(path: str) -> str:
    p = PurePosixPath(path)
    parts = list(p.parts)
    if p.name == "__init__.py":
        parts.pop()
    else:
        parts[-1] = p.stem
    return ".".join(parts)


def _resolve_from(current: str, node: ast.ImportFrom, *, is_package: bool) -> str:
    if node.level == 0:
        return node.module or ""
    package = current if is_package else current.rpartition(".")[0]
    # Relative imports are resolved from the containing package.
    prefix = package.split(".") if package else []
    trim = max(0, node.level - 1)
    if trim:
        prefix = prefix[:-trim]
    if node.module:
        prefix.extend(node.module.split("."))
    return ".".join(prefix)


def _imports(path: str, source: bytes, tracked: set[str]) -> set[str]:
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        raise ValueError(f"Cannot parse committed source {path}: {exc}") from exc
    current = _module_name(path)
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_from(current, node, is_package=PurePosixPath(path).name == "__init__.py")
            if base:
                found.add(base)
                # ``from package import module`` may trigger a submodule import.
                for alias in node.names:
                    if alias.name != "*":
                        found.add(f"{base}.{alias.name}")
    return found


def dependency_closure(rev: str, roots: tuple[str, ...]) -> set[str]:
    """Resolve static absolute/relative imports using only tracked Python blobs."""
    tracked = _tracked_python(rev)
    pending = list(roots)
    seen_modules: set[str] = set()
    files: set[str] = set()
    while pending:
        module = pending.pop()
        if module in seen_modules:
            continue
        seen_modules.add(module)
        path = _module_path(module, tracked)
        if path is None:
            continue  # stdlib, third-party, or optional unavailable import
        # Python executes every containing package initializer before a submodule.
        # Include them explicitly because they often re-export shared helpers.
        path_obj = PurePosixPath(path)
        for parent in path_obj.parents:
            init_path = (parent / "__init__.py").as_posix()
            if init_path in tracked:
                pending.append(_module_name(init_path))
        if path in files:
            continue
        files.add(path)
        # Python resolves each parent package before a module; preserve committed
        # __init__.py blobs so the snapshot cannot fall through to the live repo.
        parent = PurePosixPath(path).parent
        while str(parent) not in (".", ""):
            package_init = (parent / "__init__.py").as_posix()
            if package_init in tracked:
                pending.append(_module_name(package_init))
            parent = parent.parent
        source = _git(rev, "show", f"{rev}:{path}")
        current = _module_name(path)
        for imported in _imports(path, source, tracked):
            # Keep only imports resolving to committed project modules.
            if _module_path(imported, tracked) is not None:
                pending.append(imported)
    return files


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _blob(rev: str, path: str) -> bytes:
    try:
        return _git(rev, "show", f"{rev}:{path}")
    except subprocess.CalledProcessError as exc:
        raise FileNotFoundError(f"{path} is not present in committed revision {rev[:12]}") from exc


def _write_git_file(rev: str, relative: str, destination: Path) -> dict[str, Any]:
    data = _blob(rev, relative)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    return {"path": relative, "bytes": len(data), "sha256": _sha256(data)}


def _patch_frozen_runtime(data: bytes) -> tuple[bytes, dict[str, str]]:
    text = data.decode("utf-8")
    before = "REPO = Path(__file__).resolve().parents[2]"
    after = 'REPO = Path(os.environ.get("WEAVE_ROOT", Path(__file__).resolve().parents[2])).resolve()'
    if text.count(before) != 1:
        raise ValueError("Expected exactly one committed src/utils/runtime.py REPO assignment")
    patched = text.replace(before, after)
    return patched.encode("utf-8"), {"from": before, "to": after}


def _patch_measure_root(data: bytes) -> tuple[bytes, dict[str, str]]:
    text = data.decode("utf-8")
    before = "REPO = Path(__file__).resolve().parents[2]"
    after = 'REPO = Path(os.environ.get("WEAVE_ROOT", Path(__file__).resolve().parents[2])).resolve()'
    if text.count(before) != 1:
        raise ValueError("Expected exactly one src/eval/measure.py REPO assignment")
    if "import os\n" not in text:
        text = text.replace("import json\n", "import json\nimport os\n", 1)
    patched = text.replace(before, after)
    return patched.encode("utf-8"), {"from": before, "to": after,
                                    "added_import": "import os" not in data.decode("utf-8")}


def _patch_features_root(data: bytes) -> tuple[bytes, dict[str, str]]:
    text = data.decode("utf-8")
    before = "REPO = Path(__file__).resolve().parents[2]"
    after = 'REPO = Path(os.environ.get("WEAVE_ROOT", Path(__file__).resolve().parents[2])).resolve()'
    if text.count(before) != 1:
        raise ValueError("Expected exactly one src/utils/features.py REPO assignment")
    if "import os\n" not in text:
        text = text.replace("from pathlib import Path\n", "from pathlib import Path\nimport os\n", 1)
    patched = text.replace(before, after)
    return patched.encode("utf-8"), {"from": before, "to": after,
                                    "added_import": "import os" not in data.decode("utf-8")}


def _patch_subprocess_env(data: bytes) -> tuple[bytes, dict[str, str]]:
    text = data.decode("utf-8")
    before = "proc = subprocess.run(cmd, cwd=cwd or REPO, env=sanitize_cuda_env())"
    after = ('frozen = Path(__file__).resolve().parents[2]\n'
             '    env = sanitize_cuda_env({**os.environ, "PYTHONPATH": str(frozen) + os.pathsep + os.environ.get("PYTHONPATH", "")})\n'
             '    proc = subprocess.run(cmd, cwd=cwd or frozen, env=env)')
    if text.count(before) != 1:
        raise ValueError("Expected exactly one isolated Python launch environment")
    patched = text.replace(before, after)
    return patched.encode("utf-8"), {"from": before, "to": after}


def _verify_isolated_import(frozen: Path, roots: tuple[str, ...]) -> dict[str, Any]:
    """Import the frozen entry points with only the snapshot on sys.path."""
    check = r'''import importlib, json, os, sys
from pathlib import Path
frozen = Path(sys.argv[1]).resolve()
roots = json.loads(sys.argv[2])
repo = Path.cwd().resolve()
external = [p for p in sys.path if p and not Path(p).resolve().is_relative_to(repo)]
sys.path[:] = [str(frozen), str(frozen / "tools" / "12h"), str(frozen / "tools" / "legacy_root"), *external]
os.environ.setdefault("WEAVE_ROOT", str(Path.cwd()))
for name in roots:
    importlib.import_module(name)
bad = []
for name, mod in list(sys.modules.items()):
    if name.split(".", 1)[0] not in {"exp", "src", "tools", "paths"}:
        continue
    file = getattr(mod, "__file__", None)
    if file and not Path(file).resolve().is_relative_to(frozen):
        bad.append((name, str(Path(file).resolve())))
if bad:
    raise RuntimeError("Project modules escaped frozen source tree: " + repr(bad[:20]))
print(json.dumps({"status": "passed", "project_modules": sum(1 for n in sys.modules if n.split(".",1)[0] in {"exp","src","tools","paths"})}))
'''
    env = os.environ.copy()
    env["PYTHONPATH"] = ""
    env["WEAVE_ROOT"] = str(ROOT)
    try:
        proc = subprocess.run(
        [sys.executable, "-I", "-c", check, str(frozen), json.dumps(roots)],
        cwd=ROOT,
        env=env,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Frozen isolated import check failed:\n{exc.stderr}") from exc
    return json.loads(proc.stdout.strip().splitlines()[-1])


def freeze_sources(
    revision: str = "5512681e9f83ca243e3bd6f646197a7dee6bc706",
    out: Path | str = DEFAULT_FROZEN,
    roots: tuple[str, ...] = DEFAULT_ROOTS,
    *,
    overwrite: bool = False,
    verify_imports: bool = True,
) -> dict[str, Any]:
    rev = _revision(revision)
    files = dependency_closure(rev, roots)
    runtime_path = "src/utils/runtime.py"
    if runtime_path not in files:
        raise RuntimeError("Inference closure did not include src/utils/runtime.py")
    target = Path(out)
    if not target.is_absolute():
        target = ROOT / target
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite:
        existing_manifest = target / "freeze_manifest.json"
        if existing_manifest.is_file():
            existing = json.loads(existing_manifest.read_text(encoding="utf-8"))
            if existing.get("git_commit") == rev and tuple(existing.get("roots", ())) == roots:
                return existing
        raise FileExistsError(f"Frozen source target exists: {target}; pass --overwrite to replace")

    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        rows: list[dict[str, Any]] = []
        patch_record: dict[str, Any] = {}
        for relative in sorted(files):
            data = _blob(rev, relative)
            if relative == runtime_path:
                data, patch_record[runtime_path] = _patch_frozen_runtime(data)
            elif relative == "src/utils/runtime.py":
                data, patch_record[relative] = _patch_subprocess_env(data)
            elif relative == "src/eval/measure.py":
                data, patch_record[relative] = _patch_measure_root(data)
            elif relative == "src/utils/features.py":
                data, patch_record[relative] = _patch_features_root(data)
            dst = staging.joinpath(*PurePosixPath(relative).parts)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            rows.append({"path": relative, "bytes": len(data), "sha256": _sha256(data)})
        manifest = {
            "schema": "cleave_frozen_sources_v1",
            "git_commit": rev,
            "roots": list(roots),
            "resolution": "AST import closure from committed Git blobs; function-local imports included",
            "files": rows,
            "patched_files": {
                runtime_path: {
                    "reason": "resolve project assets from WEAVE_ROOT while code executes from immutable snapshot",
                    "change": patch_record.get(runtime_path),
                },
                "src/utils/runtime.py:run_isolated_python": {
                    "reason": "pass the frozen source snapshot to referee child processes",
                    "change": patch_record.get("src/utils/runtime.py"),
                },
                "src/eval/measure.py": {
                    "reason": "resolve test protocol, feature cache, and outputs from WEAVE_ROOT in referee child process",
                    "change": patch_record.get("src/eval/measure.py"),
                },
                "src/utils/features.py": {
                    "reason": "resolve frozen reference bank cache from WEAVE_ROOT in referee process",
                    "change": patch_record.get("src/utils/features.py"),
                }
            },
            "import_check": None,
        }
        (staging / "freeze_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        if verify_imports:
            manifest["import_check"] = _verify_isolated_import(staging, roots)
            (staging / "freeze_manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        if target.exists():
            shutil.rmtree(target)
        os.replace(staging, target)
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _verify_bundle(bundle: Path) -> dict[str, Any]:
    manifest_path = bundle / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing bundle manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified = []
    for name, meta in manifest.get("assets", {}).items():
        path = bundle / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing bundle asset: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.stat().st_size != int(meta["bytes"]) or digest != meta["sha256"]:
            raise ValueError(f"Bundle checksum mismatch: {name}")
        verified.append(name)
    if not verified:
        raise ValueError("Bundle manifest contains no assets")
    return {"manifest_sha256": _sha256(manifest_path.read_bytes()), "assets_verified": verified}


def _acceptance_status(
    report_path: Path | None,
    *,
    config_sha: str,
    frozen_sha: str,
    bundle_sha: str,
) -> tuple[str, dict[str, Any] | None]:
    if report_path is None:
        return "unvalidated", None
    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected = {
        "schema": ACCEPTANCE_SCHEMA,
        "status": "passed",
        "full_test750": True,
        "candidate_config_sha256": config_sha,
        "frozen_manifest_sha256": frozen_sha,
        "bundle_manifest_sha256": bundle_sha,
    }
    mismatches = {k: {"expected": v, "actual": report.get(k)} for k, v in expected.items() if report.get(k) != v}
    if mismatches:
        raise ValueError(f"Acceptance report does not match this package: {mismatches}")
    return "accepted", {"path": report_path.name, "sha256": _sha256(report_path.read_bytes()), "report": report}


def pack_release(
    *,
    revision: str = "HEAD",
    source_revision: str | None = None,
    frozen: Path | str = DEFAULT_FROZEN,
    bundle: Path | str = DEFAULT_BUNDLE,
    config: Path | str,
    acceptance: Path | str | None = None,
    out: Path | str = DEFAULT_PACKAGE,
    overwrite: bool = False,
) -> dict[str, Any]:
    rev = _revision(revision)
    source_rev = _revision(source_revision) if source_revision else None
    frozen_path = Path(frozen)
    bundle_path = Path(bundle)
    target = Path(out)
    frozen_path = frozen_path if frozen_path.is_absolute() else ROOT / frozen_path
    bundle_path = bundle_path if bundle_path.is_absolute() else ROOT / bundle_path
    target = target if target.is_absolute() else ROOT / target
    frozen_path, bundle_path, target = frozen_path.resolve(), bundle_path.resolve(), target.resolve()
    if not (frozen_path / "freeze_manifest.json").is_file():
        raise FileNotFoundError(f"Missing frozen source manifest: {frozen_path}")
    freeze_manifest = json.loads((frozen_path / "freeze_manifest.json").read_text(encoding="utf-8"))
    if freeze_manifest.get("git_commit") != (source_rev or rev):
        raise ValueError("Frozen source revision differs from the requested release source revision")
    bundle_report = _verify_bundle(bundle_path)
    config_path = Path(config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config_data = config_path.read_bytes()
    json.loads(config_data)
    config_sha = _sha256(config_data)
    frozen_manifest_sha = _sha256((frozen_path / "freeze_manifest.json").read_bytes())
    acceptance_path = Path(acceptance) if acceptance else None
    if acceptance_path is not None and not acceptance_path.is_absolute():
        acceptance_path = ROOT / acceptance_path
    state, acceptance_meta = _acceptance_status(
        acceptance_path,
        config_sha=config_sha,
        frozen_sha=frozen_manifest_sha,
        bundle_sha=bundle_report["manifest_sha256"],
    )
    if target.exists() and not overwrite:
        raise FileExistsError(f"Package target exists: {target}; pass --overwrite to replace")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        shutil.copytree(frozen_path, staging / "frozen")
        shutil.copytree(bundle_path, staging / "bundle")
        (staging / "config.json").write_bytes(config_data)
        source_rows = []
        for relative in PACKAGE_SOURCES:
            data = _blob(rev, relative)
            source_rows.append(_write_git_file(rev, relative, staging / relative))
        (staging / "requirements-deploy.txt").write_text(
            "# Install a CUDA-enabled PyTorch wheel matching the target driver first.\n"
            "torch>=2.3\n"
            "torchvision>=0.18\n"
            "numpy>=1.24\n"
            "scipy>=1.10\n"
            "pillow>=10.0\n"
            "diffusers>=0.38,<0.39\n"
            "transformers>=4.57,<5\n"
            "accelerate>=1.10\n"
            "safetensors>=0.4\n"
            "scikit-learn>=1.4\n",
            encoding="utf-8",
        )
        release = {
            "schema": "cleave_deploy_package_v1",
            "git_commit": rev,
            "frozen_source_commit": freeze_manifest.get("git_commit"),
            "acceptance_status": state,
            "candidate_config_sha256": config_sha,
            "frozen_manifest_sha256": frozen_manifest_sha,
            "bundle": bundle_report,
            "acceptance": acceptance_meta,
            "sources": source_rows,
            "checksum_scope": "SHA256SUMS covers every release file except SHA256SUMS itself",
        }
        (staging / "release_manifest.json").write_text(
            json.dumps(release, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        checksums: list[tuple[str, str]] = []
        for path in sorted(p for p in staging.rglob("*") if p.is_file()):
            rel = path.relative_to(staging).as_posix()
            if rel == "SHA256SUMS":
                continue
            checksums.append((_sha256(path.read_bytes()), rel))
        sums = "".join(f"{digest}  {path}\n" for digest, path in checksums)
        (staging / "SHA256SUMS").write_text(sums, encoding="utf-8")
        if target.exists():
            shutil.rmtree(target)
        os.replace(staging, target)
        return release
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true", help="Freeze committed source closure and verify isolated imports")
    mode.add_argument("--pack", action="store_true", help="Assemble a release directory from frozen sources and a verified bundle")
    parser.add_argument("--revision", default="HEAD", help="Git commit, tag, or ref (all copied files come from this revision)")
    parser.add_argument("--source-revision", default=None,
                        help="Independent immutable inference-source commit for --pack")
    parser.add_argument("--freeze-revision", default="5512681e9f83ca243e3bd6f646197a7dee6bc706",
                        help="Immutable committed inference tree used by --freeze")
    parser.add_argument("--root-module", action="append", dest="roots", help="Import root; repeat to add a root")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--config", type=Path, help="Committed or local JSON runtime configuration to package")
    parser.add_argument("--acceptance", type=Path, help="Optional full Test750 acceptance JSON; must match all package hashes")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        result = freeze_sources(
            args.freeze_revision,
            args.out or DEFAULT_FROZEN,
            tuple(args.roots) if args.roots else DEFAULT_ROOTS,
            overwrite=args.overwrite,
        )
    else:
        if args.config is None:
            parser.error("--pack requires --config JSON")
        result = pack_release(
            revision=args.revision,
            source_revision=args.source_revision,
            frozen=args.frozen,
            bundle=args.bundle,
            config=args.config,
            acceptance=args.acceptance,
            out=args.out or DEFAULT_PACKAGE,
            overwrite=args.overwrite,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
