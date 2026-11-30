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
DEFAULT_ENVIRONMENT = Path("runs/deploy_3060/environment.json")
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
    "deploy/verify.py",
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
PINNED_DEPENDENCIES = (
    "torch", "torchvision", "triton", "numpy", "scipy", "pillow", "tqdm", "requests",
    "transformers", "diffusers", "accelerate", "safetensors", "scikit-learn",
)
OPTIONAL_DEPENDENCIES = ("lpips",)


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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _config_table_from_runtime(source: bytes) -> dict[str, Any]:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "CONFIGS" for target in node.targets):
            value = ast.literal_eval(node.value)
            if not isinstance(value, dict):
                break
            return value
    raise ValueError("Could not read literal CONFIGS table from as-executed runtime")


def _normalize_candidate_config(value: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": value.get("name"),
        "compile_components": list(value.get("compile_components", [])),
        "cuda_graph_components": list(value.get("cuda_graph_components", [])),
        "channels_last_s10": bool(value.get("channels_last_s10", True)),
        "solver_startup": value.get("solver_startup", "midpoint"),
        "pcore_steps": int(value.get("pcore_steps", 6)),
        "pcore_cfg_branches": int(value.get("pcore_cfg_branches", 4)),
    }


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
            if (existing.get("git_commit") == rev
                    and tuple(existing.get("roots", ())) == roots
                    and not existing.get("patched_files", {}).get("src/utils/runtime.py:run_isolated_python")):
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
            for cache in staging.rglob("__pycache__"):
                shutil.rmtree(cache)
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
        digest = _sha256_file(path)
        if path.stat().st_size != int(meta["bytes"]) or digest != meta["sha256"]:
            raise ValueError(f"Bundle checksum mismatch: {name}")
        verified.append(name)
    if not verified:
        raise ValueError("Bundle manifest contains no assets")
    return {"manifest_sha256": _sha256(manifest_path.read_bytes()), "assets_verified": verified}


def _verify_frozen_tree(frozen: Path, manifest: dict[str, Any]) -> tuple[int, str]:
    """Verify every frozen source against its final manifest and hash the tree."""
    rows = manifest.get("files")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Frozen source manifest has no file inventory")
    seen: set[str] = set()
    canonical: list[str] = []
    for row in sorted(rows, key=lambda item: item.get("path", "")):
        rel = row.get("path")
        if not isinstance(rel, str) or rel in seen or PurePosixPath(rel).is_absolute() or ".." in PurePosixPath(rel).parts:
            raise ValueError(f"Invalid or duplicate frozen manifest path: {rel!r}")
        seen.add(rel)
        path = frozen.joinpath(*PurePosixPath(rel).parts)
        if not path.is_file():
            raise FileNotFoundError(f"Frozen source missing: {rel}")
        digest = _sha256_file(path)
        if path.stat().st_size != row.get("bytes") or digest != row.get("sha256"):
            raise ValueError(f"Frozen source checksum mismatch: {rel}")
        canonical.append(f"{rel}\0{path.stat().st_size}\0{digest}\n")
    actual_python = {
        path.relative_to(frozen).as_posix()
        for path in frozen.rglob("*.py")
        if "__pycache__" not in path.parts
    }
    if actual_python != seen:
        raise ValueError(
            "Frozen source tree has Python files outside its manifest: "
            f"unlisted={sorted(actual_python - seen)[:10]}, missing={sorted(seen - actual_python)[:10]}"
        )
    return len(rows), _sha256("".join(canonical).encode("utf-8"))


def _environment_packages(environment: dict[str, Any]) -> dict[str, str]:
    packages = environment.get("packages")
    if not isinstance(packages, dict):
        raise ValueError("Environment JSON must contain a top-level 'packages' object")
    normalized: dict[str, str] = {}
    for name, record in packages.items():
        version = record.get("version") if isinstance(record, dict) else record
        if isinstance(version, str) and version.strip():
            normalized[name.casefold().replace("_", "-")] = version.strip()
    return normalized


def _validate_environment(environment: dict[str, Any], *, accepted: bool) -> None:
    required_fields = ("python", "platform", "device", "driver", "cuda_runtime")
    missing = [name for name in required_fields if not isinstance(environment.get(name), str) or not environment[name].strip()]
    try:
        versions = _environment_packages(environment)
    except ValueError:
        if accepted:
            raise
        versions = {}
    missing_packages = [name for name in PINNED_DEPENDENCIES if name not in versions]
    if accepted and (missing or missing_packages):
        raise ValueError(f"Environment evidence incomplete: fields={missing}, package_versions={missing_packages}")


def _requirements_text(environment: dict[str, Any] | None, *, accepted: bool) -> str:
    if environment is None:
        if accepted:
            raise ValueError("Accepted package requires target environment package versions")
        return (
            "# Unvalidated package: install exactly the environment recorded for its target first.\n"
            "# An unpinned requirements file is deliberately not emitted.\n"
        )
    versions = _environment_packages(environment)
    missing = [name for name in PINNED_DEPENDENCIES if name not in versions]
    missing_optional = [name for name in OPTIONAL_DEPENDENCIES if name not in versions]
    if missing:
        if accepted:
            raise ValueError(f"Target environment is missing package versions: {missing}")
        missing_note = ", ".join(missing)
    else:
        missing_note = "none"
    if missing_optional:
        missing_note += "; optional not recorded: " + ", ".join(missing_optional)
    rows = [
        "# Exact measured versions from evidence/environment.json.",
        "# Install torch/torchvision from the matching PyTorch CUDA wheel index if needed.",
        f"# Missing optional package versions in captured environment: {missing_note}",
    ]
    for name in (*PINNED_DEPENDENCIES, *OPTIONAL_DEPENDENCIES):
        if name in versions:
            if name == "transformers" and ".dev" in versions[name]:
                source = environment.get("package_sources", {}).get("transformers", {})
                commit = source.get("commit") or source.get("commit_id") or source.get("vcs_info", {}).get("commit_id")
                url = source.get("url") or "https://github.com/huggingface/transformers.git"
                if not commit:
                    raise ValueError("Development transformers version requires its exact source commit in environment.package_sources")
                rows.append(f"transformers @ git+{url}@{commit}")
            else:
                rows.append(f"{name}=={versions[name]}")
    return "\n".join(rows) + "\n"


def _verify_generation_artifacts(
    report: dict[str, Any], *,
    config_sha: str,
    bundle_sha: str,
    run_root: Path = ROOT / "runs/deploy_3060",
) -> dict[str, dict[str, Any]]:
    """Bind each fresh arm receipt to its on-disk raw/eval metadata and task IDs."""
    source = report["source_contract"]
    start_contract = source["start"]
    tasks_path = ROOT / "eval_protocol/tasks_750.json"
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))["tasks"]
    if len(tasks) != 750:
        raise ValueError(f"Expected canonical 750 task protocol, got {len(tasks)}")
    task_ids = [str(task["task_id"]) for task in tasks]
    task_ids_sha = _sha256("\n".join(task_ids).encode("utf-8"))
    receipts: dict[str, dict[str, Any]] = {}
    artifact_root = run_root
    for name, arm in report["arms"].items():
        provenance = arm["generation_provenance"]
        candidate_raw = artifact_root / "raw" / name
        candidate_eval = artifact_root / "measured" / name / "eval.json"
        raw_meta_path = candidate_raw / "meta.json"
        eval_path = candidate_eval
        if not raw_meta_path.is_file() or not eval_path.is_file():
            raise FileNotFoundError(f"Missing fresh Test750 artifacts for {name}: {raw_meta_path}, {eval_path}")
        raw_bytes, eval_bytes = raw_meta_path.read_bytes(), eval_path.read_bytes()
        raw_meta, measured = json.loads(raw_bytes), json.loads(eval_bytes)
        generation_contract = raw_meta.get("generation_contract")
        legacy_contract = generation_contract is None
        if not legacy_contract and not isinstance(generation_contract, dict):
            raise ValueError(f"Invalid generation contract in raw metadata for {name}")
        expected_generation_sha = _sha256(json.dumps(generation_contract, sort_keys=True).encode())
        if _sha256(raw_bytes) != provenance["raw_meta_sha256"]:
            raise ValueError(f"Raw metadata hash mismatch for {name}")
        if _sha256(eval_bytes) != provenance["measured_eval_sha256"]:
            raise ValueError(f"Measured evaluation hash mismatch for {name}")
        if expected_generation_sha != provenance["generation_contract_sha256"]:
            raise ValueError(f"Generation contract hash mismatch for {name}")
        if provenance["task_ids_sha256"] != task_ids_sha:
            raise ValueError(f"Task ID hash is not the canonical Test750 order for {name}")
        meta_provenance = raw_meta.get("deployment_provenance", {})
        expected_meta = {
            "source_contract": start_contract,
            "candidate_config_sha256": config_sha,
            "bundle_manifest_sha256": bundle_sha,
            "full_test750": True,
            "fresh": True,
        }
        mismatches = {key: {"expected": value, "actual": meta_provenance.get(key)}
                      for key, value in expected_meta.items() if meta_provenance.get(key) != value}
        if mismatches:
            raise ValueError(f"Generation metadata does not match acceptance for {name}: {mismatches}")
        expected_mode = "e_only" if "_e_l075" in name.casefold() else "e_to_p"
        expected_knob = 0.75 if expected_mode == "e_only" else 0.72
        contract_requirements = {
            "schema": "cleave_deploy_3060_generation_v1",
            "candidate_config_sha256": config_sha,
            "bundle_manifest_sha256": bundle_sha,
            "source_contract": start_contract,
            "tasks_sha256": _sha256(tasks_path.read_bytes()),
            "candidate_tag": name,
            "mode": expected_mode,
            "knob": expected_knob,
            "task_ids_sha256": task_ids_sha,
            "profile": "selective_compile",
            "solver": {"startup": "midpoint", "steps": 6, "nfe": 29, "cfg_branches": 4},
            "precision": {"a0": "fp16", "ecore": "fp16", "pcore": "fp16", "s10": "fp16"},
            "decoder": "S10B",
            "preprocessing": "512px RGB bicubic, canonical test750",
        }
        contract_mismatches = {} if legacy_contract else {
            key: {"expected": expected, "actual": generation_contract.get(key)}
            for key, expected in contract_requirements.items() if generation_contract.get(key) != expected
        }
        if contract_mismatches:
            raise ValueError(f"Generation contract does not match this acceptance for {name}: {contract_mismatches}")
        meta_requirements = {
            "arm": name,
            "mode": expected_mode,
            "knob": expected_knob,
            "profile": "optimized",
            "wrong_target": False,
            "n_tasks": 750,
        }
        meta_mismatches = {key: {"expected": expected, "actual": raw_meta.get(key)}
                           for key, expected in meta_requirements.items() if raw_meta.get(key) != expected}
        if meta_mismatches:
            raise ValueError(f"Raw arm metadata does not match generation contract for {name}: {meta_mismatches}")
        raw_ids = [str(task_id) for batch in raw_meta.get("batches", []) for task_id in batch.get("ids", [])]
        if raw_ids != task_ids:
            raise ValueError(f"Raw metadata task IDs are incomplete or out of canonical order for {name}")
        rows = measured.get("rows", [])
        measured_ids = [str(row.get("task_id", "")) for row in rows]
        counts = (measured.get("n_total"), measured.get("n_cross"), measured.get("n_same"))
        if counts != (750, 600, 150) or measured_ids != task_ids:
            raise ValueError(f"Measured evaluator output is incomplete or out of canonical order for {name}: {counts}")
        receipts[name] = {
            "raw_meta": raw_meta_path,
            "eval": eval_path,
            "raw_meta_sha256": _sha256(raw_bytes),
            "measured_eval_sha256": _sha256(eval_bytes),
            "task_ids_sha256": task_ids_sha,
            "legacy_contract_note": (
                "As-executed full run had no structured generation_contract; its receipt hashes JSON null. "
                "Acceptance is bound by deployment_provenance (identical start/end source contract, config and bundle), "
                "the immutable raw meta/eval hashes, exact canonical task IDs, and top-level raw mode/knob/profile. "
                "No structured generation contract has been fabricated or added to the preserved run artifacts."
            ) if legacy_contract else None,
        }
    return receipts


def _acceptance_status(
    report_path: Path | None,
    *,
    config_sha: str,
    frozen_sha: str,
    bundle_sha: str,
    run_root: Path | None = None,
    runtime_source: bytes | None = None,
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
    source = report.get("source_contract")
    if not isinstance(source, dict):
        mismatches["source_contract"] = {"expected": "matching start/end contracts", "actual": source}
    else:
        start = source.get("start")
        end = source.get("end")
        if not isinstance(start, dict) or not isinstance(end, dict) or start != end:
            mismatches["source_contract.start/end"] = {"expected": "identical source contract objects", "actual": source}
        elif start.get("bundle_sha256") != bundle_sha or start.get("frozen_sha256") != frozen_sha:
            mismatches["source_contract.hashes"] = {
                "expected": {"bundle_sha256": bundle_sha, "frozen_sha256": frozen_sha},
                "actual": {"bundle_sha256": start.get("bundle_sha256"), "frozen_sha256": start.get("frozen_sha256")},
            }
    arms = report.get("arms")
    required_provenance = {
        "raw_meta_sha256",
        "measured_eval_sha256",
        "generation_contract_sha256",
        "task_ids_sha256",
        "n_tasks",
        "reused",
    }
    if not isinstance(arms, dict) or len(arms) != 2:
        mismatches["arms"] = {"expected": "exactly two complete E/P Test750 arms", "actual": arms}
    else:
        task_hashes: set[str] = set()
        arm_names = [name.casefold() for name in arms]
        if not (any("_e_l075" in name for name in arm_names) and any("_p_s072" in name for name in arm_names)):
            mismatches["arms.work_points"] = {
                "expected": "one E l=.75 arm and one P s=.72 arm",
                "actual": list(arms),
            }
        for name, arm in arms.items():
            provenance = arm.get("generation_provenance") if isinstance(arm, dict) else None
            if not isinstance(arm, dict) or arm.get("n_tasks") != 750:
                mismatches[f"arms.{name}.n_tasks"] = {"expected": 750, "actual": arm.get("n_tasks") if isinstance(arm, dict) else None}
            gate = arm.get("paired_gate") if isinstance(arm, dict) else None
            if not isinstance(gate, dict) or gate.get("status") != "pass" or gate.get("non_inferiority_pass") is not True:
                mismatches[f"arms.{name}.paired_gate"] = {"expected": "pass with non-inferiority", "actual": gate}
            elif (not isinstance(gate.get("checks"), dict) or not gate["checks"]
                  or not all(value is True for value in gate["checks"].values())):
                mismatches[f"arms.{name}.paired_gate.checks"] = {
                    "expected": "all non-inferiority checks true",
                    "actual": gate.get("checks"),
                }
            if not isinstance(provenance, dict):
                mismatches[f"arms.{name}.generation_provenance"] = {"expected": sorted(required_provenance), "actual": provenance}
                continue
            missing = required_provenance - set(provenance)
            if missing:
                mismatches[f"arms.{name}.generation_provenance.missing"] = sorted(missing)
            for field_name in ("raw_meta_sha256", "measured_eval_sha256", "generation_contract_sha256", "task_ids_sha256"):
                value = provenance.get(field_name)
                if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                    mismatches[f"arms.{name}.generation_provenance.{field_name}"] = {"expected": "lowercase SHA-256", "actual": value}
                elif field_name == "task_ids_sha256":
                    task_hashes.add(value)
            if provenance.get("n_tasks") != 750 or provenance.get("reused") is not False:
                mismatches[f"arms.{name}.generation_provenance.fresh_750"] = {
                    "expected": {"n_tasks": 750, "reused": False},
                    "actual": {"n_tasks": provenance.get("n_tasks"), "reused": provenance.get("reused")},
                }
        if len(task_hashes) > 1:
            mismatches["arms.task_ids_sha256"] = {"expected": "same canonical 750 task IDs for both arms", "actual": sorted(task_hashes)}
    if mismatches:
        raise ValueError(f"Acceptance report does not match this package: {mismatches}")
    artifact_root = report_path.parent.resolve() if run_root is None else Path(run_root).resolve()
    allowed_root = (ROOT / "runs/deploy_3060").resolve()
    if not artifact_root.is_relative_to(allowed_root):
        raise ValueError(f"Acceptance artifacts must stay inside {allowed_root}: {artifact_root}")
    receipts = _verify_generation_artifacts(report, config_sha=config_sha, bundle_sha=bundle_sha, run_root=artifact_root)
    runner_path, runtime_path = artifact_root / "runner_as_executed.py", artifact_root / "runtime_as_executed.py"
    if any(receipt["legacy_contract_note"] for receipt in receipts.values()):
        if not runner_path.is_file() or not runtime_path.is_file():
            raise FileNotFoundError("Legacy generation receipts require the collected as-executed runner/runtime source evidence")
        runtime_tree = ast.parse(runtime_path.read_text(encoding="utf-8"))
        candidate_runtime = runtime_source if runtime_source is not None else (ROOT / "deploy/runtime.py").read_bytes()
        current_tree = ast.parse(candidate_runtime)
        def inference_nodes(tree):
            names = {"GraphCall", "DeployPipeline", "load_config", "make_pipeline"}
            return {node.name: ast.dump(node, include_attributes=False)
                    for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names}
        if inference_nodes(runtime_tree) != inference_nodes(current_tree):
            raise ValueError("Packaged deployment inference functions differ from runtime_as_executed.py")
    return "accepted", {
        "path": report_path.name,
        "sha256": _sha256(report_path.read_bytes()),
        "report": report,
        "generation_artifacts": receipts,
        "as_executed_sources": {
            "runner": {"path": runner_path, "sha256": _sha256_file(runner_path)},
            "runtime": {"path": runtime_path, "sha256": _sha256_file(runtime_path)},
        } if runner_path.is_file() and runtime_path.is_file() else {},
    }


def pack_release(
    *,
    revision: str = "HEAD",
    source_revision: str | None = None,
    frozen: Path | str = DEFAULT_FROZEN,
    bundle: Path | str = DEFAULT_BUNDLE,
    config: Path | str,
    environment: Path | str | None = None,
    probe: Path | str | None = None,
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
    frozen_source_files, frozen_source_tree_sha = _verify_frozen_tree(frozen_path, freeze_manifest)
    bundle_report = _verify_bundle(bundle_path)
    config_path = Path(config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config_data = config_path.read_bytes()
    config_json = json.loads(config_data)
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
        runtime_source=_blob(rev, "deploy/runtime.py"),
    )
    probe_path = Path(probe) if probe else None
    if probe_path is not None and not probe_path.is_absolute():
        probe_path = ROOT / probe_path
    probe_data = probe_path.read_bytes() if probe_path else None
    probe_report = json.loads(probe_data) if probe_data else None
    probe_binding = None
    if probe_report is not None:
        if acceptance_meta is None:
            raise ValueError("Validated probe packaging requires the matching acceptance report")
        if probe_report.get("source_contract") != acceptance_meta["report"]["source_contract"]["start"]:
            raise ValueError("Speed probe source contract does not match the accepted full run")
        candidate_name = str(config_json.get("name", config_path.stem))
        measured_config = probe_report.get("configs", {}).get(candidate_name, {})
        timing = measured_config.get("timing", {})
        expected_timing = {"e_only_b1", "e_only_b4", "e_to_p_b1", "e_to_p_b4"}
        if not expected_timing.issubset(timing):
            raise ValueError(f"Speed probe has no complete B1/B4 E/P timing for candidate {candidate_name}")
        artifact_root = acceptance_path.parent.resolve()
        runner_source = artifact_root / "runner_as_executed.py"
        runtime_source = artifact_root / "runtime_as_executed.py"
        if not runner_source.is_file() or not runtime_source.is_file():
            raise FileNotFoundError("Probe binding requires as-executed runner and runtime source artifacts")
        run_configs = _config_table_from_runtime(runtime_source.read_bytes())
        runner_tree = ast.parse(runner_source.read_bytes())
        imports_runtime_configs = any(
            isinstance(node, ast.ImportFrom) and node.module == "deploy.runtime"
            and any(alias.name == "CONFIGS" for alias in node.names) for node in runner_tree.body
        )
        if not imports_runtime_configs:
            raise ValueError("As-executed probe runner does not import the runtime CONFIGS table")
        run_config = run_configs.get(candidate_name)
        if not isinstance(run_config, dict):
            raise ValueError(f"As-executed runtime has no config entry for {candidate_name}")
        expected_config = _normalize_candidate_config(config_json)
        if _normalize_candidate_config(run_config) != expected_config:
            raise ValueError("Accepted candidate config differs from runtime_as_executed CONFIGS")
        probe_binding = {
            "config_binding": "as_executed_runtime_CONFIGS",
            "candidate_name": candidate_name,
            "candidate_config_sha256": config_sha,
            "runtime_as_executed_sha256": _sha256_file(runtime_source),
            "runner_as_executed_sha256": _sha256_file(runner_source),
            "probe_source_contract_sha256": _sha256(json.dumps(probe_report["source_contract"], sort_keys=True).encode()),
            "timing_keys": sorted(expected_timing),
        }
    environment_path = Path(environment) if environment else None
    if environment_path is not None and not environment_path.is_absolute():
        environment_path = ROOT / environment_path
    environment_data = environment_path.read_bytes() if environment_path else None
    environment_json = json.loads(environment_data) if environment_data else None
    if state == "accepted" and environment_json is None:
        raise ValueError("Accepted deployment packages require --environment with the measured target versions")
    if environment_json is not None:
        _validate_environment(environment_json, accepted=(state == "accepted"))
    if target.exists() and not overwrite:
        raise FileExistsError(f"Package target exists: {target}; pass --overwrite to replace")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        shutil.copytree(frozen_path, staging / "frozen", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        copied_count, copied_tree_sha = _verify_frozen_tree(
            staging / "frozen", json.loads((staging / "frozen" / "freeze_manifest.json").read_text(encoding="utf-8"))
        )
        if copied_count != frozen_source_files or copied_tree_sha != frozen_source_tree_sha:
            raise ValueError("Frozen source changed while assembling package")
        shutil.copytree(bundle_path, staging / "bundle")
        (staging / "config.json").write_bytes(config_data)
        packaged_config = staging / "deploy" / "configs" / f"{config_path.stem}.json"
        packaged_config.parent.mkdir(parents=True, exist_ok=True)
        packaged_config.write_bytes(config_data)
        (staging / "evidence").mkdir(parents=True, exist_ok=True)
        if acceptance_path is not None:
            shutil.copy2(acceptance_path, staging / "evidence" / "acceptance.json")
        if probe_data is not None:
            (staging / "evidence" / "probe.json").write_bytes(probe_data)
        if environment_data is not None:
            (staging / "evidence" / "environment.json").write_bytes(environment_data)
        if acceptance_meta is not None:
            acceptance_provenance = {
                name: {
                    **arm["generation_provenance"],
                    "source_raw_meta_sha256": receipts[name]["raw_meta_sha256"],
                    "source_measured_eval_sha256": receipts[name]["measured_eval_sha256"],
                }
                for name, arm in acceptance_meta["report"]["arms"].items()
                for receipts in [acceptance_meta["generation_artifacts"]]
            }
            (staging / "evidence" / "generation_provenance.json").write_text(
                json.dumps(acceptance_provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            for name, receipt in acceptance_meta["generation_artifacts"].items():
                shutil.copy2(receipt["raw_meta"], staging / "evidence" / f"{name}.raw_meta.json")
                shutil.copy2(receipt["eval"], staging / "evidence" / f"{name}.eval.json")
            for kind, source in acceptance_meta["as_executed_sources"].items():
                shutil.copy2(source["path"], staging / "evidence" / f"{kind}_as_executed.py")
        if probe_binding:
            (staging / "evidence" / "probe_config_binding.json").write_text(
                json.dumps(probe_binding, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        source_rows = []
        for relative in PACKAGE_SOURCES:
            data = _blob(rev, relative)
            source_rows.append(_write_git_file(rev, relative, staging / relative))
        protocol_bytes = _blob(source_rev or freeze_manifest["git_commit"], "eval_protocol/tasks_750.json")
        if protocol_bytes != (ROOT / "eval_protocol/tasks_750.json").read_bytes():
            raise ValueError("Frozen source task protocol differs from the canonical protocol used by generation receipts")
        protocol_path = staging / "eval_protocol/tasks_750.json"
        protocol_path.parent.mkdir(parents=True, exist_ok=True)
        protocol_path.write_bytes(protocol_bytes)
        requirements = _requirements_text(environment_json, accepted=(state == "accepted"))
        (staging / "requirements-deploy.txt").write_text(requirements, encoding="utf-8")
        release = {
            "schema": "cleave_deploy_package_v1",
            "git_commit": rev,
            "frozen_source_commit": freeze_manifest.get("git_commit"),
            "acceptance_status": state,
            "candidate_config_sha256": config_sha,
            "frozen_manifest_sha256": frozen_manifest_sha,
            "frozen_source_tree_sha256": frozen_source_tree_sha,
            "frozen_source_files": frozen_source_files,
            "environment_sha256": _sha256(environment_data) if environment_data else None,
            "probe_sha256": _sha256(probe_data) if probe_data else None,
            "probe_config_binding": probe_binding,
            "tasks_manifest_sha256": _sha256(protocol_bytes),
            "environment": environment_json,
            "candidate_config": config_json,
            "bundle": bundle_report,
            "acceptance": {
                key: value for key, value in (acceptance_meta or {}).items()
                if key not in {"generation_artifacts", "as_executed_sources"}
            } if acceptance_meta else None,
            "as_executed_source_sha256": {
                kind: source["sha256"] for kind, source in (acceptance_meta or {}).get("as_executed_sources", {}).items()
            },
            "legacy_contract_notes": {
                name: receipt["legacy_contract_note"]
                for name, receipt in (acceptance_meta or {}).get("generation_artifacts", {}).items()
                if receipt["legacy_contract_note"]
            },
            "sources": source_rows,
            "frozen_metadata_corrections": {
                "src/utils/runtime.py:run_isolated_python": (
                    "Legacy freeze manifest mislabeled its REPO-assignment change as an isolated-python wrapper. "
                    "The frozen runtime contains only the explicit WEAVE_ROOT REPO assignment patch; "
                    "run_isolated_python remains byte-identical to the source Git function. "
                    "The immutable manifest is preserved because the accepted run binds its SHA-256."
                )
            } if freeze_manifest.get("patched_files", {}).get("src/utils/runtime.py:run_isolated_python") else {},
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
    parser.add_argument("--environment", type=Path, help="Measured target environment JSON; exact package versions are pinned")
    parser.add_argument("--probe", type=Path, help="Matching final-source speed/parity probe JSON to include as evidence")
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
            environment=args.environment,
            probe=args.probe,
            acceptance=args.acceptance,
            out=args.out or DEFAULT_PACKAGE,
            overwrite=args.overwrite,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
