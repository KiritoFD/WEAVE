"""Freeze the current research dependency closure without importing the mainline."""
from __future__ import annotations
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ("src.train.core.e_core", "src.eval.measure")

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)

def _module(path):
    name = path[:-3].replace("/", ".")
    return name[:-9] if name.endswith(".__init__") else name

def freeze(target):
    target = Path(target).resolve()
    if target.exists():
        return verify(target)
    files = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT, text=True).splitlines()
    known = {_module(p): p for p in files if p.endswith(".py") and
             (p.startswith(("src/", "exp/", "tools/")) or p == "paths.py") and (ROOT / p).is_file()}
    for legacy in ("tools/12h", "tools/legacy_root", "tools/legacy_utils"):
        for relative in files:
            if relative.endswith(".py") and Path(relative).parent.as_posix() == legacy:
                known.setdefault(Path(relative).stem, relative)
    pending = list(ENTRY); sources = {}; seen = set()
    while pending:
        module = pending.pop()
        if module in seen or module not in known:
            continue
        seen.add(module); relative = known[module]
        source = (ROOT / relative).read_bytes(); sources[relative] = source
        tree = ast.parse(source, filename=relative)
        canonical = _module(relative)
        package = canonical if relative.endswith("/__init__.py") else canonical.rpartition(".")[0]
        for parent in Path(relative).parents:
            key = (parent / "__init__.py").as_posix()
            if key in files: pending.append(_module(key))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import): pending.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    prefix = package.split(".")
                    if node.level > 1: prefix = prefix[:-(node.level - 1)]
                    base = ".".join(prefix + ([node.module] if node.module else []))
                else: base = node.module or ""
                if base:
                    pending.append(base); pending.extend(base + "." + a.name for a in node.names if a.name != "*")
    target.mkdir(parents=True)
    rows = []; patches = []
    for relative, original in sorted(sources.items()):
        text = original.decode("utf-8-sig")
        # The snapshot holds code only. Absolute asset roots remain the existing I: checkout.
        pattern = r'(?m)^(ROOT|REPO) = Path\(__file__\)\.resolve\(\)\.parents\[(\d+)\]$'
        # _local_eval_refs uses REPO to locate source-only legacy adapters, so keep
        # that root inside the snapshot rather than pointing at mutable code.
        if relative == "src/utils/_local_eval_refs.py": pattern = r'(?!)'
        if re.search(pattern, text):
            text = re.sub(pattern, lambda m: f'{m[1]} = Path(os.environ["WEAVE_ROOT"]).resolve()', text)
            text = text.replace("from pathlib import Path", "import os\nfrom pathlib import Path", 1)
            patches.append({"path": relative, "kind": "IO root", "reason": "asset/output root uses explicit WEAVE_ROOT"})
        if (relative == "src/train/core/duel.py" and "self.disable_patch_swd = bool(disable_patch_swd)" in text
                and "self.disable_swd = self.disable_patch_swd" not in text):
            # A concurrent refactor renamed the constructor but retained old attribute reads.
            text = text.replace("self.disable_patch_swd = bool(disable_patch_swd)",
                                "self.disable_patch_swd = bool(disable_patch_swd)\n        self.disable_swd = self.disable_patch_swd", 1)
            patches.append({"path": relative, "kind": "compatibility",
                            "reason": "restore renamed disable_swd attribute; both arms set it False"})
        data = text.encode(); out = target / relative
        out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(data)
        rows.append({"path": relative, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                     "working_tree_sha256": hashlib.sha256(original).hexdigest()})
    result = {"schema": "cleave_e_swd_snapshot_v1", "files": rows, "patches": patches,
              "roots": list(ENTRY), "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "origin": "current working tree, including untracked refactor sources; immutable copied bytes",
              "working_tree_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).splitlines()}
    result["tree_sha256"] = digest(rows)
    write(target / "manifest.json", result)
    return verify(target)

def verify(source):
    source = Path(source).resolve(); manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    expected = {row["path"] for row in manifest["files"]}
    actual = {p.relative_to(source).as_posix() for p in source.rglob("*.py")}
    if actual != expected: raise ValueError("Frozen source inventory mismatch")
    for row in manifest["files"]:
        path = source / row["path"]
        if path.stat().st_size != row["bytes"] or sha(path) != row["sha256"]:
            raise ValueError("Frozen source changed: " + row["path"])
    if digest(manifest["files"]) != manifest["tree_sha256"]: raise ValueError("Frozen manifest tree hash mismatch")
    return manifest

def activate(source):
    source = Path(source).resolve(); result = verify(source)
    os.environ["WEAVE_ROOT"] = str(ROOT)
    os.environ["PYTHONPATH"] = str(source)
    os.environ["WEAVE_STAGE1_GPU_ALLOWED"] = "1"  # Offline weights only.
    sys.path.insert(0, str(source))
    for relative in ("tools/12h", "tools/legacy_root", "tools/legacy_utils"):
        sys.path.append(str(source / relative))
    for name in ("src", "exp", "tools", "paths"):
        if name in sys.modules: raise RuntimeError("Mutable project imported before snapshot: " + name)
    for name in ENTRY: importlib.import_module(name)
    bad = []
    for name, mod in list(sys.modules.items()):
        if name.split(".")[0] in {"src", "exp", "tools", "paths"}:
            file = getattr(mod, "__file__", None)
            if file and not Path(file).resolve().is_relative_to(source): bad.append((name, file))
    if bad: raise RuntimeError("Snapshot import escaped: " + repr(bad))
    return result
