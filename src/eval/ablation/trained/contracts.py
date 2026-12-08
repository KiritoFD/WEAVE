"""CPU-only request, checkpoint and immutable bundle validation."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re
import shutil

import torch

from src.eval.ablation.matrix import Arm
from src.eval.ablation.runner import contract_hash, hash_bundle
from src.utils.runtime import read_json, save_json, sha256_file, utc


ASSETS = {"ecore.pt", "pcore.pt", "a0_encoder.pt", "s10b_decoder.pt", "k8_bank.pt",
          "a3_priors.pt", "tiny_tensors.pt", "convnext_tiny.pth"}
SCORING_CACHES = ("runs/v6_r2/cache/tasks750_source_features.pt",
                  "eval_protocol/cache/references_v1_features.pt")
CODE_INPUTS = ("paths.py", "exp/deploy_v35/__init__.py", "exp/deploy_v35/bundle.py",
               "exp/deploy_v35/pipeline.py", "exp/deploy_v35/torch_opt.py",
               "exp/deploy_v35/eval_gate.py", "exp/deploy_v35/parity.py",
               "exp/v35_final/common.py", "src/eval/measure.py", "src/eval/metrics.py",
               "src/eval/runner.py", "src/utils/protocol.py", "src/utils/runtime.py",
               "src/utils/raw_io.py", "src/utils/features.py", "src/utils/_local_eval_refs.py")


@dataclass(frozen=True)
class Checkpoint:
    name: str
    path: str
    sha256: str
    weight_type: str
    step: int
    seed: int
    training_request: str
    training_request_sha256: str


@dataclass(frozen=True)
class Request:
    schema_version: int
    component: str
    production_bundle: str
    production_manifest_sha256: str
    production_assets: dict[str, str]
    output_dir: str
    checkpoints: list[Checkpoint]
    batch_size: int
    referee_batch: int
    compile_mode: str
    referee_files: dict[str, str]
    referee_csd_fp16: bool
    knobs: tuple[float, ...] = (0.60, 0.85, 1.00, 1.25, 1.50)

    @classmethod
    def read(cls, path: Path) -> Request:
        raw = read_json(path)
        raw["checkpoints"] = [Checkpoint(**item) for item in raw["checkpoints"]]
        request = cls(**raw)
        if request.schema_version != 1 or request.component not in {"E", "P"}:
            raise ValueError("trained evaluation requires schema_version=1 and component=E/P")
        if (not request.checkpoints or request.batch_size <= 0 or request.referee_batch <= 0
                or type(request.referee_csd_fp16) is not bool):
            raise ValueError("empty checkpoints or invalid execution settings")
        if not request.knobs or any(not 0.0 < float(knob) <= 2.0 for knob in request.knobs):
            raise ValueError("knobs must be a non-empty subset of (0, 2]")
        names = [item.name for item in request.checkpoints]
        if len(set(names)) != len(names):
            raise ValueError("checkpoint names must be unique, including weight type")
        for item in request.checkpoints:
            if (re.fullmatch(r"[A-Za-z0-9_-]+", item.name) is None
                    or re.fullmatch(r"(online|fixed_\d{3})", item.weight_type) is None
                    or type(item.step) is not int or item.step <= 0
                    or type(item.seed) is not int):
                raise ValueError(f"invalid checkpoint identity: {item.name}")
        return request


def resolve(root: Path, path: str) -> Path:
    return (root / path).resolve()


def verify_file(root: Path, path: str, expected: str) -> str:
    actual = sha256_file(resolve(root, path))
    if actual != expected:
        raise ValueError(f"file SHA256 mismatch: {path}")
    return actual


def verify_checkpoint(root: Path, component: str, item: Checkpoint) -> dict:
    verify_file(root, item.path, item.sha256)
    verify_file(root, item.training_request, item.training_request_sha256)
    training = read_json(resolve(root, item.training_request))
    if (component not in training["cores"] or training["seed"] != item.seed
            or training[component.lower()]["updates"] != item.step
            or not training[component.lower()]["paired_rng"]):
        raise ValueError(f"training request identity mismatch: {item.name}")
    saved = torch.load(resolve(root, item.path), map_location="cpu", weights_only=False)
    recipe = saved["recipe"]
    if (saved["weight_type"] != item.weight_type or saved["step"] != item.step
            or recipe["seed"] != item.seed or not recipe["paired_rng"]):
        raise ValueError(f"checkpoint metadata mismatch: {item.name}")
    if not saved["ema"]:
        raise ValueError(f"checkpoint has empty model state: {item.name}")
    if component == "E":
        if saved["arch"] != "unet" or not saved["nodino"]:
            raise ValueError("this runner only accepts production-topology E checkpoints")
        if saved["raw_stats"].ndim != 2 or not saved["priors"]:
            raise ValueError(f"invalid E normalization/priors: {item.name}")
    else:
        if saved["cfg"]["seed"] != item.seed or not saved["cfg"]["paired_rng"]:
            raise ValueError(f"P config seed mismatch: {item.name}")
    return {**asdict(item), "recipe": recipe,
            "state_shapes": {name: list(value.shape) for name, value in saved["ema"].items()}}


def checkpoint_arms(component: str, item: Checkpoint, knobs=(0.60, 0.85, 1.00, 1.25, 1.50)) -> list[dict]:
    prefix = f"{item.name}_{item.weight_type}"
    if component == "E":
        arms = [Arm(f"{prefix}_e_l{round(level * 100):03d}", "trained_E", kind="e",
                    knob=level, analytic="A0").to_dict() for level in (.50, .75, .90, 1.00)]
        arms.append(Arm(f"{prefix}_p_s100", "trained_E", knob=1.00).to_dict())
        return arms
    return [Arm(f"{prefix}_p_s{round(float(level) * 100):03d}", "trained_P", knob=float(level)).to_dict()
            for level in knobs]


def prepare_manifest(output: Path, contract: dict) -> dict:
    path = output / "run_manifest.json"
    digest = contract_hash(contract)
    if path.exists():
        previous = read_json(path)
        if previous["contract_sha256"] != digest:
            raise ValueError(f"trained evaluation output contract changed: {output}")
        return previous
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"cannot adopt nonempty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {**contract, "contract_sha256": digest, "created_utc": utc()}
    save_json(path, manifest)
    return manifest


def prepare_bundle(root: Path, production: Path, destination: Path, component: str,
                   item: Checkpoint, production_identity: dict) -> dict:
    replaced = "ecore.pt" if component == "E" else "pcore.pt"
    expected = {**production_identity["assets"], replaced: item.sha256}
    if (destination / "manifest.json").exists():
        identity = hash_bundle(destination)
        if identity["assets"] != expected:
            raise ValueError(f"checkpoint bundle changed: {destination}")
        return identity
    destination.mkdir(parents=True, exist_ok=True)
    if {p.name for p in destination.iterdir()} - ASSETS:
        raise FileExistsError(f"unknown files in incomplete bundle: {destination}")
    assets = read_json(production / "manifest.json")["assets"]
    for name in sorted(ASSETS):
        source = resolve(root, item.path) if name == replaced else production / name
        target = destination / name
        if target.exists():
            if sha256_file(target) != expected[name]:
                raise ValueError(f"incomplete bundle asset mismatch: {target}")
        else:
            shutil.copy2(source, target)
        assets[name] = {"source_rel": item.path if name == replaced else assets[name]["source_rel"],
                        "bytes": target.stat().st_size, "sha256": expected[name]}
    original = read_json(production / "manifest.json")
    save_json(destination / "manifest.json", {
        **original, "assets": assets,
        "total_bytes": sum(asset["bytes"] for asset in assets.values()),
        "trained_checkpoint": asdict(item), "replaced_component": component,
        "production_manifest_sha256": production_identity["manifest_sha256"],
    })
    identity = hash_bundle(destination)
    if identity["assets"] != expected:
        raise ValueError(f"copied checkpoint bundle mismatch: {destination}")
    return identity


def inputs_contract(root: Path, request_path: Path, request: Request) -> tuple[dict, list[dict]]:
    production = resolve(root, request.production_bundle)
    identity = hash_bundle(production)
    if (identity["manifest_sha256"] != request.production_manifest_sha256
            or identity["assets"] != request.production_assets or set(identity["assets"]) != ASSETS):
        raise ValueError("production bundle differs from declared fixed asset contract")
    if set(SCORING_CACHES) - request.referee_files.keys():
        raise ValueError("referee_files must declare both formal source/reference feature caches")
    for path, digest in request.referee_files.items():
        verify_file(root, path, digest)
    replaced = "ecore.pt" if request.component == "E" else "pcore.pt"
    production_saved = torch.load(production / replaced, map_location="cpu", weights_only=False)
    production_shapes = {name: list(value.shape) for name, value in production_saved["ema"].items()}
    del production_saved
    checkpoints = [verify_checkpoint(root, request.component, item) for item in request.checkpoints]
    if any(item["state_shapes"] != production_shapes for item in checkpoints):
        raise ValueError("trained checkpoint topology differs from the fixed production component")
    tasks_path = root / "eval_protocol/tasks_750.json"
    tasks = read_json(tasks_path)["tasks"]
    if (len(tasks) != 750 or len({task["task_id"] for task in tasks}) != 750
            or sum(task["is_cross"] for task in tasks) != 600):
        raise ValueError("formal tasks must be unique Test750=Cross600+Same150")
    sources = {}
    for task in tasks:
        path = task["source_rel_path"]
        if path not in sources:
            sources[path] = verify_file(root, path, task["source_sha256"])
        if sources[path] != task["source_sha256"]:
            raise ValueError(f"conflicting task source hash: {path}")
    code_paths = list(CODE_INPUTS)
    code_paths += [p.relative_to(root).as_posix() for base in ("src/model", "src/eval/ablation")
                   for p in sorted((root / base).rglob("*.py"))]
    contract = {
        "schema_version": 1, "request_sha256": sha256_file(request_path), "request": asdict(request),
        "production_bundle": identity, "task_sha256": sha256_file(tasks_path),
        "reference_manifest_sha256": sha256_file(root / "eval_protocol/references_v1.json"),
        "tasks": [task["task_id"] for task in tasks], "source_sha256": sources,
        "code_sha256": {path: sha256_file(root / path) for path in sorted(set(code_paths))},
        "checkpoints": checkpoints,
        "arms": {item.name: checkpoint_arms(request.component, item) for item in request.checkpoints},
        "storage": "S10_pixel_exact_PNG", "e_levels": [.50, .75, .90, 1.00],
        "p_levels": [.60, .85, 1.00, 1.25, 1.50],
        "nominal_p_steps": 6, "p_solver_nfe": 7, "p_cfg_branch_evaluations": 28,
        "precision": {"a0": "float16", "ecore": "float16", "pcore": "float16",
                      "s10": "float16", "convnext": "float16", "latent": "float32"},
    }
    return contract, tasks
