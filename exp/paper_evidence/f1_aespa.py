"""Official AesPA-Net inference on the immutable fresh F1 PNG manifest.

Generation is a separate serial worker. Comparative scoring is performed by
f1_score_unified, with the same referees and reference identities as all arms.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

from .common import ROOT, read, sha, write
from .f1_light_baselines import BASE, _now, _require, input_contract

REPO = ROOT / "_ref/AesPA-Net"
WEIGHTS = ROOT / "weights_local/aespa"
COMMIT = "6afd54ae2f71686071fc7c6ea1a1041d96485ac2"
ARM = "F1_AesPA"
SOURCE_FILES = ("README.md", "aespanet_models.py", "baseline.py", "utils.py", "style_decorator.py")
WEIGHT_SHA = {
    "dec_model.pth": "1e0e84b837a88a3cafce07874d8bcc0fe8b4fe852bfbb5dd3cdfe87458165a31",
    "transformer_model.pth": "3a6b3c7ce123413667fb4ae650cf2af521e77851a3441f27a454cbfc41b2c5af",
    "vgg_normalised_conv5_1.pth": "64fa90f34b216088b6d3ac1f35a2d5b13b766c315ad05baa0b9ae6c6d6199a5b",
}
VGG_SOURCE = "https://github.com/pietrocarbo/deep-transfer/tree/master/models/autoencoder_vgg19/vgg19_5"
VGG_SOURCE_SHA = "64fa90f34b216088b6d3ac1f35a2d5b13b766c315ad05baa0b9ae6c6d6199a5b"


def torch_state(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


def torch_finite(tensor):
    import torch
    return torch.is_tensor(tensor) and bool(torch.isfinite(tensor).all())


def assets(repo=REPO, weights=WEIGHTS):
    repo, weights = Path(repo).resolve(), Path(weights).resolve()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    _require(revision == COMMIT, f"AesPA source must be official commit {COMMIT}")
    source = {}
    for relative in SOURCE_FILES:
        path = repo / relative
        original = subprocess.check_output(["git", "show", f"{COMMIT}:{relative}"], cwd=repo)
        normalized = lambda value: value.replace(b"\r\n", b"\n")
        _require(normalized(path.read_bytes()) == normalized(original), f"Official AesPA source changed: {relative}")
        source[relative] = sha(path)
    receipt_path = weights / "official_weights.json"
    receipt = read(receipt_path)
    _require(receipt["repo_commit"] == COMMIT, "AesPA weight receipt revision differs")
    checkpoints = {}
    for filename in ("dec_model.pth", "transformer_model.pth", "vgg_normalised_conv5_1.pth"):
        path = weights / filename
        item = receipt["weights"][filename]
        _require(path.is_file() and path.stat().st_size == item["bytes"] and sha(path) == item["sha256"],
                 f"AesPA checkpoint differs from receipt: {filename}")
        if filename in WEIGHT_SHA:
            _require(item["sha256"] == WEIGHT_SHA[filename], f"AesPA official weight SHA differs: {filename}")
        checkpoints[filename] = {**item, "path": str(path)}
    vgg = torch_state(weights / "vgg_normalised_conv5_1.pth")
    expected = {f"{idx}.{suffix}" for idx in (0, 2, 5, 9, 12, 16, 19, 22, 25, 29, 32, 35, 38, 42)
                for suffix in ("weight", "bias")}
    _require(set(vgg) == expected and all(torch_finite(t) for t in vgg.values()),
             "AesPA alternate VGG state dict has an incomplete or invalid encoder")
    _require(receipt["weights"]["vgg_normalised_conv5_1.pth"]["source_sha256"] == VGG_SOURCE_SHA,
             "AesPA alternate VGG source bytes differ")
    return {"repo": str(repo), "repo_commit": COMMIT, "source_sha256": source,
            "weights": checkpoints, "receipt_sha256": sha(receipt_path),
            "vgg_conversion": {"source": VGG_SOURCE, "sha256": checkpoints["vgg_normalised_conv5_1.pth"]["sha256"],
                               "reason": "Official AesPA 8 MiB Torch7 download is truncated and fails torchfile parsing; use the full VGG state_dict explicitly recommended by AesPA-Net issue #9.",
                               "tensor_count": len(vgg), "keys": sorted(vgg)},
            "inference": "official Baseline.test alpha/color+gray repeatability ratio8 levels1,2,3; Baseline_net(content,style,alpha,gray_content,style)[0]",
            "input_preprocess": "shared exact canonical RGB512 PNG; RGB01 ToTensor; no extra resize/crop",
            "alpha_rng": "Python random.seed(42+ref_index) before each image; official 5% patch-pair sampling",
            "precision": "FP32 eval batch1; official local attention and Newton whitening unchanged",
            "output": "clamp RGB01, round255 uint8 lossless raw; no JPEG"}


def _definitions(path, names, namespace):
    """Execute selected original definitions, avoiding unrelated training imports."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8-sig"))
    selected = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    _require({n.name for n in selected} == set(names), f"Official inference definitions changed: {path}")
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)


def load_model(repo=REPO, weights=WEIGHTS, device="cuda"):
    import torch
    from torch import nn
    import torch.nn.functional as functional
    repo, weights = Path(repo), Path(weights)
    # AesPA's linked 8 MiB Torch7 file is truncated. The project's issue #9
    # explicitly recommends this same VGG encoder state dict and maps these
    # exact layer indices. Build its expected module view without altering data.
    vgg_state = torch.load(weights / "vgg_normalised_conv5_1.pth", map_location="cpu", weights_only=True)
    vgg = SimpleNamespace(modules=[None] * 43)
    for idx in (0, 2, 5, 9, 12, 16, 19, 22, 25, 29, 32, 35, 38, 42):
        vgg.modules[idx] = SimpleNamespace(weight=vgg_state[f"{idx}.weight"], bias=vgg_state[f"{idx}.bias"])
    namespace = {"torch": torch, "nn": nn, "F": functional, "__name__": "f1_aespa_official"}
    _definitions(repo / "utils.py", ("SwitchWhiten2d", "Bw_wct_core", "feature_wct_simple", "init_weights", "gram_matrix"), namespace)
    # StyleDecorator is instantiated by the official model but its branch is
    # unused by Baseline_net.forward; preserve the class without its old imports.
    _definitions(repo / "style_decorator.py", ("extract_patches", "StyleDecorator"), namespace)
    _definitions(repo / "aespanet_models.py", ("size_arrange", "calc_mean_std", "mean_variance_norm", "AdaIN",
                 "AdaptiveMultiAdaAttN_v2", "AdaptiveMultiAttn_Transformer_v2", "VGGEncoder", "VGGDecoder", "Baseline_net"), namespace)
    network = namespace["Baseline_net"](pretrained_vgg=vgg)
    for model, filename in ((network.decoder, "dec_model.pth"), (network.transformer, "transformer_model.pth")):
        payload = torch.load(weights / filename, map_location="cpu", weights_only=False)
        state = payload["state_dict"]
        _require(state and all(torch.is_tensor(v) and torch.isfinite(v).all() for v in state.values()),
                 f"Invalid official AesPA state dict: {filename}")
        model.load_state_dict(state, strict=True)
    network.to(device).eval().requires_grad_(False)
    tree = ast.parse((repo / "baseline.py").read_text(encoding="utf-8-sig"))
    original = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Baseline")
    methods = [n for n in original.body if isinstance(n, ast.FunctionDef)
               and n.name in ("extract_image_patches", "adaptive_gram_weight")]
    _require(len(methods) == 2, "Official AesPA alpha methods changed")
    helper = ast.ClassDef(name="PatternRepeatability", bases=[], keywords=[], body=methods, decorator_list=[])
    ast.fix_missing_locations(helper)
    namespace["random"] = random
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(repo / "baseline.py"), "exec"), namespace)
    alpha_helper = namespace["PatternRepeatability"]()
    alpha_helper.network = network
    return network, alpha_helper


def infer(network, alpha_helper, content, style):
    """Keep the official automatic test path, including its gray/color blend."""
    from torchvision.transforms.functional import rgb_to_grayscale
    gray_content = rgb_to_grayscale(content).repeat(1, 3, 1, 1)
    gray_style = rgb_to_grayscale(style).repeat(1, 3, 1, 1)
    color = sum(alpha_helper.adaptive_gram_weight(style, level, 8) for level in (1, 2, 3)) / 3
    gray = sum(alpha_helper.adaptive_gram_weight(gray_style, level, 8) for level in (1, 2, 3)) / 3
    alpha = ((color + gray) / 2).unsqueeze(1).to(content.device)
    return network(content, style, alpha, gray_content, style)[0], alpha


def _exclusive_gpu(base):
    import fcntl
    lock = (Path(base) / "queue.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError("Fresh F1 queue owns queue.lock; defer AesPA")
    busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    if busy:
        lock.close()
        raise RuntimeError("GPU has compute workers; defer AesPA: " + busy)
    return lock


def _resume(raw, ids, contract):
    import torch
    meta_path = raw / "meta.json"
    if meta_path.exists():
        meta = read(meta_path)
        _require(meta.get("contract") == contract and meta.get("decoder") == "AesPA", "Existing AesPA raw contract changed")
        entries = meta["batches"]
    else:
        entries, offset = [], 0
        for path in sorted(raw.glob("batch_*.pt")):
            payload = torch.load(path, map_location="cpu", weights_only=False)
            group = payload["ids"]
            _require(path.name == f"batch_{offset:05d}.pt" and group == ids[offset:offset + len(group)], "AesPA interrupted task order mismatch")
            entries.append({"offset": offset, "file": path.name, "ids": group})
            offset += len(group)
    actual = [tid for entry in entries for tid in entry["ids"]]
    _require(actual == ids[:len(actual)] and len(actual) == len(set(actual)), "AesPA raw task coverage/order mismatch")
    for entry in entries:
        payload = torch.load(raw / entry["file"], map_location="cpu", weights_only=False)
        pixels = payload["rgb_u8"]
        _require(payload["ids"] == entry["ids"] and pixels.dtype == torch.uint8
                 and tuple(pixels.shape) == (len(entry["ids"]), 3, 512, 512), "AesPA raw pixel contract mismatch")
    return entries, len(actual)


def generate(base=BASE, repo=REPO, weights=WEIGHTS):
    import torch
    import numpy as np
    from PIL import Image
    from src.utils.raw_io import RawWriter
    spec, rows, details, inputs = input_contract(base)
    official = assets(repo, weights)
    contract = {"schema": "f1_aespa_frozen_generation_v1", "method": "AesPA-Net", "inputs": inputs,
                "official": official, "scope": "fresh F1 recovered selection; 750 all cross tasks", "seed": 42}
    base = Path(base)
    raw = base / "raw" / ARM
    raw.mkdir(parents=True, exist_ok=True)
    contract_path = raw / "generation_contract.json"
    if contract_path.exists():
        _require(read(contract_path) == contract, "AesPA generation resume contract differs")
    else:
        _require(not list(raw.glob("batch_*.pt")), "AesPA raw shards exist without frozen contract")
        write(contract_path, contract)
    ids = [t["task_id"] for t in spec["tasks"]]
    entries, start = _resume(raw, ids, contract)
    if start == 750 and (raw / "meta.json").is_file():
        return read(raw / "meta.json")
    lock = _exclusive_gpu(base)
    torch.manual_seed(42)
    network, helper = load_model(repo, weights, "cuda")
    writer = RawWriter(ARM, base / "raw", kind="f1_artist_holdout", expected_tasks=750)
    writer.batches, writer.n = entries, start
    begun = time.monotonic()
    with torch.inference_mode():
        for index in range(start, 750):
            row = rows[index]
            random.seed(42 + int(row["ref_index"]))
            pair = []
            for field in ("source_path", "style_paths"):
                with Image.open(row[field]) as image:
                    pair.append(torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float().unsqueeze(0).cuda() / 255.)
            output, alpha = infer(network, helper, *pair)
            _require(tuple(output.shape) == (1, 3, 512, 512) and torch.isfinite(output).all()
                     and torch.isfinite(alpha).all(), "AesPA produced invalid output")
            writer.append([ids[index]], output.clamp(0, 1))
            done = index + 1
            if done % 10 == 0 or done == 750:
                sec = (time.monotonic() - begun) / max(1, done - start)
                progress = {"arm": ARM, "completed": done, "total": 750, "sec_per_image": sec,
                            "eta_seconds": sec * (750 - done), "utc": _now(), "last_alpha": alpha.item(),
                            "peak_vram_gb": torch.cuda.max_memory_allocated() / 1024**3}
                write(base / "aespa_progress.json", progress)
                print("F1_AESPA", json.dumps(progress), flush=True)
    writer.finish(decoder="AesPA", contract=contract)
    lock.close()
    return read(raw / "meta.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        _, _, _, inputs = input_contract(args.base)
        official = assets(args.repo, args.weights)
        network, _ = load_model(args.repo, args.weights, "cpu")
        result = {"inputs": inputs, "official": official, "params": sum(p.numel() for p in network.parameters()),
                  "ready": True, "cpu_strict_load": True}
        write(args.base / "aespa_preflight.json", result)
        print(json.dumps({"ready": True, "cpu_strict_load": True, "params": result["params"]}), flush=True)
    else:
        generate(args.base, args.repo, args.weights)


if __name__ == "__main__":
    main()
