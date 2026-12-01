"""Training-only prototype reconstruction controls for frozen-checkpoint inference."""
from __future__ import annotations

import gc
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .common import digest, read, sha, utc, write


def tensor_sha(value):
    import hashlib
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def kmeans(features, count, seed, iterations):
    """The historical spherical clustering rule, using the same persisted precision."""
    generator = torch.Generator(device=features.device).manual_seed(seed)
    initial = torch.randperm(len(features), generator=generator, device=features.device)[:count]
    centers = F.normalize(features[initial].clone(), dim=-1)
    labels = torch.zeros(len(features), dtype=torch.long, device=features.device)
    for _ in range(iterations):
        labels = (features @ centers.T).argmax(dim=1)
        for index in range(count):
            members = labels == index
            if bool(members.any()):
                centers[index] = F.normalize(features[members].mean(dim=0), dim=-1)
    return labels


def build(root: Path, bundle: Path, output: Path, spec: dict):
    """Do not overwrite the accepted bank; all candidates live under trial output."""
    torch.set_num_threads(4)
    contract_path = output / "bank_manifest.json"
    sources = {"bank": bundle / "k8_bank.pt",
               "features": root / "runs/v32_nodino/cache/cnx_stiefel_cache.pt",
               "train": root / "runs/v18/cache/ccf_pool_cache.pt"}
    hashes = {key: sha(path) for key, path in sources.items()}
    contract = {"source_sha256": hashes, "recipe": spec}
    if contract_path.exists():
        saved = read(contract_path)
        if saved["contract"] != contract:
            raise RuntimeError("Prototype build contract changed; use a different experiment directory")
        for name, row in saved["banks"].items():
            if sha(output / row["file"]) != row["sha256"]:
                raise RuntimeError(f"Candidate bank changed: {name}")
        return saved
    output.mkdir(parents=True, exist_ok=True)
    bank = torch.load(sources["bank"], map_location="cpu", weights_only=False)
    train = torch.load(sources["train"], map_location="cpu", weights_only=False, mmap=True)["train"]
    feature_cache = torch.load(sources["features"], map_location="cpu", weights_only=False, mmap=True)
    features = bank["norm_417_all"].float()
    sid = train["sid"].long()
    gray = feature_cache["train"]["cnx_gray"]
    if features.shape != (4400, 417) or gray.shape != (4400, 384, 16, 16) or sid.shape != (4400,):
        raise ValueError("Training feature order/dimensions differ from the frozen bank contract")
    # Guard the two positional caches: bank core IDs are all from their intended style.
    for style, ids in enumerate(bank["core_idx_per_style"]):
        if not bool((sid[ids.long()] == style).all()):
            raise ValueError("Bank core membership and training style order differ")
    scene_chunks = []
    for offset in range(0, len(gray), 64):
        scene_chunks.append(F.normalize(F.avg_pool2d(gray[offset:offset + 64].float(), 4).flatten(1), dim=-1))
    scenes = torch.cat(scene_chunks)
    del gray, feature_cache, scene_chunks
    saved = {"schema": "cleave_prototype_build_v1", "utc": utc(), "contract": contract,
             "training_ids_sha256": digest([str(x) for x in train["ids"]]),
             "persisted_norm417_sha256": tensor_sha(bank["norm_417_all"]),
             "training_counts": torch.bincount(sid, minlength=5).tolist(), "banks": {}}
    for name, count, selected_core in (("core8", 8, True), ("all8", 8, False), ("all4", 4, False)):
        started = time.monotonic()
        u = torch.zeros(5, count, 417)
        routing = torch.zeros(5, count, 6144, dtype=torch.float16)
        members, cluster_counts = [], []
        for style in range(5):
            ids = bank["core_idx_per_style"][style].long() if selected_core else (sid == style).nonzero().flatten()
            x = F.normalize(features[ids], dim=-1)
            labels = kmeans(x, count, int(spec["seed"]) + style, int(spec["iterations"]))
            style_members = []
            counts = []
            for cluster in range(count):
                mask = labels == cluster
                # Match original empty-cluster fallback, recording the event explicitly.
                ids_cluster = ids[mask] if bool(mask.any()) else ids
                u[style, cluster] = features[ids_cluster].mean(dim=0)
                routing[style, cluster] = F.normalize(scenes[ids_cluster].mean(dim=0), dim=-1).half()
                style_members.append(ids_cluster.tolist())
                counts.append(int(mask.sum()))
            members.append(style_members)
            cluster_counts.append(counts)
        path = output / f"{name}.pt"
        if path.exists():
            raise FileExistsError(f"Unreceipted candidate bank: {path}")
        torch.save({"sub_scene": routing, "sub_raw417": u, "k_sub": count}, path)
        saved["banks"][name] = {"file": path.name, "sha256": sha(path), "bytes": path.stat().st_size,
                                "k": count, "uses_core_filter": selected_core, "build_seconds": time.monotonic() - started,
                                "cluster_counts": cluster_counts, "training_member_indices": members}
        print("BANK_BUILT", name, round(saved["banks"][name]["build_seconds"], 2), flush=True)
    # Route agreement and feature changes diagnose the fp16/reclustering reconstruction control.
    rebuilt = torch.load(output / "core8.pt", map_location="cpu", weights_only=False)
    pair_similarity = F.normalize(bank["sub_scene"].float(), dim=-1) @ F.normalize(rebuilt["sub_scene"].float(), dim=-1).transpose(1, 2)
    saved["core_reconstruction_scene_best_cosines"] = pair_similarity.amax(dim=2).tolist()
    saved["scope"] = ("Frozen-checkpoint bank compatibility only. Core8 controls persisted-fp16 clustering; "
                       "all8 removes Core filtering; all4 changes K. No claim about retrained checkpoint quality.")
    write(contract_path, saved)
    del features, scenes, bank, train
    gc.collect()
    return saved
