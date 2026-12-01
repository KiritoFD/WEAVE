"""Training-pair teacher ceiling probe and immutable V35 endpoint pool.

All teacher selection is global across a fixed source sample. This module never
uses formal test750 tasks or performs per-image referee cherry-picking.
"""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path

import torch

from exp.r4_recipe_tuning.checkpoint import atomic_json, atomic_torch_save, sha256_file
from exp.r4_recipe_tuning.continuation.runtime.assets import configured_paths, cpu_load, sha256_ids

HIGH_CONTENT = (0.60, 0.65, 0.72)
HIGH_STYLE = (1.00, 1.15, 1.25)


def paired_source_bootstrap(rows_a: list[dict], rows_b: list[dict], *, seed: int,
                           replicates: int = 2000) -> dict:
    """Paired source-cluster bootstrap with identical original pair identities."""
    import numpy as np

    by_a = {row["pair_row"]: row for row in rows_a}
    by_b = {row["pair_row"]: row for row in rows_b}
    if set(by_a) != set(by_b) or not by_a:
        raise ValueError("paired teacher endpoints must have identical nonempty pair rows")
    clusters: dict[int, list[int]] = {}
    for pair_row, row in by_a.items():
        clusters.setdefault(int(row["source_row"]), []).append(pair_row)
    sources = sorted(clusters)
    generator = np.random.default_rng(seed)
    metrics = ("dino_c", "dino_s", "target_top1", "source_lock", "lpips", "gray_l1", "oklab_mean_l1")
    samples = np.empty((replicates, len(metrics)), dtype=np.float64)
    for draw in range(replicates):
        chosen_sources = generator.choice(sources, size=len(sources), replace=True)
        selected_rows = [row for source in chosen_sources for row in clusters[int(source)]]
        for column, metric in enumerate(metrics):
            samples[draw, column] = np.mean([by_b[row][metric] - by_a[row][metric] for row in selected_rows])
    estimates = {metric: float(np.mean([by_b[row][metric] - by_a[row][metric] for row in by_a]))
                               for metric in metrics}
    intervals = {metric: [float(value) for value in np.quantile(samples[:, i], [.025, .975])]
                 for i, metric in enumerate(metrics)}
    return {"source_clusters": len(sources), "replicates": replicates,
            "estimates": estimates, "ci95": intervals,
            "supports_style_gain": intervals["dino_s"][0] > 0 or intervals["target_top1"][0] > 0}


def validate_pool(train: dict, pairs: dict) -> dict:
    src, tid = pairs["src"].long(), pairs["tid"].long()
    same = pairs["same"].bool()
    if src.ndim != 1 or tid.shape != src.shape or same.shape != src.shape:
        raise ValueError("teacher source/target/same rows differ")
    if bool(((src < 0) | (src >= len(train["ids"]))).any()) or bool(((tid < 0) | (tid >= 5)).any()):
        raise ValueError("teacher pair index is out of train or target-style bounds")
    cells = torch.bincount(src * 5 + tid, minlength=len(train["ids"]) * 5).reshape(-1, 5)
    used = cells.sum(1) > 0
    if not bool((cells[used] == 1).all()):
        raise ValueError("teacher pool must have one row per source-target cell")
    if not torch.equal(same, train["sid"][src].long() == tid):
        raise ValueError("teacher same identity differs from train source/target IDs")
    for name in ("hiC", "hiS"):
        if tuple(pairs[name].shape) != (len(src), 4, 64, 64):
            raise ValueError(f"teacher endpoint {name} has incompatible shape")
    return {"pair_count": len(src), "source_count": int(used.sum()), "same_count": int(same.sum()),
            "cross_count": int((~same).sum()), "train_ids_sha256": sha256_ids(list(train["ids"])),
            "pair_index_sha256": hashlib.sha256(torch.stack((src, tid), 1).numpy().tobytes()).hexdigest()}


def select_balanced_cross_pairs(train: dict, pairs: dict, *, per_target: int = 60,
                                seed: int = 20261130) -> torch.Tensor:
    """Select unique cross pairs, exactly balanced over five target styles."""
    validate_pool(train, pairs)
    if per_target <= 0:
        raise ValueError("per_target must be positive")
    gen = torch.Generator().manual_seed(int(seed))
    chosen = []
    for target in range(5):
        eligible = ((~pairs["same"].bool()) & (pairs["tid"].long() == target)).nonzero().flatten()
        if len(eligible) < per_target:
            raise ValueError(f"target {target} has only {len(eligible)} cross pairs")
        chosen.append(eligible[torch.randperm(len(eligible), generator=gen)[:per_target]])
    rows = torch.cat(chosen)
    src, tid = pairs["src"].long()[rows], pairs["tid"].long()[rows]
    identity = torch.stack((src, tid), 1)
    if len(torch.unique(identity, dim=0)) != len(rows):
        raise ValueError("selected teacher diagnostic contains duplicate pairs")
    return rows


def pair_noise(pair_rows: torch.Tensor, shape: tuple[int, ...], seed: int) -> torch.Tensor:
    """Stable row-specific noise, identical across every teacher knob."""
    return torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(
        int(seed) + int(row) * 1009)) for row in pair_rows.tolist()])


def assemble_pool(train: dict, pairs: dict, rows: torch.Tensor, chunks: list[dict], contract: dict) -> dict:
    """Pure assembly/identity gate shared by the GPU builder and CPU tests."""
    rows = rows.cpu().long()
    expected = torch.arange(len(pairs["src"]))
    if not torch.equal(rows, expected):
        raise ValueError("full teacher chunks must cover the ordered original pair rows exactly")
    collected = {"hiC": [], "hiS": []}
    cursor = 0
    contract_sha = hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    for part in chunks:
        part_rows = part["rows"].cpu().long()
        if not torch.equal(part_rows, rows[cursor:cursor + len(part_rows)]):
            raise ValueError("teacher chunk order/identity has a gap or duplicate")
        if part.get("contract_sha256") != contract_sha:
            raise ValueError("teacher chunk was generated under a different contract")
        for key in ("hiC", "hiS"):
            if tuple(part[key].shape) != (len(part_rows), 4, 64, 64) or not bool(torch.isfinite(part[key]).all()):
                raise ValueError(f"teacher chunk endpoint {key} has wrong shape/nonfinite values")
            collected[key].append(part[key].cpu().half())
        cursor += len(part_rows)
    if cursor != len(rows):
        raise ValueError(f"teacher chunks cover {cursor} of {len(rows)} rows")
    result = {key: pairs[key][rows] for key in ("src", "tid", "same")}
    result.update({key: torch.cat(value) for key, value in collected.items()})
    result["recipe_hash"], result["contract"] = contract_sha, contract
    validate_pool(train, result)
    return result


def teacher_contract(root: Path, *, ecore_checkpoint: Path, pcore_checkpoint: Path,
                     schedule_variant: str, seed: int, pair_identity: dict) -> dict:
    paths = configured_paths(root)
    return {"schema_version": 1, "scope": "training-pair teacher experiment; not formal test750",
            "ecore_checkpoint": str(ecore_checkpoint), "ecore_sha256": sha256_file(ecore_checkpoint),
            "pcore_checkpoint": str(pcore_checkpoint), "pcore_sha256": sha256_file(pcore_checkpoint),
            "old_pool_sha256": sha256_file(paths["e_pool"]), "schedule_variant": schedule_variant,
            "seed": int(seed), "pair_identity": pair_identity,
            "noise_contract": "CPU row generator(seed + pair_row*1009), reused across knobs",
            "old_teacher_noise": "not stored in old pool; no matched old/new noise claim",
            "decoder": "S10", "solver": "six-step V35 dpm2m", "A3": "class (alpha_y=1, alpha_c=1)",
            "endpoint_storage": "scaled FP16 latent"}


def _free_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.inference_mode()
def generate_pool(root: Path, *, rows: torch.Tensor, high_c: float, high_s: float,
                  output: Path, ecore_checkpoint: Path, pcore_checkpoint: Path,
                  schedule_variant: str = "legacy", seed: int = 20261130,
                  device: str = "cuda:0", batch_size: int = 16, should_stop=None) -> dict:
    """Build a new 7500-row E teacher pool from V35 E->A3->P endpoints.

    `rows` must be the original 1500-source x 5-target row list. Same rows retain
    source latent endpoints; cross rows are generated at two global strengths.
    The old pool path is never opened for writing.
    """
    from exp.r4_recipe_tuning.runtime.inference import schedule_variants
    from exp.v20.slf_flow import project_latent_y16_lcn
    from exp.v27_single.bare_q32 import load_cache
    from exp.v32_nodino.build_cnx_assets import build_or_load_cnx_assets
    from exp.v32_nodino.cnx_layout import match_cnx_k8_submode
    from exp.v33_semantic_control.models import integrate_v33_trajectory
    from exp.v35_final import build_pcore_startpoint
    from exp.v35_final.common import load_v32_ecore_and_priors, load_pcore_v35
    from src.utils import load_s10_decoder

    if high_c not in HIGH_CONTENT or high_s not in HIGH_STYLE:
        raise ValueError("teacher high-C/high-S levels must come from the preregistered global grid")
    root, output = root.resolve(), output.resolve()
    paths = configured_paths(root)
    v18 = load_cache(paths["ccf_pool"])
    pairs = cpu_load(paths["e_pool"])
    train = v18["train"]
    identity = validate_pool(train, pairs)
    rows = rows.cpu().long()
    contract = teacher_contract(root, ecore_checkpoint=ecore_checkpoint, pcore_checkpoint=pcore_checkpoint,
                                schedule_variant=schedule_variant, seed=seed, pair_identity=identity)
    contract.update(high_c=float(high_c), high_s=float(high_s), rows_sha256=hashlib.sha256(rows.numpy().tobytes()).hexdigest(),
                    row_count=len(rows), ecore_init_sha256=sha256_file(ecore_checkpoint),
                    pcore_init_sha256=sha256_file(pcore_checkpoint))
    output.mkdir(parents=True, exist_ok=True)
    final = output / "pool_V35_r4.pt"
    stamp = output / "contract.json"
    if stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")) != contract:
        raise ValueError("existing V35 teacher output directory has a different immutable contract")
    if final.exists():
        saved = cpu_load(final)
        if saved.get("contract") != contract:
            raise ValueError("existing V35 teacher pool contract mismatch")
        return {"path": str(final), "sha256": sha256_file(final), "reused": True, "contract": contract}
    atomic_json(stamp, contract)
    variants = schedule_variants()
    if schedule_variant not in variants:
        raise ValueError(f"unknown schedule variant {schedule_variant}")
    assets = build_or_load_cnx_assets(device=device)
    pcore, _ = load_pcore_v35(pcore_checkpoint, device=device)
    ecore, raw_stats, priors_ec, priors_a = load_v32_ecore_and_priors(device=device, checkpoint=ecore_checkpoint)
    # The teacher model consumes/returns scaled latents. S10 is reserved for
    # the subsequent quality probe; it is not part of the generator target.
    stiefel, bank = assets["stiefel"], assets["bank"]
    schedule = variants[schedule_variant]
    chunks = []
    temp = output / "chunks"
    temp.mkdir(exist_ok=True)
    try:
        for start in range(0, len(rows), batch_size):
            if should_stop is not None and should_stop():
                raise InterruptedError("V35 full teacher generation interrupted at batch boundary")
            stop = min(start + batch_size, len(rows))
            chunk_path = temp / f"batch_{start:05d}.pt"
            selected = rows[start:stop]
            if chunk_path.is_file():
                chunk = cpu_load(chunk_path)
                if not torch.equal(chunk["rows"], selected) or chunk["contract_sha256"] != hashlib.sha256(
                        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest():
                    raise ValueError("teacher generation resume chunk identity/contract mismatch")
            else:
                src_idx = pairs["src"][selected].long()
                tid = pairs["tid"][selected].long().to(device)
                same = pairs["same"][selected].bool()
                source = train["z"][src_idx].to(device).float()
                noise = pair_noise(selected, tuple(source.shape[1:]), seed).to(device)
                c64 = train["c_64"][src_idx].to(device).float()
                q32 = stiefel["train"]["q32"][src_idx].to(device).float()
                cnx_gray = stiefel["train"]["cnx_gray"][src_idx].to(device).float()
                endpoints = {}
                for level in (high_c, high_s):
                    kw = dict(schedule(level)); lam = float(kw.pop("draft_lambda", .75))
                    draft = ecore(source, c64, q32, tid, torch.full((len(src_idx),), lam, device=device),
                                  raw_stats, priors_ec, noise=noise).half().float()
                    startpoint = build_pcore_startpoint(draft, tid, priors_a, alpha_y=1., alpha_c=1.)
                    style = match_cnx_k8_submode(cnx_gray, tid, bank)
                    y16 = project_latent_y16_lcn(source, v18["luma_proj"]["w"].to(device).float(),
                                                 v18["luma_proj"]["b"].to(device).float())
                    endpoint = integrate_v33_trajectory(pcore, startpoint, noise, y16, q32, tid, style,
                                                       steps=6, solver="dpm2m", **kw).cpu().half()
                    endpoint[same] = train["z"][src_idx[same.cpu()]].half()
                    endpoints["hiC" if level == high_c else "hiS"] = endpoint
                chunk = {"rows": selected, "contract_sha256": hashlib.sha256(
                    json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                    **endpoints}
                atomic_torch_save(chunk_path, chunk)
            chunks.append(chunk)
        result = assemble_pool(train, pairs, rows, chunks, contract)
        if any(len(result[key]) != 7500 for key in ("src", "tid", "same", "hiC", "hiS")):
            raise ValueError("generated V35 endpoint pool is not the complete 7500-row contract")
        atomic_torch_save(final, result)
        for path in temp.glob("batch_*.pt"):
            path.unlink()
        temp.rmdir()
    finally:
        del pcore, ecore, assets, raw_stats, priors_ec, priors_a
        _free_cuda()
    return {"path": str(final), "sha256": sha256_file(final), "reused": False, "contract": contract}


@torch.inference_mode()
def generate_probe(root: Path, *, ecore_checkpoint: Path, pcore_checkpoint: Path,
                   output: Path, schedule_variant="legacy", seed=20261130,
                   per_target=60, batch_size=8, device="cuda:0", should_stop=None) -> dict:
    """Generate six global-rule endpoints for the 300-pair ceiling probe."""
    from exp.r4_recipe_tuning.runtime.inference import schedule_variants
    from exp.v20.slf_flow import project_latent_y16_lcn
    from exp.v27_single.bare_q32 import load_cache
    from exp.v32_nodino.build_cnx_assets import build_or_load_cnx_assets
    from exp.v32_nodino.cnx_layout import match_cnx_k8_submode
    from exp.v33_semantic_control.models import integrate_v33_trajectory
    from exp.v35_final import build_pcore_startpoint
    from exp.v35_final.common import load_v32_ecore_and_priors, load_pcore_v35

    root, output = root.resolve(), output.resolve()
    paths = configured_paths(root)
    v18 = load_cache(paths["ccf_pool"])
    train, pairs = v18["train"], cpu_load(paths["e_pool"])
    identity = validate_pool(train, pairs)
    rows = select_balanced_cross_pairs(train, pairs, per_target=per_target, seed=seed)
    contract = teacher_contract(root, ecore_checkpoint=ecore_checkpoint, pcore_checkpoint=pcore_checkpoint,
                                schedule_variant=schedule_variant, seed=seed, pair_identity=identity)
    contract.update(scope="300 cross training pairs; six preregistered global endpoints; not test750",
                    selected_rows=rows.tolist(), rows_sha256=hashlib.sha256(rows.numpy().tobytes()).hexdigest(),
                    high_content_grid=list(HIGH_CONTENT), high_style_grid=list(HIGH_STYLE),
                    batch_size=int(batch_size))
    output.mkdir(parents=True, exist_ok=True)
    stamp = output / "probe_contract.json"
    if stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")) != contract:
        raise ValueError("existing teacher probe directory belongs to another pair/checkpoint contract")
    atomic_json(stamp, contract)
    variants = schedule_variants()
    if schedule_variant not in variants:
        raise ValueError(f"unknown schedule variant {schedule_variant}")
    assets = build_or_load_cnx_assets(device=device)
    pcore, _ = load_pcore_v35(pcore_checkpoint, device=device)
    ecore, raw_stats, priors_ec, priors_a = load_v32_ecore_and_priors(device=device, checkpoint=ecore_checkpoint)
    stiefel, bank = assets["stiefel"], assets["bank"]
    schedule = variants[schedule_variant]
    result = {}
    try:
        for label, levels in (("hiC", HIGH_CONTENT), ("hiS", HIGH_STYLE)):
            for level in levels:
                endpoint_path = output / f"{label}_s{int(round(level*100)):03d}.pt"
                if endpoint_path.is_file():
                    saved = cpu_load(endpoint_path)
                    if not torch.equal(saved["pair_rows"], rows) or saved["contract"] != contract:
                        raise ValueError(f"cached teacher probe endpoint identity mismatch: {endpoint_path}")
                    result[f"{label}_{level:.2f}"] = endpoint_path
                    continue
                chunks = []
                for start in range(0, len(rows), batch_size):
                    if should_stop is not None and should_stop():
                        raise InterruptedError("teacher probe interrupted at batch boundary")
                    selected = rows[start:start + batch_size]
                    src_idx = pairs["src"][selected].long()
                    tid = pairs["tid"][selected].long().to(device)
                    source = train["z"][src_idx].to(device).float()
                    noise = pair_noise(selected, tuple(source.shape[1:]), seed).to(device)
                    lam = float(schedule(level).get("draft_lambda", .75))
                    draft = ecore(source, train["c_64"][src_idx].to(device).float(),
                                  stiefel["train"]["q32"][src_idx].to(device).float(), tid,
                                  torch.full((len(src_idx),), lam, device=device), raw_stats, priors_ec,
                                  noise=noise).half().float()
                    startpoint = build_pcore_startpoint(draft, tid, priors_a, alpha_y=1., alpha_c=1.)
                    style = match_cnx_k8_submode(stiefel["train"]["cnx_gray"][src_idx].to(device).float(), tid, bank)
                    y16 = project_latent_y16_lcn(source, v18["luma_proj"]["w"].to(device).float(),
                                                 v18["luma_proj"]["b"].to(device).float())
                    kw = dict(schedule(level)); kw.pop("draft_lambda", None)
                    endpoint = integrate_v33_trajectory(pcore, startpoint, noise, y16,
                        stiefel["train"]["q32"][src_idx].to(device).float(), tid, style,
                        steps=6, solver="dpm2m", **kw).cpu().half()
                    chunks.append(endpoint)
                latent = torch.cat(chunks)
                if tuple(latent.shape) != (len(rows), 4, 64, 64) or not bool(torch.isfinite(latent).all()):
                    raise ValueError(f"invalid teacher probe endpoint {label} {level}")
                atomic_torch_save(endpoint_path, {"pair_rows": rows, "latent": latent,
                                                 "contract": contract, "kind": label, "level": level})
                result[f"{label}_{level:.2f}"] = endpoint_path
    finally:
        del pcore, ecore, assets, raw_stats, priors_ec, priors_a
        _free_cuda()
    return {"contract": contract, "endpoints": {key: str(path) for key, path in result.items()}}


@torch.inference_mode()
def audit_probe(root: Path, *, rows: torch.Tensor, endpoints: dict[str, Path], output: Path,
                seed: int = 20261130, device: str = "cuda:0", batch_size: int = 8) -> dict:
    """Score six generated and two historical endpoint sets on identical pairs.

    Quality rows are training-source diagnostics only. Per-target C/S/top1, source
    lock, LPIPS, grayscale structure, color shift and paired bootstrap CIs are
    recorded. Global choice is made by aggregated evidence, never per pair.
    """
    import numpy as np
    from PIL import Image
    from src.utils import FeatureStack, decode_s10, load_s10_decoder, reference_bank
    from src.utils.features import STYLES
    from src.utils.structure import rgb_to_gray, rgb_to_oklab

    root, output = root.resolve(), output.resolve()
    paths = configured_paths(root)
    v18 = cpu_load(paths["ccf_pool"]); train, pairs = v18["train"], cpu_load(paths["e_pool"])
    identity = validate_pool(train, pairs)
    rows = rows.cpu().long()
    if rows.numel() == 0 or len(rows.unique()) != len(rows):
        raise ValueError("probe audit requires nonempty unique source-target rows")
    sets = {"old_hiC": pairs["hiC"][rows].half(), "old_hiS": pairs["hiS"][rows].half()}
    for key, path in endpoints.items():
        saved = cpu_load(path)
        if not torch.equal(saved["pair_rows"], rows):
            raise ValueError(f"new teacher endpoint rows differ from probe rows: {key}")
        sets[key] = saved["latent"].half()
    source = train["z"][pairs["src"][rows].long()].float()
    tid = pairs["tid"][rows].long()
    sid = train["sid"][pairs["src"][rows].long()].long()
    task_ids = [f"train-{int(source_row)}-target-{int(target)}" for source_row, target in
                zip(pairs["src"][rows].tolist(), tid.tolist())]
    refs = json.loads((root / "eval_protocol/references_v1.json").read_text(encoding="utf-8"))["references"]
    stack, bank, decoder = FeatureStack(device), reference_bank(device), load_s10_decoder(device)
    proto = stack.csd_prototypes
    ref_stems = {name: [item["stem"] for item in values] for name, values in refs.items()}
    output_rows = {name: [] for name in sets}
    try:
        for start in range(0, len(rows), batch_size):
            stop = min(start + batch_size, len(rows)); src_rgb = decode_s10(
                decoder, source[start:stop].to(device), batch=batch_size, output_cpu=False).clamp(0, 1)
            src_u8 = src_rgb.mul(255).round().byte().cpu()
            src_pil = [Image.fromarray(x.permute(1, 2, 0).numpy(), "RGB") for x in src_u8]
            src_feats = stack.extract(src_pil, batch=batch_size)
            for name, values in sets.items():
                rgb = decode_s10(decoder, values[start:stop].to(device).float(), batch=batch_size,
                                 output_cpu=False).clamp(0, 1)
                u8 = rgb.mul(255).round().byte().cpu()
                pils = [Image.fromarray(x.permute(1, 2, 0).numpy(), "RGB") for x in u8]
                feats = stack.extract(pils, batch=batch_size)
                dino = feats["dino"].float()
                score_by_target = []
                for style, reference in zip(STYLES, bank["dino"]):
                    sims = dino @ reference.T
                    stems = ref_stems[style]
                    for i, source_index in enumerate(range(start, stop)):
                        stem = train["ids"][int(pairs["src"][rows[source_index]])].split("__")[-1]
                        if stem in stems:
                            sims[i, stems.index(stem)] = -1e9
                    score_by_target.append(sims.max(1).values)
                dino_scores = torch.stack(score_by_target, dim=1).cpu()
                csd_scores = np.asarray(feats["csd"]) @ proto.T
                clip_scores = (feats["clip"].float() @ bank["clip"].T).cpu()
                lpips = stack.lpips_vs(u8, src_rgb, batch=batch_size).cpu()
                gray_delta = (rgb_to_gray(rgb) - rgb_to_gray(src_rgb)).abs().mean((1, 2, 3)).cpu()
                color_delta = (rgb_to_oklab(rgb).mean((2, 3)) - rgb_to_oklab(src_rgb).mean((2, 3))).abs().mean(1).cpu()
                for local, index in enumerate(range(start, stop)):
                    target, source_style = int(tid[index]), int(sid[index]); prediction = int(csd_scores[local].argmax())
                    stem = train["ids"][int(pairs["src"][rows[index]])].split("__")[-1]
                    output_rows[name].append({"pair_row": int(rows[index]), "source_row": int(pairs["src"][rows[index]]),
                        "task_id": task_ids[index],
                        "src_stem": stem, "source_sid": source_style, "target_sid": target,
                        "dino_c": float((feats["dino"][local] * src_feats["dino"][local]).sum()),
                        "dino_s": float(dino_scores[local, target]), "target_top1": int(prediction == target),
                        "source_lock": int(prediction == source_style), "lpips": float(lpips[local]),
                        "gray_l1": float(gray_delta[local]), "oklab_mean_l1": float(color_delta[local]),
                        "clip_s": float(clip_scores[local, target]), "csd_scores": csd_scores[local].tolist()})
        # Paired bootstrap keeps the same source rows aligned across endpoint rules.
        summaries = {}
        for name, result_rows in output_rows.items():
            summaries[name] = {"rows": result_rows, "dino_c": float(np.mean([r["dino_c"] for r in result_rows])),
                "dino_s": float(np.mean([r["dino_s"] for r in result_rows])),
                "target_top1": float(np.mean([r["target_top1"] for r in result_rows])),
                "source_lock": float(np.mean([r["source_lock"] for r in result_rows])),
                "lpips": float(np.mean([r["lpips"] for r in result_rows])),
                "gray_l1": float(np.mean([r["gray_l1"] for r in result_rows])),
                "oklab_mean_l1": float(np.mean([r["oklab_mean_l1"] for r in result_rows]))}
        if set(summaries) != {"old_hiC", "old_hiS"} | set(endpoints):
            raise ValueError("teacher probe did not score all declared endpoint sets")
        # Selection is a single global pair of strength rules. This is only a
        # candidate-building decision; downstream training still compares old pool.
        candidates = []
        paired = {}
        for c in HIGH_CONTENT:
            ck = f"hiC_{c:.2f}"; old = summaries["old_hiC"]; new = summaries[ck]
            paired[ck] = paired_source_bootstrap(output_rows["old_hiC"], output_rows[ck], seed=seed + int(c * 1000))
            candidates.append({"role": "hiC", "endpoint": ck, "level": c,
                "dc": new["dino_c"] - old["dino_c"], "ds": new["dino_s"] - old["dino_s"],
                "top1": new["target_top1"] - old["target_top1"], "lpips": new["lpips"] - old["lpips"],
                "guard": new["source_lock"] <= old["source_lock"] + .02,
                "paired_bootstrap": paired[ck]})
        c_choices = [x for x in candidates if x["guard"] and x["dc"] >= -.01
                     and paired[x["endpoint"]]["supports_style_gain"]]
        chosen_c = max(c_choices, key=lambda x: (x["ds"] + .5*x["top1"] - .25*x["lpips"], x["endpoint"])) if c_choices else None
        s_candidates = []
        for level in HIGH_STYLE:
            key = f"hiS_{level:.2f}"; new = summaries[key]; old = summaries["old_hiS"]
            paired[key] = paired_source_bootstrap(output_rows["old_hiS"], output_rows[key], seed=seed + 5000 + int(level * 1000))
            s_candidates.append({"role": "hiS", "endpoint": key, "level": level,
                "dc": new["dino_c"] - old["dino_c"], "ds": new["dino_s"] - old["dino_s"],
                "top1": new["target_top1"] - old["target_top1"], "lpips": new["lpips"] - old["lpips"],
                "guard": new["source_lock"] <= old["source_lock"] + .02,
                "paired_bootstrap": paired[key]})
        s_choices = [x for x in s_candidates if x["guard"] and x["dc"] >= -.03
                     and paired[x["endpoint"]]["supports_style_gain"]]
        chosen_s = max(s_choices, key=lambda x: (x["ds"] + .5*x["top1"] - .25*x["lpips"], x["endpoint"])) if s_choices else None
        payload = {"schema_version": 1, "scope": "train-only teacher ceiling probe; global rule choice",
            "seed": seed, "pair_rows": rows.tolist(), "pair_identity": identity,
            "summaries": {k: {m: v for m, v in s.items() if m != "rows"} for k,s in summaries.items()},
            "per_task": output_rows, "candidate_comparisons": candidates+s_candidates,
            "selection": {"chosen_hiC": chosen_c, "chosen_hiS": chosen_s,
                          "rule": "one global strength per endpoint; C/LPIPS/source-lock guards; not per-row referee selection"},
            "paired_bootstrap": {}}
        # Source is the resampling cluster and style is held in each row.
        for role, old_key in (("hiC", "old_hiC"), ("hiS", "old_hiS")):
            chosen = chosen_c if role == "hiC" else chosen_s
            if not chosen:
                payload["paired_bootstrap"][role] = {"supported": False, "reason": "no candidate passes preregistered guards"}
                continue
            payload["paired_bootstrap"][role] = paired[chosen["endpoint"]]
        atomic_json(output, payload)
        return {"report": str(output), "selection": payload["selection"], "summaries": payload["summaries"],
                "paired_bootstrap": payload["paired_bootstrap"]}
    finally:
        del stack, bank, decoder
        _free_cuda()
