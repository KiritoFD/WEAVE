"""Generate and score frozen-cache Holdout-750 for the aligned P-Core experiment."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.eval.metrics import enrich_rows, summarize_rows
from src.utils.png_storage import png_filename
from src.utils.raw_io import PNGWriter
from src.utils.protocol import canonical_pid
from src.utils.runtime import REPO, read_json, save_json, sha256_file, utc

DEFAULT_CONFIG = REPO / "runs/p_2b_aligned_10h_20261212/holdout_config.json"
LEGACY_ROOT = REPO / "runs/holdout_20261212"
STYLES = ("Early_Renaissance", "Impressionism", "Minimalism", "Rococo", "Ukiyo_e")
EXPECTED_P00 = "cb7dbaaef610309452ec48a95b50a1153405920880eb61408abb33243effbd16"


def _load_holdout(spec_path: Path, cache_path: Path, stiefel_path: Path) -> dict:
    spec = torch.load(spec_path, map_location="cpu", weights_only=False, mmap=True)
    cache = torch.load(cache_path, map_location="cpu", weights_only=False, mmap=True)
    stiefel = torch.load(stiefel_path, map_location="cpu", weights_only=False, mmap=True)
    tasks, source_idx = spec["tasks"], spec["src_idx"].long()
    if len(tasks) != 750 or len({task["task_id"] for task in tasks}) != 750:
        raise ValueError("Frozen Holdout-750 must have 750 distinct tasks")
    if len(source_idx) != 150 or len(set(source_idx.tolist())) != 150:
        raise ValueError("Frozen Holdout-750 must select 150 unique sources")
    source_set, ref_set = set(source_idx.tolist()), set(spec["ref_idx"].long().tolist())
    if source_set & ref_set:
        raise ValueError("Holdout source and reference banks must be disjoint by item")
    if tuple(spec["src_u8"].shape) != (150, 3, 512, 512) or spec["src_u8"].dtype != torch.uint8:
        raise ValueError("Frozen Holdout source RGB must be uint8 (150,3,512,512)")
    if len({task["source_pos"] for task in tasks}) != 150:
        raise ValueError("Holdout tasks must cover exactly 150 sources")
    if sum(task["source_style_id"] != task["target_style_id"] for task in tasks) != 600:
        raise ValueError("Frozen Holdout-750 must contain Cross600 + Same150")
    for source_pos in range(150):
        group = [task for task in tasks if task["source_pos"] == source_pos]
        if len(group) != 5 or {task["target_style_id"] for task in group} != set(range(5)):
            raise ValueError(f"Source position {source_pos} must have all five target styles")
    ho = cache["holdout"]
    if tuple(ho["z"].shape) != (300, 4, 64, 64) or tuple(ho["c_64"].shape) != (300, 4, 64, 64):
        raise ValueError("V18 latent and structure caches differ from the frozen 300-item holdout")
    if tuple(stiefel["holdout"]["q32"].shape) != (300, 32, 16, 16):
        raise ValueError("Stiefel cache holdout Q32 differs from the frozen 300-item holdout")
    for task in tasks:
        source_pos = task["source_pos"]
        if task["orig_holdout_idx"] != int(source_idx[source_pos]):
            raise ValueError(f"Frozen task-to-source index mismatch: {task['task_id']}")
        if task["source_style_id"] != int(ho["sid"][source_idx[source_pos]]):
            raise ValueError(f"Frozen task-to-source style mismatch: {task['task_id']}")
    train_pids = {canonical_pid(value) for value in cache["train"]["ids"]}
    source_pids = {canonical_pid(ho["ids"][index]) for index in source_idx.tolist()}
    if source_pids & train_pids:
        raise ValueError("Holdout source works overlap the P-Core training works")
    return {"spec": spec, "cache": cache, "stiefel": stiefel,
            "tasks": tasks, "source_idx": source_idx}


def _source_noise(seed: int, source_ids: list[str]) -> torch.Tensor:
    base = torch.Generator().manual_seed(seed)
    bank = torch.randn((750, 4, 64, 64), generator=base)
    tasks = read_json(REPO / "eval_protocol/tasks_750.json")["tasks"]
    by_stem = {task["source_stem"]: index for index, task in enumerate(tasks)}
    return torch.stack([bank[by_stem[source_id]] for source_id in source_ids])


def _task_noise(seed: int, count: int) -> torch.Tensor:
    return torch.randn((count, 4, 64, 64), generator=torch.Generator().manual_seed(seed))


def _lpips_reference01(rgb: torch.Tensor) -> torch.Tensor:
    if rgb.dtype == torch.uint8:
        return rgb.float().div(255.0)
    if not rgb.is_floating_point() or bool((rgb < 0).any()) or bool((rgb > 1).any()):
        raise ValueError("LPIPS reference must be uint8 RGB or float RGB01")
    return rgb.float()


def _read_raw_ids(raw_dir: Path, tasks: list[dict]) -> tuple[list[str], Path, dict[str, str]]:
    meta_path = raw_dir / "meta.json"
    meta = read_json(meta_path)
    task_ids = [task["task_id"] for task in tasks]
    if "batches" in meta:
        manifest_ids = [task_id for batch in meta["batches"] for task_id in batch["ids"]]
        png_root = Path(meta["png_dir"]) if "png_dir" in meta else raw_dir
        png_root = png_root if png_root.is_absolute() else raw_dir / png_root
        if any(len(batch["pixel_sha256"]) != len(batch["ids"]) for batch in meta["batches"]):
            raise ValueError(f"Raw PNG manifest hashes differ from its task ID count: {raw_dir}")
        hashes = {task_id: digest for batch in meta["batches"]
                  for task_id, digest in zip(batch["ids"], batch["pixel_sha256"])}
    else:
        manifest_ids = task_ids
        png_root = raw_dir
        hashes = {}
        if meta["n"] != 750:
            raise ValueError(f"Legacy Holdout raw output has wrong task count: {raw_dir}")
    if manifest_ids != task_ids:
        raise ValueError(f"Raw image task order differs from the frozen Holdout-750 contract: {raw_dir}")
    for task_id in task_ids:
        if not (png_root / png_filename(task_id)).is_file():
            raise FileNotFoundError(f"Missing Holdout image for {task_id}: {png_root}")
    return task_ids, png_root, hashes


def _score_raw(raw_dir: Path, output_dir: Path, loaded: dict, stack, device: str,
               *, micro_batch: int) -> dict:
    spec, tasks = loaded["spec"], loaded["tasks"]
    task_ids, png_root, expected_hashes = _read_raw_ids(raw_dir, tasks)
    output_path = output_dir / "eval.json"
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite a scored Holdout result: {output_path}")
    task_by_id = {task["task_id"]: task for task in tasks}
    ref_dino = [value.to(device) for value in spec["ref_dino"]]
    ref_clip = spec["ref_clip"].to(device)
    source_rgb = spec["src_u8"]
    source_dino = spec["src_dino"].numpy()
    source_csd = spec["src_csd"].numpy()
    proto = spec["csd_proto"].to(device)
    rows = []
    for offset in range(0, len(task_ids), micro_batch):
        ids = task_ids[offset:offset + micro_batch]
        group = [task_by_id[task_id] for task_id in ids]
        images, pixels = [], []
        for task_id in ids:
            path = png_root / png_filename(task_id)
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
            expected = expected_hashes.get(task_id)
            if expected is not None and hashlib.sha256(rgb.tobytes()).hexdigest() != expected:
                raise ValueError(f"PNG pixel hash differs from its raw manifest: {path}")
            images.append(Image.fromarray(rgb))
            pixels.append(rgb)
        u8 = torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).contiguous()
        features = stack.extract(images, batch=micro_batch)
        dino, csd, clip = features["dino"], features["csd"], features["clip"]
        dino_scores = torch.stack(
            [(dino @ refs.T).max(1).values for refs in ref_dino], dim=1
        ).cpu().numpy()
        csd_scores = torch.as_tensor(csd, device=device) @ proto.T
        clip_scores = (clip @ ref_clip.T).cpu().numpy()
        positions = [task["source_pos"] for task in group]
        source_u8 = torch.stack([source_rgb[pos] for pos in positions])
        lpips = stack.lpips_vs(u8, _lpips_reference01(source_u8), batch=micro_batch).cpu().tolist()
        for i, task in enumerate(group):
            src_pos = task["source_pos"]
            src_style = task["source_style_id"]
            target = task["target_style_id"]
            score = csd_scores[i].cpu().numpy()
            predicted = int(score.argmax())
            rows.append({
                "task_id": task["task_id"], "src_stem": task["source_stem"],
                "src_style": task["source_style"], "tgt_style": task["target_style"],
                "src_style_id": src_style, "tgt_style_id": target, "is_cross": src_style != target,
                "pred_class": predicted, "style_scores_5": dino_scores[i].tolist(),
                "clip_scores_5": clip_scores[i].tolist(), "csd_scores_5": score.tolist(),
                "dino_s": float(dino_scores[i, target]),
                "dino_c": float(dino[i].cpu().numpy() @ source_dino[src_pos]),
                "lpips": float(lpips[i]), "target_top1": int(predicted == target),
                "target_margin": float(score[target] - np.delete(score, target).max()),
                "dT": float(score[target] - source_csd[src_pos] @ proto[target]),
            })
    rows = enrich_rows(rows, styles=STYLES, require_full=True)
    summary = summarize_rows(rows, styles=STYLES, require_full=True)
    _, png_root, _ = _read_raw_ids(raw_dir, tasks)
    digest = hashlib.sha256()
    for task_id in task_ids:
        path = png_root / png_filename(task_id)
        digest.update(task_id.encode())
        digest.update(path.read_bytes())
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {"n_total": len(rows), "n_cross": sum(row["is_cross"] for row in rows),
              "n_same": sum(not row["is_cross"] for row in rows), "rows": rows,
              "summary": summary, "task_ids": task_ids,
              "source_output_sha256": digest.hexdigest(),
              "lpips_protocol": "Generated uint8 RGB; reference RGB converted to RGB01",
              "scorer_code_sha256": {
                  str(path.relative_to(REPO)): sha256_file(path)
                  for path in (Path(__file__), REPO / "src/utils/features.py",
                               REPO / "src/eval/metrics.py")
              },
              "scored_utc": utc()}
    save_json(output_path, result)
    return result


def _validate_legacy_assets(loaded: dict) -> dict:
    measured = {}
    identity = None
    for path in sorted((LEGACY_ROOT / "measured").glob("*/eval.json")):
        record = read_json(path)
        rows = record["rows"]
        ids = [row["task_id"] for row in rows]
        if len(ids) != 750 or len(set(ids)) != 750:
            raise ValueError(f"Existing Holdout evaluation is incomplete: {path}")
        task_ids = [task["task_id"] for task in loaded["tasks"]]
        if ids != task_ids or any(
            row["src_stem"] != task["source_stem"]
            or row["src_style_id"] != task["source_style_id"]
            or row["tgt_style_id"] != task["target_style_id"]
            for row, task in zip(rows, loaded["tasks"])
        ):
            raise ValueError(f"Existing Holdout evaluation identity differs from frozen spec: {path}")
        if identity is None:
            identity = [(row["task_id"], row["src_stem"], row["src_style_id"], row["tgt_style_id"])
                        for row in rows]
        elif identity != [(row["task_id"], row["src_stem"], row["src_style_id"], row["tgt_style_id"])
                          for row in rows]:
            raise ValueError("Existing Holdout arms do not share identical source/task/target ordering")
        measured[path.parent.name] = record
    raw = {}
    for path in sorted((LEGACY_ROOT / "raw").glob("*/meta.json")):
        meta = read_json(path)
        pngs = list(path.parent.glob("*.png"))
        if meta["n"] != 750 or len(pngs) != 750:
            raise ValueError(f"Existing Holdout raw PNG set is incomplete: {path.parent}")
        _read_raw_ids(path.parent, loaded["tasks"])
        raw[path.parent.name] = meta
    return {"measured_arms": measured, "raw_arms": raw}


class _HoldoutPipeline:
    """Load only E-Core, S10, and K1 assets used by cached-latent Holdout."""

    def __init__(self, bundle_dir: Path, device: str):
        from exp.deploy_v35.bundle import load_s10b_from_file
        from exp.deploy_v35.torch_opt import FastS10BDecoder

        self.device = device
        self.pcore_dtype = torch.float16
        self.fast_ecore = None
        self.fast_s10 = FastS10BDecoder(load_s10b_from_file(bundle_dir / "s10b_decoder.pt", device),
                                        dtype=torch.float16, channels_last=True)
        self.fast_s10.eval().requires_grad_(False)
        self.priors_a = {key: value.to(device=device, dtype=torch.float32)
                         for key, value in torch.load(bundle_dir / "a3_priors.pt", map_location="cpu",
                                                      weights_only=False).items()}
        self.sub_raw417 = torch.load(bundle_dir / "k8_bank.pt", map_location="cpu",
                                     weights_only=False)["sub_raw417"].to(device=device, dtype=torch.float32)
        self.fast_pcore = None

    def install_pcore(self, pcore) -> None:
        from exp.deploy_v35.torch_opt import HoistedPCoreStep

        self.fast_pcore = HoistedPCoreStep(pcore, dtype=self.pcore_dtype).to(self.device)
        self.fast_pcore.eval().requires_grad_(False)

    def load_ecore(self, path: Path) -> None:
        from exp.v28_unified.student_models import build_student_model
        from exp.deploy_v35.torch_opt import FastECore

        ec_sv = torch.load(path, map_location="cpu", weights_only=False)
        raw_stats = ec_sv["raw_stats"].to(device=self.device, dtype=torch.float32)
        priors_ec = {key: value.to(device=self.device, dtype=torch.float32)
                     for key, value in ec_sv["priors"].items()}
        ecore = build_student_model(ec_sv.get("arch", "unet"), raw_stats.shape[-1], device=self.device)
        if "architecture_contract" in ec_sv:
            contract = ec_sv["architecture_contract"]
            ecore.source_gate_mode = contract["source_gate_mode"]
            ecore.spatial_route = contract["spatial_route"]
            ecore.chroma_scale = contract["chroma_scale"]
            ecore.noise_scale = contract["noise_scale"]
        ecore.load_state_dict(ec_sv["ema"], strict=True)
        self.fast_ecore = FastECore(ecore, raw_stats, priors_ec, dtype=self.pcore_dtype)
        self.fast_ecore.to(self.device).eval().requires_grad_(False)

    def _run_ecore(self, z_src, c64, q32, tid, lam, eps):
        lam_t = torch.full((len(tid),), float(lam), device=self.device, dtype=torch.float32)
        return self.fast_ecore(z_src, c64, q32, tid, lam_t, eps)

    def _decode_s10(self, latent):
        return self.fast_s10(latent)

    def _get_callable(self, name, batch, module):
        return module


def cpu_smoke(config_path: Path | None = None) -> dict:
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    config = read_json(config_path)
    if config.get("status") != "schedule_pending_sweep_lock_and_P11_checkpoint":
        _validate_config(config_path, config, check_checkpoints=False)
    spec_path = REPO / "runs/v34_frontier/holdout/holdout_750_spec.pt"
    cache_path = REPO / "runs/v18/cache/ccf_pool_cache.pt"
    stiefel_path = REPO / "runs/v32_nodino/cache/cnx_stiefel_cache.pt"
    loaded = _load_holdout(spec_path, cache_path, stiefel_path)
    legacy = _validate_legacy_assets(loaded)
    reference = _lpips_reference01(torch.full((1, 3, 2, 2), 255, dtype=torch.uint8))
    if float(reference.min()) != 1.0 or float(reference.max()) != 1.0:
        raise ValueError("LPIPS RGB255-to-RGB01 conversion smoke failed")
    with tempfile.TemporaryDirectory(prefix="weave-holdout-smoke-") as temp:
        writer = PNGWriter("cpu_smoke", Path(temp), kind="holdout_cpu_smoke", expected_tasks=2)
        writer.append(["smoke_0", "smoke_1"], torch.zeros(2, 3, 8, 8))
        manifest = writer.finish(contract="cpu-smoke")
        reloaded = read_json(manifest / "meta.json")
        image_path = manifest / "images" / png_filename("smoke_0")
        with Image.open(image_path) as image:
            image.load()
            if image.size != (8, 8) or image.mode != "RGB":
                raise ValueError("PNG writer CPU round-trip smoke failed")
        if len(reloaded["batches"]) != 1 or reloaded["batches"][0]["ids"] != ["smoke_0", "smoke_1"]:
            raise ValueError("PNG writer manifest smoke failed")
        new_ids, new_root, new_hashes = _read_raw_ids(
            manifest, [{"task_id": "smoke_0"}, {"task_id": "smoke_1"}])
        if new_ids != ["smoke_0", "smoke_1"] or new_root != manifest / "images" or len(new_hashes) != 2:
            raise ValueError("PNGWriter manifest scorer compatibility smoke failed")
        legacy_meta = {"n": 750}
        legacy_tasks = [{"task_id": f"ho_{index:04d}"} for index in range(750)]
        legacy_root = Path(temp) / "legacy"
        legacy_root.mkdir()
        save_json(legacy_root / "meta.json", legacy_meta)
        for task in legacy_tasks:
            Image.new("RGB", (2, 2)).save(legacy_root / f"{task['task_id']}.png")
        ids, png_root, hashes = _read_raw_ids(legacy_root, legacy_tasks)
        if ids != [task["task_id"] for task in legacy_tasks] or png_root != legacy_root or hashes:
            raise ValueError("Legacy root-level PNG writer compatibility smoke failed")
    p00 = torch.load(REPO / "runs/bundle_P00/pcore.pt", map_location="cpu",
                     weights_only=False, mmap=True)
    ec_sv = torch.load(REPO / "runs/bundle_P00/ecore.pt", map_location="cpu",
                       weights_only=False, mmap=True)
    if p00["cfg"]["total_params"] != 44_540_532 or p00["cfg"]["u_dim"] != 417:
        raise ValueError("Frozen P00 model architecture contract differs from the current weights")
    if ec_sv["arch"] != "unet" or not ec_sv["nodino"]:
        raise ValueError("Frozen E00 architecture contract differs from the P00-aligned inference bank")
    return {"status": "CPU_SMOKE_PASS", "holdout_tasks": 750, "cross": 600, "same": 150,
            "legacy_measured_arms": sorted(legacy["measured_arms"]),
            "legacy_raw_arms": sorted(legacy["raw_arms"]),
            "lpips_reference_max_from_255": float(reference.max()),
            "p00_weight_sha256": sha256_file(REPO / "runs/bundle_P00/pcore.pt"),
            "ecore_weight_sha256": sha256_file(REPO / "runs/bundle_P00/ecore.pt"),
            "gpu_initialized": torch.cuda.is_initialized(),
            "config_path": str(config_path) if config_path else None,
            "spec_sha256": sha256_file(spec_path)}


def _validate_config(config_path: Path, config: dict, arm_names: set[str] | None = None,
                     *, check_checkpoints: bool = True) -> tuple[dict, list[dict]]:
    for key in ("schema_version", "spec_path", "latent_cache", "stiefel_cache", "bundle_dir",
                "output_root", "device", "schedule", "arms", "asset_sha256"):
        config[key]
    if config["schema_version"] != 1:
        raise ValueError("Unsupported Holdout config schema")
    schedule = config["schedule"]
    for key in ("lambda_E", "tau0", "ws", "wc", "wsp", "rescale_phi", "gamma",
                "guidance_scale", "late_scale", "steps", "alpha_y", "alpha_c"):
        schedule[key]
    if schedule["lscale"] != 0.0:
        raise ValueError("K1+2B Holdout requires lscale=0")
    if schedule["steps"] != 6:
        raise ValueError("Holdout contract is frozen to the six-step midpoint-start solver")
    for name in ("spec", "latent_cache", "stiefel_cache", "pcore", "ecore",
                 "s10b_decoder", "k8_bank", "a3_priors"):
        digest = config["asset_sha256"][name]
        if len(digest) != 64 or digest != digest.lower():
            raise ValueError(f"asset SHA-256 must be lowercase: {name}")
    if config.get("status") != "frozen":
        raise ValueError("Holdout config must be marked frozen after the sweep and weights are fixed")
    if not check_checkpoints and config.get("status") != "frozen":
        raise ValueError("Scoring requires the same frozen config that generated the raw arm")
    arms = config["arms"]
    if not arms or len({arm["name"] for arm in arms}) != len(arms):
        raise ValueError("Holdout config needs distinct named P-Core arms")
    selected = arms if arm_names is None else [arm for arm in arms if arm["name"] in arm_names]
    if arm_names is not None and (not selected or {arm["name"] for arm in selected} != arm_names):
        raise ValueError(f"Requested arms do not match Holdout config: {sorted(arm_names)}")
    for arm in selected:
        for key in ("name", "checkpoint", "checkpoint_sha256"):
            arm[key]
        if check_checkpoints:
            checkpoint = Path(arm["checkpoint"])
            checkpoint = checkpoint if checkpoint.is_absolute() else REPO / checkpoint
            if not checkpoint.is_file() or sha256_file(checkpoint) != arm["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint missing or hash mismatch for {arm['name']}: {checkpoint}")
            arm["checkpoint"] = str(checkpoint.resolve())
            if arm["name"] == "P00" and arm["checkpoint_sha256"] != EXPECTED_P00:
                raise ValueError("P00 anchor differs from the registered 2026-12-12 P00 checkpoint")
    for key in ("spec_path", "latent_cache", "stiefel_cache", "bundle_dir", "output_root"):
        value = Path(config[key])
        config[key] = value if value.is_absolute() else REPO / value
        if key != "output_root" and not config[key].is_file() and not config[key].is_dir():
            raise FileNotFoundError(config[key])
    if not config["bundle_dir"].is_dir():
        raise NotADirectoryError(config["bundle_dir"])
    bundle = config["bundle_dir"]
    for name, filename in (("pcore", "pcore.pt"), ("ecore", "ecore.pt"),
                           ("s10b_decoder", "s10b_decoder.pt"),
                           ("k8_bank", "k8_bank.pt"), ("a3_priors", "a3_priors.pt")):
        expected = config["asset_sha256"][name]
        if sha256_file(bundle / filename) != expected:
            raise ValueError(f"Pinned inference asset differs from the Holdout config: {name}")
    for name in ("spec_path", "latent_cache", "stiefel_cache"):
        if sha256_file(config[name]) != config["asset_sha256"][name]:
            raise ValueError(f"Frozen Holdout input SHA-256 differs: {name}")
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    return config, selected


def generate(config_path: Path, arm_names: list[str]) -> None:
    from exp.deploy_v35.bundle import load_pcore_from_file
    from exp.v20.slf_flow import project_latent_y16_lcn
    from exp.v35_final.common import build_pcore_startpoint
    from src.eval.aligned_experiment.sweep import integrate_k1_nostruct
    from src.utils.protocol import EVAL_SEED
    from src.utils.vae import decode_s10

    config = read_json(config_path)
    if not arm_names or len(set(arm_names)) != len(arm_names):
        raise ValueError("Pass distinct P-Core arm names to generate")
    if read_json(config_path).get("status") != "frozen":
        raise ValueError("Complete the sweep selection and P11 checkpoint hash before Holdout generation")
    config, selected = _validate_config(config_path, config, set(arm_names))
    loaded = _load_holdout(config["spec_path"], config["latent_cache"], config["stiefel_cache"])
    pipeline = _HoldoutPipeline(config["bundle_dir"], config["device"])
    schedule = config["schedule"]
    cache, source_idx = loaded["cache"], loaded["source_idx"]
    ho = cache["holdout"]
    z_src = ho["z"][source_idx].float()
    c64_src = ho["c_64"][source_idx].float()
    q32_src = loaded["stiefel"]["holdout"]["q32"][source_idx].float()
    y16_src = project_latent_y16_lcn(
        z_src, cache["luma_proj"]["w"].float(), cache["luma_proj"]["b"].float())
    eps_src = torch.randn(z_src.shape, generator=torch.Generator().manual_seed(EVAL_SEED + 777))
    tasks = loaded["tasks"]
    source_positions = torch.tensor([task["source_pos"] for task in tasks], dtype=torch.long)
    targets = torch.tensor([task["target_style_id"] for task in tasks], dtype=torch.long)
    output_root = config["output_root"] / "raw"
    config_sha = sha256_file(config_path)
    for arm in selected:
        checkpoint = Path(arm["checkpoint"])
        if sha256_file(checkpoint) != arm["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed after Holdout preflight: {checkpoint}")
        raw_dir = output_root / arm["name"]
        meta_path = raw_dir / "meta.json"
        if meta_path.exists():
            meta = read_json(meta_path)
            identity_matches = (meta["config_sha256"] == config_sha
                                and meta["checkpoint_sha256"] == arm["checkpoint_sha256"])
            if not identity_matches:
                raise ValueError(f"Existing Holdout arm identity differs: {raw_dir}")
            _read_raw_ids(raw_dir, tasks)
            continue
        pipeline.load_ecore(config["bundle_dir"] / "ecore.pt")
        pcore, _ = load_pcore_from_file(checkpoint, device=config["device"], dtype=torch.float32)
        pipeline.install_pcore(pcore)
        del pcore
        writer = PNGWriter(arm["name"], output_root, kind="aligned_holdout_750", expected_tasks=750)
        traces = []
        for offset in range(0, 750, 16):
            group = tasks[offset:offset + 16]
            sl = slice(offset, offset + len(group))
            source_pos = source_positions[sl]
            tid = targets[sl].to(config["device"])
            ze = pipeline._run_ecore(z_src[source_pos].to(config["device"]),
                c64_src[source_pos].to(config["device"]), q32_src[source_pos].to(config["device"]),
                tid, float(schedule["lambda_E"]), eps_src[source_pos].to(config["device"]))
            ze_start = build_pcore_startpoint(ze, tid, pipeline.priors_a,
                alpha_y=float(schedule["alpha_y"]), alpha_c=float(schedule["alpha_c"]))
            k1 = pipeline.sub_raw417[tid].mean(dim=1)
            latent, trace = integrate_k1_nostruct(pipeline, ze_start,
                eps_src[source_pos].to(config["device"]), y16_src[source_pos].to(config["device"]),
                q32_src[source_pos].to(config["device"]), tid, k1,
                tau0=float(schedule["tau0"]), ws=float(schedule["ws"]), wc=float(schedule["wc"]),
                wsp=float(schedule["wsp"]), rescale_phi=float(schedule["rescale_phi"]),
                gamma=float(schedule["gamma"]), guidance_scale=float(schedule["guidance_scale"]),
                late_scale=float(schedule["late_scale"]), steps=int(schedule["steps"]))
            if traces and trace != traces[0]:
                raise ValueError("Canonical K1+2B solver trace changed across inference batches")
            traces.append(trace)
            rgb = decode_s10(pipeline.fast_s10.s10, latent, batch=64,
                             dtype=torch.float16, output_cpu=False).clamp(0.0, 1.0)
            writer.append([task["task_id"] for task in group], rgb)
        writer.finish(arm=arm["name"], schedule=schedule, solver_trace=traces[0],
            checkpoint=str(arm["checkpoint"]), checkpoint_sha256=arm["checkpoint_sha256"],
            config_sha256=config_sha, holdout_spec_sha256=sha256_file(config["spec_path"]),
            seed=EVAL_SEED + 777, routing="K1 arithmetic mean over frozen K8 sub_raw417",
            cfg_mode="2b_nostruct", holdout_identity="V18 work-disjoint Holdout-750")
        pipeline.fast_pcore = None
        pipeline.fast_ecore = None
        gc.collect()
        torch.cuda.empty_cache()
        del pipeline


def score(config_path: Path, raw_dirs: list[Path], *, device: str, micro_batch: int) -> None:
    config = read_json(config_path)
    config, arms = _validate_config(config_path, config, check_checkpoints=False)
    arms_by_name = {arm["name"]: arm for arm in arms}
    if micro_batch <= 0:
        raise ValueError("Referee microbatch must be positive")
    for raw_dir in raw_dirs:
        if not raw_dir.is_dir():
            raise NotADirectoryError(raw_dir)
    loaded = _load_holdout(config["spec_path"], config["latent_cache"], config["stiefel_cache"])
    from src.utils import FeatureStack

    stack = FeatureStack(device)
    config_sha = sha256_file(config_path)
    for raw_dir in raw_dirs:
        arm = raw_dir.name
        meta = read_json(raw_dir / "meta.json")
        if meta.get("kind") == "aligned_holdout_750":
            if arm not in arms_by_name or meta["arm"] != arm:
                raise ValueError(f"Raw Holdout arm is absent from its config: {raw_dir}")
            if meta["config_sha256"] != config_sha:
                raise ValueError(f"Raw Holdout config hash differs: {raw_dir}")
            if meta["checkpoint_sha256"] != arms_by_name[arm]["checkpoint_sha256"]:
                raise ValueError(f"Raw Holdout checkpoint hash differs: {raw_dir}")
            if meta["holdout_spec_sha256"] != config["asset_sha256"]["spec"]:
                raise ValueError(f"Raw Holdout spec hash differs: {raw_dir}")
        output = config["output_root"] / "measured" / arm
        eval_path = output / "eval.json"
        if eval_path.exists():
            raise FileExistsError(f"Refusing to overwrite a scored Holdout result: {eval_path}")
        record = _score_raw(raw_dir, output, loaded, stack, device, micro_batch=micro_batch)
        cross = [row for row in record["rows"] if row["is_cross"]]
        means = {name: sum(row[name] for row in cross) / len(cross)
                 for name in ("target_top1", "dino_c", "dino_s", "lpips")}
        print(f"[Holdout score] {arm} Cross600 Top1={means['target_top1']:.4f} "
              f"DINO-C={means['dino_c']:.4f} DINO-S={means['dino_s']:.4f} "
              f"LPIPS={means['lpips']:.4f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--smoke", action="store_true",
                        help="CPU-only frozen-contract, writer, and LPIPS-scale smoke")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--arms", nargs="*", default=[])
    parser.add_argument("--score-raw", nargs="*", type=Path, default=[])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--micro-batch", type=int, default=16)
    args = parser.parse_args()
    if args.smoke:
        print(json.dumps(cpu_smoke(args.config), ensure_ascii=False, indent=2))
        return
    if args.generate:
        generate(args.config, args.arms)
    if args.score:
        config = read_json(args.config)
        raw_dirs = args.score_raw or [Path(config["output_root"]) / "raw" / name for name in args.arms]
        score(args.config, raw_dirs, device=args.device, micro_batch=args.micro_batch)


if __name__ == "__main__":
    main()
