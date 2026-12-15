"""WEAVE evaluation: raw latents/images in, metrics and PNGs out.

Completely separate from src/infer. Consumes whatever src/infer stored, so
metrics can be recomputed without touching the GPU generation path. Runs on
CPU or a free GPU; the encoder/feature models are the only GPU need.
"""
from __future__ import annotations

from pathlib import Path
import json
import hashlib
import os
import sys
import time

import numpy as np
import torch

# NumPy 1.x <-> 2.x pickle unpickling compatibility for cached feature tensors
if not hasattr(np, "_core") and hasattr(np, "core"):
    sys.modules.setdefault("numpy._core", np.core)
    for _sub in ("multiarray", "umath", "numeric", "_multiarray_umath"):
        if hasattr(np.core, _sub):
            sys.modules.setdefault(f"numpy._core.{_sub}", getattr(np.core, _sub))

REPO = Path(__file__).resolve().parents[2]
STYLES = ["Early_Renaissance", "Impressionism", "Minimalism", "Rococo", "Ukiyo_e"]


def _image_groups(batches: list[dict], limit: int):
    remaining = limit
    for batch in batches:
        if limit and remaining == 0:
            break
        ids = batch["ids"]
        keep = len(ids) if limit == 0 else min(len(ids), remaining)
        if keep:
            yield batch, keep
            remaining -= keep


def _unused_feature_models(device: str):
    """Retained only so stale imports fail loudly rather than silently."""
    raise NotImplementedError("feature loading moved to src.utils.FeatureStack")


def _measure_with_context(
    raw_dir: Path,
    out: Path,
    *,
    by_id: dict[str, dict],
    src: dict,
    ref_manifest: dict,
    stack,
    proto,
    rd,
    rc,
    write_png: bool,
    limit: int,
    micro_batch: int,
    save_features: bool = True,
) -> list[dict]:
    from PIL import Image
    from .metrics import enrich_rows, summarize_rows
    from src.utils.raw_io import load_raw_batch, load_raw_file, save_png_batch_fast
    from src.utils.png_storage import png_filename
    from src.utils.raw_io import raw_output_identity
    from src.utils.runtime import save_json

    raw_dir, out = Path(raw_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if write_png:
        (out / "images").mkdir(exist_ok=True)

    meta_path = raw_dir / "meta.json"
    _, source_output_sha256 = raw_output_identity(raw_dir)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rows, feats = [], {"dino": [], "csd": [], "clip": []}
    t0 = time.time()
    png_root = meta.get("png_dir")
    if png_root is not None:
        png_root = Path(png_root)
        if not png_root.is_absolute():
            png_root = raw_dir / png_root
        manifest_ids = [task_id for entry in meta["batches"] for task_id in entry["ids"]]
        if len(set(manifest_ids)) != len(manifest_ids):
            raise ValueError(f"PNG manifest has duplicate task IDs: {raw_dir / 'meta.json'}")
        if meta["n_tasks"] != len(manifest_ids):
            raise ValueError(f"PNG manifest task count mismatch: {raw_dir / 'meta.json'}")
        expected_ids = [task["task_id"] for task in json.loads(
            (REPO / "eval_protocol/tasks_750.json").read_text(encoding="utf-8"))["tasks"]]
        if manifest_ids != expected_ids:
            raise ValueError(f"PNG task order differs from frozen task protocol: {raw_dir / 'meta.json'}")
    else:
        manifest_ids = [task_id for entry in meta["batches"] for task_id in entry["ids"]]
        if len(set(manifest_ids)) != len(manifest_ids) or meta["n_tasks"] != len(manifest_ids):
            raise ValueError(f"raw manifest task IDs/count invalid: {meta_path}")

    for entry, batch_limit in _image_groups(meta["batches"], limit):
        if png_root is None:
            payload = load_raw_file(raw_dir / entry["file"])
            batch_ids = payload["ids"]
            if entry.get("ids", batch_ids) != batch_ids:
                raise ValueError(f"raw batch IDs differ from manifest: {entry['file']}")
            if "rgb_u8" not in payload:
                raise ValueError("raw batch has no rgb_u8; re-run inference with decoding enabled")
            u8 = payload["rgb_u8"]
            keep = batch_limit
            batch_ids = batch_ids[:keep]
            u8 = u8[:keep]
            if not keep:
                break
            imgs = [Image.fromarray(a) for a in u8.permute(0, 2, 3, 1).numpy()]
        else:
            batch_ids = entry["ids"]
            arrays = []
            expected_hashes = entry.get("pixel_sha256", [])
            if len(expected_hashes) != len(batch_ids):
                raise ValueError(f"PNG integrity manifest missing in {raw_dir / 'meta.json'}")
            keep = batch_limit
            batch_ids = batch_ids[:keep]
            expected_hashes = expected_hashes[:keep]
            if not keep:
                break
            for task_id, expected in zip(batch_ids, expected_hashes):
                path = png_root / png_filename(task_id)
                with Image.open(path) as image:
                    array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
                actual = hashlib.sha256(array.tobytes()).hexdigest()
                if actual != expected:
                    raise ValueError(f"PNG is not pixel-exact vs S10 uint8 output: {path}")
                arrays.append(array)
            u8 = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous()
            imgs = [Image.fromarray(array) for array in arrays]
        if limit and len(rows) >= limit:
            break
        group = [by_id[i] for i in batch_ids]
        if write_png:
            save_png_batch_fast(u8, [t["task_id"] for t in group], out / "images")

        feats_out = stack.extract(imgs, batch=micro_batch)
        df, cf, clf = feats_out["dino"], feats_out["csd"], feats_out["clip"]
        scores_by_style = []
        for style, p in zip(STYLES, rd):
            sim = df @ p.T
            stems = [r["stem"] for r in ref_manifest[style]]
            for i, t in enumerate(group):
                if t["source_stem"] in stems:
                    sim[i, stems.index(t["source_stem"])] = -1e9
            scores_by_style.append(sim.max(1).values)
        scores = torch.stack(scores_by_style, 1).cpu().numpy()
        cs = cf @ proto.T
        clips = (clf @ rc.T).cpu().numpy()
        raw_rgb = torch.stack([src["raw_rgb"][t["source_stem"]] for t in group])
        lr = stack.lpips_vs(u8, raw_rgb, batch=micro_batch).cpu().tolist()

        for i, t in enumerate(group):
            ss, ts = t["source_style_id"], t["target_style_id"]
            p_cls = int(cs[i].argmax())
            rows.append({
                "task_id": t["task_id"], "src_stem": t["source_stem"],
                "src_style": t["source_style"], "tgt_style": t["target_style"],
                "src_style_id": int(ss), "tgt_style_id": int(ts), "is_cross": ss != ts,
                "pred_class": p_cls,
                "style_scores_5": scores[i].tolist(), "clip_scores_5": clips[i].tolist(),
                "csd_scores_5": cs[i].tolist(), "dino_s": float(scores[i, ts]),
                "dino_c": float(df[i].cpu().numpy() @ src["raw_dino"][t["source_stem"]]),
                "lpips": float(lr[i]), "target_top1": int(p_cls == ts),
                "target_margin": float(cs[i, ts] - np.delete(cs[i], ts).max()),
                "dT": float(cs[i, ts] - src["raw_csd"][t["source_stem"]] @ proto[ts]),
            })
        if save_features:
            feats["dino"].append(df.cpu()); feats["csd"].append(torch.from_numpy(cf))
            feats["clip"].append(clf.cpu())
        print(f"  measure [{raw_dir.name}] {len(rows)} {time.time() - t0:.1f}s", flush=True)

    rows = enrich_rows(rows, styles=STYLES)
    full = len(rows) == 750 and not limit
    summary = summarize_rows(rows, styles=STYLES, require_full=full)
    save_json(out / "eval.json", {
        "n_total": len(rows), "n_cross": sum(r["is_cross"] for r in rows),
        "n_same": sum(not r["is_cross"] for r in rows), "rows": rows,
        "summary": summary,
        "task_ids": [row["task_id"] for row in rows],
        "source_output_sha256": source_output_sha256,
        "limit": limit,
    })
    if save_features:
        temporary = out / f"features.pt.tmp-{os.getpid()}"
        torch.save({"task_ids": [r["task_id"] for r in rows],
                    "dino": torch.cat(feats["dino"]), "csd": torch.cat(feats["csd"]),
                    "clip": torch.cat(feats["clip"])}, temporary)
        os.replace(temporary, out / "features.pt")
    return rows


def measure_batch(
    pairs: list[tuple[Path, Path]],
    *,
    device: str = "cuda",
    write_png: bool = True,
    limit: int = 0,
    micro_batch: int | None = None,
) -> list[list[dict]]:
    """Measure multiple test750 raw directories in a single FeatureStack initialization."""
    from src.utils import FeatureStack, auto_referee_batch, reference_bank

    mb = int(micro_batch) if micro_batch is not None else auto_referee_batch(device)
    tasks = json.loads((REPO / "eval_protocol/tasks_750.json").read_text(encoding="utf-8"))["tasks"]
    by_id = {t["task_id"]: t for t in tasks}
    src = torch.load(REPO / "runs/v6_r2/cache/tasks750_source_features.pt",
                     map_location="cpu", weights_only=False)
    ref_manifest = json.loads((REPO / "eval_protocol/references_v1.json").read_text(encoding="utf-8"))["references"]

    stack = FeatureStack(device)
    bank = reference_bank(device)
    proto = stack.csd_prototypes
    rd, rc = bank["dino"], bank["clip"]

    return [
        _measure_with_context(
            Path(r_dir), Path(o_dir),
            by_id=by_id, src=src, ref_manifest=ref_manifest,
            stack=stack, proto=proto, rd=rd, rc=rc,
            write_png=write_png, limit=limit, micro_batch=mb,
        )
        for r_dir, o_dir in pairs
    ]


def measure(raw_dir: Path, out: Path, *, device: str = "cuda", write_png: bool = True,
            limit: int = 0, micro_batch: int | None = None) -> list[dict]:
    return measure_batch(
        [(raw_dir, out)], device=device, write_png=write_png, limit=limit, micro_batch=micro_batch
    )[0]


def main():
    import argparse
    default_dev = "cuda" if torch.cuda.is_available() else "cpu"
    ap = argparse.ArgumentParser(description="Measure metrics from stored raw outputs")
    ap.add_argument("--raw", help="directory written by src.infer.run")
    ap.add_argument("--out")
    ap.add_argument("--pairs", nargs="+", help="one or more raw_dir::out_dir pairs for single-load batch eval")
    ap.add_argument("--device", default=default_dev)
    ap.add_argument("--no-png", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--micro-batch", type=int, default=0)
    a = ap.parse_args()
    mb = a.micro_batch if a.micro_batch > 0 else None
    if a.pairs:
        pairs = []
        for spec in a.pairs:
            raw_s, out_s = spec.split("::", 1)
            pairs.append((Path(raw_s), Path(out_s)))
        res = measure_batch(pairs, device=a.device, write_png=not a.no_png, limit=a.limit, micro_batch=mb)
        print(f"EVAL_BATCH_DONE {len(res)} arms", flush=True)
    else:
        if not a.raw or not a.out:
            ap.error("Either --pairs or both --raw and --out are required")
        rows = measure(Path(a.raw), Path(a.out), device=a.device,
                       write_png=not a.no_png, limit=a.limit, micro_batch=mb)
        print(f"EVAL_DONE {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
