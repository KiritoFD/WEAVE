"""P0 data pipeline on 4090: deduplicate local paintings, classify via Qwen3-VL, and export curated splits."""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import shutil
import threading
import time
from typing import Any
import urllib.request

import numpy as np
from PIL import Image

from src.shanshui import REPO, IMG_EXTS
from src.shanshui_styles import STYLES, STYLE_TIDS

PROMPT_TEMPLATE = """你是一名中国传统山水画鉴藏专家。请严格只根据当前画面的可见视觉特征进行判断，不要猜测。
要求：
1. 判断是否是真实传统中国山水画且画面有效（剔除现代AI生成图、非山水主体、人物/建筑主导画面、大片题跋页、严重水印、色卡或教学拼图）。
2. 将有效传统山水画归入以下三类设色之一（不能确定则选 uncertain）：
   - ink_wash（水墨）：以墨线、墨块、墨色浓淡表现山水，基本不施彩。注意：宣纸/绢本自然老化泛黄、红色印章不算设色。
   - light_crimson（浅绛）：墨骨皴擦为主，在山石/坡面/林木间主动薄施赭石、淡红褐等淡彩（少量淡青绿可存在）。注意：整幅纸面泛黄不能当作浅绛！
   - blue_green（青绿）：山石、坡面以石青、石绿等青绿矿物设色为主要视觉语言（含大青绿、小青绿）。注意：仅局部树叶带绿不算青绿！
   - uncertain：混合难分、金碧/泼彩边界、严重褪色或无法确定。

仅输出合法 JSON（不要 Markdown 代码块）：
{
  "is_traditional_landscape": true,
  "style": "ink_wash" | "light_crimson" | "blue_green" | "uncertain",
  "confidence": 0.90,
  "evidence": "25字以内简述依据",
  "technique": "xieyi" | "gongbi" | "unknown",
  "quality": "pass" | "reject",
  "reject_reason": null
}"""


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _dhash(im: Image.Image, size: int = 8) -> str:
    g = np.asarray(im.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return f"{val:016x}"


def audit_existing_paintings(
    shanshui_root: Path,
    p0_root: Path,
    *,
    min_edge: int = 512,
    crop_extreme_ar: bool = True,
) -> Path:
    """Scan local Shan-shui datasets, MD5/dhash deduplicate, and write raw_candidates.jsonl."""
    reports_dir = p0_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = reports_dir / "raw_candidates.jsonl"

    source_dirs = [
        ("clpd", shanshui_root / "Chinese-Landscape-Painting-Dataset-main", "research_only_or_pending"),
        ("clap", shanshui_root / "chinese_landscape_paintings/chinese_landscape_paintings/train", "research_only_or_pending"),
        ("art_style", shanshui_root / "Chinese_art_dataset/style_images", "research_only_or_pending"),
        ("wash_trainB", shanshui_root / "wash_ink_dataset_fin/scenery/trainB", "research_only_or_pending"),
    ]
    seen_md5: set[str] = set()
    rows: list[dict[str, Any]] = []
    skipped = Counter()

    for src_name, src_dir, lic_status in source_dirs:
        if not src_dir.is_dir():
            continue
        for p in sorted(src_dir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
                continue
            if p.name.startswith("f_") or p.name.startswith("._") or p.name in {"dataset-samples.jpg", "paper-figure.jpg"}:
                skipped["ignored_name"] += 1
                continue
            digest = _md5(p)
            if digest in seen_md5:
                skipped["md5_dup"] += 1
                continue
            seen_md5.add(digest)
            try:
                with Image.open(p) as im:
                    w, h = im.size
                    if min(w, h) < min_edge:
                        skipped["small_edge"] += 1
                        continue
                    ar = max(w / max(1, h), h / max(1, w))
                    if ar > 3.5 and not crop_extreme_ar:
                        skipped["extreme_ar"] += 1
                        continue
                    arr = np.asarray(im.convert("RGB").resize((64, 64)), dtype=np.float32) / 255.0
                    if float(arr.mean()) < 0.22:
                        skipped["too_dark"] += 1
                        continue
                    dh = _dhash(im)
            except Exception:
                skipped["corrupt"] += 1
                continue
            rows.append({
                "image_id": digest[:16],
                "md5": digest,
                "dhash": dh,
                "source": src_name,
                "raw_path": str(p),
                "width": w,
                "height": h,
                "usage_status": lic_status,
            })

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[Audit] Found {len(rows)} unique >= {min_edge}px paintings (skipped={dict(skipped)}) -> {out_jsonl}", flush=True)
    return out_jsonl


def _encode_b64_512(path: Path) -> str:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((512, 512), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_json_obj(text: str) -> dict[str, Any]:
    s = text.strip()
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        raise ValueError(f"No JSON found in: {s[:160]}")
    return json.loads(m.group(0))


def _query_vlm(path: Path, endpoint: str) -> dict[str, Any]:
    b64 = _encode_b64_512(path)
    payload = {
        "model": "Qwen3-VL-8B-Instruct",
        "temperature": 0.0,
        "max_tokens": 180,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": PROMPT_TEMPLATE},
                ],
            }
        ],
    }
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    content = res["choices"][0]["message"]["content"]
    obj = _parse_json_obj(content)
    style = str(obj.get("style", "uncertain")).strip()
    if style not in {"ink_wash", "light_crimson", "blue_green", "uncertain"}:
        style = "uncertain"
    return {
        "is_traditional_landscape": bool(obj.get("is_traditional_landscape", False)),
        "style": style,
        "confidence": float(obj.get("confidence", 0.0)),
        "evidence": str(obj.get("evidence", ""))[:80],
        "technique": str(obj.get("technique", "unknown")),
        "quality": "pass" if str(obj.get("quality", "reject")).lower() == "pass" else "reject",
        "reject_reason": obj.get("reject_reason"),
    }


def classify_with_vlm(
    p0_root: Path,
    *,
    endpoint: str = "http://127.0.0.1:8089",
    workers: int = 4,
    limit: int = 0,
) -> Path:
    """Resumably classify raw_candidates.jsonl via local Qwen3-VL llama-server."""
    reports_dir = p0_root / "reports"
    cand_path = reports_dir / "raw_candidates.jsonl"
    out_path = reports_dir / "vlm_labels.jsonl"

    cands = [json.loads(line) for line in cand_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    done: dict[str, dict[str, Any]] = {}
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["image_id"]] = row

    todo = [c for c in cands if c["image_id"] not in done]
    if limit > 0:
        todo = todo[:limit]
    print(f"[VLM] Total={len(cands)}, already_done={len(done)}, todo={len(todo)}, workers={workers}", flush=True)
    if not todo:
        return out_path

    lock = threading.Lock()
    t0 = time.monotonic()
    counts = Counter()
    errors = 0

    def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        v = _query_vlm(Path(item["raw_path"]), endpoint)
        return {**item, **v}

    with out_path.open("a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_one, it): it for it in todo}
            for idx, fut in enumerate(as_completed(futs), 1):
                it = futs[fut]
                try:
                    row = fut.result()
                except Exception as exc:
                    errors += 1
                    row = {
                        **it,
                        "is_traditional_landscape": False,
                        "style": "uncertain",
                        "confidence": 0.0,
                        "evidence": f"vlm_error: {str(exc)[:50]}",
                        "technique": "unknown",
                        "quality": "reject",
                        "reject_reason": "vlm_error",
                    }
                with lock:
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fout.flush()
                    key = row["style"] if (row["is_traditional_landscape"] and row["quality"] == "pass") else "reject"
                    counts[key] += 1
                if idx % 100 == 0 or idx == len(todo):
                    dt = max(0.1, time.monotonic() - t0)
                    print(f"  [VLM] {idx}/{len(todo)} ({idx/dt:.2f} img/s, err={errors}) counts={dict(counts)}", flush=True)

    print(f"[VLM] Finished batch in {time.monotonic() - t0:.1f}s -> {out_path}", flush=True)
    return out_path


def _hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def _classify_ink_wash_bw(raw_path: Path) -> tuple[str, str]:
    """Separate neutral B&W ink wash from warm antique/tinted paper scans.

    Excludes small red artist seals before computing mean chroma, 85th-pct chroma,
    warmth (R - B), and luminance. Returns (sub_bucket_or_reject, label_source).
    """
    with Image.open(raw_path) as im:
        arr = np.asarray(im.convert("RGB").resize((128, 128), Image.BILINEAR), dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    seal = ((r - g) > 0.16) & ((r - b) > 0.16) & (chroma > 0.18)
    mask = ~seal if int((~seal).sum()) >= 100 else np.ones_like(chroma, dtype=bool)
    mc = float(chroma[mask].mean())
    q85 = float(np.quantile(chroma[mask], 0.85))
    mw = float((r[mask] - b[mask]).mean())
    my = float(luma[mask].mean())
    if mc <= 0.055 and q85 <= 0.090 and abs(mw) <= 0.045 and my >= 0.35:
        return "ink_wash", "qwen3_vl_8b+bw_ink_verified"
    if mw > 0.02 and my >= 0.35:
        return "yellowed_ink", "qwen3_vl_8b+bw_ink_yellowed"
    return "reject", "qwen3_vl_8b+bw_ink_muddy_or_cool"


def _vermilion_seal_mask(rgb01: np.ndarray) -> np.ndarray:
    """Detect small bright vermilion artist seals without matching amber/brown silk."""
    r, g, b = rgb01[:, :, 0], rgb01[:, :, 1], rgb01[:, :, 2]
    hard = (r > 0.45) & ((r - g) > 0.24) & ((r - b) > 0.24)
    if float(hard.mean()) > 0.03:
        return np.zeros_like(r, dtype=np.float32)
    s_r = np.clip((r - 0.38) / 0.14, 0.0, 1.0)
    s_rg = np.clip(((r - g) - 0.20) / 0.10, 0.0, 1.0)
    s_rb = np.clip(((r - b) - 0.20) / 0.10, 0.0, 1.0)
    return (s_r * s_rg * s_rb).astype(np.float32)


def neutralize_yellowed_ink(
    rgb01: np.ndarray,
    *,
    target_mc: float = 0.018,
    alpha_cap: float = 0.30,
    luma_lift: float = 0.35,
    protect_seal: bool = True,
    seal_keep_ratio: float = 0.75,
) -> np.ndarray:
    """Adaptively desaturate antique yellow paper tint while lifting dark silk midtones."""
    w_seal = _vermilion_seal_mask(rgb01) if protect_seal else np.zeros(rgb01.shape[:2], dtype=np.float32)
    paper_mask = w_seal < 0.2
    if int(paper_mask.sum()) < 100:
        paper_mask = np.ones(rgb01.shape[:2], dtype=bool)

    work = rgb01
    if luma_lift > 0.0:
        r0, g0, b0 = work[:, :, 0], work[:, :, 1], work[:, :, 2]
        luma0 = 0.299 * r0 + 0.587 * g0 + 0.114 * b0
        my = float(luma0[paper_mask].mean())
        if my < 0.55:
            gamma = max(0.62, 1.0 - luma_lift * (0.55 - my) / 0.22)
            work = np.clip(work, 0.0, 1.0) ** gamma

    r, g, b = work[:, :, 0], work[:, :, 1], work[:, :, 2]
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    gray = luma[:, :, None]
    mc = float(chroma[paper_mask].mean())

    keep = min(alpha_cap, target_mc / max(mc, 1e-6))
    out = gray + keep * (work - gray)

    if protect_seal and float(w_seal.max()) > 0.0:
        ws = (w_seal * seal_keep_ratio)[:, :, None]
        out = out * (1.0 - ws) + work * ws

    return np.clip(out, 0.0, 1.0)


def _gray_one_ink_image(
    raw_path: Path,
    dst_path: Path,
    *,
    target_mc: float,
    alpha_cap: float,
    luma_lift: float,
    protect_seal: bool,
    force: bool = False,
) -> Path:
    if dst_path.is_file() and not force:
        return dst_path
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(raw_path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    out = neutralize_yellowed_ink(
        arr,
        target_mc=target_mc,
        alpha_cap=alpha_cap,
        luma_lift=luma_lift,
        protect_seal=protect_seal,
    )
    pil_out = Image.fromarray((out * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    tmp_path = dst_path.with_suffix(".tmp.jpg")
    pil_out.save(tmp_path, format="JPEG", quality=95, subsampling=0)
    tmp_path.replace(dst_path)
    return dst_path


def export_curated_splits(
    p0_root: Path,
    nature_clean_dir: Path,
    *,
    min_conf: float = 0.70,
    n_val_per_style: int = 40,
    n_test_per_style: int = 50,
    n_test_photos: int = 150,
    seed: int = 42,
    curated_subdir: str = "curated",
    reports_subdir: str = "reports",
    vlm_labels_path: Path | None = None,
    gray_dir: Path | None = None,
    target_mc: float = 0.018,
    alpha_cap: float = 0.30,
    luma_lift: float = 0.35,
    protect_seal: bool = True,
    force_gray: bool = False,
    gray_workers: int = 8,
) -> Path:
    """Export dhash-deduped, group-isolated train/val/test paintings and photo/{train,test}."""
    labels_path = vlm_labels_path if vlm_labels_path is not None else (p0_root / "reports" / "vlm_labels.jsonl")
    curated = p0_root / curated_subdir
    reports = p0_root / reports_subdir
    reports.mkdir(parents=True, exist_ok=True)
    proc_gray_dir = gray_dir if gray_dir is not None else (p0_root / "processed_ink_gray")

    for sp in ("train", "val", "test"):
        for st in STYLES:
            d = curated / sp / st
            if d.is_dir():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "test"):
        d = curated / "photo" / sp
        if d.is_dir():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    all_rows = [json.loads(line) for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    accepted_by_style: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rejected_rows: list[dict[str, Any]] = []
    ink_filter_counts: Counter[str] = Counter()
    yellowed_todo: list[tuple[dict[str, Any], Path]] = []

    for row in all_rows:
        ok = (
            row.get("is_traditional_landscape") is True
            and row.get("quality") == "pass"
            and row.get("style") in STYLE_TIDS
            and float(row.get("confidence", 0.0)) >= min_conf
            and Path(row["raw_path"]).is_file()
        )
        if not ok:
            rejected_rows.append(row)
            continue
        style_out = row["style"]
        label_src = "qwen3_vl_8b"
        if style_out == "ink_wash":
            bucket, label_src = _classify_ink_wash_bw(Path(row["raw_path"]))
            ink_filter_counts[bucket] += 1
            if bucket == "reject":
                rejected_rows.append({**row, "reject_reason": "ink_wash_nonbw_muddy_or_cool"})
                continue
            if bucket == "yellowed_ink":
                gray_dst = proc_gray_dir / f"{row['image_id']}.jpg"
                yellowed_todo.append((row, gray_dst))
                accepted_by_style["ink_wash"].append({
                    **row,
                    "style": "ink_wash",
                    "_export_path": str(gray_dst),
                    "_label_source": "qwen3_vl_8b+bw_ink_grayed",
                })
                continue
        accepted_by_style[style_out].append({
            **row,
            "style": style_out,
            "_export_path": row["raw_path"],
            "_label_source": label_src,
        })

    if yellowed_todo:
        print(
            f"[Gray] Processing {len(yellowed_todo)} yellowed ink_wash paintings -> {proc_gray_dir} "
            f"(target_mc={target_mc}, alpha_cap={alpha_cap}, luma_lift={luma_lift}, protect_seal={protect_seal})",
            flush=True,
        )
        t_gray = time.monotonic()
        with ThreadPoolExecutor(max_workers=gray_workers) as ex:
            futs = [
                ex.submit(
                    _gray_one_ink_image,
                    Path(r["raw_path"]),
                    dst,
                    target_mc=target_mc,
                    alpha_cap=alpha_cap,
                    luma_lift=luma_lift,
                    protect_seal=protect_seal,
                    force=force_gray,
                )
                for r, dst in yellowed_todo
            ]
            for idx, fut in enumerate(as_completed(futs), 1):
                fut.result()
                if idx % 500 == 0 or idx == len(yellowed_todo):
                    print(f"  [Gray] {idx}/{len(yellowed_todo)} in {time.monotonic() - t_gray:.1f}s", flush=True)

    # Perceptual near-duplicate grouping (dhash hamming <= 4) so duplicates never span train/val/test
    rng = random.Random(seed)
    manifest_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "min_conf": min_conf,
        "ink_wash_filter": dict(ink_filter_counts),
        "styles": {},
        "photos": {},
    }

    for style in STYLES:
        tid = STYLE_TIDS[style]
        pool = accepted_by_style[style]
        # Cluster near-duplicates greedily by exact bucket / Hamming <= 4
        groups: list[list[dict[str, Any]]] = []
        rep_hashes: list[str] = []
        for r in pool:
            dh = r["dhash"]
            matched = -1
            for gi, rh in enumerate(rep_hashes):
                if _hamming_hex(dh, rh) <= 4:
                    matched = gi
                    break
            if matched >= 0:
                groups[matched].append(r)
            else:
                rep_hashes.append(dh)
                groups.append([r])

        rng.shuffle(groups)
        n_groups = len(groups)
        nv = min(n_val_per_style, max(5, n_groups // 10))
        nt = min(n_test_per_style, max(5, n_groups // 10))
        val_groups = groups[:nv]
        test_groups = groups[nv : nv + nt]
        train_groups = groups[nv + nt :]

        sp_counts = Counter()
        for sp_name, g_list in (("val", val_groups), ("test", test_groups), ("train", train_groups)):
            for gi, grp in enumerate(g_list):
                wg_id = f"{style}_g{gi:05d}"
                # Keep one primary representative for val/test so evaluation has zero near-dups; keep unique members in train
                chosen = grp[:1] if sp_name in {"val", "test"} else grp
                for item in chosen:
                    raw_p = Path(item["raw_path"])
                    src_p = Path(item.get("_export_path") or item["raw_path"])
                    dst_p = curated / sp_name / style / f"{item['image_id']}{src_p.suffix.lower()}"
                    os.symlink(src_p, dst_p)
                    sp_counts[sp_name] += 1
                    manifest_rows.append({
                        "image_id": item["image_id"],
                        "work_group_id": wg_id,
                        "source": item["source"],
                        "raw_path": str(raw_p),
                        "source_image_path": str(src_p),
                        "image_path": str(dst_p),
                        "tid": tid,
                        "style": style,
                        "label_source": item.get("_label_source", "qwen3_vl_8b"),
                        "confidence": item["confidence"],
                        "evidence": item["evidence"],
                        "usage_status": item["usage_status"],
                        "split": sp_name,
                    })

        summary["styles"][style] = {
            "tid": tid,
            "total_accepted": len(pool),
            "unique_work_groups": n_groups,
            "counts": dict(sp_counts),
        }

    # Export clean landscape photos (150 test -> 450 fixed tasks, rest train), preserving existing test split if present
    nat_imgs = sorted(p for p in nature_clean_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    existing_test_dir = p0_root / "curated" / "photo" / "test"
    existing_test_names = {p.name for p in existing_test_dir.iterdir()} if existing_test_dir.is_dir() else set()
    if len(existing_test_names) >= n_test_photos:
        test_ph = [p for p in nat_imgs if p.name in existing_test_names]
        train_ph = [p for p in nat_imgs if p.name not in existing_test_names]
    else:
        photo_rng = random.Random(seed)
        photo_rng.shuffle(nat_imgs)
        test_ph = nat_imgs[:n_test_photos]
        train_ph = nat_imgs[n_test_photos:]
    test450_rows = []
    for i, p in enumerate(test_ph):
        dst = curated / "photo" / "test" / p.name
        os.symlink(p, dst)
        for style in STYLES:
            test450_rows.append({"task_id": f"{p.stem}__{style}", "photo_path": str(dst), "style": style, "tid": STYLE_TIDS[style]})
    for p in train_ph:
        os.symlink(p, curated / "photo" / "train" / p.name)
    summary["photos"] = {"train": len(train_ph), "test": len(test_ph), "test450_tasks": len(test450_rows)}

    (reports / "manifest.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in manifest_rows) + "\n", encoding="utf-8")
    (reports / "rejected.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rejected_rows) + "\n", encoding="utf-8")
    (reports / "test450.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in test450_rows) + "\n", encoding="utf-8")
    (reports / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Export] Curated summary: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return reports / "summary.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--step", choices=("audit", "classify", "export", "all"), required=True)
    ap.add_argument("--shanshui-root", default="datasets/shanshui")
    ap.add_argument("--nature-clean-dir", default="datasets/shanshui_nature_clean/images")
    ap.add_argument("--p0-root", default="datasets/shanshui_p0")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8089")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-conf", type=float, default=0.70)
    ap.add_argument("--curated-subdir", default="curated")
    ap.add_argument("--reports-subdir", default="reports")
    ap.add_argument("--target-mc", type=float, default=0.018)
    ap.add_argument("--alpha-cap", type=float, default=0.30)
    ap.add_argument("--luma-lift", type=float, default=0.35)
    ap.add_argument("--no-protect-seal", action="store_true")
    ap.add_argument("--force-gray", action="store_true")
    ap.add_argument("--gray-workers", type=int, default=8)
    args = ap.parse_args()

    sh_root = Path(args.shanshui_root)
    if not sh_root.is_absolute():
        sh_root = REPO / sh_root
    nat_dir = Path(args.nature_clean_dir)
    if not nat_dir.is_absolute():
        nat_dir = REPO / nat_dir
    p0_root = Path(args.p0_root)
    if not p0_root.is_absolute():
        p0_root = REPO / p0_root

    if args.step in {"audit", "all"}:
        audit_existing_paintings(sh_root, p0_root)
    if args.step in {"classify", "all"}:
        classify_with_vlm(p0_root, endpoint=args.endpoint, workers=args.workers, limit=args.limit)
    if args.step in {"export", "all"}:
        export_curated_splits(
            p0_root,
            nat_dir,
            min_conf=args.min_conf,
            curated_subdir=args.curated_subdir,
            reports_subdir=args.reports_subdir,
            target_mc=args.target_mc,
            alpha_cap=args.alpha_cap,
            luma_lift=args.luma_lift,
            protect_seal=not args.no_protect_seal,
            force_gray=args.force_gray,
            gray_workers=args.gray_workers,
        )


if __name__ == "__main__":
    main()
