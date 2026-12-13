"""Blind AB/BA VLM pre-screening via local Qwen3VL-8B-Instruct llama-server (G3-VLM)."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import io
import json
from pathlib import Path
import random
import re
from typing import Any
import urllib.request

from PIL import Image

from src.shanshui_prior.config import ShanshuiPriorConfig

STYLE_CN = {"ink_wash": "水墨", "light_crimson": "浅绛", "blue_green": "青绿"}

VLM_RUBRIC = """你是一名中国传统山水画审美与学科先验盲评专家。
输入顺序：图1为原照片（仅作意象和空间关系参照，不要求像素对齐），图2为候选A，图3为候选B。目标子风格为【{style_cn}】。
请严格盲评候选A和候选B，忽略画幅微小差异，不要偏好更像照片或更鲜艳的图。
按以下维度比较（填 "A" / "B" / "TIE"）：
1. void_layout：留白与虚实关系（云水/远景是否虚灵，山石实体是否成立，非死白或满屏密纹）
2. brush_ink：骨法用笔与墨韵（山石树木是否有笔势、皴擦、墨色层次，而非摄影噪点、过度平滑或机械边缘）
3. abstraction：摄影痕迹消解（是否成功去掉相机纹理/真实反光/插画感，同时保留主要山水意象）
4. style_fit：是否符合目标【{style_cn}】设色与画意（不把泛黄纸色或假印章当风格）
5. overall_winner：综合以上维度，哪幅更像有意识经营过的传统中国山水画？

仅输出合法 JSON（不要 Markdown 代码块）：
{
  "void_layout": "A" | "B" | "TIE",
  "brush_ink": "A" | "B" | "TIE",
  "abstraction": "A" | "B" | "TIE",
  "style_fit": "A" | "B" | "TIE",
  "overall_winner": "A" | "B" | "TIE",
  "confidence": 0.85,
  "evidence": "30字以内具体可见依据"
}"""


def _img_to_b64_uri(path: Path, max_edge: int = 512) -> str:
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        m = max(w, h)
        if m > max_edge:
            s = max_edge / float(m)
            im = im.resize((max(32, int(round(w * s))), max(32, int(round(h * s)))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _query_vlm(server_url: str, prompt: str, uris: list[str]) -> dict[str, Any]:
    content = [{"type": "text", "text": prompt}]
    for u in uris:
        content.append({"type": "image_url", "image_url": {"url": u}})
    payload = {
        "model": "qwen3-vl",
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.1,
        "max_tokens": 256,
    }
    req = urllib.request.Request(
        f"{server_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = data["choices"][0]["message"]["content"].strip()
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    if not m:
        return {"overall_winner": "UNKNOWN", "raw": txt}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {"overall_winner": "UNKNOWN", "raw": txt}


def _flip_ab(val: str) -> str:
    if val == "A":
        return "B"
    if val == "B":
        return "A"
    return val


def build_pairs(cfg: ShanshuiPriorConfig, *, max_pairs: int = 120) -> list[dict[str, Any]]:
    run_dir = cfg.run_dir
    pred_root = run_dir / "predictions/qwen"
    manifest_path = run_dir / "manifests/asset_manifest.jsonl"
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    dev_photos = {r["work_id"]: r for r in rows if r["domain"] == "N_natural_photo" and r["split"] == "G_dev"}

    arms = [d.name for d in sorted(pred_root.iterdir()) if d.is_dir() and d.name != "S3_draft"]
    by_task: dict[tuple[str, str], dict[str, Path]] = {}
    for arm in arms:
        for p in sorted((pred_root / arm).glob("*.png")):
            parts = p.stem.split("__")
            if len(parts) != 2:
                continue
            src_id, style = parts
            if src_id in dev_photos:
                by_task.setdefault((src_id, style), {})[arm] = p

    rng = random.Random(cfg.seed)
    all_pairs: list[dict[str, Any]] = []
    for (src_id, style), arm_map in sorted(by_task.items()):
        avail = sorted(arm_map.keys())
        if len(avail) < 2:
            continue
        for i in range(len(avail)):
            for j in range(i + 1, len(avail)):
                a1, a2 = avail[i], avail[j]
                all_pairs.append({
                    "pair_id": f"{src_id}__{style}__{a1}__vs__{a2}",
                    "source_id": src_id,
                    "source_path": dev_photos[src_id]["path"],
                    "style": style,
                    "arm_1": a1,
                    "path_1": str(arm_map[a1]),
                    "arm_2": a2,
                    "path_2": str(arm_map[a2]),
                })
    rng.shuffle(all_pairs)
    return all_pairs[:max_pairs]


def run_vlm_prescreen(cfg: ShanshuiPriorConfig, *, server_url: str, max_pairs: int = 120, ab_ba: bool = True) -> dict[str, Any]:
    run_dir = cfg.run_dir
    ann_dir = run_dir / "annotation"
    ann_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = ann_dir / "pairwise_labels.jsonl"

    done_ids: set[str] = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["pair_id"])

    pairs = build_pairs(cfg, max_pairs=max_pairs)
    pending = [p for p in pairs if p["pair_id"] not in done_ids]
    rng = random.Random(cfg.seed + 7)
    consistent_cnt = 0
    total_ab_ba = 0
    win_counts = Counter()

    with out_jsonl.open("a", encoding="utf-8") as f:
        for idx, p in enumerate(pending):
            src_uri = _img_to_b64_uri(Path(p["source_path"]))
            u1 = _img_to_b64_uri(Path(p["path_1"]))
            u2 = _img_to_b64_uri(Path(p["path_2"]))
            prompt = VLM_RUBRIC.format(style_cn=STYLE_CN[p["style"]])

            flip = rng.random() < 0.5
            uris_fwd = [src_uri, u2, u1] if flip else [src_uri, u1, u2]
            res_fwd = _query_vlm(server_url, prompt, uris_fwd)
            w_fwd = _flip_ab(res_fwd.get("overall_winner", "UNKNOWN")) if flip else res_fwd.get("overall_winner", "UNKNOWN")

            w_rev = "SKIPPED"
            consistent = True
            if ab_ba:
                uris_rev = [src_uri, u1, u2] if flip else [src_uri, u2, u1]
                res_rev = _query_vlm(server_url, prompt, uris_rev)
                # In reverse call, A and B are swapped relative to fwd
                raw_rev = res_rev.get("overall_winner", "UNKNOWN")
                w_rev = raw_rev if flip else _flip_ab(raw_rev)
                total_ab_ba += 1
                consistent = (w_fwd == w_rev) and w_fwd in {"A", "B", "TIE"}
                if consistent:
                    consistent_cnt += 1

            final_winner = w_fwd if (not ab_ba or w_fwd == w_rev) else "TIE"
            if final_winner == "A":
                win_counts[p["arm_1"]] += 1
            elif final_winner == "B":
                win_counts[p["arm_2"]] += 1
            else:
                win_counts["TIE"] += 1

            rec = {
                **p,
                "rater_type": "VLM_Qwen3VL_8B_Q4_G3_prescreen",
                "ab_winner": w_fwd,
                "ba_winner": w_rev,
                "ab_ba_consistent": consistent,
                "overall_winner": final_winner,
                "axes_fwd": {k: (_flip_ab(res_fwd.get(k, "UNKNOWN")) if flip else res_fwd.get(k, "UNKNOWN"))
                             for k in ("void_layout", "brush_ink", "abstraction", "style_fit")},
                "evidence": res_fwd.get("evidence", ""),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if (idx + 1) % 10 == 0:
                print(f"[VLM] {idx + 1}/{len(pending)} pairs done", flush=True)

    return {
        "total_pairs": len(pairs),
        "completed_now": len(pending),
        "ab_ba_consistency": round(consistent_cnt / max(1, total_ab_ba), 4) if total_ab_ba else None,
        "win_counts": dict(win_counts),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run blind AB/BA VLM pre-screening.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--server-url", default="http://127.0.0.1:8091")
    ap.add_argument("--max-pairs", type=int, default=120)
    ap.add_argument("--no-abba", action="store_true")
    args = ap.parse_args()
    cfg = ShanshuiPriorConfig.from_json(args.config)
    print(json.dumps(run_vlm_prescreen(cfg, server_url=args.server_url, max_pairs=args.max_pairs, ab_ba=not args.no_abba), indent=2))


if __name__ == "__main__":
    main()
