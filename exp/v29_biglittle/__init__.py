"""V29 big.LITTLE Dual-Weight System (11.1M E-Core + 22M Q32-PCore-Flow + 10.7M S10B)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.eval.runner import run_measure_subprocess
from src.utils import decode_s10, load_s10_decoder, reference_bank
from src.utils._local_eval_refs import csd_prototypes
from src.utils.raw_io import RawWriter
from src.utils.runtime import REPO as ROOT, read_json, save_json

STYLES = ("Early_Renaissance", "Impressionism", "Minimalism", "Rococo", "Ukiyo_e")
OUT = ROOT / "runs/v29_biglittle"
ECORE_CKPT = ROOT / "runs/v28_unified/students/Adv1NFE_V22_projgan/Adv1NFE_V22_projgan_final.pt"
PEAK1500_CKPT = ROOT / "runs/v22/tmatrix/slf_T4Ssnap1500.pt"
Q32_FLAGSHIP_CKPT = ROOT / "runs/v27/icme_q32_flagship.pt"
POOL_C_PATH = ROOT / "runs/v28_unified/pools/pool_C.pt"

SEED_V29 = 20261129
MAX_VRAM_GB = 18.5


def atomic_save(payload, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def peak_vram_gb(device: str = "cuda") -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)


def assert_vram_budget(limit_gb: float = MAX_VRAM_GB, device: str = "cuda", tag: str = "") -> float:
    gb = peak_vram_gb(device)
    if gb > limit_gb:
        raise RuntimeError(f"[{tag}] Peak VRAM {gb:.2f} GB exceeded limit {limit_gb:.2f} GB")
    return gb


class RawWriterV29(RawWriter):
    def __init__(self, arm_name: str, dec=None, device: str = "cuda", *, raw_root: Path | None = None):
        super().__init__(arm_name, raw_root=raw_root or (OUT / "raw"), kind="v29_biglittle")
        self._dec = dec
        self._device = device

    def write_batch(self, z_final: torch.Tensor, tasks_slice: list[dict]) -> None:
        if self._dec is None:
            self._dec = load_s10_decoder(self._device)
        ids = [t["task_id"] for t in tasks_slice]
        rgb01 = decode_s10(self._dec, z_final, batch=32).clamp(0.0, 1.0)
        self.append(ids, rgb01, z_final=z_final)

    def finalize(self, **extra) -> dict:
        self.finish(**extra)
        return read_json(self.path / "meta.json")


def hard_hits(arm_name: str) -> dict[str, list[int]]:
    rows = read_json(OUT / "measured" / arm_name / "eval.json")["rows"]
    counts = {}
    for sid, key in ((0, "ER"), (4, "Uki")):
        grp = [r for r in rows if r["is_cross"] and r["tgt_style_id"] == sid]
        counts[key] = [sum(int(r["target_top1"]) for r in grp), len(grp)]
    return counts


def compute_csls_k10(arm_name: str) -> dict:
    rows = [r for r in read_json(OUT / "measured" / arm_name / "eval.json")["rows"] if r["is_cross"]]
    src_feats = torch.load(ROOT / "runs/v6_r2/cache/tasks750_source_features.pt", map_location="cpu", weights_only=False)
    tasks = read_json(ROOT / "eval_protocol/tasks_750.json")["tasks"]
    stems = sorted({t["source_stem"] for t in tasks})
    proto = csd_prototypes()
    bg = np.stack([src_feats["raw_csd"][s] for s in stems])
    bg_sim = bg @ proto.T
    r_proto = np.sort(bg_sim, axis=0)[-10:].mean(0)
    x = np.array([r["csd_scores_5"] for r in rows])
    y = np.array([r["tgt_style_id"] for r in rows])
    pred = (2.0 * x - r_proto).argmax(axis=1)
    return {
        "csls_k10": round(float((pred == y).mean()), 4),
        "csls_k10_er": [int(((pred == 0) & (y == 0)).sum()), int((y == 0).sum())],
        "csls_k10_uki": [int(((pred == 4) & (y == 4)).sum()), int((y == 4).sum())],
    }


def compute_dino_top5_mean(m_dir: Path) -> float:
    """Compute Cross600 DINO-S Top-5 Mean from measured features.pt (same protocol as top5_pareto_metrics)."""
    ft_path = m_dir / "features.pt"
    if not ft_path.exists():
        return 0.0
    ft = torch.load(ft_path, map_location="cpu", weights_only=False)
    rd = reference_bank("cpu")["dino"]
    ref_m = read_json(ROOT / "eval_protocol/references_v1.json")["references"]
    tasks = {t["task_id"]: t for t in read_json(ROOT / "eval_protocol/tasks_750.json")["tasks"]}
    top5s = []
    for tid_s, df in zip(ft["task_ids"], ft["dino"]):
        t = tasks[tid_s]
        if t["source_style_id"] == t["target_style_id"]:
            continue
        ts = int(t["target_style_id"])
        sim = (df @ rd[ts].T).clone()
        stems = [r["stem"] for r in ref_m[STYLES[ts]]]
        if t["source_stem"] in stems:
            sim[stems.index(t["source_stem"])] = -1e9
        top5s.append(float(sim.topk(5).values.mean()))
    return round(float(sum(top5s) / max(len(top5s), 1)), 4)


def summarize_eval_v29(arm_name: str, m_dir: Path) -> dict:
    s = read_json(m_dir / "summary_v29.json")
    c = s["cross600"]
    rows = read_json(m_dir / "eval.json")["rows"]
    imp_min = [r for r in rows if r["src_style"] == "Impressionism" and r["tgt_style"] == "Minimalism"]
    out = {
        "csd_top1": round(c["csd_top1"], 4),
        "dino_s": round(c["dino_s"], 4),
        "dino_s_top5": compute_dino_top5_mean(m_dir),
        "dino_c": round(c["dino_c"], 4),
        "style_affinity": round(c["style_affinity"], 4),
        "clip_s": round(c["clip_s"], 4),
        "lpips": round(c["lpips"], 4),
        "same150_top1": round(s["same150"]["csd_top1"], 4),
        "imp_to_min_top1": round(sum(int(r["target_top1"]) for r in imp_min) / max(len(imp_min), 1), 4),
        "per_target": {k: round(v["csd_top1"], 4) for k, v in s.get("per_target_cross120", {}).items()},
        "hits": hard_hits(arm_name),
    }
    out.update(compute_csls_k10(arm_name))
    return out


def run_measure_v29(arm_name: str, device: str = "cuda") -> dict:
    m_dir = OUT / "measured" / arm_name
    if (m_dir / "summary_v29.json").exists():
        return summarize_eval_v29(arm_name, m_dir)
    s = run_measure_subprocess(OUT / "raw" / arm_name, m_dir, arm_name=arm_name, device=device)
    save_json(m_dir / "summary_v29.json", s)
    res = summarize_eval_v29(arm_name, m_dir)
    c = s["cross600"]
    pt = {k[:3]: round(v["csd_top1"] * 100, 1) for k, v in s["per_target_cross120"].items()}
    print(
        f"[V29 EVAL] {arm_name:32s} | Top1={c['csd_top1']*100:5.2f}% "
        f"DINO-S={c['dino_s']:.4f} (Top5={res['dino_s_top5']:.4f}) "
        f"DINO-C={c['dino_c']:.4f} LPIPS={c['lpips']:.4f} Same={s['same150']['csd_top1']*100:5.1f}% | Top1:{pt}",
        flush=True,
    )
    return res
