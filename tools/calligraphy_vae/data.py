"""Clean7 calligraphy data: filtered records, group splits, paired sampling.

Source of truth is assets/clean7/train.csv restricted to dataset_group="new"
(original cleaned scans; Flux-generated rows are excluded). Images are
256x256 binary grayscale PNGs (0=ink, 255=paper), 1 channel on disk.

Splits (deterministic, seed-fixed):
  * unseen-char: 150 whole characters held out (all writers) -- glyphs never
    seen in training, used only for final generalisation checks.
  * val: ~5% of remaining samples grouped by exact 8x8 average-hash so exact
    duplicate scans never straddle train/val (no work-id field exists in the
    CSV; the filtered set has a single scan source, jdj_v4_clean).
  * train: the rest.

Glyph vocab: characters with >= glyph_min_count train samples. Other
characters still train reconstruction but get glyph_target=-1 (no glyph CE).
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
STYLES_KAI_WRITERS = ()  # filled from data (compact writer ids, script 0)
STYLES_XING_WRITERS = ()


def load_records(csv_path: Path) -> list[dict]:
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if r["dataset_group"] == "new"]
    writer_ids = sorted({int(r["calligrapher_id"]) for r in rows})
    script_ids = sorted({int(r["script_id"]) for r in rows})
    writer_map = {old: new for new, old in enumerate(writer_ids)}
    script_map = {old: new for new, old in enumerate(script_ids)}
    writer_names = {}
    slot_keys = set()
    records = []
    for r in rows:
        w = writer_map[int(r["calligrapher_id"])]
        s = script_map[int(r["script_id"])]
        writer_names[w] = r["calligrapher"]
        slot_keys.add((w, s))
        records.append({
            "img_id": int(r["img_id"]),
            "path": r["image_path"],
            "char": r["character"],
            "writer": w,
            "script": s,
            "slot": (w, s),
        })
    slots = {slot: i for i, slot in enumerate(sorted(slot_keys))}
    for rec in records:
        rec["slot"] = slots[rec["slot"]]
    # Writer/script validity masks derived from observed slots.
    kai_writers = sorted({rec["writer"] for rec in records if rec["script"] == 0})
    xing_writers = sorted({rec["writer"] for rec in records if rec["script"] == 1})
    meta = {
        "writer_map": {str(k): v for k, v in writer_map.items()},
        "script_map": {str(k): v for k, v in script_map.items()},
        "writer_names": {str(k): v for k, v in writer_names.items()},
        "kai_writers": kai_writers,
        "xing_writers": xing_writers,
        "num_writers": len(writer_ids),
        "num_slots": len(slots),
        "filtered_rows": len(records),
    }
    return records, meta


def _ahash64(path: str) -> int:
    with Image.open(path) as im:
        small = np.asarray(im.convert("L").resize((8, 8), Image.BOX), dtype=np.float32)
    bits = small > small.mean()
    value = 0
    for b in bits.reshape(-1):
        value = (value << 1) | int(b)
    return value


def build_splits(records: list[dict], *, seed: int = 42, unseen_char_count: int = 150,
                 val_fraction: float = 0.05, glyph_min_count: int = 10) -> dict:
    chars = sorted({r["char"] for r in records})
    rng = random.Random(seed)
    shuffled_chars = list(chars)
    rng.shuffle(shuffled_chars)
    unseen_chars = set(shuffled_chars[:unseen_char_count])
    rest = [i for i, r in enumerate(records) if r["char"] not in unseen_chars]
    unseen_idx = [i for i, r in enumerate(records) if r["char"] in unseen_chars]

    with ThreadPoolExecutor(max_workers=12) as pool:
        hashes = list(pool.map(_ahash64, [records[i]["path"] for i in rest]))
    groups: dict[int, list[int]] = defaultdict(list)
    for pos, h in zip(rest, hashes):
        groups[h].append(pos)
    group_keys = sorted(groups)
    rng2 = random.Random(seed + 1)
    rng2.shuffle(group_keys)
    val_count_target = int(round(val_fraction * len(rest)))
    val_idx: list[int] = []
    for key in group_keys:
        if len(val_idx) >= val_count_target:
            break
        val_idx.extend(groups[key])
    val_set = set(val_idx)
    train_idx = [i for i in rest if i not in val_set]
    train_idx.sort()
    val_idx.sort()

    counts = Counter(records[i]["char"] for i in train_idx)
    vocab = {c: i for i, c in enumerate(sorted(c for c, n in counts.items() if n >= glyph_min_count))}

    # Same-char, same-script, multi-writer groups over train records.
    by_char_script: dict[tuple, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for pos in train_idx:
        r = records[pos]
        by_char_script[(r["char"], r["script"])][r["writer"]].append(pos)
    multi_groups = {
        f"{char}|{script}": {str(w): ps for w, ps in sorted(writers.items())}
        for (char, script), writers in sorted(by_char_script.items())
        if len(writers) >= 2
    }
    slots: dict[str, list[int]] = defaultdict(list)
    for pos in train_idx:
        slots[str(records[pos]["slot"])].append(pos)

    split = {
        "seed": seed,
        "unseen_chars": sorted(unseen_chars),
        "train_idx": train_idx,
        "val_idx": val_idx,
        "unseen_idx": sorted(unseen_idx),
        "glyph_vocab": vocab,
        "multi_groups": multi_groups,
        "slots": {k: v for k, v in sorted(slots.items())},
        "records_meta": {
            "img_id": [r["img_id"] for r in records],
            "char": [r["char"] for r in records],
            "writer": [r["writer"] for r in records],
            "script": [r["script"] for r in records],
            "slot": [r["slot"] for r in records],
        },
    }
    return split


def save_splits(split: dict, records: list[dict], meta: dict, out_path: Path) -> dict:
    payload = {**split, "meta": meta,
               "paths": [r["path"] for r in records]}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(out_path)
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {"path": str(out_path), "sha256": digest, "bytes": out_path.stat().st_size}


def load_splits(split_path: Path) -> dict:
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    meta = payload["meta"]
    rm = payload["records_meta"]
    records = []
    for i in range(len(rm["img_id"])):
        records.append({
            "img_id": rm["img_id"][i], "path": payload["paths"][i],
            "char": rm["char"][i], "writer": rm["writer"][i],
            "script": rm["script"][i], "slot": rm["slot"][i],
        })
    return {"records": records, "meta": meta, "split": payload}


def load_gray(path: str) -> torch.Tensor:
    with Image.open(path) as im:
        if im.mode != "L" or im.size != (256, 256):
            raise ValueError(f"expected 256x256 mode-L PNG, got {im.mode} {im.size}: {path}")
        arr = np.asarray(im, dtype=np.float32)
    return torch.from_numpy(arr).div_(127.5).sub_(1.0).unsqueeze(0)


class CalliDataset(torch.utils.data.Dataset):
    """Items addressed by global record position (batch_sampler gives globals)."""

    def __init__(self, records: list[dict], glyph_vocab: dict[str, int]):
        self.records = records
        self.glyph_vocab = glyph_vocab

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, pos: int) -> dict:
        rec = self.records[pos]
        return {
            "x": load_gray(rec["path"]),
            "glyph": self.glyph_vocab.get(rec["char"], -1),
            "writer": rec["writer"],
            "script": rec["script"],
            "pos": pos,
        }


def collate(items: list[dict]) -> dict:
    return {
        "x": torch.stack([it["x"] for it in items]),
        "glyph": torch.tensor([it["glyph"] for it in items], dtype=torch.long),
        "writer": torch.tensor([it["writer"] for it in items], dtype=torch.long),
        "script": torch.tensor([it["script"] for it in items], dtype=torch.long),
        "pos": torch.tensor([it["pos"] for it in items], dtype=torch.long),
    }


def make_step_batches(split: dict, steps: int, *, seed: int, batch: int = 32) -> list[list[int]]:
    """Deterministic per-step batches: 8 random + 8 same-char pairs + 8 sqrt-balanced.

    Pair members are adjacent (positions 8..23), so microbatch chunks of 8
    keep each pair inside one chunk.
    """
    assert batch == 32, "fixed CalliVAE batch composition assumes batch=32"
    train_idx = split["train_idx"]
    slots = split["slots"]
    slot_keys = sorted(slots, key=lambda k: int(k))
    slot_weights = [len(slots[k]) ** 0.5 for k in slot_keys]
    multi_items = []
    for key, writers in split["multi_groups"].items():
        multi_items.append({int(w): ps for w, ps in writers.items()})
    rng = random.Random(seed)
    batches: list[list[int]] = []
    for _ in range(steps):
        batch_idx = [rng.choice(train_idx) for _ in range(8)]
        for _ in range(8):
            writers = rng.choice(multi_items)
            wa, wb = rng.sample(sorted(writers), 2)
            batch_idx.append(rng.choice(writers[wa]))
            batch_idx.append(rng.choice(writers[wb]))
        for slot_key in rng.choices(slot_keys, weights=slot_weights, k=8):
            batch_idx.append(rng.choice(slots[slot_key]))
        batches.append(batch_idx)
    return batches
