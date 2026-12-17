"""Frozen-latent probes for CalliVAE arms.

Glyph probe: linear classifier on avg-pooled latents (1024d), trained on
frozen train latents, evaluated on val. Writer probe: linear classifier
trained on a disjoint set of characters, evaluated cross-character on val
(script-masked), plus same-char/same-script 2AFC margin accuracy.

Usage:
    python -m tools.calligraphy_vae.probe --stock-vae pretrained_models/sd-vae-ft-ema --out runs/calli/C0_probe.json
    python -m tools.calligraphy_vae.probe --snapshot runs/calli/dual/snapshots/step_16000/vae_ema.pt --out runs/calli/C4_probe.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

from tools.calligraphy_vae.data import CalliDataset, load_gray, load_splits
from tools.calligraphy_vae.heads import writer_stats

ROOT = Path(__file__).resolve().parents[2]


def _resolve(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def load_encoder_modules(source: str, path: Path, stock_vae: Path, device: str):
    vae = AutoencoderKL.from_pretrained(stock_vae, torch_dtype=torch.float32,
                                        local_files_only=True)
    if source == "snapshot":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        ema = ck["ema"]
        vae.encoder.load_state_dict({k[len("encoder."):]: v for k, v in ema.items()
                                     if k.startswith("encoder.")}, strict=True)
        vae.quant_conv.load_state_dict({k[len("quant_conv."):]: v for k, v in ema.items()
                                        if k.startswith("quant_conv.")}, strict=True)
    encoder = vae.encoder.to(device).eval()
    quant = vae.quant_conv.to(device).eval()
    for p in list(encoder.parameters()) + list(quant.parameters()):
        p.requires_grad_(False)
    return encoder, quant


@torch.no_grad()
def encode_positions(encoder, quant, records, positions, device: str) -> torch.Tensor:
    zs = []
    for start in range(0, len(positions), 128):
        xs = []
        for pos in positions[start:start + 128]:
            xs.append(load_gray(records[pos]["path"]))
        x = torch.stack(xs).to(device)
        x3 = x.half()[:, None].expand(-1, 3, -1, -1).contiguous(
            memory_format=torch.channels_last) if x.dim() == 3 else \
            x.half().expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            post = DiagonalGaussianDistribution(quant(encoder(x3)))
        zs.append(post.mean.float().cpu())
    return torch.cat(zs)


def _train_linear(Xtr, ytr, n_classes, *, epochs=30, lr=1e-3, wd=1e-4,
                  seed=42, device="cuda:0", mask_fn=None) -> nn.Linear:
    torch.manual_seed(seed)
    lin = nn.Linear(Xtr.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * ((len(Xtr) + 511) // 512)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
    X = Xtr.to(device)
    y = ytr.to(device)
    for _ in range(epochs):
        perm = torch.randperm(len(X), device=device)
        for start in range(0, len(X), 512):
            idx = perm[start:start + 512]
            loss = F.cross_entropy(lin(X[idx]).float(), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return lin.eval()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=("stock", "snapshot"), required=True)
    ap.add_argument("--snapshot", type=Path, default=None)
    ap.add_argument("--stock-vae", type=Path, default=ROOT / "pretrained_models/sd-vae-ft-ema")
    ap.add_argument("--splits", type=Path, default=ROOT / "runs/calli/cache/splits.json")
    ap.add_argument("--allowed-from", type=Path, default=None,
                    help="unused; masks come from splits meta")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.source == "snapshot" and args.snapshot is None:
        raise ValueError("--snapshot is required for snapshot source")

    payload = load_splits(args.splits)
    records, meta, split = payload["records"], payload["meta"], payload["split"]
    vocab = split["glyph_vocab"]
    train_idx = split["train_idx"]
    val_idx = split["val_idx"]
    num_writers = int(meta["num_writers"])
    allowed = torch.zeros(2, num_writers, dtype=torch.bool)
    for w in meta["kai_writers"]:
        allowed[0, int(w)] = True
    for w in meta["xing_writers"]:
        allowed[1, int(w)] = True

    encoder, quant = load_encoder_modules(args.source, args.snapshot, args.stock_vae, args.device)
    dataset = CalliDataset(records, vocab)
    del dataset  # positions loaded directly

    def pooled(positions):
        z = encode_positions(encoder, quant, records, positions, args.device)
        return F.avg_pool2d(z, 2).flatten(1)

    # Glyph probe on a 30k train subsample.
    rng = random.Random(123)
    glyph_train_pos = [p for p in rng.sample(train_idx, len(train_idx)) if records[p]["char"] in vocab][:30000]
    Xtr = pooled(glyph_train_pos)
    ytr = torch.tensor([vocab[records[p]["char"]] for p in glyph_train_pos], dtype=torch.long)
    Xval = pooled(val_idx)
    yval = torch.tensor([vocab.get(records[p]["char"], -1) for p in val_idx], dtype=torch.long)
    glyph_lin = _train_linear(Xtr, ytr, len(vocab))
    with torch.no_grad():
        pred = glyph_lin(Xval.to(args.device)).argmax(1).cpu()
    mask = yval >= 0
    glyph_acc = float((pred[mask] == yval[mask]).float().mean()) if bool(mask.any()) else None

    # Writer cross-char probe: disjoint character halves.
    chars = sorted(vocab)
    rng_c = random.Random(7)
    rng_c.shuffle(chars)
    chars_a = set(chars[:len(chars) // 2])
    writer_train_pos = [p for p in train_idx if records[p]["char"] in chars_a]
    rng.shuffle(writer_train_pos)
    writer_train_pos = writer_train_pos[:40000]
    Xw_tr = pooled(writer_train_pos)
    yw_tr = torch.tensor([records[p]["writer"] for p in writer_train_pos], dtype=torch.long)
    writer_lin = _train_linear(Xw_tr, yw_tr, num_writers)
    # Cross-char test: val samples whose char is in vocab but not in A.
    test_pos = [p for p in val_idx if records[p]["char"] in vocab and records[p]["char"] not in chars_a]
    Xw_te = pooled(test_pos)
    with torch.no_grad():
        logits = writer_lin(Xw_te.to(args.device))
    scripts = torch.tensor([records[p]["script"] for p in test_pos], dtype=torch.long)
    writers = torch.tensor([records[p]["writer"] for p in test_pos], dtype=torch.long)
    masked_pred = logits.masked_fill(~allowed.to(args.device)[scripts.to(args.device)], -1e4).argmax(1).cpu()
    writer_acc = float((masked_pred == writers).float().mean()) if len(test_pos) else None

    # Same-char/same-script 2AFC on cross-char test samples.
    from collections import defaultdict
    groups: dict[tuple, list[int]] = defaultdict(list)
    for j, p in enumerate(test_pos):
        groups[(records[p]["char"], records[p]["script"])].append(j)
    margins = []
    logits_cpu = logits.cpu()
    for js in groups.values():
        by_writer: dict[int, list[int]] = defaultdict(list)
        for j in js:
            by_writer[int(writers[j])].append(j)
        ws = sorted(by_writer)
        for a in range(len(ws)):
            for b in range(a + 1, len(ws)):
                ja = by_writer[ws[a]][0]
                jb = by_writer[ws[b]][0]
                m = float((logits_cpu[ja, ws[a]] - logits_cpu[ja, ws[b]])
                          - (logits_cpu[jb, ws[a]] - logits_cpu[jb, ws[b]]))
                margins.append(m)
    afc = float(np.mean([m > 0 for m in margins])) if margins else None

    out = {
        "source": args.source, "snapshot": str(args.snapshot) if args.snapshot else None,
        "glyph_probe_val_acc": glyph_acc, "glyph_probe_n": int(mask.sum()),
        "writer_crosschar_acc_masked": writer_acc, "writer_crosschar_n": len(test_pos),
        "writer_2afc": afc, "writer_2afc_pairs": len(margins),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
