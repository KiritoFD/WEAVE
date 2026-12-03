"""Generate 512x512 pseudo Shan-shui ground-truth targets for clean photos using FLUX.2-klein-4B.

Designed to run on 4090 using the diffusers>=0.37 environment (pass --model-dir).
Does not launch automatically during V35 training; invoke standalone once GPU is free.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps
import torch

from src.shanshui import REPO, collect_images, resolve_repo_path

DEFAULT_PROMPT = (
    "Transform this landscape photograph into a traditional Chinese Shan-shui ink-wash "
    "painting on pale xuan paper, preserving exact mountain ridges, rivers, and spatial "
    "composition, with expressive ink-wash brushwork, muted cyan-grey and light ochre "
    "pigment washes, gentle mist, clean edges, and no text or watermarks."
)


def _seed_for_path(p: Path) -> int:
    return int(hashlib.sha256(str(p).encode("utf-8")).hexdigest()[:8], 16)


def _prep_512(path: Path, *, crop_extreme_ar: bool = True) -> Image.Image:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        ar = max(w / max(1, h), h / max(1, w))
        if crop_extreme_ar and ar > 1.45:
            return ImageOps.fit(rgb, (512, 512), method=Image.Resampling.LANCZOS)
        return rgb.resize((512, 512), Image.Resampling.LANCZOS)


def _load_or_encode_prompt(model_dir: Path, cache_path: Path, prompt: str, device: str) -> torch.Tensor:
    if cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if cached.get("prompt", "").strip() == prompt.strip():
            return cached["prompt_embeds"]

    from diffusers import Flux2KleinPipeline

    print(f"[FLUX-GT] Encoding prompt once with {model_dir.name}...", flush=True)
    enc_pipe = Flux2KleinPipeline.from_pretrained(
        model_dir,
        transformer=None,
        vae=None,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).to(device)
    with torch.inference_mode():
        prompt_embeds, _ = enc_pipe.encode_prompt(prompt=prompt, device=device, max_sequence_length=512)
        if isinstance(prompt_embeds, tuple):
            prompt_embeds = prompt_embeds[0]
        prompt_embeds = prompt_embeds.detach().cpu()
    del enc_pipe
    gc.collect()
    torch.cuda.empty_cache()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"prompt": prompt, "prompt_embeds": prompt_embeds}, cache_path)
    return prompt_embeds


def _resolve_photo_list(args: argparse.Namespace) -> list[Path]:
    if args.input_dir:
        return collect_images(resolve_repo_path(args.input_dir))
    manifest_p = resolve_repo_path(args.cache_manifest)
    if manifest_p.is_file():
        cache_p = manifest_p.with_name("shanshui_cache.pt")
        if cache_p.is_file():
            payload = torch.load(cache_p, map_location="cpu", weights_only=False)
            splits = ("train_photos", "test_photos") if args.include_test else ("train_photos",)
            out: list[Path] = []
            for sp in splits:
                out.extend(Path(p) for p in payload["paths"][sp])
            return out
    raise FileNotFoundError(f"Provide --input-dir or existing cache at {manifest_p}")


def _save_preview(records: list[dict[str, Any]], out_path: Path, n_show: int = 16) -> None:
    sub = records[:n_show]
    if not sub:
        return
    cell, cols = 256, 4
    rows = (len(sub) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell * 2, rows * cell), (22, 22, 22))
    draw = ImageDraw.Draw(canvas)
    for idx, rec in enumerate(sub):
        r, c = divmod(idx, cols)
        x0, y0 = c * cell * 2, r * cell
        with Image.open(rec["src_512"]) as s_im, Image.open(rec["gt_512"]) as g_im:
            canvas.paste(s_im.convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS), (x0, y0))
            canvas.paste(g_im.convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS), (x0 + cell, y0))
        draw.rectangle([x0, y0, x0 + 96, y0 + 18], fill=(0, 0, 0))
        draw.text((x0 + 4, y0 + 3), f"{idx:02d} src|gt", fill=(255, 230, 120))
    canvas.save(out_path, quality=92)


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", default="../models/FLUX.2-klein-4B", help="Path to local FLUX.2-klein-4B directory")
    ap.add_argument("--cache-manifest", default="runs/shanshui_v35_clean/cache/manifest.json")
    ap.add_argument("--input-dir", default="", help="Optional folder of input photos (overrides cache_manifest)")
    ap.add_argument("--output-dir", default="runs/shanshui_v35_clean/flux_pseudo_gt")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on number of photos (0 = all)")
    ap.add_argument("--include-test", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    from diffusers import Flux2KleinPipeline

    class _PairedKleinPipeline(Flux2KleinPipeline):
        @torch.no_grad()
        def prepare_image_latents(self, images, batch_size, generator, device, dtype):
            image = torch.cat(images, dim=0).to(device=next(self.vae.parameters()).device, dtype=dtype)
            latent = self._encode_vae_image(image, generator=None)
            ids = self._prepare_image_ids([latent[:1]]).repeat(batch_size, 1, 1).to(device)
            packed = self._pack_latents(latent).to(device)
            return packed, ids

    model_dir = resolve_repo_path(args.model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"FLUX.2-klein-4B not found at {model_dir}")

    out_dir = resolve_repo_path(args.output_dir)
    src_dir = out_dir / "src_512"
    gt_dir = out_dir / "gt_512"
    src_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    photos = _resolve_photo_list(args)
    if args.limit > 0:
        photos = photos[: args.limit]
    print(f"[FLUX-GT] Found {len(photos)} input photos -> {out_dir}", flush=True)

    journal = out_dir / "completed.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if journal.is_file():
        for line in journal.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if Path(rec["src_512"]).is_file() and Path(rec["gt_512"]).is_file():
                done[rec["input_path"]] = rec

    pending = [p for p in photos if str(p) not in done]
    print(f"[FLUX-GT] Resuming {len(done)} done, {len(pending)} pending", flush=True)
    if not pending:
        _save_preview(list(done.values()), out_dir / "preview_16.png")
        return

    prompt_embeds = _load_or_encode_prompt(
        model_dir, out_dir / "prompt_embeds.pt", args.prompt, args.device,
    ).to(args.device)

    pipe = _PairedKleinPipeline.from_pretrained(
        model_dir,
        text_encoder=None,
        tokenizer=None,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).to(args.device)
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_slicing()

    t0 = time.monotonic()
    with journal.open("a", encoding="utf-8", buffering=1) as log:
        for st in range(0, len(pending), args.batch):
            grp = pending[st : st + args.batch]
            imgs = [_prep_512(p, crop_extreme_ar=True) for p in grp]
            gens = [torch.Generator(device=args.device).manual_seed(_seed_for_path(p)) for p in grp]
            outs = pipe(
                image=imgs,
                prompt_embeds=prompt_embeds.repeat(len(grp), 1, 1),
                height=512,
                width=512,
                num_inference_steps=int(args.steps),
                guidance_scale=float(args.guidance),
                max_sequence_length=512,
                generator=gens,
            ).images

            for p, s_im, g_im in zip(grp, imgs, outs):
                tag = hashlib.md5(str(p).encode("utf-8")).hexdigest()[:10]
                stem = f"{p.stem[:32]}_{tag}.png"
                sp, gp = src_dir / stem, gt_dir / stem
                s_im.save(sp)
                g_im.save(gp)
                rec = {"input_path": str(p), "src_512": str(sp), "gt_512": str(gp), "seed": _seed_for_path(p)}
                log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done[str(p)] = rec

            if (st // args.batch) % 10 == 0 or st + len(grp) >= len(pending):
                elapsed = time.monotonic() - t0
                print(f"  [FLUX-GT] {len(done)}/{len(photos)} ({elapsed:.1f}s)", flush=True)

    _save_preview(list(done.values()), out_dir / "preview_16.png")
    print(f"[FLUX-GT] Complete: {len(done)} pairs -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
