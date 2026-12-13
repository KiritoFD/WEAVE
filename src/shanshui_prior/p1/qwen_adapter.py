"""P1.3 Semantic-Spatial branch decoupling & temporal release adapter for QwenImage21Pipeline."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from PIL import Image
import torch


def interpolate_schedule(knots: list[float], steps: int) -> list[float]:
    """Interpolate 8-knot schedule [high noise -> low noise] to `steps` denoising iterations."""
    if steps <= 1:
        return [float(knots[0])]
    x_src = np.linspace(0.0, 1.0, len(knots))
    x_dst = np.linspace(0.0, 1.0, steps)
    return [round(float(v), 4) for v in np.interp(x_dst, x_src, knots)]


class QwenBranchAdapter:
    """External adapter separating semantic_image (MLLM) and spatial_image (VAE) + temporal release."""

    def __init__(self, pipe) -> None:
        self.pipe = pipe

    @torch.inference_mode()
    def generate(
        self,
        *,
        prompt: str,
        negative_prompt: str,
        semantic_images: list[Image.Image],
        spatial_images: list[Image.Image],
        height: int,
        width: int,
        steps: int = 20,
        cfg_scale: float = 4.0,
        output_res: int = 512,
        seed: int = 42,
        schedule_knots: list[float] | None = None,
    ) -> tuple[Image.Image, dict[str, Any]]:
        pipe = self.pipe
        device = pipe._execution_device
        multiple_of = pipe.vae_scale_factor * 2
        width = width // multiple_of * multiple_of
        height = height // multiple_of * multiple_of

        from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import (  # type: ignore
            QwenImage21KVCache,
            calculate_dimensions,
            calculate_shift,
            retrieve_timesteps,
        )

        def _prep_imgs(imgs: list[Image.Image]):
            sizes, pil_res, vae_ts = [], [], []
            for img in imgs:
                im = img.convert("RGBA") if img.mode != "RGBA" else img
                iw, ih = im.size
                tw, th, _ = calculate_dimensions(output_res * output_res, iw / ih)
                sizes.append((tw, th))
                pil_res.append(pipe.image_processor.resize(im, width=tw, height=th))
                vae_ts.append(pipe.image_processor.preprocess(im, width=tw, height=th).unsqueeze(2))
            return sizes, pil_res, vae_ts

        sem_sizes, sem_pils, _ = _prep_imgs(semantic_images)
        spa_sizes, _, spa_vaes = _prep_imgs(spatial_images)
        if sem_sizes != spa_sizes:
            # Align spatial resize to match semantic token layout if aspect differs
            spa_vaes = [
                pipe.image_processor.preprocess(
                    img.convert("RGBA") if img.mode != "RGBA" else img,
                    width=sw,
                    height=sh,
                ).unsqueeze(2)
                for img, (sw, sh) in zip(spatial_images, sem_sizes)
            ]
            spa_sizes = sem_sizes

        do_cfg = cfg_scale > 1.0 and bool(negative_prompt)
        prompt_embeds, prompt_mask, img_pad_mask = pipe.encode_prompt(
            image=sem_pils, prompt=prompt, device=device, num_images_per_prompt=1
        )
        if do_cfg:
            neg_embeds, neg_mask, neg_pad_mask = pipe.encode_prompt(
                image=sem_pils, prompt=negative_prompt, device=device, num_images_per_prompt=1
            )

        gen = torch.Generator(device="cuda").manual_seed(seed)
        latents, input_images_latents = pipe.prepare_latents(
            spa_vaes, 1, pipe.transformer.config.in_channels, height, width, prompt_embeds.dtype, device, gen, None
        )

        img_shapes = [[*[(1, h // pipe.vae_scale_factor, w // pipe.vae_scale_factor) for w, h in spa_sizes], (1, height // pipe.vae_scale_factor, width // pipe.vae_scale_factor)]]
        sigmas = np.linspace(1.0, 1.0 / steps, steps)
        mu = calculate_shift(
            latents.shape[1],
            pipe.scheduler.config.get("base_image_seq_len", 256),
            pipe.scheduler.config.get("max_image_seq_len", 4096),
            pipe.scheduler.config.get("base_shift", 0.5),
            pipe.scheduler.config.get("max_shift", 1.15),
        )
        timesteps, _ = retrieve_timesteps(pipe.scheduler, steps, device, sigmas=sigmas, mu=mu)
        img_pad_mask = torch.cat([img_pad_mask, img_pad_mask.new_ones(img_pad_mask.shape[0], latents.shape[1] // 4)], dim=1)
        if do_cfg:
            neg_pad_mask = torch.cat([neg_pad_mask, neg_pad_mask.new_ones(neg_pad_mask.shape[0], latents.shape[1] // 4)], dim=1)

        # Temporal release requires disabling KV cache so varying spatial condition is recomputed each step
        is_dynamic = schedule_knots is not None
        alphas = interpolate_schedule(schedule_knots, len(timesteps)) if is_dynamic else [1.0] * len(timesteps)
        cache_enabled = (not is_dynamic) and bool(pipe.transformer.config.causal_condition)
        n_blk = len(pipe.transformer.transformer_blocks)
        cond_cache = QwenImage21KVCache(n_blk) if cache_enabled else None
        neg_cache = QwenImage21KVCache(n_blk) if (cache_enabled and do_cfg) else None

        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        pipe.scheduler.set_begin_index(0)
        for i, t in enumerate(timesteps):
            kv_mode = "extract" if (cache_enabled and i == 0) else ("cached" if cache_enabled else None)
            alpha_i = alphas[i]
            cur_spa = input_images_latents * alpha_i if (input_images_latents is not None and is_dynamic) else input_images_latents
            model_in = torch.cat([cur_spa, latents], dim=1) if cur_spa is not None else latents
            ts_vec = t.expand(latents.shape[0]).to(latents.dtype)

            with pipe.transformer.cache_context("cond"):
                noise_pred = pipe.transformer(
                    hidden_states=model_in,
                    timestep=ts_vec / 1000,
                    encoder_hidden_states=prompt_embeds,
                    encoder_hidden_states_mask=prompt_mask,
                    img_shapes=img_shapes,
                    img_mask=img_pad_mask,
                    kv_cache=cond_cache,
                    kv_cache_mode=kv_mode,
                    return_dict=False,
                )[0][:, -latents.size(1) :]

            if do_cfg:
                with pipe.transformer.cache_context("uncond"):
                    neg_pred = pipe.transformer(
                        hidden_states=model_in,
                        timestep=ts_vec / 1000,
                        encoder_hidden_states=neg_embeds,
                        encoder_hidden_states_mask=neg_mask,
                        img_shapes=img_shapes,
                        img_mask=neg_pad_mask,
                        kv_cache=neg_cache,
                        kv_cache_mode=kv_mode,
                        return_dict=False,
                    )[0][:, -latents.size(1) :]
                noise_pred = neg_pred + cfg_scale * (noise_pred - neg_pred)

            latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

        latents = pipe._unpack_latents(latents, height, width, pipe.vae_scale_factor).to(pipe.vae.dtype)
        l_mean = torch.tensor(pipe.vae.config.latents_mean).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(latents.device, latents.dtype)
        l_std = torch.tensor(pipe.vae.config.latents_std).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(latents.device, latents.dtype)
        latents = latents * l_std + l_mean
        decoded = pipe.vae.decode(latents, return_dict=False)[0][:, :, 0]
        pil_out = pipe.image_processor.postprocess(decoded, output_type="pil")[0]
        dt = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
        return pil_out, {
            "elapsed_sec": round(dt, 3),
            "peak_vram_gb": round(peak_gb, 3),
            "kv_cache": cache_enabled,
            "schedule": alphas if is_dynamic else "full_1.0",
        }


def run_qwen_batch(model_dir: str, tasks_jsonl: str, results_jsonl: str) -> None:
    """Process a JSONL batch of Qwen tasks with atomic resume and decoupled/temporal support."""
    import argparse
    import json
    from pathlib import Path
    from diffusers import QwenImage21Pipeline  # type: ignore

    tasks_path = Path(tasks_jsonl)
    res_path = Path(results_jsonl)
    res_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    if res_path.exists():
        for line in res_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("task_id") and Path(rec["out_path"]).exists():
                    done_ids.add(rec["task_id"])
            except Exception:
                pass

    tasks = [json.loads(l) for l in tasks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    pending = [t for t in tasks if t["task_id"] not in done_ids]
    if not pending:
        return

    pipe = QwenImage21Pipeline.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    adapter = QwenBranchAdapter(pipe)

    with res_path.open("a", encoding="utf-8") as fout:
        for t in pending:
            sem_pils = [Image.open(p).convert("RGB") for p in t["semantic_paths"]]
            spa_pils = [Image.open(p).convert("RGB") for p in t["spatial_paths"]]
            w, h = sem_pils[0].size
            out_res = int(t.get("output_res", 512))
            scale = out_res / float(max(w, h))
            th = max(32, int(round(h * scale)) // 16 * 16)
            tw = max(32, int(round(w * scale)) // 16 * 16)

            pil_out, meta = adapter.generate(
                prompt=t["prompt"],
                negative_prompt=t.get("negative_prompt", ""),
                semantic_images=sem_pils,
                spatial_images=spa_pils,
                height=th,
                width=tw,
                steps=int(t.get("steps", 20)),
                cfg_scale=float(t.get("cfg_scale", 4.0)),
                output_res=out_res,
                seed=int(t.get("seed", 42)),
                schedule_knots=t.get("schedule_knots"),
            )
            out_p = Path(t["out_path"])
            out_p.parent.mkdir(parents=True, exist_ok=True)
            pil_out.save(out_p)
            rec = {
                "task_id": t["task_id"],
                "out_path": str(out_p),
                **{k: v for k, v in t.items() if k not in {"prompt", "negative_prompt"}},
                **meta,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--results", required=True)
    args = ap.parse_args()
    run_qwen_batch(args.model_dir, args.tasks, args.results)
