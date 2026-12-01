"""Matched fixed-budget E-Core objective training on the isolated 3060 source."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from .snapshot import ROOT, write


def cpu_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def load_assets(config, device):
    assets = {
        name: torch.load(ROOT / relative, map_location="cpu", weights_only=False, mmap=True)
        for name, relative in config["assets"].items()
    }
    priors = {name: assets["foundation"]["priors"][name].to(device).float()
              for name in ("P_Y", "P_C", "mu_c", "std_c")}
    return assets, assets["stats"]["raw_stats"].to(device).float(), priors


def critic_factory(assets, bundle, vgg, device, *, disable_moment_matching=False,
                   disable_gss=False, include_discriminator=True):
    from src.train.core.duel import _DuelPerceptualCritic

    luma = {name: torch.as_tensor(value) for name, value in assets["ccf"]["luma_proj"].items()}
    critic = _DuelPerceptualCritic(
        luma,
        device=device,
        convnext_path=bundle / "convnext_tiny.pth",
        vgg16_path=vgg,
        s10_path=bundle / "s10b_decoder.pt",
        share_frozen_features=True,
        disable_patch_swd=True,
        disable_moment_matching=disable_moment_matching,
        disable_gss=disable_gss,
        include_vgg_discriminator=include_discriminator,
        include_cnx_discriminator=include_discriminator,
    )
    if not disable_moment_matching:
        cross = (~assets["teacher"]["same"].bool()).nonzero().flatten()
        critic.set_moment_scale(assets["teacher"]["hiS"][cross[::125][:48]])
    return critic


def objective_weights(config, arm):
    selected = config["objective_arms"][arm]
    return {
        "w_mom": 0.0 if selected["disable_moment_matching"] else config["w_mom"],
        "w_vgg_swd": 0.0,
        "w_cnx_swd": 0.0,
        "w_gss": 0.0 if selected["disable_gss"] else config["w_gss"],
        "w_lcn": config["w_lcn"],
    }


def train(config, arm, output, bundle, vgg, provenance, *, resume=False, device="cuda"):
    from src.model.student import build_student_model
    from src.train.core.checkpoint import atomic_torch_save, capture_rng_state, restore_rng_state
    from src.train.core.duel import ProjectedMultiScaleD
    from src.train.core.e_core import _latent_loss_ecore
    from src.train.core.training.data_sampling import _compute_targets, _sample_duel_batch
    from src.utils.runtime import seed_all

    output = Path(output)
    run = output / "training" / arm
    run.mkdir(parents=True, exist_ok=True)
    selected = config["objective_arms"][arm]
    latent_only = selected["disable_pixel_level"]
    gan_enabled = selected["gan_enabled"]
    cuda = str(device).startswith("cuda")

    seed_all(config["seed"] + 10)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    assets, raw_stats, priors = load_assets(config, device)
    critic = None if latent_only else critic_factory(
        assets, bundle, vgg, device,
        disable_moment_matching=selected["disable_moment_matching"],
        disable_gss=selected["disable_gss"],
        include_discriminator=gan_enabled,
    )

    torch.manual_seed(config["generator_seed"])
    model = build_student_model("unet", raw_stats.shape[-1], device=device)
    torch.manual_seed(config["discriminator_seed"])
    disc = (ProjectedMultiScaleD(seed=config["discriminator_seed"], include_vgg=True).to(device)
            if gan_enabled else None)

    shared = output / "step_zero.pt"
    if arm == config["default_arms"][0] and not resume:
        if disc is None:
            d_init = ProjectedMultiScaleD(seed=config["discriminator_seed"], include_vgg=True)
            d_state = cpu_state(d_init)
            del d_init
        else:
            d_state = cpu_state(disc)
        seed_all(config["train_rng_seed"])
        initial = {"g": cpu_state(model), "d": d_state, "rng": capture_rng_state()}
        atomic_torch_save(shared, initial)
    initial = torch.load(shared, map_location="cpu", weights_only=False)
    model.load_state_dict(initial["g"])
    if disc is not None:
        disc.load_state_dict(initial["d"])

    ema = copy.deepcopy(model).eval().requires_grad_(False)
    model_params, ema_params = list(model.parameters()), list(ema.parameters())
    opt_g = torch.optim.AdamW(
        model_params, lr=config["lr"], betas=tuple(config["betas"]),
        weight_decay=config["weight_decay"], fused=cuda,
    )
    opt_d = (torch.optim.AdamW(
        disc.parameters(), lr=config["discriminator_lr"], betas=tuple(config["betas"]),
        weight_decay=config["discriminator_weight_decay"], fused=cuda,
    ) if disc is not None else None)

    sampler = torch.Generator().manual_seed(config["seed"] + 33)
    restore_rng_state(initial["rng"])
    checkpoint = run / "resume.pt"
    start = 0
    if resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        if disc is not None:
            disc.load_state_dict(saved["disc"])
            opt_d.load_state_dict(saved["opt_d"])
        ema.load_state_dict(saved["ema"])
        opt_g.load_state_dict(saved["opt_g"])
        start = saved["step"]
        sampler.set_state(saved["sampler_rng"])
        restore_rng_state(saved["rng"])

    pairs = assets["teacher"]
    training = assets["ccf"]["train"]
    same_ids = pairs["same"].bool().nonzero().flatten()
    cross_ids = (~pairs["same"].bool()).nonzero().flatten()
    if latent_only:
        from exp.v19.aniso_teacher import latent_lcn_cost

        luma = assets["ccf"]["luma_proj"]
        luma_w = torch.as_tensor(luma["w"], dtype=torch.float32, device=device)
        luma_b = torch.as_tensor(luma["b"], dtype=torch.float32, device=device)

    target_steps = config["updates"]
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()

    def save(step):
        atomic_torch_save(checkpoint, {
            "model": model.state_dict(), "disc": disc.state_dict() if disc is not None else None,
            "ema": ema.state_dict(), "opt_g": opt_g.state_dict(),
            "opt_d": opt_d.state_dict() if opt_d is not None else None,
            "step": step, "sampler_rng": sampler.get_state(), "rng": capture_rng_state(),
            "provenance": provenance,
        })

    for step in range(start + 1, target_steps + 1):
        if step <= config["warmup"]:
            multiplier = step / config["warmup"]
        else:
            fraction = (step - config["warmup"]) / (config["updates"] - config["warmup"])
            multiplier = config["minimum_lr_ratio"] + (1 - config["minimum_lr_ratio"]) * .5 * (
                1 + math.cos(math.pi * fraction)
            )
        for optimizer, rate in ((opt_g, config["lr"]), (opt_d, config["discriminator_lr"])):
            if optimizer is not None:
                for group in optimizer.param_groups:
                    group["lr"] = rate * multiplier

        indices, levels, tiers = _sample_duel_batch(
            pairs, same_ids, cross_ids, step, config["effective_batch"], config["pixel_micro"], sampler,
        )
        noise_generator = torch.Generator(device=device).manual_seed(config["seed"] + 17000 + step)
        projection_generator = torch.Generator(device=device).manual_seed(config["seed"] + 7000 + step)
        projections = tuple(
            torch.linalg.qr(
                torch.randn(channels, 64, generator=projection_generator, device=device), mode="reduced",
            ).Q for channels in (64, 128, 256)
        )
        projections = ()
        opt_g.zero_grad(set_to_none=True)
        latent_value = torch.zeros((), device=device)
        pixel_value = torch.zeros((), device=device)
        adv_value = torch.zeros((), device=device)
        cached = None

        for begin in range(0, config["effective_batch"], config["micro"]):
            end = min(begin + config["micro"], config["effective_batch"])
            idx = indices[begin:end]
            src = pairs["src"][idx]
            strength = levels[begin:end].to(device)
            tier = tiers[begin:end].to(device)
            zs = training["z"][src].to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
            same = pairs["same"][idx].to(device).bool()
            tid = pairs["tid"][idx].to(device)
            target = _compute_targets(
                zs, pairs["hiC"][idx].to(device).float(), None,
                pairs["hiS"][idx].to(device).float(), strength, tier, "2tier",
            )
            target = torch.where(same[:, None, None, None], zs, target)
            noise = torch.randn(zs.shape, device=device, dtype=zs.dtype, generator=noise_generator)
            pred = model(
                zs, training["c_64"][src].to(device).float(),
                assets["cnx"]["train"]["q32"][src].to(device).float(),
                tid, strength, raw_stats, priors, noise=noise,
            )
            latent = _latent_loss_ecore(pred, target, strength, same) * ((end - begin) / config["effective_batch"])

            if begin == 0:
                selected_pixels = slice(0, config["pixel_micro"])
                if latent_only:
                    active = (~same[selected_pixels]).float() * (strength[selected_pixels] > .15).float()
                    lcn = latent_lcn_cost(pred[selected_pixels], zs[selected_pixels], luma_w, luma_b)
                    pixel = (active * config["w_lcn"] * lcn).mean()
                    adv = torch.zeros((), device=device)
                    (latent + config["pixel_weight"] * pixel).backward()
                    cached = None
                else:
                    sample_weights = torch.where(
                        strength[selected_pixels] > .6,
                        torch.full_like(strength[selected_pixels], 1.8),
                        torch.ones_like(strength[selected_pixels]),
                    )
                    pixel, fake, real, _ = critic.compute_pixel_and_struct(
                        pred[selected_pixels], target[selected_pixels], zs[selected_pixels],
                        same[selected_pixels], strength[selected_pixels], projections,
                        sample_weights=sample_weights,
                        disable_patch_swd=True,
                        disable_gss=selected["disable_gss"],
                        return_real_rgb=gan_enabled,
                        **objective_weights(config, arm),
                    )
                    ramp = ((strength[selected_pixels] - .35) / .40).clamp(0, 1) * (
                        ~same[selected_pixels]
                    ).float()
                    adv_weight = (
                        config["gan_weight"] * max(0., min(1., (step - config["gan_start"]) / config["gan_ramp"]))
                        if gan_enabled else 0.
                    )
                    if adv_weight:
                        disc.requires_grad_(False)
                        fake_features = critic.extract_d_feats(fake)
                        adv = -(ramp * disc(fake_features, tid[selected_pixels])).mean()
                        disc.requires_grad_(True)
                    else:
                        adv = torch.zeros((), device=device)
                    (latent + config["pixel_weight"] * pixel + adv_weight * adv).backward()
                    cached = ((real.detach(), fake.detach(), tid[selected_pixels].detach(), ramp.detach())
                              if gan_enabled else None)
                pixel_value, adv_value = pixel.detach(), adv.detach()
            else:
                latent.backward()
            latent_value += latent.detach()

        norm = torch.nn.utils.clip_grad_norm_(model_params, config["generator_grad_clip"])
        opt_g.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, model_params, 1.0 - config["ema_decay"])

        dloss = torch.zeros((), device=device)
        if opt_d is not None:
            opt_d.zero_grad(set_to_none=True)
            real, fake, tid, ramp = cached
            real_features = critic.extract_d_feats(real)
            fake_features = critic.extract_d_feats(fake)
            real_logits = disc({name: value.detach() for name, value in real_features.items()}, tid)
            fake_logits = disc({name: value.detach() for name, value in fake_features.items()}, tid)
            dloss = (ramp * (F.relu(1 - real_logits) + F.relu(1 + fake_logits))).mean()
            dloss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), config["discriminator_grad_clip"])
            opt_d.step()

        if step == 1 or step % 25 == 0 or step == target_steps:
            seconds = (time.monotonic() - started) / (step - start)
            progress = {
                "arm": arm, "step": step, "updates": target_steps,
                "seconds_per_step": seconds, "eta_seconds": seconds * (target_steps - step),
                "latent": float(latent_value), "pixel": float(pixel_value), "adv": float(adv_value),
                "D": float(dloss), "grad_norm": float(norm.detach()),
            }
            print(json.dumps(progress), flush=True)
            write(run / "progress.json", progress)
        if step % config["checkpoint_interval"] == 0 or step == target_steps:
            save(step)

    if cuda:
        torch.cuda.synchronize(device)
    atomic_torch_save(run / "final.pt", {
        "ema": cpu_state(ema), "raw_stats": raw_stats.cpu(),
        "priors": {name: value.cpu() for name, value in priors.items()},
        "arch": "unet", "nodino": True, "step": target_steps,
        "weight_type": "fixed_994", "initialization": str(shared),
        "provenance": provenance, "arm": arm,
    })
    peak_alloc = torch.cuda.max_memory_allocated(device) if cuda else 0
    report = {
        "status": "trained", "arm": arm, "updates": target_steps,
        "initialization": {
            "generator_seed": config["generator_seed"],
            "discriminator_seed": config["discriminator_seed"],
            "rng_seed": config["train_rng_seed"],
        },
        "provenance": provenance,
        "elapsed_seconds": time.monotonic() - started,
        "peak_allocated_bytes": peak_alloc,
        "loss_weights": objective_weights(config, arm),
        "disable_pixel_level": latent_only,
        "full_vgg_cnx_discriminator": disc is not None,
        "swd_computation_disabled": True,
        "rgb_decoder_used_during_training": not latent_only,
        "rgb_objectives_disabled": [name for name, disabled in (
            ("moments", selected["disable_moment_matching"]),
            ("Patch-SWD", True),
            ("GSS", selected["disable_gss"]),
            ("RGB-feature GAN", not gan_enabled),
        ) if disabled],
        "latent_lcn_retained": True,
        "objective": {
            "latent_huber_haar": True,
            "moments": not selected["disable_moment_matching"],
            "patch_swd": False,
            "gss": not selected["disable_gss"],
            "gan": gan_enabled,
            "latent_lcn": True,
        },
    }
    write(run / "report.json", report)
    return report
