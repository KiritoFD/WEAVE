"""One clean paired V35 training loop, using frozen leaf implementations."""
from __future__ import annotations
import copy
import hashlib
import inspect
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from .snapshot import ROOT, digest, sha, write

def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

def load_assets(config, device):
    assets = {name: torch.load(ROOT / relative, map_location="cpu", weights_only=False, mmap=True)
              for name, relative in config["assets"].items() if name != "test_struct"}
    pairs, train = assets["teacher"], assets["ccf"]["train"]
    src, tid = pairs["src"].long(), pairs["tid"].long()
    if not torch.equal(train["sid"][src] == tid, pairs["same"].bool()):
        raise ValueError("Teacher pair same/style identity mismatch")
    if len(src) != 7500 or len(src.unique()) != 1500:
        raise ValueError("Expected frozen 1500-source × five-target teacher pool")
    counts = torch.bincount(src * 5 + tid, minlength=len(train["sid"]) * 5).reshape(-1, 5)
    if not bool((counts[src.unique()] == 1).all()): raise ValueError("Teacher has duplicate/missing target rows")
    if len(assets["cnx"]["train"]["q32"]) != len(train["z"]): raise ValueError("CNX training row mismatch")
    priors = {k: assets["foundation"]["priors"][k].to(device).float() for k in ("P_Y", "P_C", "mu_c", "std_c")}
    return assets, assets["stats"]["raw_stats"].to(device).float(), priors

def critic_factory(assets, bundle, vgg, device, *, disable_patch_swd=False,
                   disable_moment_matching=False, disable_gss=False,
                   include_vgg_discriminator=True, include_cnx_discriminator=True):
    from src.train.core.duel import _DuelPerceptualCritic
    keys = inspect.signature(_DuelPerceptualCritic).parameters
    flags = ({"disable_patch_swd": disable_patch_swd,
              "disable_moment_matching": disable_moment_matching, "disable_gss": disable_gss,
              "include_vgg_discriminator": include_vgg_discriminator,
              "include_cnx_discriminator": include_cnx_discriminator}
             if "disable_patch_swd" in keys else {"disable_swd": disable_patch_swd})
    luma = {key: torch.as_tensor(value) for key, value in assets["ccf"]["luma_proj"].items()}
    critic = _DuelPerceptualCritic(luma, device=device,
              convnext_path=bundle / "convnext_tiny.pth", vgg16_path=vgg,
              s10_path=bundle / "s10b_decoder.pt", share_frozen_features=True, **flags)
    if not disable_moment_matching:
        cross = (~assets["teacher"]["same"].bool()).nonzero().flatten()
        critic.set_moment_scale(assets["teacher"]["hiS"][cross[::125][:48]])
    return critic

def models(config, stats_dim, device):
    from src.model.student import build_student_model
    from src.train.core.duel import ProjectedMultiScaleD
    torch.manual_seed(config["generator_seed"])
    model = build_student_model("unet", stats_dim, device=device)
    torch.manual_seed(config["discriminator_seed"])
    disc = ProjectedMultiScaleD(seed=config["discriminator_seed"], include_vgg=True).to(device)
    return model, disc

def weights(config, arm):
    arm_cfg = config["objective_arms"][arm]
    return {
        "w_mom": 0.0 if arm_cfg["disable_moment_matching"] else config["w_mom"],
        "w_vgg_swd": 0.0 if arm_cfg["disable_patch_swd"] else config["w_vgg_swd"],
        "w_cnx_swd": 0.0 if arm_cfg["disable_patch_swd"] else config["w_cnx_swd"],
        "w_gss": 0.0 if arm_cfg["disable_gss"] else config["w_gss"],
        "w_lcn": config["w_lcn"],
    }

def train(config, arm, output, bundle, vgg, provenance, smoke=False, resume=False, device="cuda"):
    from src.train.core.checkpoint import atomic_torch_save, capture_rng_state, restore_rng_state
    from src.train.core.support.r5_state import state_sha256
    from src.train.core.e_core import _latent_loss_ecore
    from src.train.core.training.data_sampling import _sample_duel_batch, _compute_targets
    from src.train.core.optim import update_ema
    from src.utils.runtime import seed_all
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    run = output / ("smoke" if smoke else "training") / arm; run.mkdir(parents=True, exist_ok=True)
    report_path = run / "report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if report["provenance"] != provenance: raise ValueError("Existing training report provenance differs")
        return report
    seed_all(config["seed"] + 10)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    arm_cfg = config["objective_arms"][arm]
    latent_only = bool(arm_cfg["disable_pixel_level"] or config.get("disable_pixel_level", False))
    if latent_only != bool(arm_cfg["disable_pixel_level"]):
        raise ValueError("global disable_pixel_level disagrees with the selected objective arm")
    gan_enabled = bool(arm_cfg["gan_enabled"])
    disable_swd = bool(arm_cfg["disable_patch_swd"])
    assets, raw_stats, priors = load_assets(config, device)
    critic = None if latent_only else critic_factory(
        assets, bundle, vgg, device,
        disable_patch_swd=disable_swd,
        disable_moment_matching=bool(arm_cfg["disable_moment_matching"]),
        disable_gss=bool(arm_cfg["disable_gss"]),
        include_vgg_discriminator=bool(arm_cfg["gan_enabled"]),
        include_cnx_discriminator=bool(arm_cfg["gan_enabled"]),
    )
    if disable_swd and not latent_only and critic.swd_ext is not None:
        raise RuntimeError("SWD-off arms must disable SWD feature extraction")
    if smoke and arm in {"swd_on", "swd_off"}:
        write(run / "objective_probe.json", probe(critic, assets, config, device))
    if latent_only or not gan_enabled:
        from src.model.student import build_student_model
        torch.manual_seed(config["generator_seed"])
        model = build_student_model("unet", raw_stats.shape[-1], device=device)
        disc = None
    else:
        model, disc = models(config, raw_stats.shape[-1], device)
    shared = output / "step_zero.pt"
    if shared.exists():
        initial = torch.load(shared, map_location="cpu", weights_only=False)
        if initial["provenance"] != provenance: raise ValueError("Shared step-zero contract differs")
        model.load_state_dict(initial["g"], strict=True)
        if disc is not None:
            disc.load_state_dict(initial["d"], strict=True)
    else:
        if disc is None:
            from src.train.core.duel import ProjectedMultiScaleD
            torch.manual_seed(config["discriminator_seed"])
            d_init = ProjectedMultiScaleD(seed=config["discriminator_seed"], include_vgg=True)
            d_state = cpu_state(d_init)
            del d_init
        else:
            d_state = cpu_state(disc)
        seed_all(config["train_rng_seed"])
        initial = {"g": cpu_state(model), "d": d_state, "rng": capture_rng_state(), "provenance": provenance}
        initial["state_sha256"] = state_sha256(initial["g"], initial["d"])
        atomic_torch_save(shared, initial)
    if disc is None:
        if state_sha256(model.state_dict(), initial["d"]) != initial["state_sha256"]:
            raise ValueError("G initialization differs from shared G/D step-zero")
    elif state_sha256(model.state_dict(), disc.state_dict()) != initial["state_sha256"]:
        raise ValueError("G/D shared initialization state differs")
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt_g = torch.optim.AdamW(model.parameters(), lr=config["lr"], betas=tuple(config["betas"]), weight_decay=config["weight_decay"])
    opt_d = (None if latent_only or not arm_cfg["gan_enabled"] else torch.optim.AdamW(
        disc.parameters(), lr=config["discriminator_lr"], betas=tuple(config["betas"]),
        weight_decay=config["discriminator_weight_decay"]))
    sampler = torch.Generator().manual_seed(config["seed"] + 33)
    restore_rng_state(initial["rng"])
    checkpoint = run / "resume.pt"; start = 0; sample_stream_sha = hashlib.sha256(b"cleave_e_swd_samples_v1").hexdigest()
    if checkpoint.exists():
        if not resume: raise FileExistsError("Resume exists; use --resume explicitly: " + str(checkpoint))
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved["provenance"] != provenance or saved["arm"] != arm: raise ValueError("Resume contract mismatch")
        model.load_state_dict(saved["model"])
        if disc is not None:
            disc.load_state_dict(saved["disc"])
        elif saved.get("disc") is not None:
            raise ValueError("D-disabled resume unexpectedly contains discriminator state")
        if opt_d is not None:
            opt_d.load_state_dict(saved["opt_d"])
        elif saved.get("opt_d") is not None:
            raise ValueError("D-disabled resume unexpectedly contains optimizer state")
        ema.load_state_dict(saved["ema"])
        opt_g.load_state_dict(saved["opt_g"])
        start = saved["step"]; sampler.set_state(saved["sampler_rng"]); restore_rng_state(saved["rng"])
        sample_stream_sha = saved["samples_sha256"]
    pair, tr = assets["teacher"], assets["ccf"]["train"]
    same = pair["same"].bool().nonzero().flatten(); cross = (~pair["same"].bool()).nonzero().flatten()
    if latent_only:
        from exp.v19.aniso_teacher import latent_lcn_cost
        luma = assets["ccf"]["luma_proj"]
        luma_w = luma["w"].to(device).float()
        luma_b = luma["b"].to(device).float()
    target_steps = 2 if smoke else config["updates"]
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    def save(step):
        atomic_torch_save(checkpoint, {"model": model.state_dict(), "disc": disc.state_dict() if disc is not None else None, "ema": ema.state_dict(),
            "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict() if opt_d is not None else None, "step": step, "arm": arm,
            "sampler_rng": sampler.get_state(), "rng": capture_rng_state(), "provenance": provenance,
            "samples_sha256": sample_stream_sha, "init_sha256": initial["state_sha256"]})
    for step in range(start + 1, target_steps + 1):
        if step <= config["warmup"]: multiplier = step / config["warmup"]
        else:
            fraction = (step - config["warmup"]) / (config["updates"] - config["warmup"])
            multiplier = config["minimum_lr_ratio"] + (1 - config["minimum_lr_ratio"]) * .5 * (1 + math.cos(math.pi * fraction))
        for optimizer, rate in ((opt_g, config["lr"]), (opt_d, config["discriminator_lr"])):
            if optimizer is not None:
                for group in optimizer.param_groups: group["lr"] = rate * multiplier
        indices, levels, tiers = _sample_duel_batch(pair, same, cross, step, config["effective_batch"], config["pixel_micro"], sampler)
        step_hash = hashlib.sha256()
        for value in (indices, levels, tiers): step_hash.update(value.contiguous().numpy().tobytes())
        projections = ()
        if not latent_only and not disable_swd:
            pg = torch.Generator(device=device).manual_seed(config["seed"] + 7000 + step)
            projections = tuple(torch.linalg.qr(torch.randn(c, 64, generator=pg, device=device), mode="reduced").Q for c in (64, 128, 256))
        opt_g.zero_grad(set_to_none=True); pixel_value = latent_value = adv_value = 0.0
        for begin in range(0, config["effective_batch"], config["micro"]):
            end = min(begin + config["micro"], config["effective_batch"]); idx = indices[begin:end]
            si = pair["src"][idx]; lv = levels[begin:end].to(device); tc = tiers[begin:end].to(device)
            zs = tr["z"][si].to(device).float(); sm = pair["same"][idx].to(device).bool(); tid = pair["tid"][idx].to(device)
            target = _compute_targets(zs, pair["hiC"][idx].to(device).float(), None, pair["hiS"][idx].to(device).float(), lv, tc, "2tier")
            target = torch.where(sm[:, None, None, None], zs, target)
            noise = torch.randn_like(zs); step_hash.update(noise.detach().cpu().numpy().tobytes())
            pred = model(zs, tr["c_64"][si].to(device).float(), assets["cnx"]["train"]["q32"][si].to(device).float(), tid, lv, raw_stats, priors, noise=noise)
            latent = _latent_loss_ecore(pred, target, lv, sm) * ((end - begin) / config["effective_batch"])
            if begin == 0:
                pix = slice(0, config["pixel_micro"])
                if latent_only:
                    active = (~sm[pix]).float() * (lv[pix] > .15).float()
                    lcn = latent_lcn_cost(pred[pix], zs[pix], luma_w, luma_b)
                    pixel = (active * config["w_lcn"] * lcn).mean()
                    adv = torch.zeros((), device=device)
                    (latent + config["pixel_weight"] * pixel).backward()
                    cached = None
                else:
                    sw = torch.where(lv[pix] > .6, torch.full_like(lv[pix], 1.8), torch.ones_like(lv[pix]))
                    pixel, fake, real, _ = critic.compute_pixel_and_struct(
                        pred[pix], target[pix], zs[pix], sm[pix], lv[pix], projections,
                        sample_weights=sw, disable_swd=disable_swd,
                        disable_gss=bool(arm_cfg["disable_gss"]),
                        return_real_rgb=bool(arm_cfg["gan_enabled"]), **weights(config, arm))
                    ramp = ((lv[pix] - .35) / .40).clamp(0, 1) * (~sm[pix]).float()
                    adv_weight = (config["gan_weight"] * max(0.0, min(1.0, (step - config["gan_start"]) / config["gan_ramp"]))
                                  if arm_cfg["gan_enabled"] else 0.0)
                    if adv_weight:
                        disc.requires_grad_(False)
                        adv = -(ramp * disc(critic.extract_d_feats(fake), tid[pix])).mean()
                        disc.requires_grad_(True)
                    else:
                        adv = torch.zeros((), device=device)
                    (latent + config["pixel_weight"] * pixel + adv_weight * adv).backward()
                    cached = ((real.detach(), fake.detach(), tid[pix].detach(), ramp.detach())
                              if arm_cfg["gan_enabled"] else None)
                pixel_value = pixel.item(); adv_value = adv.item()
            else:
                latent.backward()
            latent_value += latent.item()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["generator_grad_clip"], error_if_nonfinite=True)
        opt_g.step(); update_ema(ema, model, config["ema_decay"])
        dloss = torch.zeros((), device=device)
        if opt_d is not None:
            opt_d.zero_grad(set_to_none=True); real, fake, tid, ramp = cached
            if ramp.sum().item() > 0:
                dr = disc(critic.extract_d_feats(real), tid); df = disc(critic.extract_d_feats(fake), tid)
                dloss = (ramp * (F.relu(1 - dr) + F.relu(1 + df))).mean(); dloss.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), config["discriminator_grad_clip"], error_if_nonfinite=True); opt_d.step()
        sample_stream_sha = digest([sample_stream_sha, step, step_hash.hexdigest()])
        if step == 1 or step % 25 == 0 or step == target_steps:
            seconds = (time.monotonic() - started) / (step - start)
            progress = {"arm": arm, "step": step, "updates": target_steps, "seconds_per_step": seconds,
                "eta_seconds": seconds * (target_steps - step), "latent": latent_value, "pixel": pixel_value,
                "adv": adv_value, "D": dloss.item(), "grad_norm": norm.item(), "provenance": provenance}
            print(json.dumps(progress), flush=True); write(run / "progress.json", progress)
        if step % config["checkpoint_interval"] == 0 or step == target_steps: save(step)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    if not smoke:
        atomic_torch_save(run / "final.pt", {"ema": cpu_state(ema), "raw_stats": raw_stats.cpu(),
            "priors": {k: v.cpu() for k, v in priors.items()}, "arch": "unet", "nodino": True,
            "step": target_steps, "weight_type": "fixed_994", "init_sha256": initial["state_sha256"],
            "provenance": provenance, "arm": arm})
    objective = {"latent_huber_haar": True, "moments": not arm_cfg["disable_moment_matching"],
                 "patch_swd": not disable_swd, "gss": not arm_cfg["disable_gss"],
                 "gan": bool(arm_cfg["gan_enabled"]), "latent_lcn": True}
    peak_alloc = torch.cuda.max_memory_allocated(device) if str(device).startswith("cuda") else 0
    report = {"status": "smoke" if smoke else "trained", "arm": arm, "updates": target_steps,
        "init_sha256": initial["state_sha256"], "step_zero_file_sha256": sha(shared), "provenance": provenance,
        "elapsed_seconds": time.monotonic() - started, "peak_allocated_bytes": peak_alloc,
        "samples_sha256": sample_stream_sha, "loss_weights": weights(config, arm),
        "disable_pixel_level": latent_only,
        "full_vgg_cnx_discriminator": disc is not None,
        "swd_computation_retained": not disable_swd and not latent_only,
        "swd_computation_disabled": disable_swd or latent_only,
        "rgb_decoder_used_during_training": not latent_only,
        "rgb_objectives_disabled": [name for name, off in (
            ("moments", bool(arm_cfg["disable_moment_matching"])),
            ("Patch-SWD", disable_swd), ("GSS", bool(arm_cfg["disable_gss"])),
            ("RGB-feature GAN", not bool(arm_cfg["gan_enabled"]))) if off],
        "latent_lcn_retained": True,
        "objective": objective}
    write(report_path, report); return report
