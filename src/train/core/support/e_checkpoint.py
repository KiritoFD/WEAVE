"""The shared periodic and final E scratch resume payload."""
from __future__ import annotations

import torch
from src.train.core.checkpoint import atomic_torch_save, capture_rng_state, sha256_file
from src.train.core.support.r5_state import state_sha256
from src.train.core.support.architecture import e_architecture_metadata
from src.train.trajectory import load_resume, save_resume


def resume_payload(*, model, disc, opt_g, opt_d, ema_shadows, base_ema_state,
                   ema_specs, step, init_sha, recipe_sha, recipe, pair_manifest,
                   sampler, zero_copy, device) -> dict:
    return {
        "model": model.state_dict(), "disc": disc.state_dict() if disc is not None else None,
        "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict() if opt_d is not None else None,
        "ema_shadows": ema_shadows, "base_ema_state": base_ema_state,
        "ema_specs": list(ema_specs), "step": step,
        **({} if zero_copy else {"init_sha256": init_sha, "recipe_sha256": recipe_sha}),
        **({"r6_recipe": recipe, "r6_sample_rng": sampler.get_state(),
            "r6_rng": torch.cuda.get_rng_state(device)} if zero_copy else {}),
        "recipe": recipe, "pair_selection": pair_manifest, **e_architecture_metadata(recipe),
        "sampler_rng": sampler.get_state(), "rng_state": capture_rng_state(),
    }


def save_smoke_resume(run_dir, *, core, step, init_sha, run_seed, request_seed,
                      recipe, pair_manifest, updates, lr_g, lr_d, warmup_steps,
                      model, disc, opt_g, opt_d, sampler, rng_state):
    path = save_resume(run_dir, {
        "core": core, "step": int(step), "init_sha256": init_sha,
        "run_seed": int(run_seed), "request_seed": int(request_seed),
        "recipe": recipe, "pair_selection": pair_manifest,
        "schedule": {"lr_g": lr_g, "lr_d": lr_d, "warmup_steps": warmup_steps,
                     "updates": updates},
        "model": model.state_dict(), "disc": disc.state_dict() if disc is not None else None,
        "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict() if opt_d is not None else None,
        "sampler_generator": sampler.get_state(), "rng_state": rng_state(),
    })
    resume, path = load_resume(run_dir)
    if (resume["step"] != step or resume["init_sha256"] != init_sha
            or resume["recipe"] != recipe or resume["pair_selection"] != pair_manifest
            or state_sha256(resume["model"]) != state_sha256(model.state_dict())):
        raise ValueError("E warm-start smoke full-resume round-trip identity mismatch")
    return path


def load_adopted_checkpoint(path, expected_sha256, stats_dim: int, device):
    if sha256_file(path) != expected_sha256:
        raise ValueError("E adopted init weight SHA-256 mismatch")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    required = {"ema", "raw_stats", "priors", "arch", "step", "params"}
    if not required.issubset(checkpoint):
        raise ValueError(f"E adopted checkpoint missing fields: {sorted(required - set(checkpoint))}")
    if checkpoint["arch"] != "unet" or checkpoint["step"] != 2800 or checkpoint["params"] != 11_131_268:
        raise ValueError("E adopted checkpoint is not the selected step-2800 U-Net")
    if checkpoint["raw_stats"].shape != (5, stats_dim):
        raise ValueError("E adopted raw statistics shape mismatch")
    raw_stats = checkpoint["raw_stats"].to(device).float()
    priors = {key: checkpoint["priors"][key].to(device).float()
              for key in ("P_Y", "P_C", "mu_c", "std_c")}
    return checkpoint, raw_stats, priors


def initialize_from_adopted(checkpoint, path: Path, model, disc, *, seed, recipe, provenance, expected_sha256):
    if path.is_file():
        initial = torch.load(path, map_location="cpu", weights_only=False)
        if (initial["step"] != 0 or initial["seed"] != seed
                or initial["init_from_weights_sha256"] != expected_sha256
                or initial["provenance"] != dict(provenance)
                or set(initial["g"]) != set(model.state_dict())
                or state_sha256(initial["g"], initial["d"] or {}) != initial["state_sha256"]):
            raise ValueError("E adopted warm-start step0 artifact identity mismatch")
        model.load_state_dict(initial["g"], strict=True)
        if disc is not None:
            disc.load_state_dict(initial["d"], strict=True)
        return initial["state_sha256"]
    model.load_state_dict(checkpoint["ema"], strict=True)
    init_sha = state_sha256(model.state_dict(), disc.state_dict() if disc is not None else {})
    from src.train.core.checkpoint import atomic_torch_save
    atomic_torch_save(path, {
        "g": model.state_dict(), "d": disc.state_dict() if disc is not None else None,
        "seed": seed, "step": 0, **e_architecture_metadata(recipe),
        "state_sha256": init_sha, "init_from_weights_sha256": expected_sha256,
        "provenance": dict(provenance),
    })
    return init_sha


def save_weights(run_dir, *, model, base_ema_state, ema_shadows, names,
                 raw_stats, priors, step, params, init_sha, recipe, zero_copy) -> list[str]:
    states = [{"spec": {"name": "fixed_994", "kind": "fixed", "beta": .994},
               "state": base_ema_state}, *ema_shadows]
    states = [item for item in states if item["spec"]["name"] in names]
    for name, state in [(item["spec"]["name"], item["state"]) for item in states] + [("online", model.state_dict())]:
        atomic_torch_save(run_dir / f"{name}.pt", {
            "ema": {key: value.detach().cpu() for key, value in state.items()},
            "raw_stats": raw_stats.detach().cpu(),
            "priors": {key: value.detach().cpu() for key, value in priors.items()},
            "step": step, "params": params, **e_architecture_metadata(recipe), "nodino": True,
            "weight_type": name, **({} if zero_copy else {"init_sha256": init_sha}), "recipe": recipe})
    return [item["spec"]["name"] for item in states]
