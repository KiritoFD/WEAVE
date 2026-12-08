"""The shared periodic and final E scratch resume payload."""
from __future__ import annotations

import torch
from src.train.core.checkpoint import capture_rng_state
from src.train.core.checkpoint import atomic_torch_save
from src.train.core.support.architecture import e_architecture_metadata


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
