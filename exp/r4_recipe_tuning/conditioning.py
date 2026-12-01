"""Optional K8 A3 moments, with membership reconstruction checked against the old bank.

No new KMeans fit or test-image statistic can silently replace the original
clusters. A failed reconstruction blocks this candidate and leaves class A3
available. This module never changes E-Core conditioning.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F

from exp.r4_recipe_tuning.checkpoint import atomic_torch_save, sha256_file


class MembershipMismatch(RuntimeError):
    pass


@torch.no_grad()
def reconstruct_memberships(bank: dict, cnx_gray: torch.Tensor, *, seed: int = 20261132) -> tuple[list[list[torch.Tensor]], dict]:
    """Reproduce the bank's KMeans35 and verify centroid and route prototypes.

    The persisted 417D vectors are fp16. Their centroid validation tolerance is
    bounded by their actual fp16 rounding interval; route prototypes use the
    identical stored fp16 CNX source features and must agree to rounding.
    """
    from exp.v20.submode_patchswd import _kmeans_unit

    raw = bank["norm_417_all"].float().cpu()
    gray = cnx_gray.float().cpu()
    if raw.ndim != 2 or raw.shape[1] != 417 or len(raw) != len(gray) or int(bank["k_sub"]) != 8:
        raise MembershipMismatch("old bank must contain aligned train 417D/CNX tensors and K=8")
    scene = F.normalize(F.avg_pool2d(gray, 4).flatten(1), dim=-1)
    core = [ids.long().cpu() for ids in bank["core_idx_per_style"]]
    if len(core) != 5 or any(len(ids) != 180 for ids in core):
        raise MembershipMismatch("expected the original core180 for each of five styles")
    expected_raw = bank["sub_raw417"].float().cpu()
    expected_scene = bank["sub_scene"].float().cpu()
    groups: list[list[torch.Tensor]] = []
    checks = []
    # Roundoff interval for each persisted feature; averages stay inside the
    # average per-coordinate quantization interval when membership is exact.
    half = bank["norm_417_all"].cpu().half()
    upper = torch.nextafter(half, torch.full_like(half, float("inf"))).float()
    lower = torch.nextafter(half, torch.full_like(half, -float("inf"))).float()
    interval = torch.maximum(upper - raw, raw - lower) * 0.5 + 2e-7
    for style, ids in enumerate(core):
        _, labels = _kmeans_unit(F.normalize(raw[ids], dim=-1), k=8, iters=35, seed=seed + style)
        style_groups = []
        for cluster in range(8):
            selected = ids[labels == cluster]
            # Original builder filled empty clusters from the entire core180.
            validation_ids = selected if len(selected) else ids
            actual_raw = bank["norm_417_all"][validation_ids].float().mean(0)
            raw_error = (actual_raw - expected_raw[style, cluster]).abs()
            tolerance = interval[validation_ids].mean(0) + 3e-7
            actual_scene = F.normalize(scene[validation_ids].mean(0), dim=-1).half().float()
            scene_error = (actual_scene - expected_scene[style, cluster]).abs().max()
            if bool((raw_error > tolerance).any()) or float(scene_error) > 6.2e-5:
                raise MembershipMismatch(
                    f"old K8 membership could not be verified at style={style}, cluster={cluster}; "
                    f"raw max={float(raw_error.max()):.8g}, route max={float(scene_error):.8g}; "
                    "retain class A3 (do not infer old labels from nearest prototypes)"
                )
            member_hash = hashlib.sha256(validation_ids.numpy().tobytes()).hexdigest()
            checks.append({"style": style, "cluster": cluster, "count": len(selected),
                           "members_sha256": member_hash, "raw_max_abs_error": float(raw_error.max()),
                           "scene_max_abs_error": float(scene_error)})
            style_groups.append(selected)
        groups.append(style_groups)
    return groups, {"seed": seed, "iterations": 35, "k": 8,
                    "source": "original cached fp16 417D; centroids checked against fp32 bank",
                    "route_source": "original cached grayscale ConvNeXt 4x4 descriptor",
                    "checks": checks}


@torch.no_grad()
def build_k8_moments(z_train: torch.Tensor, groups: list[list[torch.Tensor]], class_priors: dict) -> dict:
    from exp.v34_frontier.stage_a_startpoint import decompose_py_luma

    p_y, p_c, u_y = (class_priors[key].float().cpu() for key in ("P_Y", "P_C", "u_y"))
    moments = {"mu_low_1d": torch.zeros(5, 8, 1, 1, 1),
               "std_low_1d": torch.zeros(5, 8, 1, 1, 1),
               "mu_c": torch.zeros(5, 8, 4, 1, 1), "std_c": torch.zeros(5, 8, 4, 1, 1)}
    counts = torch.zeros(5, 8, dtype=torch.long)
    for style, style_groups in enumerate(groups):
        for cluster, ids in enumerate(style_groups):
            counts[style, cluster] = len(ids)
            if not len(ids):
                for key in moments:
                    moments[key][style, cluster] = class_priors[key][style]
                continue
            totals = {key: torch.zeros_like(value[style, cluster]) for key, value in moments.items()}
            for batch_ids in ids.split(32):
                z = z_train[batch_ids].float().cpu()
                low, _, _ = decompose_py_luma(z, p_y, kernel_size=19, sigma=4.5)
                scalar = torch.einsum("c,bchw->bhw", u_y, low).unsqueeze(1)
                chroma = torch.einsum("ij,bjhw->bihw", p_c, z)
                totals["mu_low_1d"] += scalar.mean((2, 3), keepdim=True).sum(0)
                totals["std_low_1d"] += scalar.std((2, 3), unbiased=False, keepdim=True).sum(0)
                totals["mu_c"] += chroma.mean((2, 3), keepdim=True).sum(0)
                totals["std_c"] += chroma.std((2, 3), unbiased=False, keepdim=True).sum(0)
            for key in moments:
                moments[key][style, cluster] = totals[key] / len(ids)
    return {**moments, "counts": counts, "P_Y": p_y, "P_C": p_c, "u_y": u_y,
            "statistic": "mean of within-image spatial mean/std; no between-image variance"}


def build_or_load_k8_candidate(config, *, root: Path, output: Path) -> dict:
    """Cache only a verified training-member candidate, bound to source hashes."""
    from exp.v34_frontier.stage_a_startpoint import build_or_load_analytic_priors
    from exp.v27_single.bare_q32 import load_cache
    paths = config.assets.resolve(root)
    hashes = {key: sha256_file(paths[key]) for key in ("cnx_bank", "cnx_stiefel", "ccf_pool", "ecore")}
    if output.is_file():
        saved = torch.load(output, map_location="cpu", weights_only=False)
        if saved.get("source_sha256") == hashes:
            return saved
        raise MembershipMismatch("K8 moment cache source hashes changed; use a new arm output")
    bank = torch.load(paths["cnx_bank"], map_location="cpu", weights_only=False)
    stiefel = torch.load(paths["cnx_stiefel"], map_location="cpu", weights_only=False)
    groups, evidence = reconstruct_memberships(bank, stiefel["train"]["cnx_gray"])
    ecore = torch.load(paths["ecore"], map_location="cpu", weights_only=False)
    prior_path = root / "runs/v34_frontier/cache/v34_analytic_priors.pt"
    if not prior_path.is_file():
        raise MembershipMismatch("class A3 prior cache missing; candidate builder must not create untracked assets")
    class_priors = torch.load(prior_path, map_location="cpu", weights_only=False)
    pool = torch.load(paths["ccf_pool"], map_location="cpu", weights_only=False)
    candidate = build_k8_moments(pool["train"]["z"], groups, class_priors)
    candidate.update({"source_sha256": hashes, "membership": evidence})
    atomic_torch_save(output, candidate)
    return candidate


def make_draft_transform(candidate: dict, *, mode: str, alpha_y: float = 1.0, alpha_c: float = 1.0):
    """Return the V35 opt-in callback; class mode returns its original A3."""
    if mode not in {"class", "K8-hard", "K8-shrunk"}:
        raise ValueError(f"unknown A3 profile: {mode}")

    def transform(z_e, tid, cnx_gray, cnx_bank, class_priors):
        from exp.v34_frontier.stage_a_startpoint import decompose_py_luma

        if mode == "class":
            from exp.v35_final import build_pcore_startpoint

            return build_pcore_startpoint(z_e, tid, class_priors, alpha_y=alpha_y, alpha_c=alpha_c)
        src_scene = F.normalize(F.avg_pool2d(cnx_gray.float(), 4).flatten(1), dim=-1)
        route = torch.einsum("bd,bkd->bk", src_scene, cnx_bank["sub_scene"].to(z_e.device).float()[tid]).argmax(1)
        selected = {key: candidate[key].to(z_e.device) for key in ("P_Y", "P_C", "u_y")}
        count = candidate["counts"].to(z_e.device)[tid, route].float()
        weight = count / (count + 10.0) if mode == "K8-shrunk" else (count > 0).float()
        for key in ("mu_low_1d", "std_low_1d", "mu_c", "std_c"):
            per_example = candidate[key].to(z_e.device)[tid, route]
            class_target = class_priors[key].to(z_e.device)[tid]
            w = weight.reshape(-1, *([1] * (per_example.ndim - 1)))
            selected[key] = class_target.lerp(per_example, w)
        # Apply A3 directly to per-example moments; build_pcore_startpoint's
        # contract indexes style-first tables by tid and cannot accept this
        # already-routed batch tensor without adding an erroneous batch axis.
        zf = z_e.float()
        delta = torch.zeros_like(zf)
        p_y = selected["P_Y"]
        p_c = selected["P_C"]
        u_y = selected["u_y"]
        if alpha_y != 0:
            low, _, _ = decompose_py_luma(zf, p_y, kernel_size=19, sigma=4.5)
            scalar = torch.einsum("c,bchw->bhw", u_y, low).unsqueeze(1)
            scalar_new = ((scalar - scalar.mean((2, 3), keepdim=True)) /
                          scalar.std((2, 3), keepdim=True, unbiased=False).clamp_min(1e-4) *
                          selected["std_low_1d"] + selected["mu_low_1d"])
            low_new = scalar_new * u_y.view(1, 4, 1, 1)
            delta = delta + float(alpha_y) * (low_new - low)
        if alpha_c != 0:
            chroma = torch.einsum("ij,bjhw->bihw", p_c, zf)
            chroma_new = ((chroma - chroma.mean((2, 3), keepdim=True)) /
                          chroma.std((2, 3), keepdim=True, unbiased=False).clamp_min(1e-4) *
                          selected["std_c"] + selected["mu_c"])
            matched = torch.einsum("ij,bjhw->bihw", p_c, chroma_new)
            delta = delta + float(alpha_c) * (matched - chroma)
        return zf + delta

    return transform
