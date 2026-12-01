"""R4 E300 CPU teacher-band audit and separately invoked CUDA feature parity.

CPU mode reads scaled latent endpoints only. It does not claim RGB/model quality.
Feature parity loads the real E/S10/VGG/CNX path and is a serial GPU job; never
invoke it while another job owns the GPU.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import torch

from exp.r4_recipe_tuning.continuation.runtime.assets import configured_paths, cpu_load, sha256_ids
from exp.r4_recipe_tuning.checkpoint import sha256_file
from exp.r4_recipe_tuning.objectives import high_frequency_energy_deficit
from src.utils.runtime import REPO
from src.utils.structure import dwt2_haar


def select_pairs(pairs: dict, count: int, seed: int) -> torch.Tensor:
    """Balanced target styles, unique cross pair rows, independent CPU RNG."""
    if count <= 0 or count % 5:
        raise ValueError("pair count must be a positive multiple of five")
    gen, selected = torch.Generator().manual_seed(seed), []
    for style in range(5):
        eligible = ((~pairs["same"].bool()) & (pairs["tid"] == style)).nonzero().flatten()
        if len(eligible) < count // 5:
            raise ValueError(f"style {style} has fewer than {count // 5} cross pairs")
        selected.append(eligible[torch.randperm(len(eligible), generator=gen)[:count // 5]])
    return torch.cat(selected)


def _bands(x: torch.Tensor) -> dict[str, torch.Tensor]:
    ll, lh, hl, hh = dwt2_haar(x.float())
    _, lh2, hl2, hh2 = dwt2_haar(ll)
    return dict(zip(("LH1", "HL1", "HH1", "LH2", "HL2", "HH2"), (lh, hl, hh, lh2, hl2, hh2)))


def band_audit(a: torch.Tensor, b: torch.Tensor, alpha: torch.Tensor) -> dict:
    result, bands_a, bands_b = {}, _bands(a), _bands(b)
    for name, ba in bands_a.items():
        bb = bands_b[name]
        data = high_frequency_energy_deficit(ba, bb, alpha)
        e_a, e_b = ba.square().mean((2, 3)), bb.square().mean((2, 3))
        w = alpha.float().view(-1, 1)
        bary = (1 - w) * e_a + w * e_b
        error = (data["energy_mix"] - data["energy_identity"]).abs()
        result[name] = {"endpoint_a_energy_per_channel": e_a.mean(0).tolist(),
                        "endpoint_b_energy_per_channel": e_b.mean(0).tolist(),
                        "bary_energy_per_channel": bary.mean(0).tolist(),
                        "mix_energy_per_channel": data["energy_mix"].mean(0).tolist(),
                        "deficit_per_channel": data["deficit"].mean(0).tolist(),
                        "deficit_fraction_mean": float((data["deficit"] / bary.clamp_min(1e-12)).mean()),
                        "centered_corr_mean": float(data["centered_corr"].mean()),
                        "identity_max_abs_error": float(error.max())}
    return result


def cpu_teacher_audit(root: Path, *, count: int = 300, seed: int = 20261129) -> dict:
    from exp.v28_unified.train_student import MODE_PATTERN_2TIER, _compute_targets, _sample_strengths_and_targets
    root = root.resolve()
    paths = configured_paths(root)
    train, pairs = cpu_load(paths["ccf_pool"])["train"], cpu_load(paths["e_pool"])
    rows = select_pairs(pairs, count, seed)
    src, tid = pairs["src"][rows].long(), pairs["tid"][rows].long()
    source, a, b = train["z"][src].float(), pairs["hiC"][rows].float(), pairs["hiS"][rows].float()
    codes = MODE_PATTERN_2TIER[torch.arange(count) % len(MODE_PATTERN_2TIER)]
    levels, codes = _sample_strengths_and_targets(codes, count, torch.Generator().manual_seed(seed + 1), "2tier")
    alpha = ((levels - 0.45) / 0.55).clamp(0, 1)
    target = _compute_targets(source, a, None, b, levels, codes, "2tier")
    expected = torch.where((levels <= .45)[:, None, None, None],
                           source.lerp(a, (levels / .45).clamp(0, 1)[:, None, None, None]),
                           a.lerp(b, alpha[:, None, None, None]))
    active = codes == 3
    mapping = [{"pair_row": int(row), "train_row": int(si), "source_id": train["ids"][int(si)],
                "source_sid": int(train["sid"][int(si)]), "target_sid": int(ti), "same": False,
                "mode": int(code), "lambda": float(level), "alpha_hiC_hiS": float(w)}
               for row, si, ti, code, level, w in zip(rows, src, tid, codes, levels, alpha)]
    grid = {}
    for level in (.45, .50, .60, .75, 1.0):
        grid[str(level)] = band_audit(a, b, torch.full((count,), (level - .45) / .55))
    return {"schema_version": 1, "observed_utc": datetime.now(timezone.utc).isoformat(), "root": str(root),
            "scope": "CPU scaled-latent teacher endpoints; no S10/RGB or E response measured", "gpu_executed": False,
            "sample_count": count, "seed": seed, "selection": "unique cross pair rows; equal target-style counts",
            "train_ids_sha256": sha256_ids(list(train["ids"])),
            "selected_pair_rows_sha256": hashlib.sha256(rows.numpy().tobytes()).hexdigest(),
            "target_style_counts": dict(Counter(tid.tolist())), "mode_counts": dict(Counter(codes.tolist())),
            "mode_contract": {"0": "lambda=.45 -> hiC", "1": "lambda=1 -> hiS", "2": "source->hiC at lambda/.45",
                              "3": "hiC->hiS at alpha=(lambda-.45)/.55", "same": "trainer overrides target with source"},
            "target_mapping_max_abs_error": float((target - expected).abs().max()),
            "mode0_equals_hiC": bool(torch.equal(target[codes == 0], a[codes == 0])),
            "mode1_equals_hiS": bool(torch.equal(target[codes == 1], b[codes == 1])),
            "mapping": mapping, "mode3_bands": band_audit(a[active], b[active], alpha[active]), "lambda_grid": grid}


def gradient_comparison(actual: torch.Tensor, reference: torch.Tensor, *, rtol: float, atol: float) -> dict:
    aa, bb = actual.float().flatten(), reference.float().flatten()
    finite = bool(torch.isfinite(aa).all() and torch.isfinite(bb).all())
    relative = float((aa - bb).norm() / bb.norm().clamp_min(1e-12))
    return {"passed": finite and relative <= rtol and bool(torch.allclose(aa, bb, rtol=rtol, atol=atol)), "finite": finite,
            "max_abs_error": float((aa - bb).abs().max()),
            "relative_l2": relative,
            "cosine": float(torch.nn.functional.cosine_similarity(aa, bb, dim=0)),
            "reference_norm": float(bb.norm())}


def feature_gradient_parity(root: Path, *, device: str = "cuda", seed: int = 20261129,
                            rtol: float = .03, atol: float = 2e-5,
                            precision: str = "bfloat16") -> dict:
    """Real E output, S10 and three style losses; enumerate Bernoulli endpoints.

    Compare deterministic barycenter with (1-alpha)*sample(A)+alpha*sample(B).
    Use weighted full batches so reductions match the trainer. Same and low
    lambda rows keep their original texture target. Structural terms are zeroed
    in BOTH expressions to isolate style; Haar is never changed or required.
    """
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("feature-target parity requires an explicit available CUDA device")
    if precision not in {"bfloat16", "float32"}:
        raise ValueError(f"unsupported parity precision: {precision}")
    root = root.resolve()
    from exp.v28_unified.student_models import build_student_model
    from exp.v28_unified.train_duel import _DuelPerceptualCritic
    from exp.v28_unified.train_student import _compute_targets
    paths = configured_paths(root)
    pack, pairs = cpu_load(paths["ccf_pool"]), cpu_load(paths["e_pool"])
    train, st = pack["train"], cpu_load(paths["cnx_stiefel"])
    cross = select_pairs(pairs, 5, seed)[:3]
    same_row = pairs["same"].nonzero().flatten()[:1]
    rows = torch.cat((cross, same_row))
    src, tid = pairs["src"][rows].long(), pairs["tid"][rows].long().to(device)
    same = pairs["same"][rows].bool().to(device)
    levels, codes = torch.tensor([.60, .75, .25, .60], device=device), torch.tensor([3, 3, 2, 0], device=device)
    alpha, active = ((levels - .45) / .55).clamp(0, 1), (codes == 3) & ~same
    source, a, b = train["z"][src].float().to(device), pairs["hiC"][rows].float().to(device), pairs["hiS"][rows].float().to(device)
    target = _compute_targets(source, a, None, b, levels, codes, "2tier")
    target = torch.where(same[:, None, None, None], source, target)
    warm = cpu_load(paths["ecore"])
    model = build_student_model(warm.get("arch", "unet"), warm["raw_stats"].shape[-1], device=device)
    model.load_state_dict(warm["ema"], strict=True)
    model.eval()
    noise = torch.randn(source.shape, generator=torch.Generator(device=device).manual_seed(seed), device=device)
    if precision == "float32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model.float()
    autocast = (torch.autocast("cuda", dtype=torch.bfloat16) if precision == "bfloat16"
                else torch.autocast("cuda", enabled=False))
    with autocast:
        prediction = model(source, train["c_64"][src].to(device).float(), st["train"]["q32"][src].to(device).float(),
                           tid, levels, warm["raw_stats"].to(device).float(),
                           {k: v.to(device).float() for k, v in warm["priors"].items()}, noise=noise)
    critic = _DuelPerceptualCritic(pack["luma_proj"], device=device, precision=precision)
    cross_all = (~pairs["same"]).nonzero().flatten()
    critic.set_moment_scale(pairs["hiS"][cross_all[::125][:48]])
    gen = torch.Generator(device=device).manual_seed(seed + 2)
    proj = tuple(torch.linalg.qr(torch.randn(c, 64, device=device, generator=gen), mode="reduced").Q for c in (64, 128, 256))
    checks = {}
    for name, weights in (("moments", (1., 0., 0.)), ("vgg_swd", (0., 1., 0.)), ("cnx_swd", (0., 0., 1.)),
                          ("combined", (.25, .22, .28))):
        kwargs = dict(w_mom=weights[0], w_vgg_swd=weights[1], w_cnx_swd=weights[2], w_gss=0., w_lcn=0.)
        def evaluate(**extra):
            return critic.compute_pixel_and_struct(prediction, target, source, same, levels, proj, **kwargs, **extra)[0]
        actual = evaluate(r4_endpoint_a=a, r4_endpoint_b=b, r4_alpha=alpha, r4_bary_mask=active)
        grad_actual = torch.autograd.grad(actual, prediction)[0]
        # For inactive rows alpha weight is set to zero, preserving exactly
        # one copy of their original target in the reference expression.
        w = torch.where(active, alpha, torch.zeros_like(alpha))
        la = evaluate(r4_endpoint_sample=a, r4_bary_mask=active, sample_weights=1 - w)
        grad_a = torch.autograd.grad(la, prediction)[0]
        lb = evaluate(r4_endpoint_sample=b, r4_bary_mask=active, sample_weights=w)
        grad_b = torch.autograd.grad(lb, prediction)[0]
        checks[name] = gradient_comparison(grad_actual, grad_a + grad_b, rtol=rtol, atol=atol)
        checks[name].update(actual_loss=float(actual.detach()), reference_loss=float((la + lb).detach()))
        if name == "combined":
            params = list(model.parameters())
            ga = torch.autograd.grad(prediction, params, grad_actual, retain_graph=True, allow_unused=True)
            gr = torch.autograd.grad(prediction, params, grad_a + grad_b, allow_unused=True)
            checks["ecore_parameter_gradient"] = gradient_comparison(
                torch.cat([g.flatten() for g in ga if g is not None]),
                torch.cat([g.flatten() for g in gr if g is not None]), rtol=rtol, atol=atol)
    return {"schema_version": 1, "observed_utc": datetime.now(timezone.utc).isoformat(), "root": str(root),
            "scope": "style feature-target gradient parity on real E/S10/VGG/CNX; enumerated endpoint expectation",
            "passed": all(x["passed"] for x in checks.values()), "gpu_executed": True, "device": device,
            "precision": precision, "tf32_enabled": (torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32),
            "model_dtype": str(next(model.parameters()).dtype), "s10_dtype": str(critic.pixel.decoder_dtype),
            "haar_target": "original", "endpoint_haar_required": False, "rtol": rtol, "atol": atol,
            "seed": seed, "pair_rows": rows.tolist(), "train_rows": src.tolist(), "alpha": alpha.tolist(),
            "active": active.tolist(), "checks": checks,
            "source_sha256": {key: sha256_file(paths[key]) for key in ("ecore", "s10", "cnx_stiefel")},
            "implementation_sha256": {str(path.relative_to(root)): sha256_file(path) for path in
                                      (root / "exp/v28_unified/train_duel.py", root / "exp/r4_recipe_tuning/continuation/runtime/diagnostics.py")},
            "train_ids_sha256": sha256_ids(list(train["ids"])),
            "limitation": "four real rows with fixed projections/noise; does not claim quality or sampled variance"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO)
    parser.add_argument("--mode", choices=("teacher-bands", "feature-parity"), default="teacher-bands")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--rtol", type=float, default=.03)
    parser.add_argument("--atol", type=float, default=2e-5)
    parser.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite diagnostic: {args.output}")
    torch.set_num_threads(args.cpu_threads)
    report = (cpu_teacher_audit(args.root, count=args.pairs, seed=args.seed) if args.mode == "teacher-bands" else
              feature_gradient_parity(args.root, device=args.device, seed=args.seed, rtol=args.rtol, atol=args.atol,
                                      precision=args.precision))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"output": str(args.output), "scope": report["scope"], "passed": report.get("passed"),
                      "gpu_executed": report["gpu_executed"]}, ensure_ascii=False))
    if report.get("passed") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
