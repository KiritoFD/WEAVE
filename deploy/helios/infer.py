"""Run one deterministic HELIOS edit from an RGB image."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image

from paths import eval_cache_root, resolve_config_path

from .pipeline import ADOPTED_SHA256, HeliosPipeline, inference_plan, inference_roles, load_rgb, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path(__file__).with_name("weights.json"),
                        help="portable JSON mapping adopted roles to relative/root-token paths")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target", required=True, type=int, choices=range(5))
    parser.add_argument("--mode", choices=("e", "p"), default="p")
    parser.add_argument("--strength", type=float)
    parser.add_argument("--seed", type=int, default=20261185)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    weights_path = args.weights.resolve()
    weights_json = json.loads(weights_path.read_text(encoding="utf-8"))
    if set(weights_json) != set(ADOPTED_SHA256):
        raise ValueError(f"weights JSON roles must equal {sorted(ADOPTED_SHA256)}")
    plan = inference_plan(args.mode, args.strength)
    required = inference_roles(args.mode)

    def resolve_weight(value: str) -> Path:
        if value.startswith("@eval/"):
            return eval_cache_root(*value[len("@eval/"):].split("/"))
        return Path(resolve_config_path(value))

    weights = {role: resolve_weight(weights_json[role]) for role in required}
    pipeline = HeliosPipeline(weights, mode=args.mode, device=args.device)
    rgb01 = load_rgb(args.input)
    noise = torch.randn((1, 4, 64, 64), generator=torch.Generator(device="cpu").manual_seed(args.seed))
    output = pipeline.infer(rgb01, args.target, strength=float(plan["strength"]), noise=noise)
    output_u8 = output[0].mul(255).round().clamp(0, 255).byte().cpu().permute(1, 2, 0).numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(output_u8, mode="RGB").save(args.output)

    receipt = {
        "schema": "helios_single_image_inference_v1",
        "mode": args.mode,
        "route": (f"A0 -> E00(lambda={plan['lambda_e']:.2f}) -> S10B" if args.mode == "e" else
                  f"A0 -> E00(lambda={plan['lambda_e']:.2f}) -> A3 -> P11(s={plan['strength']:.2f},K1,2B) -> S10B"),
        "weights": {role: {"path": str(path), "sha256": sha256_file(path),
                           "adopted_sha256": ADOPTED_SHA256[role]} for role, path in weights.items()},
        "input": str(args.input.resolve()),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "output": str(args.output.resolve()),
        "output_shape": list(output.shape),
        "output_finite": bool(torch.isfinite(output).all()),
        "target_style_id": args.target,
        "strength": plan["strength"],
        "noise_seed": args.seed,
        "device": str(args.device),
        "schedule": plan,
        "decoder_contract": "scaled latent divided by 0.18215 once; S10 checkpoint PQC applied once",
    }
    args.output.with_suffix(args.output.suffix + ".json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "HELIOS_ONE_IMAGE_OK", "output": str(args.output),
                      "shape": list(output.shape), "route": receipt["route"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
