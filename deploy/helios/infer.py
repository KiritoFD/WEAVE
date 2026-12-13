"""Run one deterministic HELIOS edit from an RGB image."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image

from .pipeline import ADOPTED_SHA256, I09, HeliosPipeline, load_rgb, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path,
                        help="JSON mapping the 8 adopted roles to existing checkpoint paths")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target", required=True, type=int, choices=range(5))
    parser.add_argument("--seed", type=int, default=20261185)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    weights_path = args.weights.resolve()
    weights_json = json.loads(weights_path.read_text(encoding="utf-8"))
    if set(weights_json) != set(ADOPTED_SHA256):
        raise ValueError(f"weights JSON roles must equal {sorted(ADOPTED_SHA256)}")
    weights = {role: Path(path) if Path(path).is_absolute() else weights_path.parent / path
               for role, path in weights_json.items()}
    pipeline = HeliosPipeline(weights, device=args.device)
    rgb01 = load_rgb(args.input)
    noise = torch.randn((1, 4, 64, 64), generator=torch.Generator(device="cpu").manual_seed(args.seed))
    output = pipeline.infer(rgb01, args.target, noise=noise)
    output_u8 = output[0].mul(255).round().clamp(0, 255).byte().cpu().permute(1, 2, 0).numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(output_u8, mode="RGB").save(args.output)

    receipt = {
        "schema": "helios_single_image_inference_v1",
        "route": "A0 -> E00(lambda=.90) -> A3 -> P11(I09,K1 arithmetic mean,2B) -> S10B",
        "weights": {role: {"path": str(path), "sha256": sha256_file(path),
                           "adopted_sha256": ADOPTED_SHA256[role]} for role, path in weights.items()},
        "input": str(args.input.resolve()),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "output": str(args.output.resolve()),
        "output_shape": list(output.shape),
        "output_finite": bool(torch.isfinite(output).all()),
        "target_style_id": args.target,
        "noise_seed": args.seed,
        "device": str(args.device),
        "schedule": I09,
        "decoder_contract": "scaled latent divided by 0.18215 once; S10 checkpoint PQC applied once",
    }
    args.output.with_suffix(args.output.suffix + ".json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "HELIOS_ONE_IMAGE_OK", "output": str(args.output),
                      "shape": list(output.shape), "route": receipt["route"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
