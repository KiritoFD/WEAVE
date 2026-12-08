"""Extract one aligned, CPU-only mechanism comparison from archived raw batches."""

import json
from pathlib import Path

import torch
from PIL import Image

from src.utils.raw_batch import load_raw_batch


ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "tmp/mechanism_raw"
OUT = ROOT / "icme2027/figures/mechanism_task009"
INDEX = 9
TASK_ID = "Early_Renaissance/Early_Renaissance__andrea-mantegna_maria-with-the-sleeping-child-1455/Ukiyo_e"
ARMS = {
    "source_chroma": "P1_A1_src_chroma_s100",
    "e_draft": "P1_A2_ecore_s100",
    "e_a3": "P1_A3_ecore_a3_s100",
    "shared_flow": "P9_U58_self_ep_s100",
    "specialized_flow": "P8_CLEAVE_Final_s100",
    "full_decoder": "P9B_p8_s100_D0_sdvae",
    "pruned_decoder": "P9B_p8_s100_D2_s10b",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT / "data/test/Early_Renaissance/Early_Renaissance__andrea-mantegna_maria-with-the-sleeping-child-1455.jpg"
    reference = ROOT / "datasets/distinct5_512/train/Ukiyo_e/Ukiyo_e__katsushika-hokusai_tea-house-at-koishikawa-the-morning-after-a-snowfall.jpg"
    Image.open(source).convert("RGB").resize((512, 512), Image.Resampling.BICUBIC).save(OUT / "source.png")
    Image.open(reference).convert("RGB").save(OUT / "target_reference.png")

    latents = {}
    for name, arm in ARMS.items():
        payload = load_raw_batch(RAW / f"{arm}.pt")
        assert payload["ids"][INDEX] == TASK_ID
        rgb = payload["rgb_u8"][INDEX].permute(1, 2, 0).numpy()
        Image.fromarray(rgb).save(OUT / f"{name}.png")
        if name in {"full_decoder", "pruned_decoder"}:
            latents[name] = payload["z_final"][INDEX]
    assert torch.equal(latents["full_decoder"], latents["pruned_decoder"])

    provenance = {
        "task_id": TASK_ID,
        "batch_index": INDEX,
        "target_reference": str(reference.relative_to(ROOT)),
        "source": str(source.relative_to(ROOT)),
        "raw_batch_root": "/root/Workspace/WEAVE/runs/v35_final/raw",
        "arms": ARMS,
        "decoder_latents_identical": True,
        "source_resize": "512x512 bicubic; outputs exported unchanged from rgb_u8",
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
