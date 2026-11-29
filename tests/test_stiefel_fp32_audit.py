from pathlib import Path

import torch
from torch import nn

from exp.paper_evidence.stiefel_s3 import (
    build_full_fp32_conditioner,
    frozen_samples,
)


def test_frozen_ns10_sample_contract_keeps_exact_150_plus_500_order():
    tasks = {
        "sources": [
            {"source_stem": f"test_{i}", "source_rel_path": f"data/test/{i}.jpg",
             "source_sha256": f"{i:064x}"}
            for i in range(150)
        ]
    }
    samples = ([{"id": f"test::test_{i}", "path": f"data/test/{i}.jpg",
                 "sha256": f"{i:064x}"} for i in range(150)]
               + [{"id": f"wikiart::painting_{i}", "path": f"datasets/wikiart/{i}.jpg",
                   "sha256": f"{i + 150:064x}"} for i in range(500)])
    audit = {"n_total": 650, "inputs": {"tasks_sha256": "tasks", "bundle_manifest_sha256": "bundle"},
             "sample_manifest": samples}
    assert frozen_samples(audit, tasks, tasks_sha256="tasks", bundle_sha256="bundle") == samples

    reordered = dict(audit, sample_manifest=list(reversed(samples)))
    try:
        frozen_samples(reordered, tasks, tasks_sha256="tasks", bundle_sha256="bundle")
    except ValueError as exc:
        assert "test150 order" in str(exc)
    else:
        raise AssertionError("Reordered frozen sample manifest must be rejected")


def test_full_fp32_conditioner_reloads_checkpoint_as_float32():
    calls = []

    class FakeConditioner(nn.Module):
        def __init__(self, cnx, w, wl, bl, **kwargs):
            super().__init__()
            self.stage3 = cnx.stage3
            self.kwargs = kwargs

    def loader(path, *, device, dtype):
        calls.append((Path(path), device, dtype))
        cnx = nn.Module()
        cnx.stage3 = nn.Conv2d(3, 4, 1).to(dtype=dtype)
        return cnx

    tiny = {"W_stiefel_cnx": torch.zeros(384, 32),
            "luma_proj": {"w": [0.0, 0.0, 0.0, 0.0], "b": 0.0}}
    fc = build_full_fp32_conditioner(Path("bundle"), tiny, device="cpu",
                                     loader=loader, factory=FakeConditioner)
    assert calls == [(Path("bundle/convnext_tiny.pth"), "cpu", torch.float32)]
    assert all(p.dtype == torch.float32 for p in fc.stage3.parameters())
    assert fc.kwargs["cnx_fp16"] is False
    assert fc.kwargs["use_exact_svd"] is True
