import hashlib
import json

import numpy as np
import pytest
import torch
from torch import nn

from exp.paper_evidence import f1_shared_protocol as contract


def test_feature_contract_checks_dimensions_finiteness_and_unit_norm():
    valid = {key: torch.nn.functional.normalize(torch.ones(3, dim), dim=-1)
             for key, dim in contract.DIMENSIONS.items()}
    record = contract.validate_features(valid, 3)
    assert set(record) == set(contract.DIMENSIONS)
    assert len(record["dino"]["sha256"]) == 64

    wrong = dict(valid, dino=torch.ones(3, 383))
    with pytest.raises(ValueError, match=r"floating \(3,384\)"):
        contract.validate_features(wrong, 3)
    nonfinite = dict(valid, csd=torch.full((3, 768), float("nan")))
    with pytest.raises(ValueError, match="nonfinite"):
        contract.validate_features(nonfinite, 3)
    not_normalized = dict(valid, clip=torch.ones(3, 512))
    with pytest.raises(ValueError, match="unit-normalized"):
        contract.validate_features(not_normalized, 3)


def test_only_exact_uint8_rgb512_outputs_are_accepted():
    assert contract.validate_output_u8(torch.zeros(2, 3, 512, 512, dtype=torch.uint8))["shape"] == [2, 3, 512, 512]
    with pytest.raises(ValueError, match="uint8"):
        contract.validate_output_u8(torch.zeros(1, 3, 512, 512))
    with pytest.raises(ValueError, match="512,512"):
        contract.validate_output_u8(torch.zeros(1, 3, 256, 256, dtype=torch.uint8))


def test_evaluation_contract_binds_payload_but_excludes_driver():
    payload = {
        "models": {name: {"source": "actual_loaded_state_dict", "n_tensors": 1,
                           "sha256": "a" * 64}
                   for name in ("dino", "csd", "clip", "lpips")},
        "code": {}, "packages": {}, "precision": {}, "preprocess": {},
        "inputs": {
            "source_pixels": {"shape": [150, 3, 512, 512], "dtype": "torch.uint8", "sha256": "b" * 64},
            "original_reference_pixels": [{"index": i} for i in range(150)],
            "style_order": list(contract.STYLES),
            "source_features": {"dino": {"shape": [150, 384], "sha256": "c" * 64},
                                "csd": {"shape": [150, 768], "sha256": "d" * 64}},
            "original_reference_features": {k: {"shape": [150, d], "sha256": "e" * 64}
                                             for k, d in contract.DIMENSIONS.items()},
        },
    }
    make = lambda p: {"schema": contract.SCHEMA, "evaluator_hash": contract._json_hash(p), "contract": p}
    first = make(payload)
    assert contract.check_evaluation_contract(first) == first["evaluator_hash"]
    with_driver_field = dict(first, scorer={"driver": "SG"})
    with pytest.raises(ValueError, match="driver provenance"):
        contract.check_evaluation_contract(with_driver_field)
    changed = json.loads(json.dumps(payload))
    changed["models"]["dino"]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="evaluator_hash"):
        contract.check_evaluation_contract({**first, "contract": changed})

