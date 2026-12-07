"""Synthetic CPU contract checks; never launches a model or a CUDA process."""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import UnidentifiedImageError
import torch

from src.eval.ablation.output import AblationPNGWriter
from src.eval.ablation.runner import contract_hash, hash_bundle
from src.eval.ablation.trained.contracts import (
    ASSETS, CODE_INPUTS, SCORING_CACHES, Checkpoint, Request, checkpoint_arms, inputs_contract,
    prepare_bundle, prepare_manifest, verify_checkpoint,
)
from src.eval.ablation.trained.runner import validate_png, validate_score
from src.eval.ablation.trained import runner
from src.utils.runtime import read_json, save_json, sha256_file


HERE = Path(__file__).resolve().parent


class Contracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cpu_fixture_", dir=HERE)
        self.root = Path(self.temporary.name).resolve()
        assert self.root.is_relative_to(HERE)
        self.addCleanup(self.temporary.cleanup)
        self.production = self.root / "production"
        self.production.mkdir()
        for name in ASSETS:
            (self.production / name).write_bytes(f"frozen:{name}".encode())
        assets = {name: {"source_rel": f"fixed/{name}", "bytes": (self.production / name).stat().st_size,
                         "sha256": sha256_file(self.production / name)} for name in ASSETS}
        save_json(self.production / "manifest.json", {
            "assets": assets, "created_utc": "frozen-production", "schedule": {"steps": 6},
            "total_bytes": sum(item["bytes"] for item in assets.values()),
        })
        self.identity = hash_bundle(self.production)
        self.training = {"cores": ["E"], "seed": 42, "e": {"updates": 2800, "paired_rng": True}}
        save_json(self.root / "train.json", self.training)
        self.saved = {"ema": {"w": torch.arange(4.0)}, "raw_stats": torch.zeros(5, 8),
                      "priors": {"p": torch.ones(2)}, "weight_type": "online", "step": 2800,
                      "recipe": {"seed": 42, "paired_rng": True}, "arch": "unet", "nodino": True}
        torch.save(self.saved, self.root / "online.pt")
        self.item = Checkpoint("B1_full_seed42", "online.pt", sha256_file(self.root / "online.pt"),
                               "online", 2800, 42, "train.json", sha256_file(self.root / "train.json"))

    def test_checkpoint_identity_and_p_schema(self):
        verified = verify_checkpoint(self.root, "E", self.item)
        self.assertEqual(verified["state_shapes"], {"w": [4]})
        for changed in (replace(self.item, seed=43), replace(self.item, step=2801),
                        replace(self.item, weight_type="fixed_994"), replace(self.item, sha256="0" * 64)):
            with self.assertRaises(ValueError):
                verify_checkpoint(self.root, "E", changed)
        save_json(self.root / "train_p.json", {"cores": ["P"], "seed": 42,
                                             "p": {"updates": 3500, "paired_rng": True}})
        torch.save({**self.saved, "step": 3500, "weight_type": "fixed_994",
                    "cfg": {"seed": 42, "paired_rng": True}}, self.root / "fixed_994.pt")
        p = replace(self.item, path="fixed_994.pt", sha256=sha256_file(self.root / "fixed_994.pt"),
                    step=3500, weight_type="fixed_994", training_request="train_p.json",
                    training_request_sha256=sha256_file(self.root / "train_p.json"))
        self.assertEqual(verify_checkpoint(self.root, "P", p)["weight_type"], "fixed_994")

    def test_isolated_and_reproducible_bundle(self):
        before = hash_bundle(self.production)
        left = prepare_bundle(self.root, self.production, self.root / "left", "E", self.item, self.identity)
        right = prepare_bundle(self.root, self.production, self.root / "right", "E", self.item, self.identity)
        self.assertEqual(left, right)
        self.assertEqual(before, hash_bundle(self.production))
        self.assertEqual(left["assets"]["ecore.pt"], self.item.sha256)
        for name in ASSETS - {"ecore.pt"}:
            self.assertEqual(left["assets"][name], self.identity["assets"][name])
        self.assertEqual(left, prepare_bundle(self.root, self.production, self.root / "left",
                                             "E", self.item, self.identity))
        manifest = read_json(self.root / "left/manifest.json")
        self.assertEqual(manifest["total_bytes"], sum(v["bytes"] for v in manifest["assets"].values()))
        (self.root / "left/pcore.pt").write_bytes(b"corrupted")
        with self.assertRaises(ValueError):
            prepare_bundle(self.root, self.production, self.root / "left", "E", self.item, self.identity)

    def test_interrupted_bundle_and_p_replacement(self):
        partial = self.root / "partial"
        partial.mkdir()
        (partial / "a0_encoder.pt").write_bytes((self.production / "a0_encoder.pt").read_bytes())
        p = prepare_bundle(self.root, self.production, partial, "P", self.item, self.identity)
        self.assertEqual(p["assets"]["pcore.pt"], self.item.sha256)
        self.assertEqual(p["assets"]["ecore.pt"], self.identity["assets"]["ecore.pt"])

    def test_request_and_manifest_change_rejected(self):
        raw = {"schema_version": 1, "component": "E", "production_bundle": "production",
               "production_manifest_sha256": self.identity["manifest_sha256"],
               "production_assets": self.identity["assets"], "output_dir": "output",
               "checkpoints": [asdict(self.item)], "batch_size": 8, "referee_batch": 16,
               "compile_mode": "", "referee_files": {}, "referee_csd_fp16": False}
        save_json(self.root / "request.json", raw)
        self.assertEqual(Request.read(self.root / "request.json").checkpoints, [self.item])
        output = self.root / "output"
        contract = {"checkpoint": asdict(self.item)}
        first = prepare_manifest(output, contract)
        self.assertEqual(first, prepare_manifest(output, contract))
        with self.assertRaises(ValueError):
            prepare_manifest(output, {"checkpoint": asdict(replace(self.item, seed=43))})
        raw["checkpoints"].append(asdict(self.item))
        save_json(self.root / "request.json", raw)
        with self.assertRaises(ValueError):
            Request.read(self.root / "request.json")

    def test_fixed_arm_coverage_and_separate_weight_types(self):
        online = checkpoint_arms("E", self.item)
        ema = checkpoint_arms("E", replace(self.item, weight_type="fixed_994"))
        self.assertEqual([arm["knob"] for arm in online[:4]], [.5, .75, .9, 1.])
        self.assertTrue(all(arm["kind"] == "e" and arm["analytic"] == "A0" for arm in online[:4]))
        self.assertEqual((online[4]["kind"], online[4]["analytic"], online[4]["knob"]), ("p", "A3", 1.))
        self.assertFalse({arm["name"] for arm in online} & {arm["name"] for arm in ema})
        self.assertEqual([arm["knob"] for arm in checkpoint_arms("P", self.item)], [.6, .85, 1., 1.25, 1.5])

    def test_full_inputs_preflight_detects_source_and_topology_drift(self):
        (self.production / "ecore.pt").write_bytes((self.root / "online.pt").read_bytes())
        manifest = read_json(self.production / "manifest.json")
        manifest["assets"]["ecore.pt"].update(
            sha256=sha256_file(self.production / "ecore.pt"),
            bytes=(self.production / "ecore.pt").stat().st_size)
        save_json(self.production / "manifest.json", manifest)
        identity = hash_bundle(self.production)
        source = self.root / "source.png"
        source.write_bytes(b"fixed-source-pixels")
        tasks = [{"task_id": f"task{i}", "source_rel_path": "source.png",
                  "source_sha256": sha256_file(source), "is_cross": i < 600} for i in range(750)]
        save_json(self.root / "eval_protocol/tasks_750.json", {"tasks": tasks})
        save_json(self.root / "eval_protocol/references_v1.json", {"references": {}})
        for path in (*SCORING_CACHES, *CODE_INPUTS):
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(f"frozen-fixture:{path}".encode())
        request = Request(1, "E", "production", identity["manifest_sha256"], identity["assets"],
                          "output", [self.item], 8, 16, "",
                          {path: sha256_file(self.root / path) for path in SCORING_CACHES}, False)
        request_path = self.root / "request.json"
        save_json(request_path, asdict(request))
        contract, actual_tasks = inputs_contract(self.root, request_path, request)
        self.assertEqual(actual_tasks, tasks)
        self.assertEqual(contract["request_sha256"], sha256_file(request_path))
        with (patch.object(runner, "ROOT", self.root),
              patch("sys.argv", ["runner", "--config", str(request_path), "--validate-only"]),
              patch.object(torch.cuda, "is_available", side_effect=AssertionError("GPU preflight forbidden"))):
            runner.main()
        self.assertEqual(read_json(self.root / "output/run_manifest.json")["epsilon_seed"], runner.EVAL_SEED)
        source.write_bytes(b"changed-source")
        with self.assertRaises(ValueError):
            inputs_contract(self.root, request_path, request)
        source.write_bytes(b"fixed-source-pixels")
        torch.save({**self.saved, "ema": {"w": torch.zeros(5)}}, self.root / "different.pt")
        changed = replace(self.item, path="different.pt", sha256=sha256_file(self.root / "different.pt"))
        with self.assertRaises(ValueError):
            inputs_contract(self.root, request_path, replace(request, checkpoints=[changed]))

    def test_png_and_score_resume_integrity(self):
        tasks = [{"task_id": f"s/t{i}", "source_style_id": 0,
                  "target_style_id": int(i < 600), "is_cross": i < 600} for i in range(750)]
        arm = checkpoint_arms("E", self.item)[0]
        arm["contract_sha256"] = contract_hash(arm)
        output = self.root / "evaluation"
        metadata = {"checkpoint_sha256": {"ecore.pt": self.item.sha256}, "epsilon_seed": 123}
        self.assertFalse(validate_png(output, arm, tasks, metadata))
        writer = AblationPNGWriter(arm["name"], output / "png", tasks,
                                  kind=f"ablation_{arm['family']}", metadata=metadata,
                                  contract_sha256=arm["contract_sha256"])
        writer.append([task["task_id"] for task in tasks[:400]], torch.zeros(400, 3, 4, 4))
        self.assertFalse(validate_png(output, arm, tasks, metadata))
        writer.append([task["task_id"] for task in tasks[400:]], torch.zeros(350, 3, 4, 4))
        writer.finish()
        self.assertTrue(validate_png(output, arm, tasks, metadata))
        with self.assertRaises(ValueError):
            validate_png(output, arm, tasks, {**metadata, "epsilon_seed": 124})
        directory = output / "measured" / arm["name"]
        rows = [{"task_id": task["task_id"], "src_style_id": 0,
                 "tgt_style_id": task["target_style_id"], "is_cross": task["is_cross"]} for task in tasks]
        evaluation = {"n_total": 750, "n_cross": 600, "n_same": 150, "rows": rows, "summary": {}}
        save_json(directory / "eval.json", evaluation)
        self.assertFalse(validate_score(output, arm, tasks, metadata))
        save_json(directory / "summary_arm.json", {"synthetic": True})
        save_json(directory / "score_receipt.json", {
            "arm_contract_sha256": arm["contract_sha256"],
            "png_meta_sha256": sha256_file(output / "png" / arm["name"] / "meta.json"),
            "eval_sha256": sha256_file(directory / "eval.json"),
            "summary_sha256": sha256_file(directory / "summary_arm.json"),
        })
        self.assertTrue(validate_score(output, arm, tasks, metadata))
        save_json(directory / "eval.json", {**evaluation, "rows": list(reversed(rows))})
        with self.assertRaises(ValueError):
            validate_score(output, arm, tasks, metadata)
        save_json(directory / "eval.json", evaluation)
        (output / "png" / arm["name"] / "images/s__t0.png").write_bytes(b"corrupted")
        with self.assertRaises(UnidentifiedImageError):
            validate_png(output, arm, tasks, metadata)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Contracts)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    save_json(HERE / "cpu_validation.json", {"tests": result.testsRun, "success": result.wasSuccessful(),
              "failures": len(result.failures), "errors": len(result.errors),
              "hardware": "CPU synthetic fixtures only", "gpu_or_remote_operations": 0})
    raise SystemExit(0 if result.wasSuccessful() else 1)
