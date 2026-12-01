"""Compact, source-clustered analysis for 3060 simplification evaluations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ("original6", "steps4", "rebuild_core8", "unfiltered8", "unfiltered4")
LIMITS = {"dino_c_min_delta": -0.005, "dino_s_min_delta": -0.005,
          "csd_top1_pp_min_delta": -2.0, "same150_pp_min_delta": -2.0,
          "lpips_max_delta": 0.005}


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_local_source_contract(source: dict, protocol: dict):
    frozen = ROOT / "runs/deploy_3060/frozen"
    bundle = ROOT / "runs/deploy_3060/bundle"
    if sha(frozen / "freeze_manifest.json") != source["frozen_manifest_sha256"]:
        raise ValueError("Local frozen manifest does not match remote generation contract")
    manifest = read(frozen / "freeze_manifest.json")
    for row in manifest["files"]:
        path = frozen / row["path"]
        if not path.is_file() or sha(path) != row["sha256"]:
            raise ValueError(f"Frozen inference source changed: {row['path']}")
    if sha(bundle / "manifest.json") != source["bundle_manifest_sha256"]:
        raise ValueError("Local model bundle does not match remote generation contract")
    for name, asset in read(bundle / "manifest.json")["assets"].items():
        if sha(bundle / name) != asset["sha256"]:
            raise ValueError(f"Bundled asset changed: {name}")
    config = ROOT / "deploy/configs/compile_ps.json"
    if sha(config) != source["base_config_sha256"]:
        raise ValueError("Accepted compile_ps config differs from experiment contract")
    if sha(ROOT / "deploy/runtime.py") != source["runtime_sha256"]:
        raise ValueError("Deploy runtime differs from experiment contract")
    actual_experiments = {path.name: sha(path) for path in (ROOT / "deploy/trials").glob("*.py")}
    if actual_experiments != source["experiment_source_sha256"]:
        raise ValueError("Deploy trial code differs from the code used by the remote run")
    if sha(ROOT / "eval_protocol/tasks_750.json") != source["tasks_sha256"]:
        raise ValueError("Canonical Test750 task manifest differs from generation contract")
    if protocol["source_contract"] != source:
        raise ValueError("Trial protocol changed during the run")


def validate_rows(path: Path, tasks: list[dict]):
    value = read(path)
    expected = {row["task_id"]: row for row in tasks}
    rows = value.get("rows", [])
    if len(rows) != 750 or len({r["task_id"] for r in rows}) != 750:
        raise ValueError(f"{path}: expected 750 unique task rows")
    if [r["task_id"] for r in rows] != [r["task_id"] for r in tasks]:
        raise ValueError(f"{path}: task order differs from canonical Test750")
    for row in rows:
        task = expected[row["task_id"]]
        if (bool(row["is_cross"]), row["src_style_id"], row["tgt_style_id"], row["src_stem"]) != (
                bool(task["is_cross"]), task["source_style_id"], task["target_style_id"], task["source_stem"]):
            raise ValueError(f"{path}: task labels differ for {row['task_id']}")
        values = [float(row[field]) for field in ("dino_c", "dino_s", "lpips", "target_top1")]
        if not np.isfinite(values).all() or row["target_top1"] not in (0, 1):
            raise ValueError(f"{path}: invalid metric row {row['task_id']}")
    if (value.get("n_total"), value.get("n_cross"), value.get("n_same")) != (750, 600, 150):
        raise ValueError(f"{path}: wrong task totals")
    by_source = {}
    for row in rows:
        by_source.setdefault(row["src_stem"], []).append(row)
    if len(by_source) != 150 or any(sum(bool(r["is_cross"]) for r in rs) != 4 or len(rs) != 5
                                    for rs in by_source.values()):
        raise ValueError(f"{path}: expected 150 source clusters of 4 cross + 1 same")
    for partition, cross in (("cross600", True), ("same150", False)):
        selected = [row for row in rows if bool(row["is_cross"]) == cross]
        for field in ("dino_c", "dino_s", "lpips", "target_top1"):
            actual = float(np.mean([row[field] for row in selected]))
            if not np.isclose(actual, value["summary"][partition]["means"][field], atol=1e-10, rtol=0):
                raise ValueError(f"{path}: stale {partition}/{field} summary")
    return value


def paired_bootstrap(candidate: dict, reference: dict, seed=20261127, n_boot=2000, limits=None):
    """Paired percentile bootstrap over the 150 shared source clusters."""
    by_c = {r["task_id"]: r for r in candidate["rows"]}
    by_r = {r["task_id"]: r for r in reference["rows"]}
    if by_c.keys() != by_r.keys():
        raise ValueError("Paired comparison task ID sets differ")
    rows = [(by_c[tid], by_r[tid]) for tid in by_c]
    stems = sorted({c["src_stem"] for c, _ in rows})
    if len(stems) != 150:
        raise ValueError(f"Expected 150 source clusters; got {len(stems)}")
    groups = {stem: [(c, r) for c, r in rows if c["src_stem"] == stem] for stem in stems}
    rng = np.random.default_rng(seed)
    chosen = rng.integers(0, len(stems), size=(n_boot, len(stems)))

    def metric_delta(c, r, name):
        if name == "csd_top1_pp":
            return 100.0 * (float(c["target_top1"]) - float(r["target_top1"]))
        return float(c[name]) - float(r[name])

    result = {"n_sources": 150, "n_boot": n_boot, "cross600": {}, "same150": {}}
    for partition, cross in (("cross600", True), ("same150", False)):
        names = ("dino_c", "dino_s", "lpips", "csd_top1_pp") if cross else ("csd_top1_pp",)
        source_values = []
        for stem in stems:
            selected = [(c, r) for c, r in groups[stem] if bool(c["is_cross"]) == cross]
            source_values.append({name: np.asarray([metric_delta(c, r, name) for c, r in selected], dtype=float)
                                 for name in names})
        counts = np.asarray([len(next(iter(row.values()))) for row in source_values], dtype=float)
        total_count = counts.sum()
        for name in names:
            sums = np.asarray([row[name].sum() for row in source_values], dtype=float)
            boots = sums[chosen].sum(axis=1) / counts[chosen].sum(axis=1)
            result[partition][name] = {"delta": float(sums.sum() / total_count),
                                       "ci95_lo": float(np.percentile(boots, 2.5)),
                                       "ci95_hi": float(np.percentile(boots, 97.5))}
    lim = limits or LIMITS
    checks = {
        "dino_c": result["cross600"]["dino_c"]["ci95_lo"] >= lim["dino_c_min_delta"],
        "dino_s": result["cross600"]["dino_s"]["ci95_lo"] >= lim["dino_s_min_delta"],
        "csd_top1": result["cross600"]["csd_top1_pp"]["ci95_lo"] >= lim["csd_top1_pp_min_delta"],
        "same150": result["same150"]["csd_top1_pp"]["ci95_lo"] >= lim["same150_pp_min_delta"],
        "lpips": result["cross600"]["lpips"]["ci95_hi"] <= lim["lpips_max_delta"],
    }
    point_checks = {
        "dino_c": result["cross600"]["dino_c"]["delta"] >= lim["dino_c_min_delta"],
        "dino_s": result["cross600"]["dino_s"]["delta"] >= lim["dino_s_min_delta"],
        "csd_top1": result["cross600"]["csd_top1_pp"]["delta"] >= lim["csd_top1_pp_min_delta"],
        "same150": result["same150"]["csd_top1_pp"]["delta"] >= lim["same150_pp_min_delta"],
        "lpips": result["cross600"]["lpips"]["delta"] <= lim["lpips_max_delta"],
    }
    result.update(checks=checks, point_checks=point_checks,
                  status="pass" if all(checks.values()) else ("inconclusive" if all(point_checks.values()) else "reject"))
    return result


def verify_generation(out, name, variant, protocol, tasks, matrix_sha):
    receipt_path = out / f"{name}_generation.json"
    timing_path = out / f"{name}_timing.json"
    meta_path = out / "raw" / f"{name}_p_s072" / "meta.json"
    receipt, timing, meta = read(receipt_path), read(timing_path), read(meta_path)
    contract = receipt["contract"]
    if (contract["source"] != protocol["source_contract"] or contract["matrix_sha256"] != matrix_sha
            or contract["variant"] != variant or timing["contract"] != contract):
        raise ValueError(f"Generation/timing contract differs for {name}")
    if (contract.get("mode"), contract.get("strength"), contract.get("startup"),
            contract.get("cfg_branches"), contract.get("same_bypass")) != ("e_to_p", 0.72, "midpoint", 4, False):
        raise ValueError(f"Unexpected inference protocol for {name}")
    if receipt["meta_sha256"] != sha(meta_path):
        raise ValueError(f"Raw meta changed for {name}")
    ids = [tid for batch in receipt["batch_sha256"] for tid in batch["ids"]]
    if ids != [t["task_id"] for t in tasks]:
        raise ValueError(f"Generation receipt IDs differ for {name}")
    for index, batch in enumerate(receipt["batch_sha256"]):
        expected_size = min(4, 750 - index * 4)
        if batch["offset"] != index * 4 or len(batch["ids"]) != expected_size or len(batch["sha256"]) != 64:
            raise ValueError(f"Generation batch inventory differs for {name}")
    meta_inventory = [{key: batch[key] for key in ("offset", "file", "ids")} for batch in receipt["batch_sha256"]]
    if meta.get("batches") != meta_inventory:
        raise ValueError(f"Receipt and raw metadata inventory differ for {name}")
    if timing["contract"] != contract or any(key not in timing["timing"] for key in ("b1", "b4")):
        raise ValueError(f"Missing B1/B4 timing for {name}")
    if meta.get("generation_contract") != contract or meta.get("n_tasks") != 750:
        raise ValueError(f"Raw metadata contract/tasks differ for {name}")
    resumed_tasks = receipt.get("resumed_tasks", 0)
    expected_new_batches = (750 - resumed_tasks + 3) // 4
    if not (0 <= resumed_tasks <= 750 and receipt.get("new_batches") == expected_new_batches):
        raise ValueError(f"Generation resume count differs for {name}")
    expected_pcalls = (variant["steps"] + 1) * expected_new_batches
    counts = receipt["actual_forward_counts"]
    if any(counts.get(key) != expected_new_batches for key in ("a0_calls", "cnx_calls", "ecore_calls", "s10_calls")):
        raise ValueError(f"Unexpected frontend/decoder counts for {name}")
    if (counts.get("pcore_batch_calls") != expected_pcalls
            or counts.get("total_flow_cond_evals") != expected_pcalls * contract["cfg_branches"] + counts.get("a0_calls", 0)):
        raise ValueError(f"Actual solver call counts mismatch for {name}: {counts}")
    for batch in ("b1", "b4"):
        measured = timing["timing"][batch]
        per_call = measured["stats_per_call"]
        if (per_call["pcore_batch_calls"] != variant["steps"] + 1
                or per_call["pcore_cond_evals"] != (variant["steps"] + 1) * 4
                or per_call["total_flow_cond_evals"] != (variant["steps"] + 1) * 4 + 1):
            raise ValueError(f"Timing/solver mismatch for {name}/{batch}")
        if measured["wall"]["n_runs"] != 12 or measured["gpu"]["n_runs"] != 12:
            raise ValueError(f"Timing sample count differs for {name}/{batch}")
    return receipt, timing, meta


def verify_bank_membership(manifest):
    """Check membership against frozen Core IDs and positional training style IDs."""
    import torch

    bank = torch.load(ROOT / "runs/deploy_3060/bundle/k8_bank.pt", map_location="cpu", weights_only=False)
    train = torch.load(ROOT / "runs/v18/cache/ccf_pool_cache.pt", map_location="cpu", weights_only=False, mmap=True)["train"]
    sid = train["sid"].long()
    for name, row in manifest["banks"].items():
        for style, clusters in enumerate(row["training_member_indices"]):
            actual = {int(index) for cluster in clusters for index in cluster}
            expected = (set(bank["core_idx_per_style"][style].long().tolist()) if row["uses_core_filter"]
                        else set((sid == style).nonzero().flatten().tolist()))
            if actual != expected:
                raise ValueError(f"Prototype membership differs from its declared training population: {name}/{style}")


def analyze(out: Path, public: Path | None = None):
    spec_path = ROOT / "deploy/trials/matrix.json"
    tasks_path = ROOT / "eval_protocol/tasks_750.json"
    spec, task_doc = read(spec_path), read(tasks_path)
    matrix_sha = sha(spec_path)
    protocol = read(out / "protocol.json")
    if protocol["matrix_sha256"] != matrix_sha or protocol["source_contract"]["tasks_sha256"] != sha(tasks_path):
        raise ValueError("Run protocol does not match the current declared matrix/tasks")
    validate_local_source_contract(protocol["source_contract"], protocol)
    gate = spec["quality_gate"]
    limits = {"dino_c_min_delta": gate["dino_c_delta_min"], "dino_s_min_delta": gate["dino_s_delta_min"],
              "csd_top1_pp_min_delta": gate["csd_top1_delta_min_pp"],
              "same150_pp_min_delta": gate["same150_top1_delta_min_pp"], "lpips_max_delta": gate["lpips_delta_max"]}
    bootstrap = dict(n_boot=gate["bootstrap_replicates"], limits=limits)
    by_name = {row["name"]: row for row in spec["inference_variants"]}
    bank_manifest_path = out / "banks/bank_manifest.json"
    bank_manifest = read(bank_manifest_path)
    if bank_manifest["contract"]["recipe"] != spec["bank_build"]:
        raise ValueError("Prototype recipe differs from declared experimental matrix")
    for key, value in bank_manifest["contract"]["source_sha256"].items():
        source_path = {"bank": ROOT / "runs/deploy_3060/bundle/k8_bank.pt",
                       "features": ROOT / "runs/v32_nodino/cache/cnx_stiefel_cache.pt",
                       "train": ROOT / "runs/v18/cache/ccf_pool_cache.pt"}[key]
        if not source_path.is_file() or sha(source_path) != value:
            raise ValueError(f"Prototype build source hash mismatch: {key}")
    for bank in bank_manifest["banks"].values():
        bank_path = out / "banks" / bank["file"]
        if not bank_path.is_file() or sha(bank_path) != bank["sha256"]:
            raise ValueError(f"Prototype candidate bank hash mismatch: {bank['file']}")
        for memberships, counts in zip(bank["training_member_indices"], bank["cluster_counts"]):
            expected_count = sum(counts)
            ids = [int(index) for cluster in memberships for index in cluster]
            if expected_count <= 0 or len(ids) != expected_count or len(set(ids)) != expected_count:
                raise ValueError(f"Overlapping/missing prototype members: {bank['file']}")
    verify_bank_membership(bank_manifest)
    tasks = task_doc["tasks"]
    if len(tasks) != 750:
        raise ValueError("Canonical task manifest is not Test750")
    evals, variants = {}, {}
    for name in VARIANTS:
        arm = out / "measured" / f"{name}_p_s072" / "eval.json"
        if not arm.exists():
            continue
        saved = validate_rows(arm, tasks)
        receipt, timing, meta = verify_generation(out, name, by_name[name], protocol, tasks, matrix_sha)
        expected_bank = {"original": None, "core8": "core8", "all8": "all8", "all4": "all4"}[by_name[name]["bank"]]
        if expected_bank is not None:
            bank_meta = bank_manifest["banks"][expected_bank]
            if receipt["contract"].get("bank_sha256") != bank_meta["sha256"]:
                raise ValueError(f"Candidate bank hash is not tied to manifest: {name}")
        elif "bank_sha256" in receipt["contract"]:
            raise ValueError(f"Original bank unexpectedly overridden: {name}")
        evals[name] = saved
        source_ci = saved["summary"]["cross600"]["source_ci"]
        variants[name] = {
            "source_ci": {
                key: {"ci95_lo": source_ci[field]["ci95"][0] * scale,
                      "ci95_hi": source_ci[field]["ci95"][1] * scale}
                for key, field, scale in (("dino_c", "dino_c", 1), ("dino_s", "dino_s", 1),
                                          ("csd_top1_pp", "target_top1", 100))
            },
            "eval_sha256": sha(arm), "eval_source": arm.resolve().relative_to(ROOT).as_posix(),
            "n_total": saved["n_total"], "n_cross": saved["n_cross"], "n_same": saved["n_same"],
            "cross600": saved["summary"]["cross600"]["means"],
            "same150": saved["summary"]["same150"]["means"],
            "cross600_source_ci": saved["summary"]["cross600"]["source_ci"],
            "same150_source_ci": saved["summary"]["same150"]["source_ci"],
        }
        variants[name]["timing"] = timing["timing"]
        variants[name]["generation_receipt_sha256"] = sha(out / f"{name}_generation.json")
        variants[name]["generation_contract"] = receipt["contract"]
        variants[name]["actual_forward_counts"] = receipt["actual_forward_counts"]

    if "original6" not in evals:
        raise ValueError("The complete original6 reference evaluation is required")
    comparisons = {
        name: paired_bootstrap(evals[name], evals["original6"], **bootstrap)
        for name in VARIANTS if name != "original6" and name in evals
    }
    # Causal contrasts for prototype simplification use the explicitly rebuilt Core8 control.
    for candidate, reference in (("unfiltered8", "rebuild_core8"), ("unfiltered4", "unfiltered8")):
        if candidate in evals and reference in evals:
            comparisons[f"{candidate}_vs_{reference}"] = paired_bootstrap(evals[candidate], evals[reference], **bootstrap)
    accepted_path = ROOT / "runs/deploy_3060/final_v2/measured/deploy_compile_ps_p_s072/eval.json"
    accepted = validate_rows(accepted_path, tasks)
    acceptance_path = ROOT / "runs/deploy_3060/final_v2/acceptance.json"
    acceptance = read(acceptance_path)
    source = protocol["source_contract"]
    for old_key, new_key in (("frozen_manifest_sha256", "frozen_manifest_sha256"),
                             ("bundle_manifest_sha256", "bundle_manifest_sha256"),
                             ("candidate_config_sha256", "base_config_sha256")):
        if acceptance[old_key] != source[new_key]:
            raise ValueError(f"Accepted {old_key} differs from original6 rerun")
    if acceptance["arms"]["deploy_compile_ps_p_s072"]["generation_provenance"]["measured_eval_sha256"] != sha(accepted_path):
        raise ValueError("Accepted evaluation is not the acceptance-bound measured artifact")
    parity = {}
    base = {r["task_id"]: r for r in accepted["rows"]}
    trial = {r["task_id"]: r for r in evals["original6"]["rows"]}
    for field in ("dino_c", "dino_s", "lpips", "target_top1", "target_margin"):
        diffs = np.asarray([float(trial[tid][field]) - float(base[tid][field]) for tid in base], dtype=float)
        parity[field] = {"mean_delta": float(diffs.mean()), "max_abs_delta": float(np.abs(diffs).max()),
                         "changed_rows": int(np.count_nonzero(diffs))}
    parity.update({"same_task_ids": True, "same_labels": True, "accepted_eval_sha256": sha(accepted_path),
                   "paired_quality_gate": paired_bootstrap(evals["original6"], accepted, **bootstrap),
                   "scope": "Metric-level reproducibility, not pixel or latent equivalence; the cause of per-row metric drift is not isolated.",
                   "rerun_eval_sha256": variants["original6"]["eval_sha256"]})
    queue_status_path = out / "status.json"
    queue_results_path = out / "results.json"
    queue_status = read(queue_status_path) if queue_status_path.exists() else {}
    queue_results = read(queue_results_path) if queue_results_path.exists() else {}
    all_complete = (len(evals) == len(VARIANTS) and queue_status.get("state") == "complete"
                    and queue_results.get("status") == "complete")
    report = {"schema": "cleave_3060_simplification_analysis_v1",
              "status": "complete" if all_complete else "partial",
              "queue_status": queue_status,
              "queue_status_sha256": sha(queue_status_path) if queue_status_path.exists() else None,
              "queue_results_sha256": sha(queue_results_path) if queue_results_path.exists() else None,
              "completed_variants": list(evals), "pending_variants": [name for name in VARIANTS if name not in evals],
              "method": {"bootstrap": "paired percentile, resample 150 source clusters, 2000 replicates, seed 20261127",
                         "quality_limits": limits, "task_manifest_sha256": sha(tasks_path),
                         "matrix_sha256": matrix_sha, "protocol_sha256": sha(out / "protocol.json"),
                         "bank_manifest_sha256": sha(bank_manifest_path),
                         "bank_build_source_hashes": bank_manifest["contract"]["source_sha256"],
                         "bank_candidate_sha256": {name: row["sha256"] for name, row in bank_manifest["banks"].items()},
                         "bank_training_membership_sha256": {
                             name: hashlib.sha256(json.dumps(row["training_member_indices"], separators=(",", ":")).encode()).hexdigest()
                             for name, row in bank_manifest["banks"].items()},
                         "bank_cluster_counts": {name: row["cluster_counts"] for name, row in bank_manifest["banks"].items()},
                         "training_counts": bank_manifest["training_counts"],
                         "training_ids_sha256": bank_manifest["training_ids_sha256"],
                         "persisted_norm417_sha256": bank_manifest["persisted_norm417_sha256"],
                         "bank_build_recipe": bank_manifest["contract"]["recipe"],
                         "core_reconstruction_scene_best_cosines": bank_manifest["core_reconstruction_scene_best_cosines"],
                         "source_contract": protocol["source_contract"]},
              "accepted_original6_parity": parity, "variants": variants, "comparisons": comparisons,
              "interpretation": {
                  "steps4": "Fixed-checkpoint 4-vs-6 inference comparison only; no retraining claim.",
                  "rebuild_core8": "Rebuild of persisted Core members is a precision/reclustering control, not the original bank.",
                  "unfiltered8": "Compare against rebuild_core8 to isolate Core filtering; do not compare directly to original and attribute all differences to filtering.",
                  "unfiltered4": "Compare against unfiltered8 to isolate prototype count K; differs from the bundled Core bank in filtering as well.",
                  "training_swd": "Not part of these inference arms; requires an independent same-init E-Core training contrast.",
                  "noninferiority": "Passing allows the predeclared tolerance; it does not establish exact equality or zero loss in every metric.",
                  "multiple_candidates": "Five fixed predeclared variants; no post-hoc strength tuning. No family-wide superiority claim."}}
    out_path = out / "analysis.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    if all_complete and read(out / "protocol.json") != protocol:
        raise ValueError("Trial source protocol changed during analysis")
    if public:
        public.parent.mkdir(parents=True, exist_ok=True)
        public.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/deploy_3060/simplifications_v1")
    parser.add_argument("--public", type=Path, default=ROOT / "docs/performance/data/3060_simplifications.json")
    args = parser.parse_args()
    result = analyze(args.out, args.public)
    print(json.dumps({"status": result["status"], "parity": result["accepted_original6_parity"],
                      "gates": {k: v["status"] for k, v in result["comparisons"].items()}}, indent=2))


if __name__ == "__main__":
    main()
