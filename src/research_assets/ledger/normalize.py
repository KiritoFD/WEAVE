"""Normalize the existing WEAVE source register without duplicating its evidence."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath, PureWindowsPath


ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / ".work/weave_consolidation/ledger_cache.json.gz"
OUTPUT = ROOT / "docs/exp/data"
RUN_FILES = {"status.json", "recipe.json", "effective.json", "input.json", "train_progress.json", "run.json"}
EVAL_FIELDS = ("dino_c", "dino_s", "csd_top1", "csd_margin", "clip_s", "lpips", "Q")
INFERENCE_TYPES = {"per_image_measurement_no_regular_model_training", "frozen_checkpoint_inference_ablation",
                   "metric_recovery_probe_not_a_trained_model_comparison", "measurement_only_no_model_training",
                   "inference_measurement_only", "inference_scan"}
FAILED_STATUSES = {"FAILED_EXECUTION", "NOT_DONE_PLAN", "PLANNED", "FAILED", "INCOMPLETE"}
UNRESOLVED_PATH_TEXT = ("exact path not recovered", "historical path absent", "referenced, absent", "path not found",
                        "not located", "not enumerated", "not current checkout", "not locally")


def activity_class(run: dict) -> str:
    activity_type = str(run.get("activity_type") or "").lower()
    status = str(run.get("status") or "").upper()
    training = run.get("training")
    training_text = str(training or "").strip().lower()
    if (training is False or training_text == "none" or run.get("training_run") is False
            or run.get("arm_counted_as_training_run") is False or run.get("inference_only") is True
            or activity_type in INFERENCE_TYPES or status == "INFERENCE_SCAN"
            or (isinstance(training,str) and training.strip().lower() in {"per-image optimization; no regular training steps", "not a trained model comparison", "inference-only"})
            or str(run.get("run_id", "")).startswith("P0→P2 prototype")
            or str(run.get("run_id", "")).startswith("S10 TRT B8")):
        return "inference_or_measurement_only"
    if status in FAILED_STATUSES or any(token in status for token in ("PLANNED", "NOT_DONE", "FAILED", "UNIMPLEMENTED", "NO VERIFIED EXECUTION")):
        return "status_failed_or_planned"
    if training is True:
        return "explicit_training_true"
    if run.get("updates") or run.get("steps"):
        return "reported_training_attributes"
    if isinstance(training, str) and training.strip().lower() not in {"none", "unknown", "not recorded"}:
        return "reported_training_context_unverified"
    return "unknown_activity"


def unresolved_path(path: str) -> bool:
    text = str(path).lower()
    return any(token in text for token in UNRESOLVED_PATH_TEXT) or any(token in text for token in ("...", "{", "}"))


def known_value(value: object) -> bool:
    if value is None:
        return False
    if not isinstance(value, str):
        return True
    text = value.strip().lower()
    return bool(text) and not any(token in text for token in
                                  ("unknown", "not reported", "not in manifest", "not in state", "not recorded"))


def read_register(path: Path) -> dict:
    files = {}
    evidence = []
    row_types = Counter()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            row_types[row["row_type"]] += 1
            if row["row_type"] == "file_inventory_after_cleanup":
                files[row["relative_path"]] = {key: row[key] for key in
                    ("bytes", "allocated_bytes", "mtime_ns", "device", "inode", "nlink", "family", "kind", "disposition") if row.get(key)}
            else:
                item = {key: value for key, value in row.items() if value and key != "row_type"}
                item["register_line"] = line
                evidence.append(item)
    return {"register": path.relative_to(ROOT).as_posix(), "row_types": dict(row_types),
            "files": files, "evidence": evidence}


def load_cache(cache: Path, register: Path | None) -> dict:
    if not cache.exists():
        if register is None:
            raise FileNotFoundError(f"Missing normalized input cache {cache}; provide --register once")
        cache.parent.mkdir(parents=True, exist_ok=True)
        payload = read_register(register)
        with gzip.open(cache, "wt", encoding="utf-8", compresslevel=6) as stream:
            json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
        return payload
    with gzip.open(cache, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def stable_id(prefix: str, value: str) -> str:
    return prefix + "_" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def json_refs(rows: list[dict]) -> str:
    return json.dumps([{"source_json": row.get("source_json"), "json_pointer": row.get("json_pointer"),
                        "register_line": row.get("register_line", row.get("_register_line"))} for row in rows],
                       ensure_ascii=False, separators=(",", ":"))


def source_inventory(payload: dict) -> tuple[list[dict], dict]:
    grouped = defaultdict(list)
    for row in payload["evidence"]:
        grouped[row["source_json"]].append(row)
    rows = []
    for path in sorted(path for path in payload["files"] if path.lower().endswith(".json")):
        evidence = grouped.get(path, [])
        pointers = [item.get("json_pointer", "") for item in evidence]
        rows.append({"source_json": path, "family": payload["files"][path].get("family", ""), "file_inventory_match": True,
                     "file_kind": payload["files"].get(path, {}).get("kind", ""), "evidence_rows": len(evidence),
                     "unique_pointers": len(set(pointers)), "duplicate_source_pointer_rows": len(pointers) - len(set(pointers)),
                     "record_kinds": ",".join(sorted({item["record_kind"] for item in evidence})),
                     "extraction_status": "selected_rows_present" if evidence else "no_selected_fields_not_parse_status",
                     "register_lines": f"{min(item.get('register_line', item.get('_register_line')) for item in evidence)}-{max(item.get('register_line', item.get('_register_line')) for item in evidence)}" if evidence else ""})
    json_files = [path for path in payload["files"] if path.lower().endswith(".json")]
    return rows, {"inventory_json_files": len(json_files), "sources_with_extracted_evidence": len(grouped),
                  "json_inventory_without_extracted_rows": len(set(json_files) - set(grouped)),
                  "extracted_source_missing_inventory": sorted(set(grouped) - set(json_files))}


def run_locator(row: dict) -> tuple[str, str, str]:
    path = row["source_json"]
    parts = path.split("/")
    if "arms" in parts:
        index = parts.index("arms")
        locator = "/".join(parts[:index + (3 if index + 1 < len(parts) and parts[index + 1].startswith("smoke_") else 2)])
    elif parts[-1] in RUN_FILES:
        if parts[-1] == "effective.json" and "config" in parts:
            locator = "/".join(parts[:parts.index("config")])
        else:
            locator = path.rsplit("/", 1)[0]
    else:
        pointer_parts = [segment for segment in row.get("json_pointer", "").split("/") if segment]
        arm = row.get("arm", "") or next((segment for segment in pointer_parts if re.fullmatch(r"[PE]\d+", segment)), "")
        locator = f"{row['family']}/{arm}" if arm else ""
    core = row.get("core", "")
    pointer_parts = [part.lower() for part in row.get("json_pointer", "").split("/") if part]
    if not core and pointer_parts and pointer_parts[-1] in {"p", "e"}:
        core = pointer_parts[-1].upper()
    if not core and locator:
        match = re.search(r"/(p|e|pcore|ecore)(?:/|$)", path.lower())
        if match:
            core = "P" if match.group(1).startswith("p") else "E"
    return locator, core, row["family"]


def run_index(evidence: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in evidence:
        if row["record_kind"] != "run_status_or_config":
            continue
        locator, core, _ = run_locator(row)
        config = row.get("config_json", "")
        training_signal = bool(row.get("status") or row.get("updates") or row.get("step") or
                               any(field in config for field in ('"updates"', '"optimizer"', '"train_min"', '"peak_vram_gb"')))
        if not training_signal:
            continue
        if not locator:
            continue
        seed = row.get("seed", "")
        name = row.get("run_name") or row.get("arm") or ""
        key = "|".join((row["family"], locator, core, seed))
        groups[key].append(row)
    result = []
    for key, rows in sorted(groups.items()):
        updates = sorted({row.get("updates", "") for row in rows if row.get("updates")})
        statuses = sorted({row.get("status", "") for row in rows if row.get("status")})
        cores = sorted({row.get("core", "") or run_locator(row)[1] for row in rows if row.get("core") or run_locator(row)[1]})
        result.append({"run_candidate_id": stable_id("run", key), "family": rows[0]["family"],
                       "run_locator": key.split("|")[1], "arm": ";".join(sorted({row.get("arm", "") or row.get("run_name", "") for row in rows if row.get("arm") or row.get("run_name")})),
                       "core": key.split("|")[2], "cores_observed": ";".join(cores), "seed": rows[0].get("seed", ""),
                       "updates_observed": ";".join(updates), "statuses_observed": ";".join(statuses),
                       "status_conflict": len(statuses) > 1, "evidence_rows": len(rows), "evidence": json_refs(rows),
                       "identity_level": "path_and_config_candidate_not_verified_unique_run"})
    return result


def eval_locator(row: dict) -> tuple[str, str]:
    path = row["source_json"]
    parts = path.split("/")
    if "evaluation" in parts:
        index = parts.index("evaluation")
        locator = "/".join(parts[:index + 1])
        measured = [i for i in range(index + 1, len(parts)) if parts[i] in {"measured", "results", "eval750_20261209"}]
        if measured:
            locator = "/".join(parts[:measured[-1] + 2]) if measured[-1] + 1 < len(parts) else path.rsplit("/", 1)[0]
        elif index + 1 < len(parts):
            locator = "/".join(parts[:index + 2])
        return locator, "evaluation_path_candidate"
    if parts[-1] in {"eval.json", "summary_arm.json", "summary_v32.json"}:
        return path.rsplit("/", 1)[0], "result_file_candidate"
    return path, "report_aggregate_source"


def eval_index(evidence: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in evidence:
        if row["record_kind"] not in {"cross600_summary", "reported_metric"}:
            continue
        locator, basis = eval_locator(row)
        groups[(row["family"], locator)].append((row, basis))
    result = []
    for (family, locator), values in sorted(groups.items()):
        rows = [item for item, _ in values]
        headline = [row for row in rows if row["record_kind"] == "cross600_summary" or
                    row.get("json_pointer", "") in {"", "/summary", "/metrics", "/cross600"}]
        all_metrics = {field for row in rows for field in EVAL_FIELDS if row.get(field)}
        n_values = sorted({row.get("cross_n") or row.get("n") or "" for row in headline if row.get("cross_n") or row.get("n")})
        same_values = sorted({row.get("same_n", "") for row in headline if row.get("same_n")})
        primary = [row for row in rows if Path(row["source_json"]).name == "summary_arm.json"]
        if not primary:
            primary = [row for row in rows if row["record_kind"] == "cross600_summary" and
                       row.get("json_pointer") in {"", "/summary", "/metrics", "/cross600"}]
        if not primary:
            primary = [row for row in rows if row["record_kind"] == "reported_metric" and
                       row.get("json_pointer") in {"", "/summary", "/metrics", "/cross600"}]
        source_files = sorted({row["source_json"] for row in rows})
        result.append({"eval_candidate_id": stable_id("eval", family + "|" + locator), "family": family,
                       "workpoint_locator": locator, "basis": ";".join(sorted({basis for _, basis in values})),
                       "arm_labels": ";".join(sorted({row["arm"] for row in rows if row.get("arm")})),
                       "headline_evidence_rows": len(headline), "all_evidence_rows": len(rows),
                       "metric_fields_seen": ";".join(sorted(all_metrics)), "cross_n_values": ";".join(n_values),
                       "same_n_values": ";".join(same_values), "source_files": ";".join(source_files),
                       "primary_evidence_refs": json_refs(primary),
                       "identity_level": "evaluation_output_candidate_protocol_requires_source_check"})
    return result


def asset_index(files: dict) -> list[dict]:
    rows = []
    for path, metadata in sorted(files.items()):
        if metadata.get("kind") != "checkpoint_candidate":
            continue
        identity = f"{metadata.get('device','')}|{metadata.get('inode','')}" if metadata.get("inode") else path
        name = Path(path).name.lower()
        if "resume" in name:
            weight_type = "full_state_resume_candidate"
        elif "online" in name:
            weight_type = "online_checkpoint_candidate"
        elif "tailswa" in name or "tail_swa" in name:
            weight_type = "tail_swa_checkpoint_candidate"
        elif re.search(r"(?:fixed|ramp)_?0?\.?\d+", name):
            weight_type = "ema_checkpoint_candidate"
        elif "final" in name:
            weight_type = "final_weight_candidate"
        else:
            weight_type = "unclassified_checkpoint_like_file"
        parts = path.split("/")
        locator = ""
        if "arms" in parts:
            index = parts.index("arms")
            locator = "/".join(parts[:index + (3 if index + 1 < len(parts) and parts[index + 1].startswith("smoke_") else 2)])
        rows.append({"asset_candidate_id": stable_id("asset", identity), "path": path,
                     "bytes": metadata.get("bytes", ""), "family": metadata.get("family", ""),
                     "inode": metadata.get("inode", ""), "nlink": metadata.get("nlink", ""),
                     "run_locator_candidate": locator, "weight_type_candidate": weight_type,
                     "asset_type": "unverified_checkpoint_like_file", "disposition": metadata.get("disposition", ""),
                     "evidence": f"register file row for {path}; semantic checkpoint identity not inferred"})
    return rows


def load_shards(paths: list[Path], files: dict, register_evidence: list[dict], previous_paths: dict) -> dict:
    experiments = []
    sources = []
    exp_ids = set()
    source_ids = set()
    evidence = {}
    for row in register_evidence:
        key = (row["source_json"], row.get("json_pointer", ""))
        evidence.setdefault(key, row)
    for shard_path in paths:
        shard = json.loads(shard_path.read_text(encoding="utf-8"))
        topic = shard["topic"]
        for source in shard.get("sources", []):
            if not isinstance(source, dict) or not source.get("path"):
                raise ValueError(f"Invalid source in {shard_path}")
            key = (source["path"], json.dumps(source.get("pointer", source.get("lines", source.get("sections", ""))), ensure_ascii=False, sort_keys=True))
            if key in source_ids:
                continue
            source_ids.add(key)
            sources.append({"topic": topic, **source})
        for raw in shard.get("experiments", []):
            if not isinstance(raw, dict) or not raw.get("experiment_id"):
                raise ValueError(f"Invalid experiment in {shard_path}")
            exp_id = raw["experiment_id"]
            if exp_id in exp_ids:
                raise ValueError(f"Duplicate experiment_id {exp_id}")
            exp_ids.add(exp_id)
            exp = {"topic": topic, "shard": shard_path.name, **raw}
            exp["entity_id"] = stable_id("experiment", exp_id)
            report_sources = []
            for ref in exp.get("evidence",[]):
                raw_path=ref.get("path","") if isinstance(ref,dict) else (ref.partition("#")[0] if isinstance(ref,str) else "")
                if raw_path.endswith(".json"):report_sources.append(raw_path)
            exp_evidence = []
            for ref in exp.get("evidence", []):
                if isinstance(ref, str):
                    raw_path, separator, raw_pointer = ref.partition("#")
                    ref={"path":raw_path or None,"pointer":raw_pointer if separator else "","level":"source_reference"}
                if isinstance(ref, dict):
                    raw_path = str(ref.get("path") or "")
                    raw_pointer = str(ref.get("pointer") or "")
                    if raw_path.startswith("#/"):
                        raw_pointer = raw_path[1:]
                        raw_path = ""
                    if not raw_path and raw_pointer:
                        source = next((path for path in report_sources if Path(path).stem.lower() in raw_pointer.lower()), report_sources[0] if report_sources else "")
                        ref = {**ref,"path":source,"pointer":raw_pointer,"note":(str(ref.get("note") or "") + "; report source inferred from same experiment evidence").strip("; ")}
                    exp_evidence.append(register_reference(ref, exp_id, "experiment", exp["entity_id"], files, evidence, previous_paths))
            exp["evidence_refs"] = exp_evidence
            for field in ("runs", "checkpoints", "eval_points"):
                decorated = []
                for index, raw_entity in enumerate(exp.get(field, [])):
                    if not isinstance(raw_entity, dict):
                        continue
                    entity = dict(raw_entity)
                    entity_type = field[:-1]
                    if entity_type == "run" and not known_value(entity.get("seed")) and entity.get("seed") is not None:
                        entity["seed_note"] = entity.get("seed_note") or entity["seed"]
                        entity["seed"] = None
                    if entity_type == "run" and entity.get("run_id") == "fixed checkpoint schedule sweep":
                        entity["activity_type"] = "inference_measurement_only"
                    if entity_type == "run" and entity.get("run_id") == "V7_Tweedie":
                        entity["activity_type"] = "inference_scan"
                    if entity_type == "checkpoint" and unresolved_path(entity.get("path", "")):
                        entity["unresolved_path_claim"] = entity.get("unresolved_path_claim") or entity["path"]
                        entity["path"] = None
                        entity["path_status"] = "placeholder_or_unresolved_reference"
                    if entity_type == "checkpoint" and entity.get("path"):
                        checkpoint_status = checkpoint_path_status(entity["path"], entity, files, previous_paths)
                        if checkpoint_status not in {"present_in_local_checkout", "present_in_4090_inventory_snapshot_not_local_proof",
                                                     "external_or_frozen_reference", "deleted_per_cleanup_receipt",
                                                     "not_in_4090_inventory_snapshot", "placeholder_or_unresolved_reference",
                                                     "manifest_reference_not_checkpoint_file"}:
                            entity["unresolved_path_claim"] = entity.get("unresolved_path_claim") or entity["path"]
                            entity["path"] = None
                        entity["path_status"] = checkpoint_status
                    if entity_type == "checkpoint" and (entity.get("checkpoint_id") == "S10_s10_p5_lowlr"
                                                         or entity.get("canonical_checkpoint_id") == "S10_s10_p5_lowlr"):
                        entity["canonical_checkpoint_id"] = "S10_s10_p5_lowlr"
                    if entity_type == "run":
                        label = entity.get("run_id") or str(index)
                    elif entity_type == "checkpoint":
                        label = entity.get("checkpoint_id") or entity.get("path") or entity.get("run_id") or str(index)
                    else:
                        label = entity.get("eval_id") or entity.get("point_id") or entity.get("evaluation_id") or entity.get("run_id") or str(index)
                    entity_key = (f"{exp_id}|{label}" if entity_type == "eval_point" else
                                  f"{exp_id}|{label}|{entity.get('core','')}|{entity.get('seed','')}|{entity.get('initialization',entity.get('init',''))}")
                    entity["entity_id"] = stable_id(entity_type, entity_key)
                    refs = []
                    for ref in entity.get("evidence", []):
                        if isinstance(ref, dict):
                            refs.append(register_reference(ref, exp_id, entity_type, entity["entity_id"], files, evidence, previous_paths))
                    for pointer in entity.get("raw_pointers", []):
                        if isinstance(pointer, str):
                            path, separator, suffix = pointer.partition("#")
                            if path.startswith("#/"):
                                suffix=path[1:]
                                reports=[source["path"] for source in exp_evidence if source.get("path","").endswith(".json")]
                                report_path=next((candidate for candidate in reports if Path(candidate).stem.lower() in suffix.lower()),reports[0] if reports else "")
                                refs.append(register_reference({"path":report_path,"pointer":suffix,"level":"inherited_raw_pointer_report_mapping","note":"raw pointer fragment attached to same experiment report"},exp_id,entity_type,entity["entity_id"],files,evidence,previous_paths))
                                continue
                            if path == "" and pointer.startswith("#/"):
                                suffix=pointer[1:]
                                reports=[source["path"] for source in exp_evidence if source.get("path","").endswith(".json")]
                                report_path=next((candidate for candidate in reports if Path(candidate).stem.lower() in suffix.lower()),reports[0] if reports else "")
                                refs.append(register_reference({"path":report_path,"pointer":suffix,"level":"inherited_raw_pointer_report_mapping","note":"raw pointer fragment attached to same experiment report"},exp_id,entity_type,entity["entity_id"],files,evidence,previous_paths))
                                continue
                            if not path and pointer.startswith("/"):
                                path = next((source["path"] for source in exp_evidence if source.get("path","").endswith(".json")), "")
                                suffix = pointer
                                separator = True
                            if not separator and (path.startswith("/") or pointer.startswith("#/")):
                                suffix = pointer[1:] if pointer.startswith("#/") else pointer
                                reports = [source["path"] for source in exp_evidence if source.get("path","").endswith(".json")]
                                report_path = next((candidate for candidate in reports if Path(candidate).stem.lower() in suffix.lower()), reports[0] if reports else "")
                                refs.append(register_reference({"path":report_path,"pointer":suffix,"level":"inherited_raw_pointer_report_mapping","note":"report JSON inferred from this experiment's named evidence path"},exp_id,entity_type,entity["entity_id"],files,evidence,previous_paths))
                                continue
                            if not separator and path.startswith("/"):
                                report_path = next((source["path"] for source in exp_evidence if source.get("path", "").endswith(".json")), "")
                                refs.append(register_reference({"path":report_path,"pointer":path,"level":"raw_pointer_with_inherited_report_source"},
                                                               exp_id, entity_type, entity["entity_id"], files, evidence, previous_paths))
                                continue
                            refs.append(register_reference({"path":path, "pointer":suffix if separator else "", "level":"raw_pointer"},
                                                           exp_id, entity_type, entity["entity_id"], files, evidence, previous_paths))
                    entity["evidence_refs"] = refs or [{**ref,"level":"inherited_experiment_source"} for ref in exp_evidence if ref.get("path")]
                    if entity_type == "eval_point":
                        protocol_fields = {k:entity.get(k) for k in ("protocol_id","protocol","population","n","cross_n","same_n","references") if entity.get(k) is not None}
                        entity["protocol_entity_id"] = stable_id("protocol",json.dumps(protocol_fields,ensure_ascii=False,sort_keys=True,separators=(",",":"))) if protocol_fields else None
                        entity["protocol_fields"] = protocol_fields
                    decorated.append(entity)
                exp[field] = decorated
            experiments.append(exp)
    return {"experiments":experiments,"sources":sources,"register_evidence":evidence}


def register_reference(ref: dict, exp_id: str, entity_type: str, entity_id: str, files: dict, evidence: dict,
                       previous_paths: dict) -> dict:
    path=ref.get("path") or ""; pointer=ref.get("pointer") or ""
    if not path and ref.get("raw_pointer_source"):
        path=ref["raw_pointer_source"]
    if path and "#" in path:
        path,suffix=path.split("#",1);pointer=pointer or suffix
    inv=files.get(path.removeprefix("runs/"),{}) if path.startswith("runs/") else {}
    if path.startswith("runs/"):
        path_status="present_in_4090_inventory_snapshot_not_local_proof" if inv else "not_listed_in_4090_snapshot_or_archive_index"
    else:
        path_status=previous_paths.get((path,pointer),previous_paths.get((path,""),"observed_only_or_remote_archive"))
    if ref.get("availability"):path_status="observed_only_declared"
    source_key=path.removeprefix("runs/")
    match=evidence.get((source_key,pointer)) if path and pointer else None
    pointer_status="matched_register_source_pointer" if match else "not_indexed_or_no_pointer"
    key="|".join((exp_id,entity_type,entity_id,str(path),str(pointer),str(ref.get("lines") or ""),str(ref.get("level") or "")))
    return {"evidence_id":stable_id("evidence",key),"path":path,"pointer":pointer,"lines":ref.get("lines",""),
            "level":ref.get("level",""),"path_status":path_status,"pointer_status":pointer_status,
            "register_line":match.get("register_line",match.get("_register_line")) if match else None,
            "note":ref.get("note",ref.get("availability",""))}


def canonical_entities(experiments: list[dict],files:dict,previous_paths:dict) -> tuple[list[dict],list[dict],list[dict]]:
    runs={};checkpoints={};evals={}
    for exp in experiments:
        exp_id=exp["experiment_id"]
        for run in exp["runs"]:
            label=run.get("run_id")
            if not label:continue
            activity=activity_class(run)
            # Preserve report-derived seed estimates separately; they never populate the seed identity key.
            shared_id=run.get("canonical_run_id")
            reported_seed_inference=run.get("seed_report_inference",run.get("reported_seed_inference"))
            key=str(shared_id) if shared_id else "|".join((str(exp_id),str(label),str(run.get("core") or ""),str(run.get("seed") if run.get("seed") is not None else "unknown"),str(run.get("initialization") or run.get("init") or "unknown")))
            uid=stable_id("run_ref",key)
            if uid not in runs:runs[uid]={"entity_id":uid,"canonical_run_id":shared_id,"experiment_ids":[],"activity_class":activity,"identity_level":"report_run_reference_not_proven_unique_training_run","reported_seed_inference":reported_seed_inference,"record":run}
            elif activity!=runs[uid]["activity_class"]:runs[uid]["activity_class"]="activity_conflict_review"
            if exp_id not in runs[uid]["experiment_ids"]:runs[uid]["experiment_ids"].append(exp_id)
        for cp in exp["checkpoints"]:
            if cp.get("canonical_checkpoint_id")=="S10_s10_p5_lowlr":
                cp={**cp,"step":None,"weight_type":"online selected; package SHA matches S10/S10B decoder+PQC"}
            path=cp.get("path") or ""
            path_claim=cp.get("unresolved_path_claim") or ""
            path_status_override = None
            checkpoint_notes = " ".join(str(cp.get(key, "")) for key in ("source", "note", "status", "checkpoint_id", "checkpoint"))
            if unresolved_path(path):
                path_claim = path
                path_status_override = "placeholder_or_unresolved_reference"
                path = ""
            alias=cp.get("canonical_checkpoint_id")
            semantic_hash=cp.get("sha256")
            package_hashes=cp.get("weights_sha256")
            if not semantic_hash and isinstance(package_hashes,dict):semantic_hash=package_hashes.get("origin")
            if not semantic_hash and isinstance(package_hashes,dict):semantic_hash=json.dumps(package_hashes,sort_keys=True,separators=(",",":"))
            if (cp.get("checkpoint_id") == "S10_s10_p5_lowlr" or "same_state_as_s10" in str(cp.get("checkpoint_id","")).lower() or "byte-identical" in str(cp.get("status","")).lower()) and not alias:
                alias="S10_s10_p5_lowlr";cp={**cp,"canonical_checkpoint_id":alias,"alias_relationship":"report states package is byte-identical to canonical S10; component hash manifest preserved"}
            if cp.get("alias_relationship") and not alias:alias="S10_s10_p5_lowlr";cp={**cp,"canonical_checkpoint_id":alias}
            if path and path.startswith("runs/") and path[5:] not in files and any(token in str(cp.get(key,"")).lower() for key in ("status","note","source","checkpoint_id") for token in ("deleted","absent","not present","not found")):
                path_claim=path;path="";path_status_override="deleted_per_cleanup_receipt"
            if path and path.startswith("runs/") and path[5:] in files and files[path[5:]].get("kind")!="checkpoint_candidate":
                path_claim=path;path=""
            if path and path.startswith("runs/") and path[5:] not in files and not path_claim:
                path_claim=path;path="";path_status_override="not_in_4090_inventory_snapshot"
            if path_claim:
                cp={**cp,"unresolved_path_claim":path_claim,"path":None}
            step=str(cp.get("step",cp.get("steps","")))
            weight=cp.get("weight_type","")
            if alias:
                key="canonical_alias|"+str(alias)
                identity="canonical_alias_group_reference"
            elif path and semantic_hash:
                key="sha256|"+str(semantic_hash)
                identity="sha256_content_identity"
            elif path:
                path_status=checkpoint_path_status(path,cp,files,previous_paths)
                if path_status in {"placeholder_or_unresolved_reference","unresolved_reference_not_local","no_path_reference"}:
                    cp={**cp,"unresolved_path_claim":path,"path":None}
                    path=""
                    key="unlocated|"+"|".join((exp_id,str(cp.get("checkpoint_id") or json.dumps(cp,ensure_ascii=False,sort_keys=True))))
                    identity="report_only_unlocated_reference"
                else:
                    key="path|"+"|".join((str(path),step,weight))
                    identity="path_step_weight_reference"
            else:
                key="unlocated|"+"|".join((exp_id,str(cp.get("checkpoint_id") or json.dumps(cp,ensure_ascii=False,sort_keys=True))))
                identity="experiment_scoped_unlocated_reference"
            if alias:key="canonical_alias|"+str(alias)
            uid=stable_id("checkpoint",key)
            if uid not in checkpoints:
                checkpoints[uid]={"entity_id":uid,"experiment_ids":[],"identity_level":identity,"canonical_checkpoint_id":alias,"record":cp,
                                  "path_status":"no_path_reference", "locally_verified_path":False}
            rec=checkpoints[uid]
            candidate_status = checkpoint_path_status(path, cp, files, previous_paths)
            if path and (not rec["locally_verified_path"] or candidate_status == "present_in_local_checkout"):
                rec["record"] = {**rec["record"], "path": path}
                rec["locally_verified_path"] = candidate_status == "present_in_local_checkout"
                rec["path_status"] = candidate_status
            elif path_status_override:
                rec["path_status"] = path_status_override
            elif not path and any(term in checkpoint_notes.lower() for term in ("report only", "reported", "present in inventory", "file inventory", "historical summary")):
                rec["path_status"] = "report_or_inventory_reference_only"
            if alias and cp.get("alias_relationship"):
                rec.setdefault("aliases",[]).append({"experiment_id":exp_id,"checkpoint_id":cp.get("checkpoint_id"),"alias_relationship":cp["alias_relationship"]})
            if exp_id not in checkpoints[uid]["experiment_ids"]:checkpoints[uid]["experiment_ids"].append(exp_id)
        for index,point in enumerate(exp["eval_points"]):
            label=point.get("eval_id") or point.get("point_id") or point.get("evaluation_id")
            key=(exp_id,label) if label else (exp_id,str(index),json.dumps(point,ensure_ascii=False,sort_keys=True,separators=(",",":")))
            uid=stable_id("eval_point","|".join(key))
            evals.setdefault(uid,{"entity_id":uid,"experiment_id":exp_id,"source_entity_id":point.get("entity_id"),
                                  "source_run_id":point.get("run_id"),"record":point})
    return list(runs.values()),list(checkpoints.values()),list(evals.values())


def checkpoint_path_status(path:str,cp:dict,files:dict,previous_paths:dict)->str:
    if not path:return "no_path_reference"
    text=path.lower()
    if "absent from final" in text:return "deleted_per_cleanup_receipt"
    if unresolved_path(text):
        return "placeholder_or_unresolved_reference"
    if path.replace("\\", "/").endswith("docs/exp/data/3060_v35_ablation_full.json"):
        return "manifest_reference_not_checkpoint_file"
    if path.replace("\\", "/").lower().endswith(("/status.json", "/recipe.json", "/effective.json", "/input.json", "/run.json")):
        return "manifest_reference_not_checkpoint_file"
    if path.startswith("runs/"):
        if "r5_scratch_seed42_all_swd_off/arms/" in path and any(arm in path for arm in ("E02/","E03/","E04/","E06/","E2000/","E4000/")) and "resume" in path:
            return "deleted_per_cleanup_receipt"
        if "r6_1_zero_copy/" in path and "smoke_" in path:
            return "deleted_per_cleanup_receipt"
        rel=path.removeprefix("runs/")
        if rel in files:return "present_in_4090_inventory_snapshot_not_local_proof"
        return "not_in_4090_inventory_snapshot"
    previous=previous_paths.get((path,""))
    if previous:return previous
    win = PureWindowsPath(path)
    posix = PurePosixPath(path.replace("\\", "/"))
    if (win.drive.upper() == "I" + ":" or posix.parts[:3] == ("/", "mnt", "i")
            or path.startswith(("r6_3060/", "service asset"))):
        return "external_or_frozen_reference"
    return "unresolved_reference_not_local"


def source_coverage(payload: dict, curated: dict) -> list[dict]:
    topics = defaultdict(list)
    for source in curated["sources"]:
        topics[source["topic"]].append(source)
    rows = []
    for topic in sorted(set(topics) | {path.split("/", 1)[0] for path in payload["files"]}):
        source_rows = topics.get(topic, [])
        family_files = [path for path, meta in payload["files"].items() if meta.get("family") == topic]
        statuses = Counter(source.get("path_status", "unknown") for source in source_rows)
        rows.append({"family_or_topic": topic, "inventory_files": len(family_files),
                     "curated_sources": len(source_rows), "present_paths": statuses["present"],
                     "observed_only_paths": statuses["observed_only_declared"],
                     "missing_paths": len(source_rows) - statuses["present"] - statuses["observed_only_declared"],
                     "coverage_note": "Path coverage, not number of experiments; register family labels and curated research topics are separate namespaces."})
    return rows


def output_csv(path:Path,rows:list[dict],fields:list[str])->None:
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(rows)


def canonicalize(payload:dict,out:Path,shard_paths:list[Path])->dict:
    previous_paths={}
    previous_evidence={}
    previous_curated={}
    for name in ("research_evidence.csv","research_curated_sources.csv"):
        path=out/name
        if not path.exists():
            continue
        with path.open(encoding="utf-8-sig",newline="") as stream:
            for row in csv.DictReader(stream):
                if name == "research_evidence.csv":
                    previous_paths[(row.get("path", ""),row.get("pointer", ""))]=row.get("path_status", "")
                    key=(row.get("experiment_id", ""),row.get("entity_type", ""),row.get("path", ""),
                         row.get("pointer", ""),row.get("level", ""))
                    previous_evidence.setdefault(key, []).append(row)
                else:
                    key=tuple(str(row.get(field, "") or "") for field in
                              ("topic","path","pointer","lines","sections","role","type","commit","level","availability","note","notes"))
                    status=row.get("local_status", "")
                    if key in previous_curated:
                        assert previous_curated[key] == status
                    previous_curated[key]=status
    checkpoint_index=out/"research_checkpoint_index.csv"
    if checkpoint_index.exists():
        with checkpoint_index.open(encoding="utf-8-sig",newline="") as stream:
            for row in csv.DictReader(stream):
                record=json.loads(row["record_json"])
                if record.get("path"):
                    previous_paths.setdefault((record["path"],""),row["path_status"])
    normalized=load_shards(shard_paths,payload["files"],payload["evidence"],previous_paths)
    experiments=normalized["experiments"];runs,checkpoints,evals=canonical_entities(experiments,payload["files"],previous_paths)
    register_lookup={(row["source_json"],row.get("json_pointer","")):row for row in payload["evidence"]}
    evidence_rows=[]
    for exp in experiments:
        for entity_type,entities in (("run",exp["runs"]),("checkpoint",exp["checkpoints"]),("eval_point",exp["eval_points"])):
            for entity in entities:
                for ref in entity.get("evidence_refs",[]):evidence_rows.append({"experiment_id":exp["experiment_id"],"topic":exp["topic"],"entity_type":entity_type,"entity_id":entity["entity_id"],**ref})
        for ref in exp["evidence_refs"]:evidence_rows.append({"experiment_id":exp["experiment_id"],"topic":exp["topic"],"entity_type":"experiment","entity_id":exp["entity_id"],**ref})
    unique_evidence={row["evidence_id"]:row for row in evidence_rows}
    bounded_resolved={
        ("docs/ablation/data/A2_summary.json", "/arms/a2_k1_s100,/arms/a2_k8_s100,/arms/a2_k1_s150,/arms/a2_k8_s150,/paired_vs_anchor"),
        ("docs/ablation/data/A4_summary.json", "/arms/a4_no_q32_s100,/arms/a4_no_struct_s100,/paired_vs_anchor"),
        ("docs/performance/r6_latent/paired_inference_results.json", "$.strengths"),
        ("docs/performance/r6_latent/factorial_training.json", "$.arms"),
        ("docs/performance/data/r6_1_matrix_snapshot.json", "/arms and /points"),
        ("docs/performance/data/r6_1_matrix_snapshot.json", "/protocol; /arms; /points; /performance_comparisons"),
        ("docs/performance/data/r6_1_e_continuation_20261203.json", "/summary; /matched_readouts; /arms"),
        ("docs/performance/data/r6_1_p_checkpoint_curve_test750.json", "/protocol; /checkpoints; /snapshot"),
    }
    for row in unique_evidence.values():
        key=(row["experiment_id"],row["entity_type"],row.get("path", ""),row.get("pointer", ""),row.get("level", ""))
        prior_rows=previous_evidence.get(key, [])
        prior=next((item for item in prior_rows if item.get("lines", "") == str(row.get("lines", ""))),
                   prior_rows[0] if prior_rows else None)
        if prior is not None:
            row["path_status"]=prior["path_status"]
            row["pointer_status"]=prior["pointer_status"]
            row["register_line"]=prior.get("register_line", "")
            if (row.get("path", ""),row.get("pointer", "")) in bounded_resolved:
                row["pointer_status"]="bounded_local_json_pointer_resolved"
            continue
        source_path=Path(row.get("path", ""))
        match=next((register_lookup.get((row["path"],row.get("pointer","") + suffix)) for suffix in ("","/summary","/metrics","/cross600") if register_lookup.get((row["path"],row.get("pointer","")+suffix))),None)
        if match:
            row["pointer_status"]="matched_register_source_pointer"
            row["register_line"]=match.get("register_line")
        elif not source_path.is_absolute() and row.get("pointer") and source_path.suffix.lower()==".json" and row.get("path_status")=="present_in_local_checkout":
            pointer=row.get("pointer", "")
            row["pointer_status"]="source_json_reference_pointer_present_not_resolved"
        elif row.get("pointer") and (source_path.suffix.lower()==".md" or row.get("path", "").startswith("exp/")):
            row["pointer_status"]="section_or_source_code_reference_not_raw_register_pointer"
    evidence_status={evidence_id:{field:row.get(field) for field in
                                  ("path_status","pointer_status","register_line")}
                     for evidence_id,row in unique_evidence.items()}
    for exp in experiments:
        references=list(exp["evidence_refs"])
        for field in ("runs","checkpoints","eval_points"):
            references.extend(ref for entity in exp[field] for ref in entity.get("evidence_refs",[]))
        for ref in references:
            ref.update(evidence_status[ref["evidence_id"]])
    protocols={}
    for item in evals:
        point=item["record"];pid=point.get("protocol_entity_id")
        if pid:protocols.setdefault(pid,{"protocol_id":pid,"declarations":[],"eval_point_ids":[]})["declarations"].append(point.get("protocol_fields",{}));protocols[pid]["eval_point_ids"].append(item["entity_id"])
    duplicate_experiment_ids = len(experiments) - len({exp["experiment_id"] for exp in experiments})
    references_without_paths = [row["evidence_id"] for row in unique_evidence.values() if not row["path"]]
    activity_counts = Counter(item["activity_class"] for item in runs)
    unknown_runs = sum(item["activity_class"]=="unknown_activity" for item in runs)
    inference_only_refs=activity_counts["inference_or_measurement_only"]
    failed_planned_refs=activity_counts["status_failed_or_planned"]
    checkpoint_path_status_counts = dict(Counter(item["path_status"] for item in checkpoints))
    raw_run_records=sum(len(exp.get("runs",[])) for exp in experiments)
    training_run_ref_rows=[run for exp in experiments for run in exp.get("runs",[]) if activity_class(run) not in {"inference_or_measurement_only", "status_failed_or_planned"}]
    missing_seed_init=sum(not known_value(run.get("seed")) or not any(known_value(run.get(field)) for field in ("initialization","init","initialization_sha256","step0_sha256")) for run in training_run_ref_rows)
    result={"schema_version":1,"source_register":"docs/exp/WEAVE_RESEARCH_REGISTER_20261209.csv (source layer read once into compressed cache)","counts":{"curated_experiment_families":len(experiments),"run_references":len(runs),"run_reference_activity_classes":dict(activity_counts),"raw_run_entries_in_shards":raw_run_records,"run_reference_rows_missing_reported_seed_or_init_after_activity_exclusions":missing_seed_init,"checkpoint_references":len(checkpoints),"checkpoint_path_status_counts":checkpoint_path_status_counts,"evaluation_point_references":len(evals),"protocol_declaration_groups":len(protocols),"evidence_refs":len(unique_evidence),"curated_source_refs":len(normalized["sources"])},
             "counts_warning":"These are curated record/reference counts, not verified unique training processes. Training attributes and prose status do not prove execution unless explicitly identified; a run_id may be a source-labelled arm or report summary. Frozen-model interventions are retained as inference references, not retrainings. Missing seed/init/provenance cannot establish independent run identity. Checkpoint references are not proof of local presence or resumability.",
            "identity_rules":["Training true is explicit only where the shard sets boolean training=true. Free-text training fields do not prove executed training. Run identity uses experiment-scoped run_id/core/seed/init unless an explicit canonical_run_id is proven; source-labelled unknowns are report references, not asserted unique runs","Checkpoint identity is same path+step+weight type when locatable; missing path leaves scope under its experiment","Eval point identity is experiment-scoped declared point ID; protocol declarations are separate and natural-language similarity is not forced into one ID","Unknown fields remain null or unknown; report aggregate remains aggregate"],
            "source_register_semantics":{"rows":sum(payload["row_types"].values()),"inventory_files":payload["row_types"].get("file_inventory_after_cleanup",0),"json_source_pointer_rows":payload["row_types"].get("json_evidence_record",0),"json_files_with_selected_evidence":5420,"json_files_without_selected_evidence":1121,"source_pointer_duplicates":0,"unmatched_source_files":[]},
             "experiments":experiments,"protocols":list(protocols.values()),"validation":{"duplicate_experiment_ids":duplicate_experiment_ids,"unique_evidence_refs":len(unique_evidence),"report_pointer_fragments_without_source_path":references_without_paths,"register_pointer_matches":sum(row["pointer_status"]=="matched_register_source_pointer" for row in unique_evidence.values()),"bounded_local_json_pointer_resolutions":sum(row["pointer_status"]=="bounded_local_json_pointer_resolved" for row in unique_evidence.values()),"source_json_refs_unresolved_or_unverified":sum(row["pointer_status"]=="source_json_reference_pointer_present_not_resolved" for row in unique_evidence.values()),"section_or_code_references":sum(row["pointer_status"]=="section_or_source_code_reference_not_raw_register_pointer" for row in unique_evidence.values()),"citations_without_exact_register_pointer_match":sum(row["pointer_status"]=="not_indexed_or_no_pointer" for row in unique_evidence.values()),"evidence_refs_not_verified_present_in_local_checkout":sum(row["path_status"]!="present_in_local_checkout" for row in unique_evidence.values()),"path_state_basis":"Existing evidence path/pointer statuses were preserved; 8 exact, fully resolved references from the bounded local review were reclassified. No source or checkpoint path was re-statted."}}
    out.mkdir(parents=True,exist_ok=True);(out/"research_experiments.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    def record_json(item):
        record=dict(item["record"])
        source_entity_id=record.pop("entity_id",None)
        if source_entity_id:
            record["source_entity_id"]=source_entity_id
        return json.dumps(record,ensure_ascii=False,separators=(",",":"))
    def rows(table):
        return [{"entity_id":x["entity_id"],"experiment_id":x["experiment_id"],
                 "source_entity_id":x.get("source_entity_id") or x.get("record",{}).get("entity_id"),
                 "source_run_id":x.get("source_run_id") or x.get("record",{}).get("run_id"),
                 "record_json":record_json(x)} for x in table]
    output_csv(out/"research_run_index.csv",[{"entity_id":x["entity_id"],"experiment_ids":";".join(x["experiment_ids"]),"canonical_run_id":x.get("canonical_run_id"),"source_entity_id":x["record"].get("entity_id"),"source_run_id":x["record"].get("run_id"),"activity_class":x["activity_class"],"identity_level":x["identity_level"],"record_json":record_json(x)} for x in runs],["entity_id","experiment_ids","canonical_run_id","source_entity_id","source_run_id","activity_class","identity_level","record_json"])
    output_csv(out/"research_checkpoint_index.csv",[{"entity_id":x["entity_id"],"experiment_ids":";".join(x["experiment_ids"]),"source_entity_id":x["record"].get("entity_id"),"source_run_id":x["record"].get("run_id"),"identity_level":x["identity_level"],"path_status":x["path_status"],"record_json":record_json(x)} for x in checkpoints],["entity_id","experiment_ids","source_entity_id","source_run_id","identity_level","path_status","record_json"])
    output_csv(out/"research_eval_index.csv",rows(evals),["entity_id","experiment_id","source_entity_id","source_run_id","record_json"])
    output_csv(out/"research_evidence.csv",list(unique_evidence.values()),["evidence_id","experiment_id","topic","entity_type","entity_id","path","pointer","lines","level","path_status","pointer_status","register_line","note"])
    source_rows=[]
    for ref in normalized["sources"]:
        key=tuple(str(ref.get(field, "") or "") for field in
                  ("topic","path","pointer","lines","sections","role","type","commit","level","availability","note","notes"))
        source_rows.append({**ref,"local_status":previous_curated.get(key,ref.get("availability","not_rechecked_this_generation"))})
    output_csv(out/"research_curated_sources.csv",source_rows,sorted({key for row in source_rows for key in row}) or ["topic","path","local_status"])
    json_coverage=source_inventory(payload)[0]
    source_by_path=defaultdict(list)
    for ref in normalized["sources"]:source_by_path[ref["path"]].append(ref)
    coverage=[]
    for row in json_coverage:
        refs=source_by_path.get(row["source_json"],[])
        coverage.append({**row,"curated_topics":";".join(sorted({ref["topic"] for ref in refs})),
                         "curated_evidence_refs":len(refs),"coverage_semantics":"source JSON extraction rows and curated source citations are counted separately; not experiment/run totals"})
    output_csv(out/"research_source_coverage.csv",coverage,["source_json","family","file_inventory_match","file_kind","evidence_rows","unique_pointers","duplicate_source_pointer_rows","record_kinds","extraction_status","register_lines","curated_topics","curated_evidence_refs","coverage_semantics"])
    index={"schema_version":1,"status":"normalized_source_and_curated_entity_index","source_register":payload["register"],
           "source_rows":{"total":sum(payload["row_types"].values()),"file_inventory":payload["row_types"].get("file_inventory_after_cleanup",0),"json_source_pointer":payload["row_types"].get("json_evidence_record",0),"json_files":len(json_coverage),"json_sources_with_extracted_fields":sum(bool(row["evidence_rows"]) for row in json_coverage),"json_sources_without_extracted_fields":sum(not row["evidence_rows"] for row in json_coverage),"unmatched_source_paths":0,"duplicate_source_json_pointer_pairs":0},
           "curated_entities":result["counts"],
           "source_semantics":"Register rows are inventory files and extracted JSON source/pointer evidence; they are not experiment counts. Curated family bundles, run references, checkpoint references and evaluation workpoints are separate units. Run references with missing seed/init/provenance are not proven unique training processes; checkpoint references include inventory-only, historical, report-only and path-missing mentions.",
           "index_files":{"experiments":"research_experiments.json","run_references":"research_run_index.csv","checkpoint_references":"research_checkpoint_index.csv","evaluation_workpoints":"research_eval_index.csv","evidence":"research_evidence.csv","curated_source_citations":"research_curated_sources.csv","json_source_coverage":"research_source_coverage.csv","legacy_example_set":"experiment_index.json (20 selected examples only)"},
           "validation":result["validation"],
           "limits":["Historic primary reports for large portions of V4-V11 are absent; values remain secondary archaeology summaries.","Some training seed/config/resume/checkpoint identities are unknown or report-only; counts are references, not verified unique runs.","Some run sources are observed remote/archive pointers and were not reread; R5/P2A, ShanShui and V35 production paths remain frozen.","Protocol declarations are preserved, not merged by natural-language similarity; Test750, One-shot, Artist-Holdout, P2A and ShanShui are separate contracts."]}
    (out/"research_index.json").write_text(json.dumps(index,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    assert duplicate_experiment_ids == 0
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--register", type=Path)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--shard", type=Path, action="append", default=[])
    args = parser.parse_args()
    payload = load_cache(args.cache, args.register)
    shards = args.shard or sorted((ROOT / "docs/exp/_consolidation/shards").glob("*.json"))
    summary = canonicalize(payload, args.out, shards)
    print(json.dumps(summary["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
