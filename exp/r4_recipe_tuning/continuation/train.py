"""Train the persistent, single-GPU continuation of the original R4.1 wall budget.

The old queue is read-only evidence. Completed arms are reused only with their
actual recipe; interrupted continuation arms resume in their own output tree.
"""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time
import traceback
from exp.r4_recipe_tuning.checkpoint import atomic_json, sha256_file
from exp.r4_recipe_tuning.config import RunConfig
from exp.r4_recipe_tuning.continuation.matrix import MATRIX, STAGES, STAGE_BUDGETS, budget_group, candidate_index
from exp.r4_recipe_tuning.continuation.execution import ExecutionMixin
from exp.r4_recipe_tuning.continuation.selection import compare_points
from exp.r4_recipe_tuning.continuation.artifact_management import cleanup_completed_arm, disk_snapshot, required_free_bytes
from exp.r4_recipe_tuning.runtime.queue import ARM_PLAN
from exp.r4_monitoring.evidence import canonical_tasks, evaluation_file, load_rows
from src.utils.runtime import REPO

STATE_VERSION=3
CORE_LEVELS={"P":("s060","s085","s125"),"E":("l050","l060","l075")}

def _load_json(path, default=None):
    return json.loads(Path(path).read_text(encoding="utf-8-sig")) if Path(path).is_file() else (default or {})

def _json_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),default=str).encode()).hexdigest()

def _pid_alive(pid):
    if int(pid or 0)<=0: return False
    try: os.kill(int(pid),0)
    except ProcessLookupError: return False
    except PermissionError: return True
    return True

def _rebase_path(value, run_root, repo_root):
    return evaluation_file(Path(run_root),value) if value and str(value)!="None" else None

def extract_arm_points(parent_run, arm_entry, core):
    result=arm_entry.get("result",{})
    if result.get("quality_rows"): return result["quality_rows"]
    points=result.get("levels",result.get("points",[]))
    required=set(CORE_LEVELS[core]); rows={}
    for point in points:
        if point.get("level") not in required: continue
        path=evaluation_file(Path(parent_run),point.get("evaluation_path"))
        if path is None: raise FileNotFoundError(f"formal evidence missing: {point}")
        rows[point["level"]]=load_rows(path,canonical_tasks(),require_quality=True)
    return rows if set(rows)==required else None

class ContinuationRunner(ExecutionMixin):
    def __init__(self, *, parent_run, output_dir, repo_root=REPO, deadline_unix=None,
                 wall_hours=36., reserve_min=30.,p_batch=128,p_micro=64,e_batch=96,e_micro=32,p_updates=600,e_updates=500,
                 run_all_conditional=False, readiness_receipt=None, cleanup_artifacts=True, disk_reserve_gib=4.,
                 retry_failed=False):
        self.parent_run=Path(parent_run).resolve(); self.output_dir=Path(output_dir).resolve()
        self.repo_root=Path(repo_root).resolve()
        if self.parent_run==self.output_dir or self.parent_run in self.output_dir.parents:
            raise ValueError("continuation output must be separate from parent run")
        self.state_path=self.output_dir/"continuation_state.json"
        self.parent_state_path=self.parent_run/"queue_state.json"
        self.parent_state=_load_json(self.parent_state_path)
        if deadline_unix is not None:
            self.deadline_unix=float(deadline_unix)
        elif not self.state_path.exists():
            self.deadline_unix=time.time()+float(wall_hours)*3600
        else:
            self.deadline_unix=float(_load_json(self.state_path).get("deadline_unix",0))
        if not self.deadline_unix: raise ValueError("an explicit deadline or positive new-run wall_hours is required")
        if not math.isfinite(float(wall_hours)) or wall_hours <= 0: raise ValueError("wall_hours must be positive and finite")
        if reserve_min < 0 or reserve_min >= wall_hours*60: raise ValueError("reserve_min must fit inside wall_hours")
        if disk_reserve_gib < 0: raise ValueError("disk reserve must be nonnegative")
        self.wall_hours=float(wall_hours)
        # Stage timings are descriptive. Only the explicit run deadline limits
        # the complete matrix; no short stage cap discards remaining candidates.
        self.stage_budgets={name: None for name in STAGE_BUDGETS}
        self.run_all_conditional=bool(run_all_conditional)
        self.readiness_receipt=Path(readiness_receipt).resolve() if readiness_receipt else None
        self.cleanup_artifacts=bool(cleanup_artifacts)
        self.disk_reserve_gib=float(disk_reserve_gib)
        self.retry_failed=bool(retry_failed)
        self._diagnostics_frozen=False
        self._diagnostic_snapshot={}
        self.reserve_sec=reserve_min*60
        self.p_batch,self.p_micro,self.e_batch,self.e_micro=p_batch,p_micro,e_batch,e_micro
        self.p_updates,self.e_updates=p_updates,e_updates
        self.config=RunConfig.read(self.repo_root/"docs/system/optimization/training/r4_config.json")
        self.config=replace(self.config,output_dir=str(self.output_dir),p_batch=p_batch,p_micro=p_micro,e_batch=e_batch,e_micro=e_micro)
        self.state_path=self.output_dir/"continuation_state.json"
        self.lock_path=self.output_dir/".continuation.lock"
        self.arm_index=candidate_index(); self.stop_requested=False
        self._lock_fd=None; self._row_cache={}
        self.manifest_path=self.repo_root/"exp/r4_recipe_tuning/continuation/manifests/source_manifest.json"

    def _remaining(self):
        if self.stop_requested: return -1.
        return self.deadline_unix-time.time()-self.reserve_sec

    def _estimate_candidate_seconds(self,candidate):
        # P600 full arm observed ~738 sec; E500 ~475 sec. Add 20%.
        if candidate.gate=="joint": return 9*65*1.2+60
        if candidate.gate=="weight_evaluation": return 2*2*3*60*1.2
        if candidate.gate=="calibration": return 100.
        updates=candidate.updates
        if candidate.stage.startswith("p-") and candidate.stage not in {"p-objectives","p-extend","p-muon"}: updates=self.p_updates
        if candidate.stage.startswith("e-") and candidate.stage not in {"e-objectives","e-extend","e-muon"}: updates=self.e_updates
        return (updates*(.78 if candidate.core=="P" else .63)+(270 if candidate.core=="P" else 160))*1.2

    def _initial_state(self):
        defaults={"P":{"lr":1.5e-5,"betas":[.9,.99],"burn_steps":25,"warmup_steps":50,"swd_policy":"first6","jacobian_power":0.,"y_full":False,"pool_mode":"src","schedule":"constant","optimizer":"adamw","seed_offset":self.config.seed},
                  "E":{"lr":3e-5,"betas":[.5,.99],"burn_steps":25,"warmup_steps":50,"input_domain":"rec","style_target":"interpolated","haar_target":"original","mid_loss_type":"original","pixel_cap_ratio":0.,"optimizer":"adamw","schedule":"constant"}}
        return {"version":STATE_VERSION,"status":"READY","deadline_unix":self.deadline_unix,
            "wall_hours":self.wall_hours,"stage_budgets":self.stage_budgets,
            "run_all_conditional":self.run_all_conditional,"cleanup_artifacts":self.cleanup_artifacts,
            "disk_reserve_gib":self.disk_reserve_gib,"retry_failed":self.retry_failed,
            "readiness_receipt":str(self.readiness_receipt) if self.readiness_receipt else None,
            "readiness_sha256":sha256_file(self.readiness_receipt) if self.readiness_receipt else None,
            "diagnostics_sha256":{},
            "reserve_sec":self.reserve_sec,"matrix_sha256":_json_sha([c.to_dict() for c in MATRIX]),
            "source_sha256":sha256_file(self.manifest_path) if self.manifest_path.exists() else None,
            "config_sha256":_json_sha(self.config.__dict__),"parent_run":str(self.parent_run),"arms":{},
            "decisions":{},"selected_recipes":defaults,"winners":{},"calibrations":{},"stage_updates":{},
            "stage_bases":{},"stage_complete":[],"budget_groups":{},"inference_contract":{"schedule_variant":"legacy","A3":"class","reason":"preserve anchors and isolate training changes; R1 alternatives remain separate evidence"}}

    def load_state(self):
        expected=self._initial_state()
        if not self.state_path.exists(): return expected
        state=_load_json(self.state_path)
        for key in ("version","deadline_unix","wall_hours","stage_budgets","reserve_sec","matrix_sha256","source_sha256","config_sha256","parent_run",
                    "run_all_conditional","cleanup_artifacts","disk_reserve_gib","retry_failed","readiness_receipt","readiness_sha256"):
            if state.get(key)!=expected[key]: raise ValueError(f"continuation contract changed: {key}")
        return state

    def _save(self,state):
        state["updated_utc"]=datetime.now(timezone.utc).isoformat()
        atomic_json(self.state_path,state)

    def plan(self):
        self.parent_state=_load_json(self.parent_state_path)
        return {"status":"DRY_RUN","parent_status":self.parent_state.get("status"),
            "parent_worker_alive":_pid_alive(self.parent_state.get("worker_pid")),
            "parent_arm_counts":dict(Counter(v.get("status") for v in self.parent_state.get("arms",{}).values())),
            "deadline_unix":self.deadline_unix,"remaining_before_reserve_sec":max(0,self._remaining()),
            "stage_budgets_sec":self.stage_budgets,"matrix_candidates":len(MATRIX),
            "run_all_conditional":self.run_all_conditional,"readiness_receipt":str(self.readiness_receipt) if self.readiness_receipt else None,
            "stages":[{"stage":stage,"candidates":[c.to_dict() for c in MATRIX if c.stage==stage],
                "estimated_core_minutes":round(sum(self._estimate_candidate_seconds(c) for c in MATRIX
                  if c.stage==stage and c.priority=="core")/60,1)} for stage in STAGES]}

    def _acquire_lock(self):
        self.output_dir.mkdir(parents=True,exist_ok=True)
        if self.lock_path.exists():
            owner=int(self.lock_path.read_text())
            if _pid_alive(owner): raise RuntimeError(f"continuation worker already alive: {owner}")
            self.lock_path.unlink()
        self._lock_fd=os.open(self.lock_path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        os.write(self._lock_fd,str(os.getpid()).encode())

    def _release_lock(self):
        if self._lock_fd is not None:
            os.close(self._lock_fd); self._lock_fd=None; self.lock_path.unlink(missing_ok=True)

    def _parent_result(self,arm_id,core):
        entry=self.parent_state.get("arms",{}).get(arm_id,{})
        if entry.get("status")!="DONE": return None
        result=dict(entry["result"]); result["quality_rows"]=extract_arm_points(self.parent_run,entry,core)
        arm=next((row for row in ARM_PLAN if row["id"]==arm_id),{})
        result["recipe"]={key:value for key,value in arm.items() if key in {"lr","betas","swd_policy","jacobian_power","y_full","pool_mode","style_target","pixel_cap_ratio","mid_loss_type"}}
        result["recipe"]["burn_steps"]=arm.get("burn",25)
        result["recipe"]["seed_offset"]=self.config.seed
        result["updates"]=arm.get("updates",self.p_updates if core=="P" else self.e_updates)
        return result

    def _baseline(self,core):
        key=f"R0-{core}-original"
        return self._parent_result(key,core)

    def _comparison(self,result,core):
        points=result.get("quality_rows")
        base=self._baseline(core)
        if not points or not base or not base.get("quality_rows"):
            return {"score":-1e9,"supported":False,"reason":"canonical baseline/quality points unavailable"}
        comparison=compare_points(base["quality_rows"],points,core)
        if not math.isfinite(comparison["score"]): comparison["score"]=-1e9
        return comparison

    def _select(self,state,stage,core):
        entries=[]
        for arm_id,entry in state["arms"].items():
            if entry.get("stage")!=stage or entry.get("status") not in {"DONE","REUSED"}: continue
            result=entry["result"]
            if not result.get("quality_rows"): continue
            comparison=self._comparison(result,core); entry["comparison"]=comparison
            entries.append((comparison["score"],arm_id,result,comparison))
        if not entries: return
        entries.sort(key=lambda x:(x[0],x[1]),reverse=True)
        _,best_id,best,comparison=entries[0]
        state["decisions"][stage]={"exploration_recipe_arm":best_id,"comparison":comparison,
            "reason":"best observed matched-C trend for continued exploration; adoption needs original-baseline evidence",
            "ranked":[{"arm":arm,"score":score,"supported":comp.get("supported",False)} for score,arm,_,comp in entries]}
        # Continuing research remains possible even when no trained checkpoint
        # has beaten the original. A selected objective is not an adoption claim.
        merged=dict(state["selected_recipes"][core]); merged.update(best.get("recipe",{}))
        if core=="E": merged.pop("seed_offset",None)
        state["selected_recipes"][core]=merged
        record={"arm":best_id,"checkpoint":best.get("checkpoint",best.get("ckpt")),
                "final_resume":best.get("final_resume",best.get("resume")),"recipe":merged,
                "updates":best.get("updates"),"quality_rows":best["quality_rows"],"comparison":comparison}
        research=state.setdefault("research_winners",{}).get(core)
        if not research or comparison["score"]>=research.get("comparison",{}).get("score",-1e9):
            state["research_winners"][core]=record
        current=state["winners"].get(core)
        if comparison.get("supported") and (not current or comparison["score"]>=current.get("comparison",{}).get("score",-1e9)):
            state["winners"][core]=record
        elif not current:
            baseline=self._baseline(core)
            state["winners"][core]={"arm":f"R0-{core}-original","checkpoint":baseline["checkpoint"],
                "final_resume":None,"recipe":merged,"quality_rows":baseline["quality_rows"],"retain_original":True}
        self._save(state)

    def _diagnostic(self,name):
        if self._diagnostics_frozen:
            return self._diagnostic_snapshot.get(name)
        for root in (self.output_dir,self.parent_run):
            names=("endpoint_gradient_parity_fp32.json","endpoint_gradient_parity.json") if name=="endpoint_gradient_parity" else (f"{name}.json",)
            for filename in names:
                path=root/"diagnostics"/filename
                if path.exists(): return _load_json(path)
        return None

    def _gate(self,candidate,state):
        if candidate.gate=="implementation_required":
            return "UNIMPLEMENTED_OPTIONAL", "conditional proposal extension lacks executor; not a scientific negative"
        selected=state.get("stage_bases",{}).get(candidate.stage,state.get("selected_recipes",{}).get(candidate.core,{}))
        style_target=candidate.recipe.get("style_target",selected.get("style_target"))
        if candidate.gate=="endpoint_feature_parity" or style_target in {"endpoint_sampled","endpoint_barycenter"}:
            evidence=self._diagnostic("endpoint_gradient_parity")
            if evidence is None: return "BLOCKED_DIAGNOSTIC", "endpoint feature gradient parity has not been executed"
            if evidence.get("precision") not in {"float32", "float64"}:
                return "BLOCKED_DIAGNOSTIC", "endpoint parity requires FP32 verification; BF16 parameter-gradient roundoff remains unresolved"
            if not evidence.get("passed"): return "BLOCKED_DIAGNOSTIC", "endpoint feature parity failed; preserve trace"
        if candidate.priority=="conditional" and not self.run_all_conditional:
            evidence=self._diagnostic(candidate.condition)
            if evidence is None: return "UNASSESSED_CONDITION",f"missing diagnostic {candidate.condition}; no scientific exclusion claimed"
            if not evidence.get("passed",evidence.get("supported",False)):
                return "SKIPPED_DIAGNOSTIC",f"recorded diagnostic does not support {candidate.condition}"
        if candidate.gate=="extension":
            winner=state.get("research_winners",{}).get(candidate.core,
                     state.get("winners",{}).get(candidate.core,{}))
            if not winner.get("final_resume"):
                return "SKIPPED_NO_WINNER", "no trained research winner with a complete optimizer/RNG resume"
        return None,None

    def _reuse(self,candidate,state):
        if candidate.priority!="reuse": return False
        result=self._parent_result(candidate.existing_arm,candidate.core)
        if not result or not result.get("quality_rows"): return False
        state["arms"][candidate.arm_id]={"status":"REUSED","stage":candidate.stage,"result":result,
            "reason":"formal evidence from the frozen pilot; actual recipe preserved"}
        return True

    def _run_average(self,candidate,state):
        core=candidate.core
        ranked=[]
        for arm,entry in state["arms"].items():
            if entry.get("status")!="DONE" or not entry.get("stage","").startswith(core.lower()+"-"): continue
            result=entry.get("result",{})
            if result.get("quality_rows") and result.get("final_resume"):
                ranked.append((self._comparison(result,core)["score"],arm,result))
        ranked.sort(reverse=True,key=lambda x:(x[0],x[1]))
        outputs={}
        selected=[]
        for _,arm,result in ranked[:2]:
            outputs[arm]=self.evaluate_weights(core,result,self.output_dir/candidate.arm_id/arm,state)
            if isinstance(outputs[arm],dict):
                for weight,weighted in outputs[arm].items():
                    if not isinstance(weighted,dict) or not weighted.get("quality_rows"): continue
                    comparison=self._comparison(weighted,core)
                    weighted["comparison"]=comparison
                    record={**result,**weighted,"arm":arm,"weight_type":weight,
                            "final_resume":result["final_resume"],"comparison":comparison}
                    selected.append((comparison["score"],arm,weight,record))
                    current=state["winners"].get(core,{})
                    if comparison.get("supported") and comparison["score"]>current.get("comparison",{}).get("score",-1e9):
                        state["winners"][core]=record
        if selected:
            best=max(selected,key=lambda x:(x[0],x[1],x[2]))[3]
            prior=state.setdefault("research_winners",{}).get(core)
            if (not prior or best["comparison"]["score"]>=prior.get("comparison",{}).get("score",-1e9)
                    or best.get("weight_type") in {"online", "tail_swa"}):
                state["research_winners"][core]=best
            state.setdefault("selected_weight_candidates",{})[core]={
                "arm":best["arm"],"weight_type":best["weight_type"],"checkpoint":best["checkpoint"],
                "final_resume":best["final_resume"],"comparison":best["comparison"]}
            self._save(state)
        return {"trajectories":outputs,"evaluated_trajectory_count":len(outputs)}

    def _execute_candidate(self,candidate,state):
        if candidate.gate=="weight_evaluation": return self._run_average(candidate,state)
        if candidate.gate=="joint":
            # Test each core's best trained research candidate even if its
            # standalone result has not passed the deployment adoption gate.
            joint_state = dict(state)
            joint_state["winners"] = {core: state.get("final_research_winners", {}).get(core,
                state.get("research_winners", {}).get(core, state["winners"].get(core)))
                                      for core in ("E", "P")}
            return self.joint_eval(candidate,joint_state)
        if candidate.gate=="extension":
            extension_state=dict(state)
            extension_state["winners"]=dict(state.get("winners",{}))
            extension_state["winners"][candidate.core]=state["research_winners"][candidate.core]
            return self.execute(candidate,extension_state)
        return self.execute(candidate,state)

    def _record_extension(self,candidate,result,state):
        comparison=self._comparison(result,candidate.core)
        record={**result,"arm":candidate.arm_id,"comparison":comparison}
        state.setdefault("research_winners",{})[candidate.core]=record
        state.setdefault("final_research_winners",{})[candidate.core]=record
        current=state["winners"].get(candidate.core,{})
        if comparison.get("supported") and comparison["score"]>current.get("comparison",{}).get("score",-1e9):
            state["winners"][candidate.core]=record

    def _validate_readiness(self):
        if self.readiness_receipt is None: return
        receipt=_load_json(self.readiness_receipt)
        if not receipt.get("passed"):
            raise ValueError("readiness receipt does not confirm successful preflight")
        matrix_sha=_json_sha([c.to_dict() for c in MATRIX])
        if receipt.get("matrix_sha256")!=matrix_sha:
            raise ValueError("readiness receipt matrix hash differs from the queued candidates")
        ids=receipt.get("candidate_ids",[])
        if not isinstance(ids,list) or len(set(ids))!=len(ids):
            raise ValueError("readiness receipt needs unique candidate_ids")
        required={c.arm_id for c in MATRIX}
        if set(ids)!=required:
            raise ValueError(f"readiness receipt candidate_ids must exactly match the full matrix; missing={sorted(required-set(ids))}, extra={sorted(set(ids)-required)}")

    def _freeze_diagnostics(self,state):
        names={c.condition for c in MATRIX if c.condition}
        names.add("endpoint_gradient_parity")
        snapshot={name:self._diagnostic(name) for name in sorted(names)}
        hashes={}
        for name in names:
            value=snapshot.get(name)
            if value is not None:
                hashes[name]=_json_sha(value)
        previous=state.get("diagnostics_sha256",{})
        if previous and previous!=hashes:
            raise ValueError("readiness/diagnostic evidence changed after this run started; use a new isolated run directory")
        self._diagnostic_snapshot=snapshot
        self._diagnostics_frozen=True
        state["diagnostics_sha256"]=hashes

    def _completed_stage(self,stage,state):
        return all(state["arms"].get(c.arm_id,{}).get("status") in {"DONE","REUSED"}
                   for c in MATRIX if c.stage==stage)

    def _cleanup_arm(self,candidate,result,state):
        if not self.cleanup_artifacts: return
        arm_dir=self.output_dir/candidate.arm_id
        if arm_dir.exists():
            report=cleanup_completed_arm(self.output_dir,arm_dir,result)
            state["arms"][candidate.arm_id]["artifact_cleanup"]=report
            self._save(state)

    def _preflight(self):
        # Validate all ordinary train/eval inputs before the first new arm.
        required=("ecore","pcore","s10","ccf_pool","test750_struct","foundation","e_pool","pool_c","cnx_stiefel","cnx_bank","e_raw_stats","eval_sources")
        paths=self.config.assets.resolve(self.repo_root)
        missing=[str(paths[key]) for key in required if not paths[key].is_file()]
        if missing: raise FileNotFoundError(f"ordinary training input missing during preflight: {missing}")
        canonical_tasks()
        self._validate_readiness()
        if self.manifest_path.exists():
            manifest=_load_json(self.manifest_path)
            bad=[key for key,value in manifest.items() if not (self.repo_root/key).is_file() or sha256_file(self.repo_root/key)!=value]
            if bad: raise RuntimeError(f"continuation source hash mismatch: {bad}")

    def preflight_candidate(self,candidate,state):
        """Resolve gates, recipes, assets and callable signatures without CUDA."""
        gate=self._gate(candidate,state)
        if gate[0]: return {"arm":candidate.arm_id,"gate":gate[0],"reason":gate[1],"ready":False}
        if candidate.gate in {"joint","weight_evaluation","extension"}:
            return {"arm":candidate.arm_id,"gate":candidate.gate,"ready":True,"reason":"CPU contract test covers adapter"}
        recipe=self._selected_execution_recipe(candidate,state)
        if candidate.core=="P":
            resolved=self._p_recipe(recipe,self._execution_updates(candidate,state))
            from exp.r4_recipe_tuning.checkpoint import sha256_file
            base=self._original_checkpoint("P")
            import torch
            warm=torch.load(base,map_location="cpu",weights_only=False,mmap=True)
            if not {"ema","cfg"}.issubset(warm): raise ValueError("P original checkpoint missing EMA/config")
            del warm
            if resolved["optimizer"]=="muon_adamw" and not (candidate.arm_id.endswith("Mu-Rel05")):
                self._apply_muon(candidate,resolved,state)
            return {"arm":candidate.arm_id,"core":"P","ready":True,"recipe":resolved,
                    "checkpoint_sha256":sha256_file(base),"signature":"train_pcore_v34"}
        from src.train.core.e_core import validate_r4_e_recipe
        resolved=validate_r4_e_recipe(self._e_recipe(recipe,updates=self._execution_updates(candidate,state)))
        base=self._original_checkpoint("E")
        from exp.r4_recipe_tuning.checkpoint import sha256_file
        import torch
        warm=torch.load(base,map_location="cpu",weights_only=False,mmap=True)
        if not {"ema","raw_stats","priors"}.issubset(warm): raise ValueError("E original checkpoint missing EMA/stats/priors")
        del warm
        if candidate.gate=="calibration" and "endpoint" in candidate.objective:
            raise ValueError("unexpected E calibration objective contract")
        return {"arm":candidate.arm_id,"core":"E","ready":True,"recipe":resolved,
                "checkpoint_sha256":sha256_file(base),"signature":"train_ecore_nodino"}

    def run(self,*,dry_run=False,max_arms=None):
        plan=self.plan()
        if dry_run: return plan
        if plan["parent_worker_alive"]: raise RuntimeError("parent worker is alive; detached launcher must wait for it before continuation")
        self._preflight(); self._acquire_lock()
        state=self.load_state(); state["status"]="RUNNING"; state["worker_pid"]=os.getpid(); state["stop_requested"]=False
        self._freeze_diagnostics(state); self._save(state)
        state["stop_requested"]=False
        def request_stop(signum,frame):
            self.stop_requested=True; state["stop_requested"]=True; self._save(state)
        old_handlers={s:signal.signal(s,request_stop) for s in (signal.SIGINT,signal.SIGTERM)}
        try:
            done=0
            for stage in STAGES:
                # A previous visit with blocked/conditional arms is revisited
                # on resume. Frozen stage_bases preserve the matched recipe.
                if self._completed_stage(stage,state): continue
                group=budget_group(stage)
                bucket=state["budget_groups"].setdefault(group,{"spent_sec":0.,"limit_sec":None})
                # Freeze one recipe and one formal update budget per comparison
                # stage. Only change it after that complete stage's selection.
                state["stage_bases"].setdefault(stage,dict(state["selected_recipes"].get("P" if stage.startswith("p-") else "E",{})))
                if stage not in state["stage_updates"]:
                    state["stage_updates"][stage]=400 if stage.endswith("muon") else self.p_updates if stage.startswith("p-") else self.e_updates
                self._save(state)
                for candidate in [c for c in MATRIX if c.stage==stage]:
                    entry=state["arms"].get(candidate.arm_id,{})
                    if entry.get("status") in {"DONE","REUSED","FAILED","UNIMPLEMENTED_OPTIONAL","SKIPPED_DIAGNOSTIC","SKIPPED_NO_WINNER","BLOCKED_DIAGNOSTIC","BLOCKED_ASSET","UNASSESSED_CONDITION"}:
                        if entry.get("status")=="FAILED" and self.retry_failed:
                            state["arms"].pop(candidate.arm_id,None)
                            entry={}
                            self._save(state)
                    if entry.get("status") in {"DONE","REUSED","FAILED","UNIMPLEMENTED_OPTIONAL","SKIPPED_DIAGNOSTIC","SKIPPED_NO_WINNER","BLOCKED_DIAGNOSTIC","BLOCKED_ASSET","UNASSESSED_CONDITION"}:
                        retryable={"BLOCKED_DIAGNOSTIC","BLOCKED_ASSET","SKIPPED_DIAGNOSTIC","SKIPPED_NO_WINNER"}
                        if not self.run_all_conditional:
                            retryable.add("UNASSESSED_CONDITION")
                        if entry.get("status") in retryable:
                            status,reason=self._gate(candidate,state)
                            if status is None:
                                state["arms"].pop(candidate.arm_id,None)
                            else:
                                entry.update(status=status,reason=reason); self._save(state); continue
                        else:
                            continue
                    if self._reuse(candidate,state): self._save(state); continue
                    status,reason=self._gate(candidate,state)
                    if status:
                        state["arms"][candidate.arm_id]={"status":status,"reason":reason,"stage":stage}; self._save(state); continue
                    estimate=self._estimate_candidate_seconds(candidate)
                    if self.stop_requested or self._remaining()<estimate:
                        state["status"]="STOP_REQUESTED" if self.stop_requested else "PAUSED_BUDGET"
                        state["next_arm"]=candidate.arm_id; self._save(state); return state
                    disk=disk_snapshot(self.output_dir)
                    if disk["free_bytes"]<required_free_bytes(candidate,reserve_gib=self.disk_reserve_gib):
                        state["status"]="PAUSED_DISK"; state["next_arm"]=candidate.arm_id
                        state["disk"]=disk; self._save(state); return state
                    started=time.time()
                    state["arms"][candidate.arm_id]={"status":"RUNNING","stage":stage,"started_unix":started,"candidate":candidate.to_dict()}
                    self._save(state)
                    print(f"CONTINUATION_START {candidate.arm_id} remaining={self._remaining()/3600:.2f}h",flush=True)
                    try:
                        result=self._execute_candidate(candidate,state)
                    except InterruptedError as exc:
                        state["arms"][candidate.arm_id].update(status="INTERRUPTED",error=str(exc))
                        state["status"]="STOP_REQUESTED"; self._save(state); return state
                    except Exception as exc:
                        state["arms"][candidate.arm_id].update(status="FAILED",error=f"{type(exc).__name__}: {exc}",traceback=traceback.format_exc())
                        elapsed=time.time()-started; bucket["spent_sec"]+=elapsed
                        state["arms"][candidate.arm_id]["elapsed_sec"]=elapsed
                        self._save(state)
                        print(f"CONTINUATION_ARM_FAILED {candidate.arm_id}: {type(exc).__name__}: {exc}",flush=True)
                        # Release references held by failed trainer/referee
                        # frames before attempting an independent candidate.
                        import gc
                        gc.collect()
                        import torch
                        if torch.cuda.is_initialized(): torch.cuda.empty_cache()
                        continue
                    elapsed=time.time()-started; bucket["spent_sec"]+=elapsed
                    state["arms"][candidate.arm_id].update(status="DONE",result=result,completed_unix=time.time(),elapsed_sec=elapsed)
                    self._save(state); done+=1
                    if candidate.gate=="extension":
                        self._record_extension(candidate,result,state)
                        self._save(state)
                    try:
                        self._cleanup_arm(candidate,result,state)
                    except Exception as exc:
                        state["arms"][candidate.arm_id]["artifact_cleanup_error"]=f"{type(exc).__name__}: {exc}"
                        self._save(state)
                    if max_arms is not None and done>=max_arms:
                        state["status"]="PAUSED_ARM_LIMIT"; self._save(state); return state
                if stage.startswith(("p-","e-")) and stage not in {"p-average","e-average","p-extend","e-extend","p-time"}:
                    self._select(state,stage,"P" if stage.startswith("p-") else "E")
                if self._completed_stage(stage,state) and stage not in state["stage_complete"]:
                    state["stage_complete"].append(stage)
                self._save(state)
            terminal={"DONE","REUSED","SKIPPED_DIAGNOSTIC","SKIPPED_NO_WINNER","UNIMPLEMENTED_OPTIONAL","BLOCKED_ASSET"}
            if not self.run_all_conditional:
                terminal.add("UNASSESSED_CONDITION")
            unresolved=[key for key,v in state["arms"].items() if v["status"] not in terminal]
            state["status"]="COMPLETE_WITH_GAPS" if unresolved else "DONE"
            state["unresolved_arms"]=unresolved; self._save(state)
            return state
        finally:
            self._write_report(state)
            for sig,handler in old_handlers.items(): signal.signal(sig,handler)
            self._release_lock()

    def _write_report(self,state):
        atomic_json(self.output_dir/"REPORT.json",state)
        lines=["# R4.1 continuation account", "",f"State: {state['status']}",
            f"Isolated run deadline: {datetime.fromtimestamp(self.deadline_unix,timezone.utc).isoformat()}",
            "Exploratory test750 selection; failed/unassessed/unfinished rows remain visible.","",
            "| Arm | Stage | Status | Seconds | Reason |","|---|---|---|---:|---|"]
        for arm,entry in state["arms"].items():
            lines.append(f"| {arm} | {entry.get('stage')} | {entry['status']} | {entry.get('elapsed_sec',0):.1f} | {entry.get('reason',entry.get('error',''))} |")
        (self.output_dir/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-run",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--root",type=Path,default=REPO)
    parser.add_argument("--deadline-unix",type=float)
    parser.add_argument("--wall-hours",type=float,default=36.)
    parser.add_argument("--run-all-conditional",action="store_true",help="Explore every implemented conditional candidate; never bypass correctness/asset gates")
    parser.add_argument("--readiness-receipt",type=Path)
    parser.add_argument("--keep-generated-artifacts",action="store_true")
    parser.add_argument("--disk-reserve-gib",type=float,default=4.)
    parser.add_argument("--retry-failed",action="store_true",help="Retry prior FAILED arms once in this isolated run")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--max-arms",type=int)
    args=parser.parse_args()
    runner=ContinuationRunner(parent_run=args.parent_run,output_dir=args.output_dir,repo_root=args.root,deadline_unix=args.deadline_unix,wall_hours=args.wall_hours,
        run_all_conditional=args.run_all_conditional,readiness_receipt=args.readiness_receipt,
        cleanup_artifacts=not args.keep_generated_artifacts,disk_reserve_gib=args.disk_reserve_gib,
        retry_failed=args.retry_failed)
    result=runner.run(dry_run=args.dry_run,max_arms=args.max_arms)
    if args.dry_run: print(json.dumps(result,indent=2,default=str))
    else: print(json.dumps({"status":result["status"],"counts":dict(Counter(v["status"] for v in result["arms"].values()))}))

if __name__=="__main__": main()
