"""Focused contracts for continuation persistence, gates and metric direction."""
import json
import time
from pathlib import Path
import pytest
from exp.r4_recipe_tuning.continuation.matrix import MATRIX, candidate_index
from exp.r4_recipe_tuning.continuation.train import ContinuationRunner
from exp.r4_recipe_tuning.continuation.selection import compare_points, interpolate
from exp.r4_monitoring.evidence import canonical_tasks

def _rows(content,style=.5,top=.5,lpips=.4):
    return [{"task_id":task,"src_stem":task.rsplit('_',1)[0],"is_cross":cross,
             "dino_c":content,"dino_s":style,"target_top1":top,"lpips":lpips}
            for task,cross in canonical_tasks().items()]

def _root(tmp_path):
    root=tmp_path/'repo'; config=root/'docs/system/optimization/training/r4_config.json'
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps({"wall_hours": 16, "seed": 20261129}), encoding="utf-8")
    parent=tmp_path/'parent'; parent.mkdir()
    (parent/'queue_state.json').write_text(json.dumps({"deadline_unix":time.time()+16*3600,"worker_pid":0,"arms":{},"status":"PARTIAL_BLOCKED"}))
    return root,parent,tmp_path/'output'

def test_metric_direction_and_no_extrapolation():
    base={"a":_rows(.6),"b":_rows(.8)}
    better={"a":_rows(.6,.52,.53,.38),"b":_rows(.8,.52,.53,.38)}
    result=compare_points(base,better,'P',n_boot=40)
    assert result['supported'] and result['score']>0
    worse={"a":_rows(.6,.52,.53,.42),"b":_rows(.8,.52,.53,.42)}
    result=compare_points(base,worse,'P',n_boot=40)
    assert not result['supported']
    assert result['targets']['0.72']['guard_regressed']
    assert interpolate(base,.9)==(None,None)

def test_deadline_and_separate_output(tmp_path):
    root,parent,out=_root(tmp_path)
    runner=ContinuationRunner(parent_run=parent,output_dir=out,repo_root=root,wall_hours=16)
    out.mkdir()
    state=runner.load_state(); runner._save(state)
    altered=json.loads((out/'continuation_state.json').read_text())
    altered['deadline_unix'] += 1
    (out/'continuation_state.json').write_text(json.dumps(altered))
    with pytest.raises(ValueError,match='deadline'):
        runner.load_state()
    with pytest.raises(ValueError,match='separate'):
        ContinuationRunner(parent_run=parent,output_dir=parent/'new',repo_root=root,wall_hours=16)
    assert out.is_dir()
    assert runner.run(dry_run=True)['matrix_candidates']==len(MATRIX)

def test_new_optimization_recipe_is_matched_and_ema_init(tmp_path):
    root,parent,out=_root(tmp_path)
    runner=ContinuationRunner(parent_run=parent,output_dir=out,repo_root=root)
    state=runner.load_state()
    state['selected_recipes']['P'].update(y_full=True,swd_policy='stratified6',jacobian_power=.5)
    index=candidate_index()
    burn0=runner._selected_execution_recipe(index['R4-P-Burn0'],state)
    burn25=runner._selected_execution_recipe(index['R4-P-Burn25'],state)
    assert burn0|{'burn_steps':25}==burn25
    assert burn0['swd_jacobian_power']==.5 and burn0['y16_full_batch']
    assert runner._execution_updates(index['R4-P-Burn0'],state)==runner._execution_updates(index['R4-P-Burn25'],state)==600
    assert index['R5-E-O2'].recipe['lr']==6e-5

def test_interrupted_arm_is_not_skipped(tmp_path,monkeypatch):
    root,parent,out=_root(tmp_path)
    runner=ContinuationRunner(parent_run=parent,output_dir=out,repo_root=root)
    monkeypatch.setattr(runner,'_preflight',lambda:None)
    monkeypatch.setattr(runner,'_reuse',lambda *args:False)
    # First stage reruns an interrupted arm and then persists the arm limit.
    monkeypatch.setattr(runner,'execute',lambda candidate,state:{'arm':candidate.arm_id})
    out.mkdir(); state=runner.load_state()
    state['arms']['R2-P-F0']={'status':'INTERRUPTED','stage':'p-objectives'}
    runner._save(state)
    result=runner.run(max_arms=1)
    assert result['arms']['R2-P-F0']['status']=='DONE'
    assert result['status']=='PAUSED_ARM_LIMIT'
    calls=[]
    monkeypatch.setattr(runner,'execute',lambda c,s:calls.append(c.arm_id) or {'arm':c.arm_id})
    result=runner.run(max_arms=1)
    assert calls==['R2-P-F1']
    assert result['arms']['R2-P-F0']['status']=='DONE'

def test_missing_diagnostic_is_not_scientific_exclusion(tmp_path):
    root,parent,out=_root(tmp_path)
    runner=ContinuationRunner(parent_run=parent,output_dir=out,repo_root=root)
    state=runner.load_state(); index=candidate_index()
    assert runner._gate(index['R3-E-F1'],state)[0]=='UNASSESSED_CONDITION'
    assert runner._gate(index['R3-E-F6b-S'],state)[0]=='BLOCKED_DIAGNOSTIC'
    assert runner._gate(index['R4-P-O1'],state)==(None,None)

def test_wall_hours_are_isolated_and_stage_budgets_do_not_cap(tmp_path):
    root,parent,out=_root(tmp_path)
    runner=ContinuationRunner(parent_run=parent,output_dir=out,repo_root=root,wall_hours=36)
    assert 35.99 < (runner.deadline_unix-time.time())/3600 <= 36
    assert all(value is None for value in runner.stage_budgets.values())
    assert runner.load_state()['wall_hours']==36

def test_run_all_conditional_does_not_forge_diagnostics(tmp_path):
    root,parent,out=_root(tmp_path)
    runner=ContinuationRunner(parent_run=parent,output_dir=out,repo_root=root,run_all_conditional=True)
    candidate=candidate_index()['R4-P-O3']
    assert runner._gate(candidate,{})==(None,None)
    # Endpoint parity remains a correctness gate even in all-conditional mode.
    assert runner._gate(candidate_index()['R3-E-F6b-S'],{})[0]=='BLOCKED_DIAGNOSTIC'
    assert runner._gate(candidate_index()['R2-P-F6'],{})[0]=='UNIMPLEMENTED_OPTIONAL'

def test_blocked_diagnostic_can_be_retried_without_mutating_frozen_snapshot(tmp_path):
    root,parent,out=_root(tmp_path)
    runner=ContinuationRunner(parent_run=parent,output_dir=out,repo_root=root)
    state=runner.load_state(); candidate=candidate_index()['R4-P-O3']
    state['arms'][candidate.arm_id]={'status':'UNASSESSED_CONDITION','stage':candidate.stage}
    runner._diagnostic_snapshot={"p_under_moves":{"passed":True}}
    runner._diagnostics_frozen=True
    assert runner._gate(candidate,state)==(None,None)

def test_readiness_receipt_is_bound_to_matrix(tmp_path):
    root,parent,out=_root(tmp_path)
    runner=ContinuationRunner(parent_run=parent,output_dir=out,repo_root=root)
    receipt=root/'receipt.json'
    receipt.write_text(json.dumps({'passed':True,'matrix_sha256':'bad','candidate_ids':[]}))
    runner.readiness_receipt=receipt
    with pytest.raises(ValueError,match='matrix hash'):
        runner._validate_readiness()

def test_readiness_receipt_requires_exact_full_matrix(tmp_path):
    root,parent,out=_root(tmp_path)
    runner=ContinuationRunner(parent_run=parent,output_dir=out,repo_root=root)
    receipt=root/'receipt.json'; receipt.write_text(json.dumps({
        'passed':True,'matrix_sha256':runner._initial_state()['matrix_sha256'],
        'candidate_ids':[candidate.arm_id for candidate in MATRIX[:-1]]}))
    runner.readiness_receipt=receipt
    with pytest.raises(ValueError,match='exactly match'):
        runner._validate_readiness()

def test_unassessed_condition_is_terminal_unless_all_conditional_requested(tmp_path):
    root,parent,out=_root(tmp_path)
    ordinary=ContinuationRunner(parent_run=parent,output_dir=out,repo_root=root)
    state=ordinary.load_state()
    ordinary._freeze_diagnostics(state)
    c=candidate_index()['R4-P-O3']
    assert ordinary._gate(c,state)[0]=='UNASSESSED_CONDITION'
    all_rows=ContinuationRunner(parent_run=parent,output_dir=tmp_path/'all',repo_root=root,run_all_conditional=True)
    assert all_rows._gate(c,all_rows.load_state())==(None,None)
    assert all_rows._gate(candidate_index()['R2-P-F6'],all_rows.load_state())[0]=='UNIMPLEMENTED_OPTIONAL'

def test_joint_uses_post_average_research_winner(tmp_path,monkeypatch):
    root,parent,out=_root(tmp_path)
    runner=ContinuationRunner(parent_run=parent,output_dir=out,repo_root=root)
    def evaluate(core,result,*args,**kwargs):
        output={}
        for weight in ('ema','online','tail_swa'):
            item={'checkpoint':str(runner.repo_root/f'{weight}.pt'),'checkpoint_sha256':'unused',
                  'quality_rows':runner._baseline(core)['quality_rows'],'levels':[],
                  'quality_evidence_paths':[]}
            output[weight]=item
        return output
    runner._baseline=lambda core:{'checkpoint':str(runner.repo_root/f'{core}.pt'),'quality_rows':_rows(.7)}
    monkeypatch.setattr(runner,'evaluate_weights',evaluate)
    state={'arms':{'R4-P-O1':{'status':'DONE','stage':'p-lr','result':{'quality_rows':_rows(.7),'final_resume':'resume.pt','checkpoint':'ema.pt'}}},
           'winners':{},'selected_recipes':{'P':{}},'research_winners':{}}
    candidate=candidate_index()['R4-P-Weights']
    def comparison(result,core):return {'supported':False,'score':1.0}
    monkeypatch.setattr(runner,'_comparison',comparison)
    runner._run_average(candidate,state)
    assert state['research_winners']['P']['weight_type']=='tail_swa'
    selected=state['research_winners']['P']
    assert selected['checkpoint'].endswith('tail_swa.pt')

def test_raw_and_periodic_cleanup_keeps_evidence_and_all_final_weights(tmp_path):
    from exp.r4_recipe_tuning.continuation.artifact_management import cleanup_completed_arm
    root=tmp_path/'run';arm=root/'candidate';raw=arm/'evaluation/ema/raw/level'
    raw.mkdir(parents=True);(raw/'batch_00000.pt').write_bytes(b'raw')
    (raw/'meta.json').write_text('{}')
    weight_dir=arm/'pcore';weight_dir.mkdir()
    for name in ('a_resume_step000200.pt','a_final_resume.pt','a_online.pt','a_tailswa.pt'):
        (weight_dir/name).write_bytes(name.encode())
    ev=arm/'evaluation/ema/level/eval.json';ev.parent.mkdir(parents=True);ev.write_text(json.dumps({'n_total':750,'n_cross':600,'n_same':150}))
    result={'quality_evidence_paths':[str(ev)]}
    report=cleanup_completed_arm(root,arm,result)
    assert report['deleted_bytes']>0
    assert not raw.exists()
    assert not (weight_dir/'a_resume_step000200.pt').exists()
    assert all((weight_dir/name).exists() for name in ('a_final_resume.pt','a_online.pt','a_tailswa.pt'))

def test_cleanup_rejects_incomplete_evidence_and_escape(tmp_path):
    from exp.r4_recipe_tuning.continuation.artifact_management import cleanup_completed_arm
    root=tmp_path/'run';arm=root/'candidate';arm.mkdir(parents=True)
    raw=arm/'raw';raw.mkdir();(raw/'batch_00000.pt').write_bytes(b'keep')
    bad=root/'bad.json';bad.write_text(json.dumps({'n_total':600,'n_cross':600,'n_same':0}))
    with pytest.raises(ValueError,match='full formal evidence'):
        cleanup_completed_arm(root,arm,{'quality_evidence_paths':[str(bad)]})
    assert (raw/'batch_00000.pt').exists()
    outside=tmp_path/'outside';outside.mkdir()
    with pytest.raises(ValueError,match='below the output root'):
        cleanup_completed_arm(root,outside,{'quality_evidence_paths':[str(bad)]})
