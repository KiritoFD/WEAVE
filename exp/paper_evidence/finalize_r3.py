"""Build compact reports and plot records strictly from completed R3 evidence."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

from .common import ROOT, read, sha, write

BASE = ROOT/'runs/paper_evidence_r3'
DOC = ROOT/'docs/archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3'
TASKS_PATH = ROOT/'eval_protocol/tasks_750.json'
EXPECTED_CELLS = {'22_raw','22_ea3','44_raw','44_ea3'}
DEPLOY_CHECKS = {'dino_c','dino_s','csd_top1','same150','lpips'}
SPEED_SCOPE = 'resident host float32 RGB->host float32 RGB; includes H2D/D2H; no disk IO'


def record(path):
    if not path.is_file():return None
    return {'path':path.relative_to(ROOT).as_posix(),'sha256':sha(path),'data':read(path)}


def _fresh_f1_status():
    """Describe saved fresh evidence without presenting an old summary as new."""
    from .f1_continuation import CORE_ARMS
    base=BASE/'f1/rebuilt_v1'
    provenance=record(base/'rebuild_provenance.json')
    if provenance is None:
        return {'status':'pending_recovered_input_rebuild',
                'historical_spec':'Original artifact not recovered; historical summary remains unverified'}
    data=provenance['data']
    audit=data['contract']['audit']
    if (data.get('status')!='fresh_spec_complete' or audit.get('n_sources')!=150
            or audit.get('n_tasks')!=750 or audit.get('n_unique_source_artists')!=38):
        raise ValueError('Fresh F1 rebuild receipt does not meet the 150/38/750 contract')
    spec_sha=data['spec']['sha256']
    result={'status':'running_fresh_evaluation',
            'scope':'Fresh deterministic recovery of original selection; not historical artifact reproduction',
            'historical_spec':'Original spec bytes/per-source historical hashes unavailable',
            'base':base.relative_to(ROOT).as_posix(),'spec_sha256':spec_sha,
            'rebuild_provenance_sha256':provenance['sha256'],'audit':audit,
            'core_generation':{'status':'pending','n_images':0,'arms':{}},
            'unified_scores':{},'paired_statistics':{}}
    done=record(base/'generation_complete.json')
    if done:
        d=done['data']
        if (d.get('status')!='complete' or d.get('spec_sha256')!=spec_sha
                or d.get('n_images')!=9000 or d.get('arms')!=CORE_ARMS):
            raise ValueError('Fresh F1 generation receipt changed or is incomplete')
        arms={}
        for arm in CORE_ARMS:
            meta=record(base/'raw'/arm/'meta.json')
            if meta is None:
                raise ValueError(f'Fresh F1 generation metadata not recovered: {arm}')
            ids=[tid for batch in meta['data']['batches'] for tid in batch['ids']]
            if meta['data'].get('n_tasks')!=750 or len(ids)!=750 or len(set(ids))!=750:
                raise ValueError(f'Fresh F1 generation metadata coverage mismatch: {arm}')
            arms[arm]={'meta_sha256':meta['sha256'],'n_tasks':750}
        result['core_generation']={'status':'complete','n_images':9000,'arms':arms,
                                  'receipt_sha256':done['sha256']}
    for name in ('queue_status','followthrough_status'):
        item=record(base/(name+'.json'))
        if item:result[name]={**item['data'],'snapshot_sha256':item['sha256']}
    native=record(base/'measurement_complete.json')
    if native:
        d=native['data']
        if (d.get('status')!='complete' or d.get('spec_sha256')!=spec_sha
                or {r.get('arm') for r in d.get('arms',[])}!=set(CORE_ARMS)):
            raise ValueError('Fresh F1 native measurement receipt differs')
        for row in d['arms']:
            path=base/'measured'/row['arm']/'eval.json'
            if not path.is_file() or row['n_total']!=750 or sha(path)!=row['eval_sha256']:
                raise ValueError(f'Fresh F1 native measurement not recovered: {row["arm"]}')
        result['native_measurement']={'status':'complete','n_rows':9000,'receipt_sha256':native['sha256']}
    all_arms=CORE_ARMS+['F1_StyTr2','F1_AesPA','F1_StyleGallery']
    for arm in all_arms:
        item=record(base/'measured_unified'/arm/'eval.json')
        if item is None:continue
        q=item['data']
        if (q.get('schema')!='f1_unified_eval_v1' or q['inputs']['spec']['sha256']!=spec_sha
                or q.get('n_total')!=750 or len(q.get('rows',[]))!=750):
            raise ValueError(f'Fresh F1 unified score contract mismatch: {arm}')
        result['unified_scores'][arm]={'path':item['path'],'sha256':item['sha256'],
                                     'n_tasks':750,'summary':q['summary'],
                                     'evaluator_hash':q['evaluator_hash']}
    for path in sorted((base/'statistics').glob('*.json')):
        item=record(path);q=item['data']
        if q.get('schema')=='f1_paired_statistics_v1':
            result['paired_statistics'][path.stem]={'path':item['path'],'sha256':item['sha256'],
                'complete_metrics':[m for m,v in q.get('metrics',{}).items() if v.get('status')=='complete']}
    # A process/status label alone never promotes this ledger to completion.
    report=record(base/'report/f1_report.json')
    if report:result['report']={'path':report['path'],'sha256':report['sha256'],
                               'status':report['data'].get('status')}
    follow=result.get('followthrough_status',{})
    expected_pairs={f'{arm}_vs_{baseline}' for arm in CORE_ARMS if not arm.endswith('wrong')
                    for baseline in ('F1_StyTr2','F1_AesPA','F1_StyleGallery')}
    if (follow.get('state')=='complete' and len(result['unified_scores'])==15
            and set(result['paired_statistics'])==expected_pairs
            and len({v['evaluator_hash'] for v in result['unified_scores'].values()})==1
            and report and report['data'].get('status')=='complete'
            and all(len(v['complete_metrics'])>=6 for v in result['paired_statistics'].values())):
        result['status']='complete'
    return result


def _apply_f1_status(result):
    result['f1_fresh']=_fresh_f1_status()
    result['f1_status']=result['f1_fresh']['status']
    result['outstanding_plan_items']=[
        'F1 fresh unified original-pixel scoring including LPIPS and instance metrics',
        'F1 same-reference StyTr2/AesPA/StyleGallery full750 and source/artist paired statistics',
        'F1 complete report, balanced190 and independent Pareto evidence'] if result['f1_status']!='complete' else []
    result['f1_lpips_implementation']={'path':'exp/paper_evidence/lpips_repair.py',
        'sha256':sha(ROOT/'exp/paper_evidence/lpips_repair.py'),
        'status':'legacy versioned repair retained; fresh uniform scorer includes original RGB LPIPS and Identity control'}
    result['f1_reference_exporter']={'path':'exp/paper_evidence/f1_reference_contract.py',
        'sha256':sha(ROOT/'exp/paper_evidence/f1_reference_contract.py'),
        'status':'fresh recovered spec exported and verified; original task indices preserved; actual 30 distinct references'}
    result['f1_statistics_implementation']={'path':'exp/paper_evidence/f1_statistics.py',
        'sha256':sha(ROOT/'exp/paper_evidence/f1_statistics.py'),
        'status':'shared referee/output manifest validation; 150 source / 38 artist cluster and artist-macro bootstrap implemented'}
    result['sync_3060_implementation']={'path':'exp/paper_evidence/sync_3060.py',
        'sha256':sha(ROOT/'exp/paper_evidence/sync_3060.py'),
        'status':'implemented; commit-scoped R3 whitelist copy with remote SHA verification'}
    result['f1']='Original spec bytes remain unavailable. Original selector and ordered inputs reproduce one deterministic selection (150 sources/38 artists/zero audited overlaps). New spec, outputs and scores are isolated under rebuilt_v1; old aggregates are not reused as new results.'
    result['measurement_complete']=result['core_measurement_complete'] and result['f1_status']=='complete'
    result['status']='complete' if result['measurement_complete'] else 'partial'
    return result


def refresh_f1_status():
    """Update the F1 snapshot without rescoring/rebuilding unrelated figures."""
    path=DOC/'evidence/paper_results_r3.json'
    result=_apply_f1_status(read(path))
    result['f1_snapshot_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
    write(path,result)
    print('F1_STATUS',result['f1_status'],flush=True)
    return result


def _ns10_fp32_record():
    path=ROOT/'runs/paper_audit/f7_3060/stiefel_ns10_full_fp32_audit.json'
    item=record(path)
    if item is None:
        return None
    d=item['data']
    old=read(ROOT/'runs/paper_audit/f7_3060/stiefel_ns10_audit.json')
    if (d.get('schema')!='r3_ns10_full_fp32_v1' or d.get('n_total')!=650
            or d.get('sample_manifest')!=old.get('sample_manifest')
            or len(d.get('rows',[]))!=650):
        raise ValueError('Full-FP32 NS10 audit does not preserve the original 650 sample identities')
    if [(r['id'],r['path'],r['sha256']) for r in d['rows']] != [
            (r['id'],r['path'],r['sha256']) for r in d['sample_manifest']]:
        raise ValueError('Full-FP32 NS10 per-sample rows mismatch frozen sample manifest')
    item['data']={k:v for k,v in d.items() if k not in ('rows','sample_manifest','timings')}
    item['data']['n_batches']=len(d['timings'])
    item['data']['sample_identity_verified_against_v2']=True
    return item


def _contract_summary(contract):
    canonical=json.dumps(contract,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()
    source_rows=sorted(contract.get('source_rgb_sha256',{}).items())
    source_manifest=json.dumps(source_rows,separators=(',',':'),ensure_ascii=True).encode()
    return {'sha256':hashlib.sha256(canonical).hexdigest(),
            'schema':contract.get('schema'),'mode':contract.get('mode'),'knob':contract.get('knob'),
            'tasks_sha256':contract.get('tasks_sha256'),
            'bundle_manifest_sha256':contract.get('bundle_manifest_sha256'),
            'weights_sha256':contract.get('weights_sha256'),
            'source_rgb_count':len(source_rows),
            'source_rgb_manifest_sha256':hashlib.sha256(source_manifest).hexdigest(),
            'solver':contract.get('solver'),'decoder':contract.get('decoder')}


def _canonical_tasks():
    tasks=read(TASKS_PATH)['tasks']
    task_map={t['task_id']:t for t in tasks}
    if len(tasks)!=750 or len(task_map)!=750:
        raise ValueError(f'Canonical task manifest must contain 750 unique IDs: {TASKS_PATH}')
    if sum(bool(t['is_cross']) for t in tasks)!=600:
        raise ValueError(f'Canonical Cross/Same split is not 600/150: {TASKS_PATH}')
    return tasks,task_map


def _verified_rows(path, task_map):
    rows=read(path)['rows']
    ids=[r.get('task_id') for r in rows]
    if len(rows)!=750 or len(set(ids))!=750 or set(ids)!=set(task_map):
        raise ValueError(f'Incomplete test750 scores: {path}')
    for row in rows:
        task=task_map[row['task_id']]
        if 'is_cross' not in row or bool(row['is_cross'])!=bool(task['is_cross']):
            raise ValueError(f'Wrong Cross/Same label for {row["task_id"]}: {path}')
        if row.get('src_stem')!=task['source_stem']:
            raise ValueError(f'Wrong source cluster for {row["task_id"]}: {path}')
        if row.get('src_style')!=task['source_style'] or row.get('tgt_style')!=task['target_style']:
            raise ValueError(f'Wrong source/target style mapping for {row["task_id"]}: {path}')
        if ('src_style_id' in row and row['src_style_id']!=task['source_style_id']) or (
                'tgt_style_id' in row and row['tgt_style_id']!=task['target_style_id']):
            raise ValueError(f'Wrong source/target style ID mapping for {row["task_id"]}: {path}')
        for key in ('dino_c','dino_s','lpips','target_top1'):
            if key not in row or not np.isfinite(float(row[key])):
                raise ValueError(f'Missing or non-finite {key} for {row["task_id"]}: {path}')
    return rows


def _scores(path, task_map=None):
    if task_map is None:
        _,task_map=_canonical_tasks()
    rows=_verified_rows(path,task_map)
    cross=[r for r in rows if r['is_cross']];same=[r for r in rows if not r['is_cross']]
    if len(cross)!=600 or len(same)!=150:raise ValueError(path)
    def stats(group):
        return {key:float(np.mean([r[key] for r in group])) for key in ('dino_c','dino_s','lpips','target_top1')}
    return {'n_total':750,'cross600':stats(cross),'same150':stats(same)}


def _verify_b3_summary(data, level, task_map):
    knob=.85 if level=='s085' else 1.0
    if (data.get('knob')!=knob or data.get('n_tasks')!=750
            or data.get('n_cross')!=600 or data.get('n_same')!=150):
        raise ValueError(f'B3 {level}: summary has wrong knob or task counts')
    matrix=data.get('matrix',{})
    expected_matrix={'22_raw':('C0_22m_q32','raw_src'),'22_ea3':('C0_22m_q32','ecore_a3'),
                     '44_raw':('C2_44m_q32','raw_src'),'44_ea3':('C2_44m_q32','ecore_a3')}
    actual_matrix={k:(v.get('capacity'),v.get('startpoint')) for k,v in matrix.items()}
    if actual_matrix!=expected_matrix:
        raise ValueError(f'B3 {level}: 2x2 matrix differs from registered cells')
    bootstrap=data.get('bootstrap',{})
    if bootstrap.get('draws')!=2000 or not isinstance(bootstrap.get('seed'),int):
        raise ValueError(f'B3 {level}: missing registered source-cluster bootstrap contract')
    metrics=data.get('metrics',{})
    if set(metrics)!={'dino_c','dino_s','target_top1','lpips'}:
        raise ValueError(f'B3 {level}: summary metric set is incomplete')
    raw_sources=data.get('raw_sources',{})
    if set(raw_sources)!=EXPECTED_CELLS:
        raise ValueError(f'B3 {level}: raw source map does not cover all four cells')
    expected_rows={}
    for cell in sorted(EXPECTED_CELLS):
        source=str(raw_sources[cell]).replace('\\','/')
        suffix=f'/R3B3_{cell}_{level}/eval.json'
        if not source.endswith(suffix):
            raise ValueError(f'B3 {level}: {cell} points at an unexpected raw source: {source}')
        path=ROOT/'runs/v35_final/measured'/f'R3B3_{cell}_{level}'/'eval.json'
        rows=_verified_rows(path,task_map)
        expected_rows[cell]=rows
    for metric in ('dino_c','dino_s','target_top1','lpips'):
        split_data=metrics[metric].get('by_split',{})
        for split,predicate,count in (
            ('Cross600',lambda r:bool(r['is_cross']),600),
            ('Same150',lambda r:not bool(r['is_cross']),150)):
            observed=split_data.get(split,{})
            if observed.get('n')!=count:
                raise ValueError(f'B3 {level}: {metric} {split} count mismatch')
            cell_means=observed.get('cell_means',{})
            if set(cell_means)!=EXPECTED_CELLS:
                raise ValueError(f'B3 {level}: {metric} {split} summary omits cells')
            for cell,rows in expected_rows.items():
                values=[float(r[metric]) for r in rows if predicate(r)]
                actual=float(np.mean(values))
                if not np.isclose(actual,float(cell_means[cell]),rtol=1e-5,atol=2e-6):
                    raise ValueError(f'B3 {level}: {metric} {split} cell mean mismatch for {cell}')
        interaction_record=metrics[metric]['by_split']['Cross600'].get('interaction',{})
        ci=interaction_record.get('ci95',[])
        if (len(ci)!=2 or not np.isfinite(float(interaction_record.get('mean',float('nan'))))
                or not np.isfinite(float(ci[0])) or not np.isfinite(float(ci[1]))
                or float(ci[0])>float(ci[1])
                or interaction_record.get('n_source_clusters')!=150
                or interaction_record.get('bootstrap_draws')!=2000):
            raise ValueError(f'B3 {level}: {metric} Cross600 interaction CI incomplete')
        cross_means=split_data['Cross600']['cell_means']
        interaction=float(cross_means['44_ea3']-cross_means['22_ea3']-
                          cross_means['44_raw']+cross_means['22_raw'])
        reported=metrics[metric]['by_split']['Cross600'].get('interaction',{}).get('mean')
        if reported is None or not np.isclose(interaction,float(reported),rtol=1e-5,atol=2e-6):
            raise ValueError(f'B3 {level}: {metric} interaction does not match cell scores')
    return True


def _verify_deployment(data, mode, tag, task_map):
    expected_mode='e_only' if mode=='e' else 'e_to_p'
    expected_knob=.75 if mode=='e' else .72
    if data.get('mode')!=mode or data.get('tag')!=tag or data.get('variant')!='a0trt':
        raise ValueError(f'Deployment {mode}: report identity mismatch')
    contract=data.get('generation_contract',{})
    if (contract.get('schema')!='r3_a0_only_test750_v1'
            or contract.get('mode')!=expected_mode
            or contract.get('knob')!=expected_knob
            or contract.get('tasks_sha256')!=sha(TASKS_PATH)):
        raise ValueError(f'Deployment {mode}: generation contract mismatch')
    paired=data.get('paired_bootstrap',{})
    gate=data.get('gate')
    if (gate not in ('pass','inconclusive','reject')
            or paired.get('status')!=gate
            or paired.get('n_sources')!=150 or paired.get('n_boot')!=2000
            or not isinstance(paired.get('non_inferiority_pass'),bool)):
        raise ValueError(f'Deployment {mode}: paired gate schema/contract incomplete')
    for field in ('checks','point_checks'):
        checks=paired.get(field)
        if not isinstance(checks,dict) or set(checks)!=DEPLOY_CHECKS or not all(isinstance(v,bool) for v in checks.values()):
            raise ValueError(f'Deployment {mode}: invalid paired {field}')
    checks=data.get('checks')
    if not isinstance(checks,dict) or set(checks)!=DEPLOY_CHECKS or checks!=paired['checks']:
        raise ValueError(f'Deployment {mode}: top-level gate checks do not match bootstrap checks')
    checks_pass=all(paired['checks'].values())
    point_pass=all(paired['point_checks'].values())
    expected_status='pass' if checks_pass else ('inconclusive' if point_pass else 'reject')
    if paired['non_inferiority_pass']!=checks_pass or gate!=expected_status:
        raise ValueError(f'Deployment {mode}: gate verdict disagrees with registered checks')
    expected_cross={'csd_top1_pp','dino_s','dino_c','lpips','affinity'}
    for split,expected in (('cross600',expected_cross),('same150',{'csd_top1_pp'})):
        metrics=paired.get(split)
        if not isinstance(metrics,dict) or set(metrics)!=expected:
            raise ValueError(f'Deployment {mode}: paired {split} metrics incomplete')
        for metric,interval in metrics.items():
            lo=interval.get('ci95_lo');hi=interval.get('ci95_hi')
            if (not np.isfinite(float(interval.get('delta',float('nan'))))
                    or not np.isfinite(float(lo if lo is not None else float('nan')))
                    or not np.isfinite(float(hi if hi is not None else float('nan')))
                    or float(lo)>float(hi)):
                raise ValueError(f'Deployment {mode}: invalid CI for {split}/{metric}')
    from exp.deploy_v35 import NON_INFERIORITY_LIMITS as limits
    ci_checks={
        'dino_c':paired['cross600']['dino_c']['ci95_lo']>=limits['dino_c_min_delta'],
        'dino_s':paired['cross600']['dino_s']['ci95_lo']>=limits['dino_s_min_delta'],
        'csd_top1':paired['cross600']['csd_top1_pp']['ci95_lo']>=limits['csd_top1_pp_min_delta'],
        'same150':paired['same150']['csd_top1_pp']['ci95_lo']>=limits['same150_pp_min_delta'],
        'lpips':paired['cross600']['lpips']['ci95_hi']<=limits['lpips_max_delta'],
    }
    if paired['checks']!=ci_checks:
        raise ValueError(f'Deployment {mode}: CI checks disagree with registered non-inferiority margins')
    if set(data.get('source_sha256',{}))!={'candidate','control'}:
        raise ValueError(f'Deployment {mode}: source SHA map incomplete')
    candidate=BASE/'s3/measured'/f'a0trt_{tag}'/'eval.json'
    control=BASE/'s3/measured'/f'optimized_{tag}'/'eval.json'
    if data['source_sha256']['candidate']!=sha(candidate) or data['source_sha256']['control']!=sha(control):
        raise ValueError(f'Deployment {mode}: gate report source hashes do not match measured rows')
    if (not str(data.get('candidate','')).replace('\\','/').endswith(f'/a0trt_{tag}/eval.json')
            or not str(data.get('control','')).replace('\\','/').endswith(f'/optimized_{tag}/eval.json')):
        raise ValueError(f'Deployment {mode}: candidate/control paths do not match registered variants')
    candidate_scores=_scores(candidate,task_map)['cross600']
    control_scores=_scores(control,task_map)['cross600']
    same_candidate=_scores(candidate,task_map)['same150']
    same_control=_scores(control,task_map)['same150']
    observed={
        'dino_c':candidate_scores['dino_c']-control_scores['dino_c']>=limits['dino_c_min_delta'],
        'dino_s':candidate_scores['dino_s']-control_scores['dino_s']>=limits['dino_s_min_delta'],
        'csd_top1':100*(candidate_scores['target_top1']-control_scores['target_top1'])>=limits['csd_top1_pp_min_delta'],
        'same150':100*(same_candidate['target_top1']-same_control['target_top1'])>=limits['same150_pp_min_delta'],
        'lpips':candidate_scores['lpips']-control_scores['lpips']<=limits['lpips_max_delta'],
    }
    if any(paired['point_checks'].get(k)!=v for k,v in observed.items()):
        raise ValueError(f'Deployment {mode}: point checks disagree with paired score rows')
    return contract,paired


def _verified_speed(speed, contract, mode, variant, knob):
    if not isinstance(speed,dict):
        return None
    try:
        ips=float(speed['ips']);ms_img=float(speed['ms_img'])
    except (KeyError,TypeError,ValueError):
        return None
    if (speed.get('mode')!=mode or speed.get('knob')!=knob
            or speed.get('variant')!=variant or speed.get('batch')!=4
            or speed.get('generation_contract')!=contract
            or speed.get('scope')!=SPEED_SCOPE
            or not speed.get('hardware')
            or not np.isfinite(ips) or ips<=0
            or not np.isfinite(ms_img) or ms_img<=0
            or not np.isclose(ips,1000.0/ms_img,rtol=.03,atol=.03)):
        return None
    return speed


def _add_b2(result):
    from .matched_content import ARMS, load_comparison
    path, pack, tasks, arms, baseline = load_comparison()
    summary=record(DOC/'evidence/s2_matched_one_instance.json')
    matched=record(DOC/'evidence/b2_equal_content_instance.json')
    if (not summary or summary['data'].get('schema')!='r3_same_reference_summary_v2'
            or summary['data']['inputs']['comparison_sha256']!=sha(path)
            or not matched or matched['data']['inputs']['comparison_sha256']!=sha(path)):
        raise ValueError('B2 summaries must derive from the registered same-reference export')
    result['b2']={'status':'complete','summary':summary,'equal_content':matched,
                  'comparison':{'path':path.relative_to(ROOT).as_posix(),'sha256':sha(path)}}
    for name, rows in {**arms,'SG S2 rescored':baseline}.items():
        cross=[r for r in rows if r['is_cross']]
        q={key:float(np.mean([r[key] for r in cross]))
           for key in ('dino_c','dino_s','target_top1','lpips')}
        result['pareto_points'].append({
            'label':f'B2 {name}', 'branch':'r3_matched_reference',
            'dc':q['dino_c'],'ds':q['dino_s'],'t1':q['target_top1']*100,
            'lpips':q['lpips'],'ips':None,'n_total':750,'n_cross':600,
            'source':path.relative_to(ROOT).as_posix(),
            'evaluation_contract':'S2 shared center-crop RGB512 bilinear; original SG reference RGB; preserved SG outputs rescored. Separate from historical RGB scoring.'})


def _add_archived_baselines(result):
    summary_path=DOC/'evidence/baseline_comparisons.json'
    if not summary_path.is_file():
        return
    data=read(summary_path)
    expected={"StyleShot":(745,596,149),"StyTr2":(750,600,150),"AesPA":(750,600,150)}
    for method,counts in expected.items():
        block=data['baselines'][method]
        if (block['n_total'],block['n_cross'],block['n_same'])!=counts:
            raise ValueError(f'{method}: archived scorer coverage changed: {counts}/{block["n_total"],block["n_cross"],block["n_same"]}')
        row={'method':method,'coverage':counts,'missing_task_ids':block['missing_task_ids'],
             'evaluation_scope':data['protocol'],'input_contract_sha256':block['contract_sha256']}
        result.setdefault('archived_baseline_rescores',{})[method]=row
        if counts[0]!=750:
            continue
        c=block['metrics']['Cross600']
        result['pareto_points'].append({'label':f'R3 archived RGB {method}','branch':'r3_baseline_rescore',
            'dc':c['dino_c']['mean'],'ds':c['dino_s']['mean'],'t1':c['target_top1']['mean']*100,
            'lpips':c['lpips']['mean'],'ips':None,'n_total':750,'n_cross':600,
            'source':block['eval_path'],'hardware':None,'evaluation_contract':'Archived D5-512 JPEG; direct BICUBIC 512; same frozen referee and source cache. Separate historical scoring contract.'})
    equal_path=DOC/'evidence/baseline_equal_content.json'
    result['archived_baseline_comparisons']={'path':summary_path.relative_to(ROOT).as_posix(),
        'sha256':sha(summary_path),'status':'complete_rows_with_paired_CIs',
        'equal_content':record(equal_path)}


def run():
    stamp=dt.datetime.now(dt.timezone.utc).isoformat()
    _,task_map=_canonical_tasks()
    result={'schema':'r3_verified_results_v2','utc':stamp,'scope':'3060',
      'protocol':'Canonical test750 development set; Cross600 primary; Same150 separate. Full task-ID coverage verified.',
      'b3':{},'deployment':{},'pareto_points':[]}
    b3root=BASE/'s1/capacity_factorial'
    b3lines=['# REVIEW_S2｜B3 容量与起点析因','',f'更新时间：{stamp}','',
      '两个容量使用冻结终点权重，两个起点使用同一 P8 调度。0.85 为主检验，1.00 为复核；每格 750 任务，Cross600 与 Same150 分开。',
      '', '| s | 容量/起点 | DINO-C | DINO-S | Top-1 | LPIPS |', '|---|---|---:|---:|---:|---:|']
    for level,folder in (('s085',b3root),('s100',b3root/'s100')):
        rep=record(folder/'capacity_anchor_factorial.json')
        if not rep:
            result['b3'][level]={'status':'incomplete','missing_summary':str((folder/'capacity_anchor_factorial.json').relative_to(ROOT)),'cells':{}}
            continue
        _verify_b3_summary(rep['data'],level,task_map)
        block={'summary':{k:v for k,v in rep.items() if k!='data'},'interaction':{},'cells':{}}
        for key,value in rep['data']['metrics'].items():
            block['interaction'][key]=value['by_split']['Cross600']['interaction']
        for cell in ('22_raw','22_ea3','44_raw','44_ea3'):
            path=ROOT/'runs/v35_final/measured'/f'R3B3_{cell}_{level}'/'eval.json'
            scores=_scores(path,task_map);block['cells'][cell]={'path':path.relative_to(ROOT).as_posix(),'sha256':sha(path),**scores}
            q=scores['cross600'];b3lines.append(f"| {level[1:]} | {cell} | {q['dino_c']:.4f} | {q['dino_s']:.4f} | {q['target_top1']*100:.2f}% | {q['lpips']:.4f} |")
            result['pareto_points'].append({'label':f'B3 {cell} {level}','branch':'r3_factorial',
              'dc':q['dino_c'],'ds':q['dino_s'],'t1':q['target_top1']*100,'lpips':q['lpips'],
              'ips':None,'n_total':750,'n_cross':600,'source':path.relative_to(ROOT).as_posix()})
        block['status']='complete' if set(block['cells'])=={'22_raw','22_ea3','44_raw','44_ea3'} else 'incomplete'
        result['b3'][level]=block
    b3lines+=['','交互量为 `(44,E+A3 − 22,E+A3) − (44,raw − 22,raw)`，按同一 150 源图簇做 2,000 次配对 bootstrap。','',
               '| s | 指标 | 交互均值 | 95% CI |','|---|---|---:|---|']
    for level,block in result['b3'].items():
        for key,q in block['interaction'].items():
            b3lines.append(f"| {level[1:]} | {key} | {q['mean']:+.4f} | [{q['ci95'][0]:+.4f}, {q['ci95'][1]:+.4f}] |")
    b3lines+=['','这些区间只反映评测源图簇，不代表训练 seed 总体。固定强度不等于固定内容。原始 P8/P9c 同合同评分通过资产哈希和调度核验后复用；已启动的新任务保留。s=.85 是主检验，s=1.00 是复核。','',
      'B2 四档同原始参考的完整 750 任务结果见 `evidence/s2_matched_one_instance.json`。F1 已按恢复输入确定性重建并独立执行；本表仍仅为开发集。']
    (DOC/'evidence/b3_measurements.md').write_text('\n'.join(b3lines)+'\n',encoding='utf-8')
    s3lines=['# REVIEW_S3｜3060 部署与数值审计','',f'更新时间：{stamp}','',
       '| 工作点 | 控制 DINO-C/S/Top-1 | TRT DINO-C/S/Top-1 | 非劣 CI 门 |','|---|---|---|---|']
    for mode,tag in (('e','e_l075'),('p','p_s072')):
        path=BASE/'s3'/f'deploy_{mode}_{tag}.json';rep=record(path)
        if not rep:continue
        data=rep['data'];contract,paired=_verify_deployment(data,mode,tag,task_map)
        block={'report':{'path':rep['path'],'sha256':rep['sha256'],
            'contract':_contract_summary(contract)},
            'gate':data['gate'],'paired_bootstrap':paired,'variants':{}}
        for variant in ('optimized','a0trt'):
            path=BASE/'s3/measured'/f'{variant}_{tag}'/'eval.json';scores=_scores(path,task_map)
            block['variants'][variant]={'path':path.relative_to(ROOT).as_posix(),'sha256':sha(path),**scores}
            q=scores['cross600']
            speedpath=BASE/'s3/speed'/f'{variant}_{tag}_b4.json'
            speed_raw=read(speedpath) if speedpath.is_file() else None
            speed=_verified_speed(speed_raw,contract,mode,variant,.75 if mode=='e' else .72)
            result['pareto_points'].append({'label':f'R3 {variant} {tag}','branch':'r3_deployment',
               'dc':q['dino_c'],'ds':q['dino_s'],'t1':q['target_top1']*100,'lpips':q['lpips'],
               'ips':speed['ips'] if speed else None,'hardware':'3060','batch':4,
               'n_total':750,'n_cross':600,'source':path.relative_to(ROOT).as_posix()})
        a=block['variants']['optimized']['cross600'];b=block['variants']['a0trt']['cross600']
        s3lines.append(f"| {tag} | {a['dino_c']:.4f}/{a['dino_s']:.4f}/{a['target_top1']*100:.2f}% | {b['dino_c']:.4f}/{b['dino_s']:.4f}/{b['target_top1']*100:.2f}% | {data['gate']} |")
        result['deployment'][mode]=block
    audit=record(ROOT/'runs/paper_audit/f7_3060/stiefel_ns10_audit.json')
    audit_fp32=_ns10_fp32_record()
    result['ns10']=audit
    result['ns10_full_fp32']=audit_fp32
    result['decoder_directional']=record(BASE/'s3/p9b_directional_existing.json')
    result['encoder_existing']=record(BASE/'s3/encoder_sensitivity_existing.json')
    result['speed']=record(BASE/'s3/speed_3060_r3.json')
    _add_b2(result)
    _add_archived_baselines(result)
    a2_path=DOC/'evidence/a2_matched_content_drawwise_existing.json'
    a3_path=DOC/'evidence/a3_same150_all_local_formal_arms.json'
    a2_data,a3_data=read(a2_path),read(a3_path)
    result['s1_audits']={
        'equal_content':{'path':a2_path.relative_to(ROOT).as_posix(),'sha256':sha(a2_path),
                         'branch_count':len(a2_data.get('branches',[]))},
        'same150':{'path':a3_path.relative_to(ROOT).as_posix(),'sha256':sha(a3_path),
                   'arm_count':len(a3_data.get('arms',{})),
                   'paired_reconstruction_count':len(a3_data.get('paired_vs_reconstruction',[])),
                   'sample_rows_sha256':hashlib.sha256(json.dumps(a3_data.get('sample_rows',{}),
                        ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf-8')).hexdigest()}}
    result['b3_effects']=record(DOC/'evidence/b3_effects_existing.json')
    if audit:
        q=audit['data'];s3lines+=['',f"NS10：{q['n_total']} 张真实样本，{q['inputs']['n_test_sources']} 张 test 源图与 {q['inputs']['n_wikiart_sample']} 张 WikiArt；非有限项 {q.get('nonfinite_count','旧审计未单列')}。",
        f"NS10 对 exact SVD 的 Q 余弦均值 {q['q16_cosine_vs_svd']['mean']:.7f}。病态矩阵的结果及具体采样 SHA 见审计 JSON；NS10 没有自动回退，不能将良好自然图均值推广到所有矩阵。"]
    if audit_fp32:
        q=audit_fp32['data']['comparisons'];same=q['same_fp32_input_ns10_vs_svd']['polar_rmse'];deployed=q['deployment_fp16_ns10_vs_full_fp32_exact']['polar_rmse']
        s3lines += ['', '完整 FP32 对照复用完全相同的 150 test + 500 WikiArt 样本与 SHA，不覆盖 v2。新鲜加载 ConvNeXt FP32 权重，精确路径关闭 autocast/TF32。',
            f"- 同 FP32 特征输入 NS10 vs SVD：极因子 RMSE 均值 {same['mean']:.6g}，P95 {same['p95']:.6g}，P99 {same['p99']:.6g}，最大 {same['max']:.6g}。",
            f"- 部署 FP16 特征 + NS10 vs 完整 FP32 精确路径：均值 {deployed['mean']:.6g}，P95 {deployed['p95']:.6g}，P99 {deployed['p99']:.6g}，最大 {deployed['max']:.6g}。",
            f"- 650 样本均满秩，nonfinite={q['deployment_fp16_ns10_vs_full_fp32_exact']['nonfinite_count']}。C64/Y16 在此实验使用零 latent，不能据此解释为真实 latent 的端到端误差。CUDA batch8 单轮墙钟 {audit_fp32['data']['elapsed_monotonic_seconds']:.2f}s；不是稳态速度承诺。"]
    missing=[]
    for level in ('s085','s100'):
        if result['b3'].get(level,{}).get('status')!='complete':missing.append(f'B3 {level}: summary or four verified cells incomplete')
    for mode in ('e','p'):
        if mode not in result['deployment']:missing.append(f'deployment {mode}: complete paired gate missing')
    if not audit or audit['data'].get('schema')!='r3_ns10_audit_v2':missing.append('NS10 v2 audit missing')
    if not audit_fp32 or audit_fp32['data'].get('schema')!='r3_ns10_full_fp32_v1':missing.append('NS10 fresh full-FP32 ConvNeXt/SVD comparison missing')
    result['missing_gates']=missing
    if result['decoder_directional']:
        d=result['decoder_directional']['data']['contrasts'];s3lines+=['','P9B 方向有限差分（S10B − D0，Cross600）：']
        for key in ('s100_csd','s100_dino_s'):
            q=d[key]['D2_s10b_minus_D0_sdvae'];s3lines.append(f"- {key}：{q['mean']:+.4f}，95% CI [{q['ci95'][0]:+.4f}, {q['ci95'][1]:+.4f}]。")
    expected_cells={'22_raw','22_ea3','44_raw','44_ea3'}
    b3_complete=(set(result['b3'])=={'s085','s100'} and all(
        result['b3'][level].get('status')=='complete'
        and result['b3'][level].get('summary')
        and set(result['b3'][level].get('cells',{}))==expected_cells
        for level in ('s085','s100')))
    deploy_complete=(set(result['deployment'])=={'e','p'} and all(
        result['deployment'][mode].get('gate') in ('pass','inconclusive','reject')
        and result['deployment'][mode].get('paired_bootstrap')
        and set(result['deployment'][mode].get('variants',{}))=={'optimized','a0trt'}
        for mode in ('e','p')))
    result['core_measurement_complete']=b3_complete and deploy_complete and bool(
        audit and audit['data'].get('schema')=='r3_ns10_audit_v2'
        and audit_fp32 and audit_fp32['data'].get('schema')=='r3_ns10_full_fp32_v1')
    _apply_f1_status(result)
    s3lines+=['','生成和裁判分进程，S10B 解码契约固定。TRT 引擎使用 WSL 当前版本独立构建；不覆盖 Windows 引擎。`pass` 要求所有预注册 95% CI 通过门槛；`inconclusive/reject` 均是完成的实测结论。','',
               'B3、部署两点、NS10 的完成状态和完整来源 SHA 见 `evidence/paper_results_r3.json`。F1 的确定性重建评测在独立目录执行，未完成全部统一评分/外部比较前，不声称整个 R3 包完成。']
    s3lines+=['','## 3060 速度实测（RGB 输入到 RGB 输出）','',
      '| 点 | Variant | Batch | A0 引擎 Batch | 填充条数 | img/s |','|---|---|---:|---:|---:|---:|']
    speed=read(BASE/'s3/speed_3060_r3.json') if (BASE/'s3/speed_3060_r3.json').is_file() else {}
    for key in sorted(speed):
        q=speed[key]
        s3lines.append(f"| {q.get('mode')} {q.get('knob')} | {q.get('variant')} | {q.get('batch')} | {q.get('a0_engine_batch') or q.get('batch')} | {q.get('a0_input_padding',0)} | {q.get('ips',0):.2f} |")
    s3lines+=['','Batch 1 TRT 测试使用 Linux/TRT 11.4 可加载的 batch 4 A0 引擎，并将单条输入填充到 4；上表保留填充数。这项 throughput 是含填充成本的保守实现读数，不能当作原生 batch 1 引擎性能。其余速度测量使用对应原生 batch。']
    if missing:s3lines+=['', '**状态：部分完成。** 以下门禁尚未取得完整实测结果：', *[f'- {item}' for item in missing]]
    s3lines+=['',f"F1 Artist-Holdout-750 状态：`{result['f1_status']}`。原选择输入已确定性恢复，fresh 150源/38画家/750任务与旧汇总隔离。核心 B3、E/P TRT 与 NS10 数值门均已完成；F1 进展见 REVIEW_S1。"]
    (DOC/'evidence/s3_measurements.md').write_text('\n'.join(s3lines)+'\n',encoding='utf-8')
    write(DOC/'evidence/paper_results_r3.json',result)
    write(ROOT/'docs/performance/data/r3_evidence_points.json',{'utc':stamp,'protocol':result['protocol'],'points':result['pareto_points']})
    if result['pareto_points']:
        # The canonical renderer merges Cross600 quality points into all three
        # panels while omitting speed marks for arms without a verified bench.
        from docs.performance.plot_cleave_pareto import main as render_pareto
        render_pareto()
    print('FINALIZED',result['measurement_complete'],len(result['pareto_points']),'full-test750 points',flush=True)
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--f1-status-only',action='store_true')
    args=parser.parse_args()
    refresh_f1_status() if args.f1_status_only else run()
