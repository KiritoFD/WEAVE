"""CPU confidence intervals for three preserved external baseline output sets."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from .common import ROOT, read, sha, write
from .audit_s1_existing import _branch_rows, _checked_a3_eval, _knob
from .matched_content import equal_content
from .scoring import BOOT, SEED, _paired

BASE = ROOT / 'runs/paper_evidence_r3/s1/baseline_rescore'
DEST = ROOT / 'docs/archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/evidence/baseline_comparisons.json'
EQUAL_DEST = ROOT / 'docs/archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/evidence/baseline_equal_content.json'
METRICS = ('dino_c','dino_s','target_top1','lpips')


def run():
    tasks_path=ROOT/'eval_protocol/tasks_750.json'
    tasks=read(tasks_path)['tasks']
    task_map={t['task_id']:t for t in tasks}
    ours=_branch_rows(task_map)
    source_path=ROOT/'runs/paper_evidence_r3/s1/input_cache/cleave_rows.json'
    result={'schema':'r3_archived_baseline_comparisons_v1',
            'protocol':'Canonical development task IDs. Frozen original score rows for ours; archived external JPEG RGB converted/resized directly to 512 BICUBIC as Evaluator V2. No external generation. Cross600 primary; Same150 separate. Missing original StyleShot source retained as an explicit missing cluster.',
            'bootstrap':{'draws':BOOT,'seed':SEED,'unit':'source-image cluster with repeated draws retained'},
            'inputs':{'tasks_sha256':sha(tasks_path),'ours_compact_sha256':sha(source_path)},
            'baselines':{},'comparisons':[], 'claim_limits':[
                'Archived JPEG scoring may differ from previous aggregate results; these values are separately versioned.',
                'Intervals reflect frozen evaluation source uncertainty, not training seeds.',
                'Marginal 95% intervals; no claim of simultaneous multi-comparison significance.',
                'Instance-fidelity cannot be inferred without actual original input reference contracts.']}
    for method in ('StyleShot','StyTr2','AesPA'):
        eval_path,config_path,summary_path=[BASE/method/name for name in ('eval.json','contract.json','summary.json')]
        pack,summary=read(eval_path),read(summary_path)
        contract=read(config_path)
        if pack['contract_sha256']!=sha(config_path) or summary['eval_sha256']!=sha(eval_path):
            raise ValueError(f'{method}: score/summary provenance mismatch')
        rows,digest=_checked_a3_eval(eval_path,task_map,allow_partial=(method=='StyleShot'))
        expected={r['task_id']:r for r in contract['images']}
        if set(expected)!={r['task_id'] for r in rows}:
            raise ValueError(f'{method}: archived image/task set differs from scores')
        for row in rows:
            if row['output_sha256']!=expected[row['task_id']]['sha256']:
                raise ValueError(f'{method}: scored output hash differs from archived image')
        ids=set(expected)
        missing=sorted(set(task_map)-ids)
        if set(missing)!=set(contract['missing_task_ids']) or set(missing)!=set(pack['missing_task_ids']):
            raise ValueError(f'{method}: inconsistent missing-task denominator')
        block={'eval_path':eval_path.relative_to(ROOT).as_posix(),'eval_sha256':digest,
               'contract_sha256':sha(config_path),'summary_sha256':sha(summary_path),
               'n_total':len(rows),'n_cross':sum(r['is_cross'] for r in rows),
               'n_same':sum(not r['is_cross'] for r in rows),
               'missing_task_ids':missing,'metrics':summary['metrics'],'equal_content':{},
               'resized_archive_images':sum(r.get('original_size',[512,512])!=[512,512] for r in rows)}
        for branch,prefix in (('P','P8_CLEAVE_Final_'),('E','P9_E_A0_')):
            order=sorted([name for name in ours if name.startswith(prefix)],key=_knob)
            selected_arms={name:[r for r in ours[name] if r['task_id'] in ids and r['is_cross']] for name in order}
            selected_tasks=[t for t in tasks if t['task_id'] in ids and t['is_cross']]
            baseline_cross=[r for r in rows if r['is_cross']]
            block['equal_content'][branch]=equal_content(selected_arms,baseline_cross,selected_tasks,order=order,metrics=METRICS)
            for arm in order:
                for split,cross in (('Cross600',True),('Same150',False)):
                    for metric in METRICS:
                        q=_paired(ours[arm],rows,metric,mask=lambda r,c=cross:bool(r['is_cross'])==c)
                        if q.get('n',0):
                            result['comparisons'].append({'baseline':method,'arm':arm,'branch':branch,
                                                           'split':split,'metric':metric,**q})
        result['baselines'][method]=block
    result['summary_sha256']=None
    # Bind equal-C analysis to the exact fixed-point JSON bytes without self-reference.
    payload={k:v for k,v in result.items() if k!='summary_sha256'}
    canonical=json.dumps(payload,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf-8')
    result['summary_sha256']=hashlib.sha256(canonical).hexdigest()
    write(DEST,result)
    print({'destination':DEST.relative_to(ROOT).as_posix(),'comparisons':len(result['comparisons']),
           'coverage':{k:[v['n_total'],v['n_cross'],v['n_same']] for k,v in result['baselines'].items()}})
    return result


def add_equal_content():
    """Compute per-draw equal-C comparisons against each archived RGB baseline."""
    from .audit_s1_existing import _branch_rows
    from .matched_content import equal_content
    tasks=read(ROOT/'eval_protocol/tasks_750.json')['tasks']
    task_map={t['task_id']:t for t in tasks}
    ours=_branch_rows(task_map)
    original=read(ROOT/'runs/paper_evidence_r3/s1/input_cache/cleave_rows.json')
    original_sha=sha(ROOT/'runs/paper_evidence_r3/s1/input_cache/cleave_rows.json')
    if any(item.get('source') and item.get('sha256') for item in original):
        for item in original:
            source=ROOT/item['source']
            if source.is_file() and sha(source)!=item['sha256']:
                raise ValueError(f"Original evaluator row source SHA mismatch: {item['arm']}")
    evaluated=read(DEST)
    canonical=json.dumps({k:v for k,v in evaluated.items() if k!='summary_sha256'},
                         ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf-8')
    if hashlib.sha256(canonical).hexdigest()!=evaluated['summary_sha256']:
        raise ValueError('Archive fixed-point comparison file changed since evaluation')
    output={'schema':'r3_a2_archived_baseline_equal_content_v1',
            'protocol':'Archived D5-512 JPEG rescore contract; exact shared task IDs per baseline; P and E remain separate; source-cluster bootstrap redraws each valid baseline source set; adjacent measured knob brackets only; one DINO-C interpolation weight shared across all metrics; no extrapolation.',
            'inputs':{'baseline_comparisons_path':DEST.relative_to(ROOT).as_posix(),
                      'baseline_comparisons_sha256':sha(DEST),
                      'cleave_rows_path':'runs/paper_evidence_r3/s1/input_cache/cleave_rows.json',
                      'cleave_rows_sha256':original_sha,
                      'tasks_sha256':sha(ROOT/'eval_protocol/tasks_750.json')},
            'bootstrap':{'draws':BOOT,'seed':SEED,'unit':'all valid Cross tasks clustered by source; repeated source draws preserve four Cross targets'},
            'baselines':{}}
    for method,block in evaluated['baselines'].items():
        if method not in ('StyleShot','StyTr2','AesPA'):
            continue
        path=ROOT/block['eval_path']; raw=read(path)
        rows=raw['rows']; by_id={r['task_id']:r for r in rows}
        if sha(path)!=block['eval_sha256'] or len(rows)!=block['n_total']:
            raise ValueError(f'{method}: evaluation SHA or row count differs from the verified summary')
        contract=read(ROOT/'runs/paper_evidence_r3/s1/baseline_rescore'/method/'contract.json')
        if sha(ROOT/'runs/paper_evidence_r3/s1/baseline_rescore'/method/'contract.json')!=block['contract_sha256']:
            raise ValueError(f'{method}: frozen input contract SHA changed')
        expected={r['task_id']:r for r in contract['images']}
        if len(rows)!=len(by_id) or set(by_id)!=set(expected):
            raise ValueError(f'{method}: score rows differ from the exact archived RGB manifest')
        for tid,row in by_id.items():
            task=task_map[tid]
            image=expected[tid]
            if (row['output_sha256']!=image['sha256'] or row['src_stem']!=task['source_stem']
                    or bool(row['is_cross'])!=bool(task['is_cross'])
                    or row['tgt_style']!=task['target_style']):
                raise ValueError(f'{method}: row/image/task mismatch at {tid}')
        baseline_meta={'eval_path':block['eval_path'],'eval_sha256':sha(path),
                       'contract_sha256':sha(ROOT/'runs/paper_evidence_r3/s1/baseline_rescore'/method/'contract.json'),
                       'coverage':{'total':len(rows),'cross':block['n_cross'],'same':block['n_same'],
                                   'missing_task_ids':block['missing_task_ids']},'branches':{}}
        cross_rows=[r for r in rows if r['is_cross']]
        source_counts={}
        for r in cross_rows:source_counts[r['src_stem']]=source_counts.get(r['src_stem'],0)+1
        if set(source_counts.values())!={4}:
            raise ValueError(f'{method}: each represented source must have exactly four Cross targets')
        for branch,prefix in (('P','P8_CLEAVE_Final_'),('E','P9_E_A0_')):
            order=sorted([name for name in ours if name.startswith(prefix)],
                         key=lambda name:int(name.rsplit('_',1)[-1][1:]))
            selected_ids=set(by_id)
            arm_rows={name:[r for r in ours[name] if r['is_cross'] and r['task_id'] in selected_ids]
                      for name in order}
            selected_tasks=[t for t in tasks if t['task_id'] in selected_ids and t['is_cross']]
            if len(selected_tasks)!=block['n_cross']:
                raise ValueError(f'{method}/{branch}: Cross denominator mismatch')
            baseline_cross=[r for r in cross_rows]
            report=equal_content(arm_rows,baseline_cross,selected_tasks,order=order)
            report['valid_source_id_sha256']=hashlib.sha256(
                '\n'.join(sorted(source_counts)).encode()).hexdigest()
            report['all_sources_have_four_cross_rows']=True
            report['stability_gate_met']=report['valid_draw_ratio']>=.95
            report['inference_status']='primary-eligible' if report['stability_gate_met'] else 'descriptive-only: valid draws below 95 percent'
            baseline_meta['branches'][branch]=report
        output['baselines'][method]=baseline_meta
    write(EQUAL_DEST,output)
    print({'output':EQUAL_DEST.relative_to(ROOT).as_posix(),'methods':list(output['baselines'])})
    return output


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',nargs='?',choices=('fixed','equal-content'),default='fixed')
    args=parser.parse_args()
    if args.stage=='fixed':run()
    else:add_equal_content()
