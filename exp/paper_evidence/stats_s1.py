"""CPU-only paired summaries from preserved per-task evidence rows."""
from __future__ import annotations

import argparse
import hashlib
import time
from collections import defaultdict

import numpy as np

from .common import ROOT, OUT, read, sha, write
from .scoring import BOOT,SEED,_cluster_ci,_paired

METRICS=('dino_c','dino_s','target_top1','lpips')
STYLES=('Early_Renaissance','Impressionism','Minimalism','Rococo','Ukiyo_e')


def _normalize_rows(rows):
    out=[]
    for row in rows:
        r=dict(row)
        if 'dino_s' not in r and 'bank_dino_s' in r:r['dino_s']=r['bank_dino_s']
        if 'target_top1' not in r and 'top1' in r:r['target_top1']=r['top1']
        if 'dino_s' not in r and 'metrics' in r:
            m=r['metrics'].get('StyleGallery',{})
            if 'bank_dino_s' in m:r['dino_s']=m['bank_dino_s']
        if 'src_stem' not in r:
            tid=r.get('task_id','')
            r['src_stem']=tid.rsplit('/',1)[0].split('/',1)[-1]
        if 'is_cross' not in r and 'task_id' in r:
            r['is_cross']=r['task_id'].rsplit('/',1)[-1] != r['task_id'].split('/')[0]
        out.append(r)
    return out


def _valid_tasks(rows,metrics=('dino_c','dino_s','target_top1')):
    return {r['task_id'] for r in rows if all(m in r and np.isfinite(float(r[m])) for m in metrics)}


def _pareto_check():
    """Validate the required vector outputs exist and describe current row coverage."""
    from docs.performance.plot_cleave_pareto import collect_triptych_data
    data=collect_triptych_data()
    svg=ROOT/'docs/performance/figures/cleave_pareto_latest.svg'
    html=ROOT/'docs/performance/figures/cleave_pareto_latest.html'
    rec={'source':'existing docs/performance/plot_cleave_pareto.py output',
         'svg':svg.relative_to(ROOT).as_posix(),'html':html.relative_to(ROOT).as_posix(),
         'svg_present':svg.is_file(),'html_present':html.is_file(),
         'ours_pcore_points':len(data['ours_pcore']),'ours_ecore_points':len(data['ours_ecore']),
         'external_points':len(data['external']),'updated_by_s1':False,
         'note':'Existing files are preserved. This 3060 Same150 task is not a completed test750 stage and supplies no new Pareto point.'}
    write(OUT/'pareto_checkpoint.json',rec)
    return rec


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--refresh',action='store_true');a=ap.parse_args()
    started=time.monotonic();tasks=read(ROOT/'eval_protocol/tasks_750.json')['tasks'];tid={t['task_id']:t for t in tasks}
    source=OUT/'input_cache/cleave_rows.json' if (OUT/'input_cache/cleave_rows.json').exists() else ROOT/'runs/cross_all750_comparison/cleave_rows.json'
    methods={}
    ours=[]
    for arm in read(source):
        rows=_normalize_rows(arm['rows'])
        original=ROOT/arm['source']
        if original.is_file():
            if sha(original)!=arm.get('sha256'):
                raise ValueError(f'{arm["arm"]}: original score SHA differs from frozen projection')
            rows=_normalize_rows(read(original)['rows'])
        rows=[dict(r,src_stem=tid[r['task_id']]['source_stem'],is_cross=tid[r['task_id']]['is_cross']) for r in rows if r['task_id'] in tid]
        methods[arm['arm']]={'rows':rows,'source':arm['source'],'source_file_sha256':arm.get('sha256'),'n':len(rows)}
        ours.append(arm['arm'])
    baseline_files={
      'StyleGallery':ROOT/'docs/baseline/StyleGallery/eval_stylegallery.json',
      'Qwen-Image-2.1-Turbo':(OUT/'input_cache/qwen_eval.json' if (OUT/'input_cache/qwen_eval.json').exists() else ROOT/'docs/baseline/QwenImage21Turbo/eval/eval.json'),
      'Hist2Style':ROOT/'docs/baseline/Hist2Style/eval/eval.json',
      'StyleShot':OUT/'baseline_rescore/StyleShot/eval.json',
      'StyTr2':OUT/'baseline_rescore/StyTr2/eval.json',
      'AesPA':OUT/'baseline_rescore/AesPA/eval.json',
    }
    cache_baselines={'Qwen-Image-2.1-Turbo':OUT/'input_cache/qwen_eval.json'}
    for name,path in baseline_files.items():
        if not path.is_file() and name in cache_baselines:path=cache_baselines[name]
        if not path.is_file():continue
        pack=read(path);rows=_normalize_rows(pack.get('rows',[]))
        if len({r.get('task_id') for r in rows}) != len(rows):
            raise ValueError(f'{name}: duplicate task IDs in preserved baseline rows')
        if any(r.get('task_id') not in tid for r in rows):
            raise ValueError(f'{name}: noncanonical task IDs in preserved baseline rows')
        for r in rows:
            task=tid[r['task_id']]
            if r.get('src_stem', task['source_stem']) != task['source_stem'] or (
                    'is_cross' in r and bool(r['is_cross']) != bool(task['is_cross'])):
                raise ValueError(f'{name}: source/split mismatch at {r["task_id"]}')
        rows=[dict(r,src_stem=tid[r['task_id']]['source_stem'],is_cross=tid[r['task_id']]['is_cross']) for r in rows if r['task_id'] in tid]
        methods[name]={'rows':rows,'source':path.relative_to(ROOT).as_posix(),'source_file_sha256':sha(path),'n':len(rows)}
    all_methods={'P8_P':sorted(x for x in ours if x.startswith('P8_')),'P9_E':sorted(x for x in ours if x.startswith('P9_'))}
    comparisons=[]
    for name,record in methods.items():
        if name in ours:continue
        for family,arms in all_methods.items():
            for arm in arms:
                rows=methods[arm]['rows']
                for split,pred in [('Cross600',lambda r:r['is_cross']),('Same150',lambda r:not r['is_cross'])]:
                    for metric in METRICS:
                        if not any(metric in r for r in record['rows']) or not any(metric in r for r in rows):continue
                        q=_paired(rows,record['rows'],metric,mask=pred)
                        q.update(comparison=name,branch=family,arm=arm,split=split,metric=metric)
                        comparisons.append(q)
    inventory=[]
    comp_path=OUT/'input_cache/comparison.json' if (OUT/'input_cache/comparison.json').exists() else ROOT/'docs/performance/protocol_comparison/comparison.json'
    for item in ('StyleShot','StyTr2','AesPA','Seedream 4.5','AdaIN','SaMST','SaMAM','CUT','SD-Turbo'):
        available_rows=methods.get(item,{}).get('rows',[])
        inventory.append({'method':item,'aggregated_available':any(x['name']==item for x in read(comp_path)['baselines']),
                           'per_task_rows_available':item in methods,
                           'archived_scored_rows':len(available_rows),
                           'canonical_ids_sha256':hashlib.sha256('\n'.join(sorted(r['task_id'] for r in available_rows)).encode()).hexdigest() if available_rows else None,
                           'rescore_input_contract':methods.get(item,{}).get('source_file_sha256')})
    result={'protocol':'Fixed test750 tasks; Cross600 primary, Same150 separate; all paired by exact task_id; cluster bootstrap resamples 150 source images preserving their rows.',
      'bootstrap':{'draws':BOOT,'seed':SEED},'source_hash':sha(source),'methods':{k:{'source':v['source'],'source_file_sha256':v.get('source_file_sha256'),'n_rows':v['n'],
        'metric_coverage':{m:sum(1 for r in v['rows'] if m in r and np.isfinite(float(r[m]))) for m in METRICS},
        'valid_joint_dino_c_dino_s_top1':len(_valid_tasks(v['rows'])),
        'valid_joint_task_ids_sha256':hashlib.sha256('\n'.join(sorted(_valid_tasks(v['rows']))).encode()).hexdigest()} for k,v in methods.items()},
      'unavailable_row_methods':inventory,'comparisons':comparisons,'elapsed_cpu_seconds':time.monotonic()-started,
      'caveat':'Fixed test750 was used for development; these paired statistics describe the frozen set, not an independent blind test. Missing rows are not inferred from aggregate means.',
      'pareto_checkpoint':_pareto_check()}
    out=OUT/'paired_test750.json';write(out,result)
    _write_coverage(result)
    _matched_content(methods)
    print(f'Wrote {out}; comparisons={len(comparisons)} elapsed={time.monotonic()-started:.1f}s',flush=True)


def _write_coverage(result):
    import csv
    p=OUT/'comparison_coverage.csv';p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='',encoding='utf-8') as fp:
        w=csv.writer(fp);w.writerow(['method','source','raw_rows','valid_rows','valid_task_ids_sha256'])
        for name,x in result['methods'].items():w.writerow([name,x['source'],x['n_rows'],x['valid_joint_dino_c_dino_s_top1'],x['valid_joint_task_ids_sha256']])
        w.writerow([]);w.writerow(['method','aggregated_available','per_task_rows_available'])
        for x in result['unavailable_row_methods']:w.writerow([x['method'],x['aggregated_available'],x['per_task_rows_available']])


def _matched_content(methods):
    sg=methods.get('StyleGallery')
    if not sg:return
    points={k:methods[k]['rows'] for k in methods if k.startswith(('P8_','P9_'))}
    dcs=[r['dino_c'] for r in sg['rows'] if r['is_cross'] and 'dino_c' in r]
    target=float(np.mean(dcs));est=[]
    byid={r['task_id']:r for r in sg['rows']}
    ids_by_source=defaultdict(list)
    for r in sg['rows']:
        if r['is_cross']:ids_by_source[r['src_stem']].append(r['task_id'])
    common=sorted(ids_by_source)
    for name,rows in points.items():
        d={r['task_id']:r for r in rows}
        ids=[t for t in sorted(d) if d[t]['is_cross'] and 'dino_s' in d[t]]
        if len(ids)!=600:continue
        pc=float(np.mean([d[t]['dino_c'] for t in ids]));ps=float(np.mean([d[t]['dino_s'] for t in ids]))
        sgc=np.array([np.mean([byid[t]['dino_c'] for t in ids_by_source[s]]) for s in common])
        sgs=np.array([np.mean([byid[t]['dino_s'] for t in ids_by_source[s]]) for s in common])
        knob=name.rsplit('_',1)[-1]
        try: value=float(knob[1:])/100 if knob[0] in ('s','l') else float(knob)
        except (ValueError,IndexError): value=float(len(est))
        est.append({'arm':name,'knob':value,'C':pc,'S':ps,'Cross600_n':600})
    branches=[]
    all_method_names={'P8_P':[x for x in points if x.startswith('P8_')],
                      'P9_E':[x for x in points if x.startswith('P9_')]}
    for branch in ('P8_P','P9_E'):
        ordered=sorted((r for r in est if r['arm'] in all_method_names[branch]),key=lambda r:r['knob'])
        hits=[]
        for a,b in zip(ordered,ordered[1:]):
            if (a['C']-target)*(b['C']-target)>0 or abs(a['C']-b['C'])<1e-12:continue
            w=(target-a['C'])/(b['C']-a['C'])
            sval=(1-w)*a['S']+w*b['S']
            hits.append({'left_arm':a['arm'],'right_arm':b['arm'],'weight_on_right':float(w),
                'bracket_C':[a['C'],b['C']],'interpolated_S':float(sval),
                'delta_vs_SG_dino_s':float(sval-np.mean(sgs))})
        branches.append({'branch':branch,'ordered_arms':ordered,'intersections':hits,
            'status':'one or more adjacent measured brackets; descriptive mean interpolation only' if hits else 'no adjacent measured bracket; do not extrapolate'})
    write(OUT/'matched_content_ci.json',{'protocol':'P and E branches kept separate and traversed in knob order; every adjacent observed C bracket is reported. Mean interpolation only; no CI and no synthetic generation.',
         'stylegallery_cross600_dino_c':target,'stylegallery_cross600_dino_s':float(np.mean(sgs)), 'branches':branches})


if __name__=='__main__':main()
