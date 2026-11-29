"""The registered 2x2 capacity by start-point comparison on canonical test750."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .common import ROOT,OUT,read,sha,write
from .scoring import BOOT,SEED,_cluster_ci

ARMS={
    '22_raw':('C0_22m_q32','raw_src'),
    '22_ea3':('C0_22m_q32','ecore_a3'),
    '44_raw':('C2_44m_q32','raw_src'),
    '44_ea3':('C2_44m_q32','ecore_a3'),
}
KNOB=.85
METRICS=('dino_c','dino_s','target_top1','lpips')


def _metric_map(arms,metric):
    maps={}
    for name,rows in arms.items():
        d={r['task_id']:r for r in rows}
        if len(d)!=750:raise ValueError(f'{name}: expected 750 unique rows, got {len(d)}')
        maps[name]=d
    ids=set.intersection(*(set(x) for x in maps.values()))
    if len(ids)!=750:raise ValueError(f'Factorial cells lack common task IDs: {len(ids)}/750')
    for name,d in maps.items():
        if any(metric not in d[t] or not np.isfinite(float(d[t][metric])) for t in ids):
            raise ValueError(f'{name}: invalid {metric}')
    return maps,sorted(ids)


def summarize_factorial(arms, tasks, *, metric=METRICS, knob=KNOB):
    """Compute matched 2x2 interaction with source-cluster bootstrap."""
    if set(arms)!=set(ARMS):raise ValueError(f'Expected factorial cells {sorted(ARMS)}, got {sorted(arms)}')
    by_task={t['task_id']:t for t in tasks}
    if len(by_task)!=750:raise ValueError('Canonical task definition must contain 750 unique task IDs')
    result={'protocol':f'Canonical test750, common exact task IDs; fixed knob s={knob:.2f}; source-cluster paired bootstrap.',
      'matrix':{k:{'capacity':v[0],'startpoint':v[1]} for k,v in ARMS.items()},
      'knob':knob,'n_tasks':750,'n_cross':600,'n_same':150,'bootstrap':{'draws':BOOT,'seed':SEED},'metrics':{}}
    for m in metric:
        maps,ids=_metric_map(arms,m)
        vals={k:np.asarray([maps[k][tid][m] for tid in ids],dtype=float) for k in ARMS}
        interaction=vals['44_ea3']-vals['22_ea3']-vals['44_raw']+vals['22_raw']
        source_ids=[by_task[t]['source_stem'] for t in ids]
        block={'interaction':_cluster_ci(interaction,source_ids),
               'cell_means':{k:float(v.mean()) for k,v in vals.items()},
               'capacity_effect_raw':_cluster_ci(vals['44_raw']-vals['22_raw'],source_ids),
               'capacity_effect_ea3':_cluster_ci(vals['44_ea3']-vals['22_ea3'],source_ids),
               'startpoint_effect_22':_cluster_ci(vals['22_ea3']-vals['22_raw'],source_ids),
               'startpoint_effect_44':_cluster_ci(vals['44_ea3']-vals['44_raw'],source_ids),
               'by_split':{}}
        for split,pred in [('Cross600',lambda t:t['is_cross']),('Same150',lambda t:not t['is_cross'])]:
            keep=[i for i,t in enumerate(ids) if pred(by_task[t])]
            if len(keep)!= (600 if split=='Cross600' else 150):raise ValueError(f'{split} coverage mismatch')
            block['by_split'][split]={'n':len(keep),'interaction':_cluster_ci(interaction[keep],[source_ids[i] for i in keep]),
                'cell_means':{k:float(v[keep].mean()) for k,v in vals.items()}}
        result['metrics'][m]=block
    result['interpretation_rule']=f'Positive interaction means capacity gain is larger with E+A3 than with raw start at fixed s={knob:.2f}. CI crossing zero is inconclusive.'
    return result


def _load_existing(arm,expected):
    from src.utils.runtime import read_json
    from exp.v35_final import OUT as V35_OUT
    path=V35_OUT/'measured'/arm/'eval.json'
    meta=V35_OUT/'raw'/arm/'meta.json'
    if not path.is_file() or not meta.is_file():return None
    m=read_json(meta)
    if len(m.get('batches',[]))==0 or m.get('n_tasks')!=750:
        raise ValueError(f'{arm}: incomplete archived raw output; do not reuse')
    if m.get('startpoint_mode')!=expected['startpoint'] or int(m.get('steps',-1))!=6:
        raise ValueError(f'{arm}: archived startpoint/steps differ from registered factorial cell')
    d=read_json(path);rows=d.get('rows',[])
    if len(rows)!=750 or len({r['task_id'] for r in rows})!=750:
        raise ValueError(f'{arm}: measured rows incomplete')
    return rows


def _resolve_p8_report():
    candidates=(ROOT/'runs/v35_final/p8_final_report.json',
                ROOT/'docs/archive/historical/v35/data/p8_final_report.json')
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError('P8 final schedule report is missing from active and archived locations')


def run(device='cuda', knob=KNOB):
    from exp.v35_final import C2_V34_CKPT,OUT as V35_OUT
    from exp.v35_final.common import eval_pcore_test750,load_pcore_v35
    from src.utils.runtime import read_json
    p8_path=_resolve_p8_report()
    p8=read_json(p8_path)
    fcfg=p8['final_schedule_cfg']
    ckpts={'22M':ROOT/'runs/v34_frontier/stage_c/C0_22m_q32/C0_22m_q32_final.pt','44M':C2_V34_CKPT}
    if not ckpts['22M'].is_file():raise FileNotFoundError(ckpts['22M'])
    inputs={'P8_report':p8_path,
        'tasks':ROOT/'eval_protocol/tasks_750.json',
        'latent_cache':ROOT/'runs/v9_local_4070/cache/n2c_z.pt',
        'c0_22':ckpts['22M'],'c2_44':ckpts['44M'],
        'a0':ROOT/'runs/a0/a0_encoder_only.pt',
        's10':ROOT/'deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt'}
    contract={k:sha(v) for k,v in inputs.items()}
    contract['schedule']={**fcfg,'knob':knob,'steps':6,'noise_seed':20261185,'q_mode':'correct','alpha_y':1.0,'alpha_c':1.0}
    contract['claim_scope']='Width plus conditioning-dimension capacity recipe comparison, not a pure parameter-count theorem.'
    work=OUT/'capacity_factorial';work.mkdir(parents=True,exist_ok=True)
    level=f's{round(knob*100):03d}'
    if knob != KNOB:
        work=work/level;work.mkdir(parents=True,exist_ok=True)
    cp=work/'contract.json'
    if cp.exists() and read(cp)!=contract:raise ValueError('S2 B3 contract changed; refusing output reuse')
    write(cp,contract)
    tasks=read(ROOT/'eval_protocol/tasks_750.json')['tasks'];arms={}
    for cell,(ckey,startpoint) in ARMS.items():
        # eval_pcore_test750 appends its own ``_s085`` level suffix.
        # Keep the prefix here so the canonical final tag is exactly once.
        tag=f'R3B3_{cell}'
        full_tag=f'{tag}_{level}'
        old=_load_existing(full_tag,{'startpoint':startpoint})
        if old is not None:
            arms[cell]=old;continue
        ck=ckpts['22M' if ckey=='C0_22m_q32' else '44M']
        pcore,_=load_pcore_v35(ck,weight_key='ema',device=device)
        out=eval_pcore_test750(tag,pcore,knob_list=(knob,),include_tau0=False,eval_wrong=False,
            alpha_y=1.0,alpha_c=1.0,ws_mul=float(fcfg['ws_mul']),wc_mul=float(fcfg['wc_mul']),
            dtau0=float(fcfg['dtau0']),steps=6,startpoint_mode=startpoint,device=device)
        del pcore
        import torch
        torch.cuda.empty_cache()
        raw=V35_OUT/'raw'/full_tag/'meta.json'
        meta=read(raw)
        if meta.get('startpoint_mode')!=startpoint or int(meta.get('steps',-1))!=6:raise ValueError(f'{full_tag}: final raw contract mismatch')
        result_rows=read_json(V35_OUT/'measured'/full_tag/'eval.json')['rows']
        if len(result_rows)!=750:raise ValueError(f'{full_tag}: expected 750 measured rows')
        arms[cell]=result_rows
        write(work/'partial.json',{'completed_cells':list(arms),'remaining_cells':[k for k in ARMS if k not in arms],
            'contract':contract,'last_cell_summary':out})
    rep=summarize_factorial(arms,tasks,knob=knob)
    rep['inputs']=contract
    rep['raw_sources']={k:str(V35_OUT/'measured'/f'R3B3_{k}_{level}'/'eval.json') for k in ARMS}
    write(work/'capacity_anchor_factorial.json',rep)
    return rep


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda')
    ap.add_argument('--knob',type=float,choices=(.85,1.0),default=KNOB);a=ap.parse_args()
    try:
        print(json.dumps(run(a.device,a.knob),ensure_ascii=False),flush=True)
    except (FileNotFoundError, KeyError) as exc:
        blocked={'stage':'S2_B3','status':'blocked','reason':str(exc),
                 'inputs_checked':[
                     str(ROOT/'runs/v34_frontier/stage_c/C0_22m_q32/C0_22m_q32_final.pt'),
                     str(ROOT/'runs/v34_frontier/stage_c/C2_44m_q32/C2_44m_q32_final.pt'),
                     str(ROOT/'runs/v35_final/p8_final_report.json'),
                     str(ROOT/'docs/archive/historical/v35/data/p8_final_report.json')],
                 'proxy_substitution':'forbidden'}
        write(OUT/'capacity_factorial'/'blocked.json',blocked)
        print(json.dumps(blocked,ensure_ascii=False),flush=True)
        raise SystemExit(2)


if __name__=='__main__':main()
