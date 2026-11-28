"""Scoring and paired cluster statistics for R3 paper evidence."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
import json

import numpy as np

from .common import ROOT, OUT, read, sha, write
from src.utils.features import reference_bank

STYLES=('Early_Renaissance','Impressionism','Minimalism','Rococo','Ukiyo_e')
BOOT=2000
SEED=20261129


def _load_referee(device='cuda'):
    import lpips
    import torch
    from src.utils._local_eval_refs import csd_model, csd_prototypes, load_dino_model, encode_dino, to_lpips_input
    csd,_,_=csd_model.load_csd(device)
    dino=load_dino_model(device=device)
    lp=lpips.LPIPS(net='alex',verbose=False).to(device).eval()
    for m in (csd,dino,lp): m.eval()
    bank=reference_bank(device)
    return csd,dino,lp,np.asarray(csd_prototypes()),encode_dino,to_lpips_input,bank['dino']


def _features(images, state, batch=8):
    import torch
    import torch.nn.functional as F
    csd,dino,_,proto,encode_dino,_,_=state
    from src.utils._local_eval_refs import csd_model
    c=csd_model.feats_pils(csd,images,batch=batch,device='cuda')
    c=c/np.linalg.norm(c,axis=1,keepdims=True).clip(1e-12)
    d,_=encode_dino(dino,images,batch=batch,device='cuda')
    d=F.normalize(d.float(),dim=-1).cpu().numpy()
    return d,np.asarray(c),np.asarray(c)@proto.T


def _cluster_ci(values, clusters, *, n_boot=BOOT, seed=SEED):
    values=np.asarray(values,dtype=np.float64)
    clusters=np.asarray(clusters,dtype=str)
    if values.ndim!=1 or values.shape!=clusters.shape or len(values)==0 or not np.isfinite(values).all():
        raise ValueError('finite paired values and same-length source IDs required')
    names,inv=np.unique(clusters,return_inverse=True)
    sums=np.bincount(inv,weights=values,minlength=len(names))
    counts=np.bincount(inv,minlength=len(names))
    rng=np.random.default_rng(seed)
    draw=rng.integers(0,len(names),size=(n_boot,len(names)))
    means=sums[draw].sum(1)/counts[draw].sum(1).clip(min=1)
    lo,hi=np.percentile(means,[2.5,97.5])
    return {'mean':float(values.mean()),'ci95':[float(lo),float(hi)],'n':len(values),
            'n_source_clusters':len(names),'bootstrap_draws':n_boot,'seed':seed}


def _paired(a,b,metric, *, mask=None):
    aa={r['task_id']:r for r in a};bb={r['task_id']:r for r in b}
    ids=sorted(aa.keys()&bb.keys())
    ids=[t for t in ids if metric in aa[t] and metric in bb[t]
         and np.isfinite(float(aa[t][metric])) and np.isfinite(float(bb[t][metric]))]
    if mask is not None: ids=[t for t in ids if mask(aa[t])]
    if not ids:return {'n':0,'status':'no common task IDs'}
    x=np.asarray([aa[t][metric] for t in ids],float)
    y=np.asarray([bb[t][metric] for t in ids],float)
    if not np.isfinite(x).all() or not np.isfinite(y).all(): raise ValueError(f'nonfinite {metric}')
    return {'n':len(ids),'ids_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
            'a_mean':float(x.mean()),'b_mean':float(y.mean()),'delta_a_minus_b':_cluster_ci(x-y,[aa[t]['src_stem'] for t in ids])}


def score_matched(full_test750=False):
    """Score all complete V36 arms against original source/reference RGB and SG."""
    import torch
    from PIL import Image
    from exp.paper_evidence.matched_one import DEST,TAUS,input_contract,_canonical
    tasks,sg,refs=input_contract(full_test750=full_test750)
    total=len(tasks)
    manifest=[json.loads(x) for x in (DEST/'matched_one_manifest.jsonl').read_text(encoding='utf-8').splitlines() if x]
    if len(manifest)!=total or len({r['task_id'] for r in manifest})!=total: raise ValueError('reference manifest incomplete/duplicate')
    for i,row in enumerate(manifest):
        t=tasks[i]
        full_index=int(read(DEST/'contract.json')['original_task_indices'][t['task_id']])
        if row['task_id']!=t['task_id'] or row['original_task_index']!=full_index or row['ref_original_sha256']!=sha(ROOT/row['ref_rel_path']):
            raise ValueError(f'reference manifest contract mismatch at {i}')
    source_images=[];reference_images=[]
    for t,row in zip(tasks,manifest):
        src=ROOT/t['source_rel_path']
        ref_path=ROOT/row['ref_rel_path']
        if sha(src)!=t['source_sha256'] or sha(ref_path)!=row['ref_original_sha256']:
            raise ValueError(f'Original RGB SHA mismatch: {t["task_id"]}')
        with Image.open(src) as im: source_images.append(_canonical(im))
        with Image.open(ref_path) as im: reference_images.append(_canonical(im))
    started=time.monotonic();state=_load_referee()
    srcd,srcc,_=_features(source_images,state,batch=8)
    refd,refc,_=_features(reference_images,state,batch=8)
    refbank=state[6]
    ref_manifest=read(ROOT/'eval_protocol/references_v1.json')['references']
    bank_stems={s:[r['stem'] for r in ref_manifest[s]] for s in STYLES}
    # Retain only original image features, never S10 reconstructions as references.
    rows_by_arm={}
    for tau in TAUS:
        name=f'Matched_One_{int(tau*100):02d}';raw=DEST/'raw'/name
        if not (raw/'meta.json').is_file():
            raise FileNotFoundError(f'{name}: generation not present; resume generation before scoring')
        meta=read(raw/'meta.json')
        ids=[tid for b in meta['batches'] for tid in b['ids']]
        if len(ids)!=total or set(ids)!={t['task_id'] for t in tasks}:
            raise ValueError(f'{name}: incomplete or wrong generation contract')
        actual_contract=meta.get('contract') or (meta.get('batches') or [{}])[0].get('contract')
        if actual_contract!=read(DEST/'contract.json'):
            raise ValueError(f'{name}: generation contract mismatch')
        rgb_by_id={}
        for b in meta['batches']:
            p=torch.load(raw/b['file'],map_location='cpu',weights_only=False)
            if p['ids']!=b['ids']:raise ValueError(f'{name}: batch IDs disagree with metadata')
            for tid,img in zip(p['ids'],p['rgb_u8']):rgb_by_id[tid]=img
        images=[Image.fromarray(rgb_by_id[t['task_id']].permute(1,2,0).numpy()) for t in tasks]
        gd,gc,gs=_features(images,state,batch=8)
        # LPIPS is strictly RGB01 on both input sides; do not pass uint8 or [-1,1].
        lpips=[];lp=state[2];to_lp=state[5]
        with torch.inference_mode():
            for i in range(0,total,4):
                g=torch.stack([torch.from_numpy(np.array(images[j],copy=True)).permute(2,0,1) for j in range(i,min(i+4,total))]).float()/255
                s=torch.stack([torch.from_numpy(np.array(source_images[j],copy=True)).permute(2,0,1) for j in range(i,min(i+4,total))]).float()/255
                val=lp(to_lp(g.cuda()),to_lp(s.cuda())).flatten().cpu().numpy()
                lpips.extend(val.tolist())
        current=[]
        for i,t in enumerate(tasks):
            sid=t['target_style_id']
            keep=[j for j,stem in enumerate(bank_stems[t['target_style']]) if stem!=t['source_stem']]
            bank_s=float(np.max(gd[i]@refbank[sid][keep].cpu().numpy().T))
            csd_scores=gs[i].astype(float).tolist()
            row=dict(task_id=t['task_id'],src_stem=t['source_stem'],src_style=t['source_style'],tgt_style=t['target_style'],
                is_cross=t['is_cross'],ref_id=manifest[i]['ref_id'],ref_original_sha256=manifest[i]['ref_original_sha256'],
                output_sha256=hashlib.sha256(np.asarray(images[i]).tobytes()).hexdigest(),
                dino_c=float(gd[i]@srcd[i]),inst_dino_s=float(gd[i]@refd[i]),inst_csd=float(gc[i]@refc[i]),
                dino_s=bank_s,bank_dino_s=bank_s,csd_scores_5=csd_scores,target_top1=int(gs[i].argmax()==sid),
                target_margin=float(csd_scores[sid]-max(v for j,v in enumerate(csd_scores) if j!=sid)),
                lpips=float(lpips[i]))
            current.append(row)
        rows_by_arm[name]=current
        write(raw/'score.json',{'arm':name,'n':len(current),'contract':read(DEST/'contract.json'),'rows':current})
        progress={'stage':f'{name}_scored','completed':len(current),'total':total,
                  'elapsed_seconds':time.monotonic()-started}
        write(DEST/'progress.json',progress);print(progress,flush=True)
    write(DEST/'matched_one_metrics.json',_summary(rows_by_arm,read(DEST/'contract.json'),full_test750))


def _summary(arms,contract,full_test750=False):
    result={'protocol':'Canonical test750; not F1 Artist-Holdout.' if full_test750 else 'Canonical Same150, not F1 Artist-Holdout.',
            'reference_contract':'original SG reference RGB, SHA256 verified; V36 A0 latent and 1561D stats recomputed from same RGB',
            'contract':contract,'arms':{}}
    result['paired_vs_sg']={}
    for name,rows in arms.items():
        block={'n':len(rows),'cross_n':sum(r['is_cross'] for r in rows),'same_n':sum(not r['is_cross'] for r in rows),'metrics':{}}
        for metric in ('dino_c','inst_dino_s','inst_csd','bank_dino_s','lpips','target_top1'):
            splits=[('cross600',lambda r:r['is_cross']),('same150',lambda r:not r['is_cross']),('all750',lambda r:True)] if full_test750 else [('same150',lambda r:not r['is_cross'])]
            for split,pred in splits:
                q=[r for r in rows if pred(r)]
                block['metrics'].setdefault(metric,{})[split]=_cluster_ci([r[metric] for r in q],[r['src_stem'] for r in q])
        result['arms'][name]=block
    sgpath=(ROOT/'docs/baseline/StyleGallery/eval_stylegallery.json' if full_test750
            else ROOT/'runs/paper_evidence_r3/s1/same150/per_task.json')
    sgraw=read(sgpath)['rows']
    sg=[]
    for r in sgraw:
        if 'metrics' in r:
            v=r['metrics']['StyleGallery']
            row=dict(task_id=r['task_id'],src_stem=r['src_stem'],is_cross=r['is_cross'],
                 dino_c=v['dino_c'],dino_s=v['bank_dino_s'],target_top1=v['target_top1'],lpips=v['lpips'])
            if 'inst_dino_s' in v:row['inst_dino_s']=v['inst_dino_s']
        else:
            row=dict(task_id=r['task_id'],src_stem=r['src_stem'],is_cross=r['is_cross'],
                dino_c=r['dino_c'],dino_s=r['dino_s'],target_top1=r['target_top1'],lpips=r['lpips'])
        sg.append(row)
    for name,rows in arms.items():
        result['paired_vs_sg'][name]={}
        for m in ('dino_c','inst_dino_s','inst_csd','dino_s','target_top1','lpips'):
            if m=='dino_s':
                result['paired_vs_sg'][name][m]=_paired(rows,sg,m,mask=lambda r:not r['is_cross'])
            elif m=='target_top1':result['paired_vs_sg'][name][m]=_paired(rows,sg,'target_top1',mask=(lambda r:r['is_cross']) if full_test750 else (lambda r:not r['is_cross']))
            elif m=='lpips':result['paired_vs_sg'][name][m]=_paired(rows,sg,'lpips',mask=(lambda r:r['is_cross']) if full_test750 else (lambda r:not r['is_cross']))
            elif m=='inst_dino_s':result['paired_vs_sg'][name][m]=_paired(rows,sg,m,mask=(lambda r:r['is_cross']) if full_test750 else (lambda r:not r['is_cross']))
            elif m=='inst_csd':result['paired_vs_sg'][name][m]={'status':'not available in historical SG per-task output'}
            else:result['paired_vs_sg'][name][m]=_paired(rows,sg,m,mask=(lambda r:r['is_cross']) if full_test750 else (lambda r:not r['is_cross']))
    if full_test750:
        result['paired_vs_sg']['scope_note']='These are same-task test750 comparisons, never Artist-Holdout. The original task IDs and SG reference rows must be checked for every arm.'
    return result


def progress(payload):
    print(payload,flush=True)
