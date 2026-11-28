"""S1 A3: real-pixel Identity and frozen A0 -> S10 reconstruction, once."""
import argparse
import csv
import gc
import hashlib
import os
import time
from pathlib import Path

from .common import OUT, ROOT, read, rgb01, same_tasks, sha, write
V36_CACHE = ROOT/'runs/v36_art_foundation/cache'
V36_CKPT = ROOT/'runs/v36_art_foundation/checkpoints/v36_main_p2_final.pt'
SAME_DIR = OUT/'same150'
TAUS=(.35,.50,.65,.80)
SOURCE_FEATURES=ROOT/'runs/v6_r2/cache/tasks750_source_features.pt'


def progress(stage, completed, total, started, *, completed_before=0, monotonic_started=None):
    elapsed = time.monotonic() - monotonic_started if monotonic_started is not None else max(0., time.time()-started)
    seconds = elapsed / max(1, completed-completed_before)
    row = dict(stage=stage, completed=completed, total=total, updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               sec_per_image=seconds, eta_seconds=seconds * (total-completed))
    write(OUT/'progress.json', row)
    print(row, flush=True)


def reconstruct():
    import numpy as np
    import torch
    from PIL import Image
    from diffusers import AutoencoderKL
    from src.utils import load_s10_decoder, decode_s10
    tasks = same_tasks(read(ROOT/'eval_protocol/tasks_750.json')['tasks'])
    a0path = ROOT/'runs/a0/a0_encoder_only.pt'
    if not a0path.is_file():
        raise FileNotFoundError(a0path)
    signature = dict(tasks=sha(ROOT/'eval_protocol/tasks_750.json'), a0=sha(a0path),
        decoder=sha(ROOT/'deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt'),
        preprocessing='RGB512_bicubic_RGB01', latent='A0.posterior.mean * 0.18215; decode_s10')
    dest = SAME_DIR
    if (dest/'contract.json').exists():
        assert read(dest/'contract.json') == signature, 'Changed reconstruction input contract'
    write(dest/'contract.json', signature)
    cfg = read(ROOT/'deliver/checkpoints/sd0_vae/config.json')
    a0 = AutoencoderKL.from_config(cfg).to('cuda').eval().half()
    ck = torch.load(a0path, map_location='cpu', weights_only=False)
    state = ck['state_dict']
    status = a0.load_state_dict(state, strict=False)
    assert not [k for k in status.missing_keys if k.startswith(('encoder.', 'quant_conv.'))]
    del ck, state
    dec = load_s10_decoder('cuda')
    started = time.time()
    monotonic_started = time.monotonic()
    for i, task in enumerate(tasks):
        target = dest/'reconstruction'/f'{i:03d}.png'
        source = dest/'sources'/f'{i:03d}.png'
        path = ROOT/task['source_rel_path']
        if sha(path) != task['source_sha256']:
            raise ValueError(f'Source file hash mismatch: {path}')
        if not target.exists():
            with Image.open(path) as im:
                rgb = im.convert('RGB').resize((512,512), Image.Resampling.BICUBIC)
            source.parent.mkdir(parents=True, exist_ok=True)
            rgb.save(source)
            x = torch.from_numpy(np.array(rgb)).permute(2,0,1).unsqueeze(0)
            with torch.inference_mode():
                z = a0.encode((rgb01(x).cuda()*2-1).half()).latent_dist.mean * .18215
                y = decode_s10(dec, z, batch=1, output_cpu=True).clamp(0,1)
            arr = (y[0].permute(1,2,0).numpy()*255).round().astype('uint8')
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(arr).save(target)
        progress('A3_reconstruction', i+1, 150, started, monotonic_started=monotonic_started)
    write(dest/'generation_complete.json', dict(n=150, contract=signature))


def score():
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from skimage.metrics import structural_similarity
    from src.utils import FeatureStack
    from src.eval.metrics import bootstrap_source_ci
    tasks = same_tasks(read(ROOT/'eval_protocol/tasks_750.json')['tasks'])
    stack = FeatureStack('cuda')
    dest = SAME_DIR
    rows = read(dest/'per_task.json')['rows'] if (dest/'per_task.json').exists() else []
    seen = {r['task_id'] for r in rows}
    manifest = ROOT/'docs/baseline/StyleGallery/sg750_manifest.csv'
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        sgmap = {r['task_id']: (i,r) for i,r in enumerate(csv.DictReader(f))}
    official = read(ROOT/'eval_protocol/references_v1.json')['references']
    official_by_hash={r['sha256']:r for records in official.values() for r in records}
    official_by_stem={r['stem']:r for records in official.values() for r in records}
    sgroot = ROOT.parent/'StyleGallery_src/StyleGallery-main/sg750_run'
    started = time.time()
    monotonic_started = time.monotonic()
    completed_before = len(rows)
    for i,task in enumerate(tasks):
        if task['task_id'] in seen:
            continue
        paths = dict(identity=dest/'sources'/f'{i:03d}.png', reconstruction=dest/'reconstruction'/f'{i:03d}.png')
        j,_ = sgmap[task['task_id']]
        sg = sgroot/f"{j:04d}_{hashlib.sha256(task['task_id'].encode()).hexdigest()[:10]}.png"
        if sg.exists(): paths['StyleGallery'] = sg
        images = [Image.open(p).convert('RGB') for p in paths.values()]
        style_path=Path(sgmap[task['task_id']][1]['style_paths'].split(';')[0])
        if not style_path.is_absolute(): style_path=ROOT/style_path
        ref_sha=sha(style_path)
        ref_meta=official_by_hash.get(ref_sha) or official_by_stem.get(style_path.stem)
        ref_path=ROOT/ref_meta['rel_path'] if ref_meta and (ROOT/ref_meta['rel_path']).is_file() else None
        if ref_path is not None: images.append(Image.open(ref_path).convert('RGB'))
        arrays = [np.array(im) for im in images]
        u8 = torch.stack([torch.from_numpy(a.copy()).permute(2,0,1) for a in arrays])
        with torch.inference_mode():
            feats = stack.extract(images,batch=1)
            lp = stack.lpips_vs(u8, rgb01(u8[:1]).expand(len(u8),-1,-1,-1),batch=1).cpu().numpy()
        assert abs(float(lp[0])) < 1e-5, 'Identity LPIPS failed'
        dino = F.normalize(torch.as_tensor(feats['dino']).float(),dim=1).cpu().numpy()
        csd = np.asarray(feats['csd']) @ np.asarray(stack.csd_prototypes).T
        metrics = {}
        gray = np.array(images[0].convert('L'))
        for k,(arm,p) in enumerate(paths.items()):
            metrics[arm] = dict(dino_c=float(dino[k]@dino[0]), lpips=float(lp[k]),
                gray_ssim=float(structural_similarity(gray, np.array(images[k].convert('L')),data_range=255)),
                target_top1=int(csd[k].argmax()==task['target_style_id']), output_sha256=sha(p))
            if ref_path is not None:
                metrics[arm]['inst_dino_s']=float(dino[k]@dino[-1])
                metrics[arm]['inst_csd']=float(csd[k,task['target_style_id']])
        metrics['reference']=({'path':str(ref_path),'sha256':ref_sha,'id':ref_meta['stem']}
                              if ref_path is not None else
                              {'path':str(style_path),'sha256':ref_sha,'id':None,'status':'original reference mapping unresolved'})
        rows.append(dict(task_id=task['task_id'],src_stem=task['source_stem'],metrics=metrics))
        write(dest/'per_task.json',dict(rows=rows,n=len(rows)))
        progress('A3_scoring',len(rows),150,started,completed_before=completed_before,
                 monotonic_started=monotonic_started)
    summary = {}
    for arm in sorted({a for r in rows for a in r['metrics']}):
        sub=[r for r in rows if arm in r['metrics']]
        summary[arm]=dict(n=len(sub),metrics={})
        for metric in ('dino_c','lpips','gray_ssim','target_top1'):
            values=[r['metrics'][arm][metric] for r in sub]
            summary[arm]['metrics'][metric]=bootstrap_source_ci(values,[r['src_stem'] for r in sub],n_boot=2000,seed=20261129)
        summary[arm]['c_p10']=float(np.percentile([r['metrics'][arm]['dino_c'] for r in sub],10))
        summary[arm]['lpips_p90']=float(np.percentile([r['metrics'][arm]['lpips'] for r in sub],90))
    write(dest/'summary.json', summary)
    write(OUT/'progress.json',dict(stage='A3_complete',completed=len(rows),total=150,
                                   updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))


def generate_v36():
    import numpy as np
    import torch
    from exp.v36_art_foundation.models import FoundationPCoreNet, StyleMLPEncoder
    from exp.v36_art_foundation.eval_v36 import reconstruct_reference_a3, sample_v36_ode
    from src.utils import load_s10_decoder
    from src.utils.raw_io import RawWriter
    from src.utils.protocol import EVAL_SEED
    tasks=same_tasks(read(ROOT/'eval_protocol/tasks_750.json')['tasks'])
    ckpath=V36_CKPT
    cache=V36_CACHE
    for path in (ckpath,cache/'v36_eval_assets.pt',cache/'v36_seen_train_priors.pt'):
        if not path.is_file(): raise FileNotFoundError(path)
    contract={'checkpoint':sha(ckpath),'eval_assets':sha(cache/'v36_eval_assets.pt'),
        'priors':sha(cache/'v36_seen_train_priors.pt'),'tasks':sha(ROOT/'eval_protocol/tasks_750.json'),
        'method':'P2 I2 reference A3; same source=reference; tau0 in .35/.50/.65/.80; wj=3.8,wc=1.6,steps=6; EVAL_SEED'}
    p2_dir=SAME_DIR/'v36'
    if (p2_dir/'contract.json').exists(): assert read(p2_dir/'contract.json')==contract,'V36 resume contract changed'
    write(p2_dir/'contract.json',contract)
    assets=torch.load(cache/'v36_eval_assets.pt',map_location='cpu',weights_only=False)
    priors=torch.load(cache/'v36_seen_train_priors.pt',map_location='cpu',weights_only=False)
    from exp.v18 import tasks_and_sources
    original,all_z,_=tasks_and_sources()
    canonical=read(ROOT/'eval_protocol/tasks_750.json')['tasks']
    if [t['task_id'] for t in original] != [t['task_id'] for t in canonical]:
        raise ValueError('V36 source-latent order differs from canonical test750')
    zc=all_z
    qall=assets['q32_750']; yall=assets['y16_750']; refs=assets['refs150']
    byid={t['task_id']:i for i,t in enumerate(read(ROOT/'eval_protocol/tasks_750.json')['tasks'])}
    eps750=torch.randn((750,4,64,64),generator=torch.Generator().manual_seed(EVAL_SEED))
    ck=torch.load(ckpath,map_location='cpu',weights_only=False)
    pcore=FoundationPCoreNet(base_dim=208,style_dim=256,cond_dim=384,use_gamma=True,
        normalize_style=True,per_layer_adagn=True,use_checkpoint=False)
    pcore.load_state_dict(ck['pcore_ema'],strict=True)
    stat_mean,stat_std=priors['stat_mean'],priors['stat_std']
    style=StyleMLPEncoder(1561,512,256,stat_mean,stat_std)
    style.load_state_dict(ck['style_enc_ema'],strict=True)
    pcore,style=pcore.cuda().eval(),style.cuda().eval()
    e_refs=style(refs['stat_1561'].float().cuda()).float().cpu()
    del ck,style; torch.cuda.empty_cache()
    dec=load_s10_decoder('cuda')
    started=time.monotonic();done=[]
    for tau in TAUS:
        name=f'v36_t{int(tau*100):02d}';rd=p2_dir/name
        if (rd/'meta.json').exists():
            meta=read(rd/'meta.json');ids=[x for b in meta['batches'] for x in b['ids']]
            if len(ids)!=150 or len(set(ids))!=150: raise ValueError(f'Incomplete existing arm: {name}')
            done.append(name); continue
        writer=RawWriter(name,p2_dir,kind='paper_evidence_r3_same150_v36',expected_tasks=150)
        writer.path=rd;ti=0;bs=8
        for st in range(0,150,bs):
            ed=min(150,st+bs);subset=tasks[st:ed];ids=torch.tensor([byid[t['task_id']] for t in subset])
            original_ids=[byid[t['task_id']] for t in subset]
            rids=torch.tensor([int(original[i]['target_style_id'])*30+(i%30) for i in original_ids],dtype=torch.long)
            z=zc[ids].float().cuda();zr=refs['z_ref'][rids].float().cuda()
            zstart=reconstruct_reference_a3(z,zr,priors,mode='I2')
            q=qall[ids].float().cuda();y=yall[ids].float().cuda();eps=eps750[ids].float().cuda();es=e_refs[rids].cuda()
            with torch.inference_mode(): zo=sample_v36_ode(pcore,zstart,y,q,es,eps,tau0=tau,steps=6,wj=3.8,wc=1.6,device='cuda')
            from src.utils import decode_s10
            rgb=decode_s10(dec,zo,batch=8,output_cpu=True).clamp(0,1)
            writer.append([t['task_id'] for t in subset],rgb);ti=ed
            progress(name,ti,150,time.time(),monotonic_started=started)
        writer.finish(contract=contract,tau0=tau,task_ids=[t['task_id'] for t in tasks])
        done.append(name); del writer; torch.cuda.empty_cache()
    write(p2_dir/'generation_complete.json',{'arms':done,'n_per_arm':150,'contract':contract})


def score_v36():
    import numpy as np,torch
    from PIL import Image
    from src.utils import FeatureStack,decode_s10,load_s10_decoder
    from src.eval.metrics import bootstrap_source_ci
    from src.utils._local_eval_refs import load_dino_model
    tasks=same_tasks(read(ROOT/'eval_protocol/tasks_750.json')['tasks']);dest=SAME_DIR/'v36'
    stack=FeatureStack('cuda');dec=load_s10_decoder('cuda');dino_model=load_dino_model('cuda')
    source=torch.load(SOURCE_FEATURES,map_location='cpu',weights_only=False);src_dino={s:source['dino'][i].float() for i,s in enumerate(source['stems'])}
    manifest=ROOT/'docs/baseline/StyleGallery/sg750_manifest.csv'
    with manifest.open(encoding='utf-8-sig',newline='') as fp: sg_by_id={r['task_id']:r for r in csv.DictReader(fp)}
    ref_records=read(ROOT/'eval_protocol/references_v1.json')['references']
    refs_by_style={s:rows for s,rows in ref_records.items()};ref_features={}
    for style,records in refs_by_style.items():
        ims=[Image.open(ROOT/x['rel_path']).convert('RGB').resize((512,512),Image.Resampling.BICUBIC) for x in records]
        f=stack.extract(ims,batch=8)
        ref_features[style]={'dino':F.normalize(torch.as_tensor(f['dino']).float(),dim=-1).cpu().numpy(),'csd':np.asarray(f['csd'])}
    rows_by_tau={}
    for tau in TAUS:
        name=f'v36_t{int(tau*100):02d}';rd=dest/name
        if (rd/'score.json').exists():
            rows_by_tau[tau]=read(rd/'score.json')['rows'];continue
        meta=read(rd/'meta.json');items=[]
        for b in meta['batches']:
            pl=torch.load(rd/b['file'],map_location='cpu',weights_only=False)
            items.extend(zip(pl['ids'],pl['z_final']))
        if len(items)!=150: raise ValueError(f'{name} incomplete')
        current=[];started=time.monotonic()
        style_contracts={}
        original,_,_=__import__('exp.v18',fromlist=['tasks_and_sources']).tasks_and_sources()
        index_by_id={t['task_id']:i for i,t in enumerate(original)}
        for task in tasks:
            if task['task_id'] not in {tid for tid,_ in items}:continue
            idx=index_by_id[task['task_id']];correct=int(original[idx]['target_style_id'])*30+(idx%30)
            sg=Path(sg_by_id[task['task_id']]['style_paths'].split(';')[0]);sg_hash=sha(sg)
            records=refs_by_style[task['target_style']]
            samehash=next((k for k,r in enumerate(records) if r['sha256']==sg_hash),None)
            if samehash is None:raise ValueError(f'Fixed SG reference has no exact V36 reference hash: {sg}')
            style_contracts[task['task_id']]={'v36_index':correct,'sg_ref_index':samehash,'match':samehash==correct%30,'sg_ref_id':records[samehash]['stem'],'sg_ref_sha256':sg_hash}
        for i,(tid,z) in enumerate(items):
            t=next(t for t in tasks if t['task_id']==tid);rgb=decode_s10(dec,z[None].float().cuda(),batch=1,output_cpu=True).clamp(0,1)
            arr=(rgb[0].permute(1,2,0).numpy()*255).round().astype('uint8');im=Image.fromarray(arr)
            refinfo=style_contracts[tid];reference=refs_by_style[t['target_style']][refinfo['sg_ref_index']]
            refimg=Image.open(ROOT/reference['rel_path']).convert('RGB').resize((512,512),Image.Resampling.BICUBIC)
            with torch.inference_mode():
                f=stack.extract([im,refimg],batch=1);lp=stack.lpips_vs(torch.from_numpy(arr.copy()).permute(2,0,1)[None],torch.from_numpy(np.asarray(refimg).copy()).permute(2,0,1)[None].float()/255,batch=1)
            generated_dino=F.normalize(torch.as_tensor(f['dino']).float(),dim=-1).cpu().numpy()
            cs=np.asarray(f['csd'])[0];sid=t['target_style_id']
            current.append({'task_id':tid,'src_stem':t['source_stem'],'source_artist':t['source_stem'],'is_cross':False,'tau0':tau,'start_mode':'I2',
                **refinfo,'inst_dino_s':float(generated_dino[0]@generated_dino[1]),'inst_csd':float(cs[sid]),
                'bank_dino_s':float(max(generated_dino[0]@ref_features[t['target_style']]['dino'].T)),
                'dino_c':float(generated_dino[0]@src_dino[t['source_stem']].numpy()),'lpips':float(lp[0]),
                'target_top1':int(cs.argmax()==sid),'target_margin':float(cs[sid]-np.delete(cs,sid).max()),
                'output_sha256':hashlib.sha256(arr.tobytes()).hexdigest()})
            progress(name,i+1,150,time.time(),monotonic_started=started)
        write(rd/'score.json',{'tau0':tau,'n':len(current),'rows':current,'reference_contract_matches':sum(r['match'] for r in current),'reference_contract_mismatches':sum(not r['match'] for r in current)})
        rows_by_tau[tau]=current
    arms=[]
    for tau,rows in rows_by_tau.items():
        metrics={}
        for m in ('dino_c','inst_dino_s','inst_csd','bank_dino_s','lpips','target_top1','target_margin'):
            metrics[m]=bootstrap_source_ci([r[m] for r in rows],[r['src_stem'] for r in rows],n_boot=2000,seed=20261129)
        arms.append({'tau0':tau,'n':len(rows),'metrics':metrics,'reference_contract_matches':sum(r['match'] for r in rows),'reference_contract_mismatches':sum(not r['match'] for r in rows)})
    write(dest/'same150_index.json',{'protocol':'same test task IDs; fixed V36 I2; source-cluster bootstrap; no cross-branch interpolation','arms':arms})


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['reconstruct','score'],required=True)
    a=ap.parse_args()
    os.environ.setdefault('HF_HUB_OFFLINE','1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    os.environ.setdefault('TORCH_HOME',str(ROOT.parent/'eval_cache/torch'))
    os.environ.setdefault('WEAVE_EVAL_CACHE_ROOT',str(ROOT.parent/'eval_cache'))
    for key in ('PYTORCH_CUDA_ALLOC_CONF','PYTORCH_ALLOC_CONF'): os.environ.pop(key,None)
    if a.stage=='reconstruct': reconstruct()
    else: score()


if __name__=='__main__': main()
