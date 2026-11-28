"""Frozen V36 / StyleGallery comparison with the same original references.

Each completed generation batch is durable and resumable. This A3 extension is
the same-style 150 control set; matched reference instances come from original RGB.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import time
from pathlib import Path

from .common import ROOT, OUT, read, sha, write, same_tasks

DEST = Path(os.environ.get('WEAVE_MATCHED_ONE_DEST', str(ROOT / 'runs/paper_evidence_r3/matched_one')))
TAUS = (.35, .50, .65, .80)
STYLES = ('Early_Renaissance', 'Impressionism', 'Minimalism', 'Rococo', 'Ukiyo_e')


def _canonical(im):
    from PIL import Image
    try:
        im.draft('RGB',(768,768))
    except Exception:
        pass
    im=im.convert('RGB')
    w,h=im.size
    if w!=h:
        side=min(w,h)
        im=im.crop(((w-side)//2,(h-side)//2,(w+side)//2,(h+side)//2))
    return im.resize((512,512),Image.Resampling.BILINEAR)


def local_path(value):
    """Resolve only a known repository-relative suffix of archived paths."""
    p = Path(value)
    if p.is_file():
        return p
    text = str(value).replace('\\', '/')
    for marker in ('/WEAVE/', 'WEAVE/'):
        if marker in text:
            candidate = ROOT / text.split(marker, 1)[1]
            if candidate.is_file():
                return candidate
            return candidate
    return p


def input_contract(*, validate_paths=True, full_test750=False):
    all_tasks = read(ROOT / 'eval_protocol/tasks_750.json')['tasks']
    tasks = all_tasks if full_test750 else same_tasks(all_tasks)
    task_ids={t['task_id'] for t in tasks}
    with (ROOT / 'docs/baseline/StyleGallery/sg750_manifest.csv').open(
            encoding='utf-8-sig', newline='') as fp:
        sg_all = {r['task_id']: r for r in csv.DictReader(fp)}
    sg={tid:sg_all[tid] for tid in task_ids}
    expected=750 if full_test750 else 150
    if len(tasks) != expected or len(sg) != expected or set(sg) != task_ids:
        raise ValueError(f'Expected canonical task set of {expected} rows')
    refs = {}
    for task in tasks:
        row = sg[task['task_id']]
        paths = row['style_paths'].split(';')
        if len(paths) != 1:
            raise ValueError('Matched-One requires one original reference per task')
        ref = local_path(paths[0])
        if validate_paths and not ref.is_file():
            raise FileNotFoundError(f'SG reference unavailable at canonical path: {ref}')
        style = task['target_style']
        if style in refs and refs[style] != ref:
            raise ValueError('Expected SG fixed reference per movement')
        refs[style] = ref
    return tasks, sg, refs


def progress(stage, completed, total, started, before=0):
    elapsed = time.monotonic() - started
    rate = elapsed / max(1, completed - before)
    status = dict(stage=stage, completed=completed, total=total,
                  sec_per_image=rate, eta_seconds=rate * (total-completed),
                  updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    write(DEST / 'progress.json', status)
    print(status, flush=True)


def generate(batch=4, limit=150, resume=False, full_test750=False):
    import numpy as np
    import torch
    from PIL import Image
    from diffusers import AutoencoderKL
    from exp.v18 import tasks_and_sources
    from exp.v35_cleave_one.style_features import ConvNeXtExplicitAndPatchBackbone
    from exp.v36_art_foundation.eval_v36 import (
        load_v36_models, reconstruct_reference_a3, sample_v36_ode)
    from src.utils import decode_s10, load_s10_decoder
    from src.utils.protocol import EVAL_SEED
    from src.utils.raw_io import RawWriter

    tasks, sg, refs = input_contract(full_test750=full_test750)
    total=len(tasks)
    paths = dict(checkpoint=ROOT/'runs/v36_art_foundation/checkpoints/v36_main_p2_final.pt',
                 eval_assets=ROOT/'runs/v36_art_foundation/cache/v36_eval_assets.pt',
                 priors=ROOT/'runs/v36_art_foundation/cache/v36_seen_train_priors.pt',
                 source_latents=ROOT/'runs/v9_local_4070/cache/n2c_z.pt',
                 a0=ROOT/'runs/a0/a0_encoder_only.pt',
                 decoder=ROOT/'deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt',
                 tasks=ROOT/'eval_protocol/tasks_750.json')
    contract = {k: sha(p) for k, p in paths.items()}
    full_tasks=read(ROOT/'eval_protocol/tasks_750.json')['tasks']
    full_index={t['task_id']:i for i,t in enumerate(full_tasks)}
    contract.update(references={s: dict(id=p.stem, sha256=sha(p)) for s,p in refs.items()},
                    task_ids=[t['task_id'] for t in tasks],
                    original_task_indices={t['task_id']:full_index[t['task_id']] for t in tasks},
                    reference_rel_paths={s:p.relative_to(ROOT).as_posix() for s,p in refs.items()},
                    preprocess='RGB center-crop square; resize512 BILINEAR; RGB01',
                    configuration=dict(start='I2', wj=3.8, wc=1.6, steps=6,
                                       gamma=.85, seed=EVAL_SEED, taus=TAUS),
                    evaluation_set='test750' if full_test750 else 'same150',
                    noise='CPU torch.randn canonical test750 order, then subset by original task index',
                    source_pixel_hashes={t['task_id']:t['source_sha256'] for t in tasks})
    # JSON round-trip normalizes tuples before comparing a resumed run.
    contract = json.loads(json.dumps(contract))
    cp = DEST/'contract.json'
    if cp.exists() and read(cp) != contract:
        raise ValueError('Matched-One input contract changed; refusing cache reuse')
    write(cp, contract)
    refcache = DEST/'reference_conditions.pt'
    if refcache.exists():
        rc = torch.load(refcache, map_location='cpu', weights_only=False)
        if rc['contract'] != contract:
            raise ValueError('Reference feature contract changed')
    elif (ROOT/'runs/paper_evidence_r3/matched_one/reference_conditions.pt').is_file():
        # Same 5 original RGB references and same frozen A0/ConvNeXt contracts;
        # evaluation task scope differs, reference feature tensors do not.
        source_cache=torch.load(ROOT/'runs/paper_evidence_r3/matched_one/reference_conditions.pt',map_location='cpu',weights_only=False)
        old=source_cache['contract']
        for key in ('references','reference_rel_paths','preprocess'):
            if old.get(key)!=contract.get(key):raise ValueError(f'Reusable reference cache mismatch: {key}')
        rc=dict(source_cache);rc['contract']=contract
        refcache.parent.mkdir(parents=True,exist_ok=True)
        torch.save(rc,refcache.with_suffix('.tmp'));refcache.with_suffix('.tmp').replace(refcache)
    else:
        ims = []
        for style_name in STYLES:
            with Image.open(refs[style_name]) as im:
                ims.append(_canonical(im))
        rgb = torch.stack([torch.from_numpy(np.array(im)).permute(2,0,1) for im in ims]).float()/255
        cfg = read(ROOT/'deliver/checkpoints/sd0_vae/config.json')
        a0 = AutoencoderKL.from_config(cfg).cuda().eval().half()
        state = torch.load(paths['a0'],map_location='cpu',weights_only=False)['state_dict']
        result = a0.load_state_dict(state, strict=False)
        if any(k.startswith(('encoder.','quant_conv.')) for k in result.missing_keys):
            raise ValueError('Incomplete frozen A0 encoder')
        with torch.inference_mode():
            zref = torch.cat([a0.encode((x.cuda().half()*2-1)).latent_dist.mean.cpu().float()*.18215
                              for x in rgb.split(1)])
        del a0, state
        gc.collect(); torch.cuda.empty_cache()
        backbone = ConvNeXtExplicitAndPatchBackbone('cuda').eval()
        from src.utils.runtime import bf16_autocast
        with torch.inference_mode(), bf16_autocast('cuda'):
            stat = torch.cat([backbone.extract_stat_1561(x.cuda()).float().cpu() for x in rgb.split(1)])
        del backbone
        gc.collect(); torch.cuda.empty_cache()
        rc = dict(contract=contract,z_ref=zref,stat_1561=stat)
        refcache.parent.mkdir(parents=True,exist_ok=True)
        torch.save(rc,refcache.with_suffix('.tmp'))
        refcache.with_suffix('.tmp').replace(refcache)
    original, zsrc, cache = tasks_and_sources()
    if [t['task_id'] for t in original] != [t['task_id'] for t in full_tasks]:
        raise ValueError('Cached source latent task order differs from canonical test750')
    if [str(x) for x in cache.get('task_ids',[])] != [t['task_id'] for t in original]:
        raise ValueError('Latent cache lacks matching canonical task_ids')
    indices=torch.tensor([full_index[t['task_id']] for t in tasks],dtype=torch.long)
    assets = torch.load(paths['eval_assets'],map_location='cpu',weights_only=False)
    pcore, style, priors = load_v36_models(paths['checkpoint'], 'cuda')
    with torch.inference_mode():
        es = style(rc['stat_1561'].cuda().float()).cpu()
    del style
    decoder = load_s10_decoder('cuda')
    eps = torch.randn(zsrc.shape,generator=torch.Generator().manual_seed(EVAL_SEED))
    manifest = []
    for i,t in enumerate(tasks):
        src = ROOT / t['source_rel_path']
        if sha(src) != t['source_sha256']:
            raise ValueError(f'Source hash mismatch: {t["task_id"]}')
        ref = refs[t['target_style']]
        with Image.open(ref) as im:
            canonical_sha = hashlib.sha256(_canonical(im).tobytes()).hexdigest()
        manifest.append(dict(task_id=t['task_id'],original_task_index=full_index[t['task_id']],source_id=t['source_stem'],
            source_rgb_sha256=t['source_sha256'],ref_id=ref.stem,
            ref_rel_path=ref.relative_to(ROOT).as_posix(),ref_original_sha256=sha(ref),canonical_rgb_sha256=canonical_sha,
            preprocess_id=contract['preprocess'],target_style=t['target_style']))
    (DEST/'matched_one_manifest.jsonl').write_text(
        '\n'.join(json.dumps(r,ensure_ascii=False) for r in manifest)+'\n',encoding='utf-8')
    complete_arms=[]
    for tau in TAUS:
        name = f'Matched_One_{int(tau*100):02d}'
        writer = RawWriter(name, DEST/'raw', kind='r3_matched_reference_test750' if full_test750 else 'r3_matched_reference_same150', expected_tasks=total)
        mp = writer.path/'meta.json'
        if mp.exists():
            meta = read(mp)
            ids = [tid for b in meta['batches'] for tid in b['ids']]
            if ids != [t['task_id'] for t in tasks[:len(ids)]]:
                raise ValueError('Resume IDs/order changed')
            recorded=meta.get('contract') or (meta.get('batches') or [{}])[0].get('contract')
            if recorded is not None and recorded != contract:
                raise ValueError('Raw batch contract changed')
            for b in meta['batches']:
                if not (writer.path/b['file']).is_file():
                    raise FileNotFoundError(writer.path/b['file'])
            if not resume and ids:
                raise RuntimeError(f'{name} already has durable batches; pass --resume to continue')
            writer.batches,writer.n = meta['batches'],len(ids)
        before = writer.n
        started = time.monotonic()
        for st in range(before,min(limit,total),batch):
            ed = min(st+batch,min(limit,total))
            tids = torch.tensor([t['target_style_id'] for t in tasks[st:ed]])
            full_ids=indices[st:ed]
            with torch.inference_mode():
                start = reconstruct_reference_a3(zsrc[full_ids].cuda(),rc['z_ref'][tids].cuda(),priors,mode='I2')
                z = sample_v36_ode(pcore,start,assets['y16_750'][full_ids].cuda().float(),
                    assets['q32_750'][full_ids].cuda().float(),es[tids].cuda(),eps[full_ids].cuda(),
                    tau0=tau,steps=6,wj=3.8,wc=1.6,device='cuda')
                rgb = decode_s10(decoder,z,batch=batch,output_cpu=True).clamp(0,1)
            if not torch.isfinite(rgb).all() or not torch.isfinite(z).all():
                raise ValueError('Nonfinite V36 output')
            writer.append([t['task_id'] for t in tasks[st:ed]],rgb,z_final=z)
            writer.batches[-1]['contract']=contract
            writer.batches[-1]['tau0']=tau
            writer.batches[-1]['kind']=writer.kind
            writer.batches[-1]['arm']=name
            durable=dict(kind=writer.kind,arm=name,n_tasks=writer.n,decoder='S10',
                batches=writer.batches,contract=contract,tau0=tau,complete=writer.n==total)
            write(mp,durable)
            progress(name,ed,total,started,before)
        if writer.n==total:
            writer.finish(contract=contract,tau0=tau,complete=True)
            complete_arms.append(name)
        if writer.n<total:
            write(DEST/'progress.json',dict(stage='pilot_checkpoint',arm=name,completed=writer.n,
                total=total,remaining_arms=len(TAUS)-len(complete_arms),contract=contract))
            print(f'PILOT_CHECKPOINT {name} {writer.n}/{total}; resume with --limit {total}',flush=True)
            return
    if len(complete_arms)==len(TAUS):
        write(DEST/'generation_complete.json',dict(arms=complete_arms,n_per_arm=total,evaluation_set='test750' if full_test750 else 'same150',contract=contract))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',choices=['generate','score'],required=True)
    ap.add_argument('--batch',type=int,default=4)
    ap.add_argument('--limit',type=int,default=150,help='Pilot checkpoint after N tasks of the current arm; resume at 150')
    ap.add_argument('--resume',action='store_true',help='Reuse verified batch prefix and continue from its exact task IDs')
    ap.add_argument('--full-test750',action='store_true',help='Use canonical Cross600+Same150 tasks for the S2 continuation')
    a=ap.parse_args()
    total=750 if a.full_test750 else 150
    if a.batch<1 or not 1<=a.limit<=total:
        ap.error(f'batch >= 1 and 1 <= limit <= {total} required')
    for key in ('PYTORCH_CUDA_ALLOC_CONF','PYTORCH_ALLOC_CONF'):
        os.environ.pop(key,None)
    if a.stage=='generate':
        generate(a.batch,a.limit,a.resume,a.full_test750)
    else:
        from .scoring import score_matched
        score_matched(a.full_test750)


if __name__=='__main__':
    main()
