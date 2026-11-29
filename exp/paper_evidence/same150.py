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
    from src.utils import FeatureStack, reference_bank
    from src.eval.metrics import bootstrap_source_ci
    tasks = same_tasks(read(ROOT/'eval_protocol/tasks_750.json')['tasks'])
    stack = FeatureStack('cuda')
    ref_dino=[x for x in reference_bank('cuda')['dino']]
    ref_stems={s:{r['stem'] for r in rs} for s,rs in read(ROOT/'eval_protocol/references_v1.json')['references'].items()}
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
    sgref_cache={}
    for s,records in official.items():
        for rec in records:
            sgref_cache[rec['sha256']]=ROOT/rec['rel_path']
    started = time.time()
    monotonic_started = time.monotonic()
    completed_before = len(rows)
    row_index={r['task_id']:i for i,r in enumerate(rows)}
    for i,task in enumerate(tasks):
        paths = dict(identity=dest/'sources'/f'{i:03d}.png', reconstruction=dest/'reconstruction'/f'{i:03d}.png')
        j,_ = sgmap[task['task_id']]
        sg = sgroot/f"{j:04d}_{hashlib.sha256(task['task_id'].encode()).hexdigest()[:10]}.png"
        if sg.exists(): paths['StyleGallery'] = sg
        images = [Image.open(p).convert('RGB') for p in paths.values()]
        style_path=Path(sgmap[task['task_id']][1]['style_paths'].split(';')[0])
        if not style_path.is_absolute(): style_path=ROOT/style_path
        ref_sha=sha(style_path)
        ref_meta=official_by_hash.get(ref_sha) or official_by_stem.get(style_path.stem)
        ref_path=sgref_cache.get(ref_sha)
        if ref_path is None:
            ref_path=Path(sgmap[task['task_id']][1]['style_paths'].split(';')[0])
            if not ref_path.is_absolute():ref_path=ROOT/ref_path
            if not ref_path.is_file():raise FileNotFoundError(f'Original SG reference not accessible: {ref_path}')
            ref_status='original SG reference verified by live SHA; reference_v1 byte hash differs'
        else:ref_status='matched reference_v1 byte SHA'
        with Image.open(ref_path) as refim:images.append(refim.convert('RGB'))
        arrays = [np.array(im) for im in images]
        u8 = torch.stack([torch.from_numpy(a.copy()).permute(2,0,1) for a in arrays])
        with torch.inference_mode():
            feats = stack.extract(images,batch=1)
            lp = stack.lpips_vs(u8, rgb01(u8[:1]).expand(len(u8),-1,-1,-1),batch=1).cpu().numpy()
        assert abs(float(lp[0])) < 1e-5, 'Identity LPIPS failed'
        dino = F.normalize(torch.as_tensor(feats['dino']).float(),dim=1).cpu().numpy()
        csd_features = np.asarray(feats['csd'])
        csd = csd_features @ np.asarray(stack.csd_prototypes).T
        csd_unit = csd_features / np.linalg.norm(csd_features, axis=1, keepdims=True).clip(1e-12)
        metrics = {}
        gray = np.array(images[0].convert('L'))
        for k,(arm,p) in enumerate(paths.items()):
            sid=int(task['target_style_id'])
            bank_sim=dino[k] @ ref_dino[sid].detach().cpu().numpy().T
            if task['source_stem'] in ref_stems[task['target_style']]:
                ref_records=read(ROOT/'eval_protocol/references_v1.json')['references'][task['target_style']]
                for ri,record in enumerate(ref_records):
                    if record['stem']==task['source_stem']:bank_sim[ri]=-1e9
            metrics[arm] = dict(dino_c=float(dino[k]@dino[0]), lpips=float(lp[k]),
                bank_dino_s=float(np.max(bank_sim)),
                gray_ssim=float(structural_similarity(gray, np.array(images[k].convert('L')),data_range=255)),
                target_top1=int(csd[k].argmax()==task['target_style_id']), output_sha256=sha(p))
            if ref_path is not None:
                metrics[arm]['inst_dino_s']=float(dino[k]@dino[-1])
                metrics[arm]['inst_csd']=float(csd_unit[k] @ csd_unit[-1])
        metrics['reference']=({'path':str(ref_path),'sha256':sha(ref_path),'id':ref_meta['stem'] if ref_meta else ref_path.stem,'status':ref_status}
                              if ref_path is not None else
                              {'path':str(style_path),'sha256':ref_sha,'id':None,'status':'original SG reference accessible' if ref_path is not None else 'original reference mapping unresolved'})
        item=dict(task_id=task['task_id'],src_stem=task['source_stem'],source_style=task['source_style'],target_style=task['target_style'],is_cross=task['is_cross'],metrics=metrics)
        if task['task_id'] in row_index:rows[row_index[task['task_id']]]=item
        else:row_index[task['task_id']]=len(rows);rows.append(item)
        write(dest/'per_task.json',dict(rows=rows,n=len(rows)))
        progress('A3_scoring',len(rows),150,started,completed_before=completed_before,
                 monotonic_started=monotonic_started)
    summary = {}
    for arm in sorted({a for r in rows for a in r['metrics'] if isinstance(r['metrics'][a],dict) and 'dino_c' in r['metrics'][a]}):
        sub=[r for r in rows if arm in r['metrics'] and isinstance(r['metrics'][arm],dict) and 'dino_c' in r['metrics'][arm]]
        summary[arm]=dict(n=len(sub),metrics={})
        for metric in ('dino_c','dino_s','inst_dino_s','inst_csd','lpips','gray_ssim','target_top1'):
            if not all(metric in r['metrics'][arm] for r in sub):continue
            values=[r['metrics'][arm][metric] for r in sub]
            summary[arm]['metrics'][metric]=bootstrap_source_ci(values,[r['src_stem'] for r in sub],n_boot=2000,seed=20261129)
        summary[arm]['c_p10']=float(np.percentile([r['metrics'][arm]['dino_c'] for r in sub],10))
        summary[arm]['lpips_p90']=float(np.percentile([r['metrics'][arm]['lpips'] for r in sub],90))
    write(dest/'summary.json', summary)
    write(OUT/'progress.json',dict(stage='A3_complete',completed=len(rows),total=150,
                                   updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['reconstruct','score'],required=True)
    a=ap.parse_args()
    os.environ.setdefault('HF_HUB_OFFLINE','1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    os.environ.setdefault('TORCH_HOME',str(ROOT.parent/'eval_cache/torch'))
    os.environ.setdefault('WEAVE_EVAL_CACHE_ROOT',str(ROOT.parent/'eval_cache'))
    for key in ('PYTORCH_CUDA_ALLOC_CONF','PYTORCH_ALLOC_CONF'): os.environ.pop(key,None)
    if a.stage=='reconstruct': reconstruct()
    elif a.stage=='score': score()
    elif a.stage=='v36-generate': generate_v36()
    else: score_v36()


if __name__=='__main__': main()
