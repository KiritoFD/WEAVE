"""S1 A3: real-pixel Identity and frozen A0 -> S10 reconstruction, once."""
import argparse
import csv
import gc
import hashlib
import os
import time
from pathlib import Path

from .common import OUT, ROOT, read, rgb01, same_tasks, sha, write


def progress(stage, completed, total, started):
    seconds = (time.time() - started) / max(1, completed)
    row = dict(stage=stage, completed=completed, total=total, updated_epoch=time.time(),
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
    dest = OUT/'same150'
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
        progress('A3_reconstruction', i+1, 150, started)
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
    dest = OUT/'same150'
    rows = read(dest/'per_task.json')['rows'] if (dest/'per_task.json').exists() else []
    seen = {r['task_id'] for r in rows}
    manifest = ROOT/'docs/baseline/StyleGallery/sg750_manifest.csv'
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        sgmap = {r['task_id']: (i,r) for i,r in enumerate(csv.DictReader(f))}
    sgroot = ROOT.parent/'StyleGallery_src/StyleGallery-main/sg750_run'
    started = time.time()
    for i,task in enumerate(tasks):
        if task['task_id'] in seen:
            continue
        paths = dict(identity=dest/'sources'/f'{i:03d}.png', reconstruction=dest/'reconstruction'/f'{i:03d}.png')
        j,_ = sgmap[task['task_id']]
        sg = sgroot/f"{j:04d}_{hashlib.sha256(task['task_id'].encode()).hexdigest()[:10]}.png"
        if sg.exists(): paths['StyleGallery'] = sg
        images = [Image.open(p).convert('RGB') for p in paths.values()]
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
        rows.append(dict(task_id=task['task_id'],src_stem=task['source_stem'],metrics=metrics))
        write(dest/'per_task.json',dict(rows=rows,n=len(rows)))
        progress('A3_scoring',len(rows),150,started)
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
    write(OUT/'progress.json',dict(stage='A3_complete',completed=len(rows),total=150,updated_epoch=time.time()))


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
