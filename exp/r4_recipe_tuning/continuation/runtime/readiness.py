"""Serial precomputation before continuation: real endpoint parity and raw input gap."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
from pathlib import Path
import time
import torch
from exp.r4_recipe_tuning.checkpoint import atomic_json
from exp.r4_recipe_tuning.continuation.runtime.assets import configured_paths,cpu_load,build_raw_condition_cache
from exp.r4_recipe_tuning.continuation.runtime.diagnostics import cpu_teacher_audit,feature_gradient_parity
from src.utils.runtime import REPO

def prepare(root:Path,output:Path):
    output.mkdir(parents=True,exist_ok=True); paths=configured_paths(root)
    start=time.time()
    teacher_path=output/'teacher_bands.json'
    if not teacher_path.exists(): atomic_json(teacher_path,cpu_teacher_audit(root))
    parity_path=output/'endpoint_gradient_parity.json'
    if not parity_path.exists():
        try:
            parity=feature_gradient_parity(root,device='cuda:0')
        except Exception as exc:
            parity={'passed':False,'error':f'{type(exc).__name__}: {exc}','scope':'feature-parity execution failed; preserve for repair'}
        atomic_json(parity_path,parity)
        print('ENDPOINT_PARITY',parity.get('passed'),parity.get('error',''),flush=True)
    raw_path=paths['raw_condition_cache']
    if not raw_path.exists():
        raw_path.parent.mkdir(parents=True,exist_ok=True)
        built=build_raw_condition_cache(root,raw_path,device='cuda:0',batch_size=16)
        atomic_json(output/'raw_build.json',built)
    raw=cpu_load(raw_path); train=cpu_load(paths['ccf_pool'])['train']
    stiefel=cpu_load(paths['cnx_stiefel'])
    gen=torch.Generator().manual_seed(20261129)
    selected=torch.randperm(len(train['ids']),generator=gen)[:300]
    rec_c=train['c_64'][selected].float(); raw_c=raw['c64'][selected].float()
    rec_q=stiefel['train']['q32'][selected].float().flatten(1); raw_q=raw['q32'][selected].float().flatten(1)
    c_relative=float((raw_c-rec_c).norm()/rec_c.norm().clamp_min(1e-12))
    q_cos=float(torch.nn.functional.cosine_similarity(raw_q,rec_q,dim=1).mean())
    # Predeclared exploratory threshold, not an independently validated benefit.
    diagnostic={'passed':c_relative>.10 or q_cos<.98,'supported':c_relative>.10 or q_cos<.98,
      'scope':'fixed 300 training sources; raw/rec conditions only; not teacher replacement or quality',
      'rows':selected.tolist(),'c64_relative_l2':c_relative,'q32_mean_cosine':q_cos,
      'thresholds':{'c64_relative_l2_above':.10,'q32_cosine_below':.98},
      'raw_condition_cache':str(raw_path),'observed_utc':datetime.now(timezone.utc).isoformat()}
    atomic_json(output/'raw_domain_gap.json',diagnostic)
    atomic_json(output/'preparation_timing.json',{'elapsed_sec':time.time()-start,'original_budget_not_reset':True})
    print('RAW_DOMAIN_GAP',diagnostic,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--root',type=Path,default=REPO)
    parser.add_argument('--output',type=Path,required=True); args=parser.parse_args()
    torch.set_num_threads(4); prepare(args.root.resolve(),args.output.resolve())
if __name__=='__main__': main()
