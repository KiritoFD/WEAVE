"""R3 F7 NS10 deployment audit using the verified local V35 bundle."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import torch

from .common import ROOT,read,sha,write
OUT=ROOT/'runs/paper_audit/f7_3060/stiefel_ns10_audit.json'
BUNDLE=ROOT/'runs/deploy_bundle_v35'

@torch.no_grad()
def run(max_wikiart=500,batch_size=16):
 from PIL import Image
 from exp.deploy_v35.pipeline import make_optimized_pipeline
 from exp.v21.stiefel_ref_cache import stiefel_polar_quotient
 start=time.monotonic()
 pipe=make_optimized_pipeline(BUNDLE,load_pcore=False,compile_mode='')
 fc=pipe.fast_cond.eval()
 tasks=read(ROOT/'eval_protocol/tasks_750.json')
 entries=[(f"test::{s['source_stem']}",ROOT/s['source_rel_path']) for s in tasks['sources']]
 wiki=ROOT/'datasets/wikiart_new_512'
 n_wiki=0
 if wiki.exists():
  files=sorted(p for p in wiki.rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png'))
  if files:
    # Deterministic exact cap avoids the floor-step occasionally selecting 501.
    ids=np.linspace(0,len(files)-1,min(max_wikiart,len(files)),dtype=np.int64)
    selected=[files[i] for i in ids]
  entries.extend((f'wikiart::{p.stem}',p) for p in selected)
  n_wiki=len(selected)
 gram_frob=[];gram_spec=[];svd_gram=[];cos=[];rmse=[];cond=[];outliers=[]
 eye=torch.eye(32,device='cuda',dtype=torch.float32)
 for st in range(0,len(entries),batch_size):
  part=entries[st:st+batch_size]; xs=[]
  for _,p in part:
   with Image.open(p) as im:
    arr=np.asarray(im.convert('RGB').resize((512,512),Image.Resampling.BICUBIC),dtype=np.float32)/255.
   xs.append(torch.from_numpy(arr).permute(2,0,1))
  rgb=torch.stack(xs).cuda()
  z=torch.zeros((len(part),4,64,64),device='cuda',dtype=torch.float32)
  _,g,q_ns,_=fc(rgb,z)
  q_svd=stiefel_polar_quotient(g.float(),pipe.w32_st)
  r_ns=q_ns.flatten(2).float()/16.;r_svd=q_svd.flatten(2).float()/16.
  fl=torch.bmm(fc.w32_t.unsqueeze(0).expand(len(part),-1,-1),g.flatten(2).float());fl-=fl.mean(-1,keepdim=True)
  singular=torch.linalg.svdvals(fl);ratio=(singular[:,0]/singular[:,-1].clamp_min(1e-8)).cpu().numpy()
  for i,(name,_) in enumerate(part):
   gn=r_ns[i]@r_ns[i].T-eye;gs=r_svd[i]@r_svd[i].T-eye
   gf=float(torch.linalg.matrix_norm(gn,ord='fro'));sp=float(torch.linalg.matrix_norm(gn,ord=2))
   sg=float(torch.linalg.matrix_norm(gs,ord='fro'))
   cv=float(torch.nn.functional.cosine_similarity(q_ns[i].flatten(),q_svd[i].flatten(),dim=0))
   er=float((q_ns[i]-q_svd[i]).square().mean().sqrt())
   gram_frob.append(gf);gram_spec.append(sp);svd_gram.append(sg);cos.append(cv);rmse.append(er);cond.append(float(ratio[i]))
   outliers.append((name,gf,sp,cv,float(ratio[i])))
  del rgb,z,g,q_ns,q_svd,r_ns,r_svd,fl,singular
  if st==0 or (st//batch_size)%10==0:print(f'NS10 {min(st+batch_size,len(entries))}/{len(entries)}',flush=True)
 def stats(x):
  a=np.asarray(x,dtype=np.float64)
  return {'mean':float(a.mean()),'p50':float(np.percentile(a,50)),'p95':float(np.percentile(a,95)),'p99':float(np.percentile(a,99)),'max':float(a.max())}
 outliers.sort(key=lambda x:-x[1])
 rep={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'protocol':'NS10 Newton-Schulz vs FP32 SVD on identical FP16 ConvNeXt feature inputs; no weights changed.','inputs':{'tasks_sha256':sha(ROOT/'eval_protocol/tasks_750.json'),'bundle_manifest_sha256':sha(BUNDLE/'manifest.json'),'n_test_sources':len(tasks['sources']),'n_wikiart_sample':n_wiki,'wikiart_sample_cap':max_wikiart,'batch_size':batch_size},'n_total':len(entries),'ns10_gram_frob_err':stats(gram_frob),'ns10_gram_spectral_err':stats(gram_spec),'svd_gram_frob_err_mean':float(np.mean(svd_gram)),'q16_cosine_vs_svd':{'mean':float(np.mean(cos)),'p05':float(np.percentile(cos,5)),'min':float(np.min(cos))},'q16_rmse_vs_svd':{'mean':float(np.mean(rmse)),'p95':float(np.percentile(rmse,95)),'max':float(np.max(rmse))},'sigma_ratio_s1_over_s32':stats(cond),'worst_5_outliers':[{'stem':n,'gram_frob':f,'gram_spec':s,'cos_vs_svd':c,'cond_ratio':r} for n,f,s,c,r in outliers[:5]],'elapsed_seconds':time.monotonic()-start}
 write(OUT,rep);print(json.dumps(rep,indent=2),flush=True);return rep
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('--max-wikiart',type=int,default=500)
 ap.add_argument('--batch-size',type=int,default=16)
 args=ap.parse_args()
 result=run(max_wikiart=args.max_wikiart,batch_size=args.batch_size)
 if args.max_wikiart and result['inputs']['n_wikiart_sample'] < args.max_wikiart:
  raise SystemExit(f"NS10 audit only sampled {result['inputs']['n_wikiart_sample']} WikiArt images; expected {args.max_wikiart}")
