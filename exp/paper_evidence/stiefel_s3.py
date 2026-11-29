"""R3 F7 NS10 deployment audit using the verified local V35 bundle."""
from __future__ import annotations
import argparse,json,time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch

from .common import ROOT,read,sha,write
OUT=ROOT/'runs/paper_audit/f7_3060/stiefel_ns10_audit.json'
BUNDLE=ROOT/'runs/deploy_bundle_v35'
FP32_OUT=OUT.with_name('stiefel_ns10_full_fp32_audit.json')
FP32_SESSION='cleave-r3-ns10-fp32'


def frozen_samples(audit, tasks, *, tasks_sha256, bundle_sha256):
 """Validate the original 150+500 list without selecting new images."""
 rows=audit.get('sample_manifest',[])
 if audit.get('n_total')!=650 or len(rows)!=650:
  raise ValueError('Require the original complete 650-row NS10 sample manifest')
 if audit.get('inputs',{}).get('tasks_sha256')!=tasks_sha256:
  raise ValueError('Frozen NS10 task hash changed')
 if audit['inputs'].get('bundle_manifest_sha256')!=bundle_sha256:
  raise ValueError('Frozen NS10 bundle hash changed')
 if len({r['id'] for r in rows})!=650 or len({r['path'] for r in rows})!=650:
  raise ValueError('Duplicate frozen sample ID or path')
 expected=[('test::'+s['source_stem'],s['source_rel_path'],s['source_sha256'])
           for s in tasks['sources']]
 if len(expected)!=150 or [(r['id'],r['path'],r['sha256']) for r in rows[:150]]!=expected:
  raise ValueError('Frozen test150 order, path, or image hash differs from canonical sources')
 if len(rows[150:])!=500 or any(not r['id'].startswith('wikiart::') for r in rows[150:]):
  raise ValueError('Require the original 500 WikiArt records after test150')
 for row in rows:
  p=Path(row['path'])
  if p.is_absolute() or '..' in p.parts or len(row.get('sha256',''))!=64:
   raise ValueError('Invalid frozen relative sample path or hash')
 return rows


def build_full_fp32_conditioner(bundle, tiny, *, device='cuda', loader=None, factory=None):
 """Reload original checkpoint bytes in FP32; never promote rounded FP16 weights."""
 if loader is None:
  from exp.deploy_v35.bundle import load_convnext_s3_from_file
  loader=load_convnext_s3_from_file
 if factory is None:
  from exp.deploy_v35.torch_opt import FastConditioner
  factory=FastConditioner
 cnx=loader(Path(bundle)/'convnext_tiny.pth',device=device,dtype=torch.float32)
 fc=factory(cnx,tiny['W_stiefel_cnx'].to(device).float(),
            torch.as_tensor(tiny['luma_proj']['w'],device=device).float(),
            torch.as_tensor(tiny['luma_proj']['b'],device=device).float(),
            cnx_fp16=False,use_exact_svd=True,ns_steps=10)
 if any(p.dtype!=torch.float32 for p in fc.stage3.parameters()):
  raise ValueError('Fresh exact feature baseline must retain checkpoint FP32 weights')
 return fc.to(device).eval().requires_grad_(False)


@contextmanager
def strict_fp32_math():
 """Disable TF32 as well as autocast for the full FP32 reference arithmetic."""
 old=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
      torch.get_float32_matmul_precision())
 torch.set_float32_matmul_precision('highest')
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cudnn.allow_tf32=False
 try:
  with torch.autocast('cuda',enabled=False):yield
 finally:
  torch.set_float32_matmul_precision(old[2])
  torch.backends.cuda.matmul.allow_tf32=old[0]
  torch.backends.cudnn.allow_tf32=old[1]


def _projected(g, wt):
 fl=torch.bmm(wt.unsqueeze(0).expand(len(g),-1,-1),g.float().flatten(2))
 return fl-fl.mean(-1,keepdim=True)


def _ns10(fl):
 eye=3*torch.eye(fl.shape[1],device=fl.device,dtype=torch.float32).unsqueeze(0)
 q=fl/fl.norm(dim=(-2,-1),keepdim=True).clamp_min(1e-6)
 for _ in range(10):q=.5*torch.bmm(eye-torch.bmm(q,q.transpose(1,2)),q)
 return (q*16.).reshape(len(fl),-1,16,16)


def _numeric_stats(values):
 a=np.asarray(values,dtype=np.float64);a=a[np.isfinite(a)]
 if not len(a):return {'n_finite':0}
 return {'n_finite':int(len(a)),'mean':float(a.mean()),'p50':float(np.percentile(a,50)),
         'p95':float(np.percentile(a,95)),'p99':float(np.percentile(a,99)),
         'min':float(a.min()),'max':float(a.max())}


def _comparison_rows(candidate, reference, full_rank):
 rows=[];eye=torch.eye(32,device=candidate.device)
 for i in range(len(candidate)):
  a=candidate[i].float();b=reference[i].float()
  finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
  row={'finite':finite,'full_rank_reference':bool(full_rank[i])}
  if finite:
   q=a.flatten(1)/16.;gram=q@q.T-eye
   row.update(gram_frob_normalized=float(torch.linalg.matrix_norm(gram)/np.sqrt(32)),
              gram_spectral=float(torch.linalg.matrix_norm(gram,ord=2)))
   if full_rank[i]:
    row.update(polar_rmse=float((a-b).square().mean().sqrt()),
               polar_cosine=float(torch.nn.functional.cosine_similarity(a.flatten(),b.flatten(),dim=0)),
               polar_relative_frob=float(torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(b).clamp_min(1e-8)))
  rows.append(row)
 return rows


def _summarize_comparison(rows):
 names=('gram_frob_normalized','gram_spectral','polar_rmse','polar_cosine','polar_relative_frob')
 count=sum(not r['finite'] for r in rows)
 return {'n':len(rows),'nonfinite_count':count,'nonfinite_rate':count/max(1,len(rows)),
         'full_rank_n':sum(r['full_rank_reference'] for r in rows),
         **{name:_numeric_stats([r[name] for r in rows if name in r]) for name in names}}


def _tensor_error(candidate, reference):
 a=candidate.float();b=reference.float();d=a-b
 return {'rmse':float(d.square().mean().sqrt()),'mae':float(d.abs().mean()),
         'max_abs':float(d.abs().max()),
         'relative_rmse':float(torch.linalg.vector_norm(d)/torch.linalg.vector_norm(b).clamp_min(1e-8))}


@torch.no_grad()
def run_full_fp32(*, batch_size=8, source=OUT, output=FP32_OUT):
 """Three controlled paths over the exact persisted 650-image v2 manifest."""
 import fcntl,os
 from PIL import Image
 from exp.deploy_v35.bundle import load_convnext_s3_from_file
 from exp.deploy_v35.torch_opt import FastConditioner
 source=Path(source);output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
 if output.exists() or output.with_suffix('.partial.json').exists():
  raise FileExistsError(f'Preserving existing NS10 FP32 output; inspect or choose another path: {output}')
 lock=output.with_suffix('.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 started=time.monotonic();audit=read(source);tasks=read(ROOT/'eval_protocol/tasks_750.json')
 manifest_sha=sha(BUNDLE/'manifest.json')
 samples=frozen_samples(audit,tasks,tasks_sha256=sha(ROOT/'eval_protocol/tasks_750.json'),bundle_sha256=manifest_sha)
 for row in samples:
  if sha(ROOT/row['path'])!=row['sha256']:raise ValueError('Frozen sample image hash changed: '+row['id'])
 bundle=read(BUNDLE/'manifest.json')
 for name in ('convnext_tiny.pth','tiny_tensors.pt'):
  if sha(BUNDLE/name)!=bundle['assets'][name]['sha256']:raise ValueError('Bundle checkpoint hash changed: '+name)
 tiny=torch.load(BUNDLE/'tiny_tensors.pt',map_location='cpu',weights_only=False)
 exact=build_full_fp32_conditioner(BUNDLE,tiny)
 # This independent second load is subsequently quantized, as deployed.
 cnx=load_convnext_s3_from_file(BUNDLE/'convnext_tiny.pth',device='cuda',dtype=torch.float32)
 deployed=FastConditioner(cnx,exact.w32_t.T,exact.wl.flatten(),exact.bl,
                         cnx_fp16=True,use_exact_svd=False,ns_steps=10).cuda().eval().requires_grad_(False)
 torch.backends.cudnn.benchmark=True
 result_rows=[];timings=[];status_path=output.with_suffix('.status.json')
 load_seconds=time.monotonic()-started;loop_started=time.monotonic()
 def timed(fn):
  torch.cuda.synchronize();t=time.monotonic();value=fn();torch.cuda.synchronize()
  return value,(time.monotonic()-t)*1000
 for start in range(0,650,batch_size):
  batch=samples[start:start+batch_size];images=[]
  for sample in batch:
   with Image.open(ROOT/sample['path']) as im:
    images.append(torch.from_numpy(np.array(im.convert('RGB').resize((512,512),Image.Resampling.BICUBIC),dtype=np.float32)/255.).permute(2,0,1))
  rgb=torch.stack(images).cuda();z=torch.zeros((len(batch),4,64,64),device='cuda')
  torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
  (c64_deployed,g16,q_deployed,y16_deployed),deploy_ms=timed(lambda:deployed(rgb,z))
  with strict_fp32_math():
   (c64_exact,g32,q_exact,y16_exact),exact_ms=timed(lambda:exact(rgb,z))
   fl32=_projected(g32,exact.w32_t);fl16=_projected(g16,exact.w32_t)
   q_ns32,ns32_ms=timed(lambda:_ns10(fl32))
   def exact16():
    u,_,vh=torch.linalg.svd(fl16,full_matrices=False)
    return (u@vh*16.).reshape(len(batch),32,16,16)
   q_svd16,svd16_ms=timed(exact16)
   s32=torch.linalg.svdvals(fl32);s16=torch.linalg.svdvals(fl16)
   ranks=(s32>256*torch.finfo(torch.float32).eps*s32[:,:1]).sum(1).cpu().tolist()
   ranks16=(s16>256*torch.finfo(torch.float32).eps*s16[:,:1]).sum(1).cpu().tolist()
   comparisons={
    'same_fp32_input_ns10_vs_svd':_comparison_rows(q_ns32,q_exact,[r==32 for r in ranks]),
    'fp16_feature_exact_vs_full_fp32_exact':_comparison_rows(q_svd16,q_exact,[r==32 and r16==32 for r,r16 in zip(ranks,ranks16)]),
    'deployment_fp16_ns10_vs_full_fp32_exact':_comparison_rows(q_deployed,q_exact,[r==32 and r16==32 for r,r16 in zip(ranks,ranks16)]),
    'deployment_ns10_vs_same_fp16_feature_svd':_comparison_rows(q_deployed,q_svd16,[r16==32 for r16 in ranks16]),
    'full_fp32_exact_self':_comparison_rows(q_exact,q_exact,[r==32 for r in ranks])}
   for i,sample in enumerate(batch):
    result_rows.append({'id':sample['id'],'path':sample['path'],'sha256':sample['sha256'],
      'rank_fp32':ranks[i],'smallest_singular_value_fp32':float(s32[i,-1]),
      'rank_fp16_features':ranks16[i],
      'smallest_singular_value_fp16_features':float(s16[i,-1]),
      'condition_fp32':float(s32[i,0]/s32[i,-1].clamp_min(1e-20)),
      'deployment_fp16_end_to_end_error':{
       'c64_structure':_tensor_error(c64_deployed[i:i+1],c64_exact[i:i+1]),
       'convnext_layout384':_tensor_error(g16[i:i+1],g32[i:i+1]),
       'q16_condition':_tensor_error(q_deployed[i:i+1],q_exact[i:i+1]),
       'y16_luma':_tensor_error(y16_deployed[i:i+1],y16_exact[i:i+1])},
      'comparisons':{key:value[i] for key,value in comparisons.items()}})
  timings.append({'batch_index':len(timings),'n':len(batch),'deployed_conditioner_ms':deploy_ms,
                  'full_fp32_exact_conditioner_ms':exact_ms,'fp32_ns10_only_ms':ns32_ms,
                  'fp16_feature_svd_only_ms':svd16_ms})
  completed=len(result_rows);elapsed=time.monotonic()-loop_started
  progress={'state':'running','pid':os.getpid(),'sequence':len(timings),'completed':completed,'total':650,
            'elapsed_monotonic_seconds':elapsed,'sec_per_image':elapsed/completed,
            'eta_seconds':elapsed/completed*(650-completed)}
  write(status_path,progress)
  write(output.with_suffix('.partial.json'),{'sample_manifest_sha256':sha(source),'completed':completed,'rows':result_rows,'timings':timings})
  print('FULL_FP32',json.dumps(progress),flush=True)
  del rgb,z,g16,g32,q_deployed,q_exact,q_ns32,q_svd16,fl16,fl32,c64_deployed,c64_exact,y16_deployed,y16_exact
 rep={'schema':'r3_ns10_full_fp32_v1','protocol':'Original frozen 150 test + 500 WikiArt image order, identical RGB512 bicubic inputs. Fresh FP32 ConvNeXt + strict FP32 SVD is the exact reference; deployed FP16 ConvNeXt + NS10 retains TF32 math. No new image selection or quality rerun.',
      'inputs':{'source_audit':str(source),'source_audit_sha256':sha(source),'tasks_sha256':sha(ROOT/'eval_protocol/tasks_750.json'),
                'bundle_manifest_sha256':manifest_sha,'convnext_checkpoint_sha256':bundle['assets']['convnext_tiny.pth']['sha256'],
                'batch_size':batch_size,'n_test_sources':150,'n_wikiart_sample':500},
      'precision':{'exact_feature_weights':'fresh checkpoint float32; never half-promoted','exact_math':'float32, autocast off, matmul/cudnn TF32 disabled',
                   'deployment_features':'independent checkpoint load then float16','deployment_math':'TF32 enabled, identical to FastConditioner deployment',
                   'rank_tolerance':'256 * float32 epsilon * largest singular value; no polar error for numerical rank < 32'},
      'n_total':650,'sample_manifest':samples,'rows':result_rows,
      'comparisons':{key:_summarize_comparison([r['comparisons'][key] for r in result_rows]) for key in result_rows[0]['comparisons']},
      'deployment_fp16_end_to_end_error':{
       name:{metric:_numeric_stats([r['deployment_fp16_end_to_end_error'][name][metric] for r in result_rows])
             for metric in ('rmse','mae','max_abs','relative_rmse')}
       for name in ('c64_structure','convnext_layout384','q16_condition','y16_luma')},
      'smallest_singular_value_fp32':_numeric_stats([r['smallest_singular_value_fp32'] for r in result_rows]),
      'condition_fp32':_numeric_stats([r['condition_fp32'] for r in result_rows]),'timings':timings,
      'timing_scope':'CUDA-synchronized single-pass per-batch conditioner and matrix-operation times; no warmup/steady-state latency claim; IO and row statistics excluded from per-operation times.',
      'load_and_validation_seconds':load_seconds,'elapsed_monotonic_seconds':time.monotonic()-started,
      'peak_vram_gb':torch.cuda.max_memory_allocated()/1024**3,'fallback':'No automatic condition-number fallback in FastConditioner; exact SVD remains explicit.',
      'synthetic':audit.get('synthetic',{}),'synthetic_reused':True}
 write(output,rep);write(status_path,{'state':'complete','completed':650,'total':650,'sequence':len(timings),'elapsed_monotonic_seconds':rep['elapsed_monotonic_seconds'],'output_sha256':sha(output)})
 print(json.dumps({k:v for k,v in rep.items() if k not in ('rows','sample_manifest','timings')},indent=2),flush=True)
 return rep


def launch_full_fp32(batch_size=8):
 """Launch exactly one audit in WSL tmux after the commit has been synced."""
 import os,shlex,subprocess,sys
 if subprocess.run(['tmux','has-session','-t',FP32_SESSION],capture_output=True).returncode==0:
  raise SystemExit('NS10 FP32 tmux already exists; inspect instead of duplicating')
 busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
 if busy.strip():raise SystemExit('GPU compute process exists: '+busy.strip())
 env=os.environ.copy();env.update(PYTHONPATH=str(ROOT),PYTHONUNBUFFERED='1',PYTHONIOENCODING='utf-8',
  OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
  WEAVE_ASSET_ROOT=str(ROOT.parent),WEAVE_EVAL_CACHE_ROOT=str(ROOT.parent/'eval_cache'),TORCH_HOME=str(ROOT.parent/'eval_cache/torch'))
 env.pop('PYTORCH_CUDA_ALLOC_CONF',None);env.pop('PYTORCH_ALLOC_CONF',None)
 FP32_OUT.parent.mkdir(parents=True,exist_ok=True)
 cmd=shlex.join([sys.executable,'-u','-m','exp.paper_evidence.stiefel_s3','--full-fp32','--batch-size',str(batch_size)])
 cmd+=' > '+shlex.quote(str(FP32_OUT.with_suffix('.log')))+' 2>&1'
 subprocess.run(['tmux','new-session','-d','-s',FP32_SESSION,'-c',str(ROOT),cmd],env=env,check=True)
 print('LAUNCHED',FP32_SESSION,flush=True)

def synthetic_audit():
 """Same deployment recurrence on full-rank and rank-deficient FP32 inputs."""
 gen=torch.Generator().manual_seed(20261129)
 u=torch.linalg.qr(torch.randn(32,32,generator=gen)).Q
 v=torch.randn(256,32,generator=gen);v-=v.mean(0,keepdim=True)
 v=torch.linalg.qr(v).Q
 eye=torch.eye(32);rows=[]
 for rank,condition in ((32,1),(32,10),(32,100),(32,10000),(32,1000000),(16,10),(1,1),(0,1)):
  singular=torch.zeros(32)
  if rank:singular[:rank]=torch.logspace(0,-np.log10(condition),rank)
  fl=(u*singular)@v.T
  start=time.perf_counter();q=fl/fl.norm().clamp_min(1e-6)
  for _ in range(10):q=.5*(3*eye-q@q.T)@q
  elapsed=(time.perf_counter()-start)*1000
  projector=u[:,:rank]@u[:,:rank].T
  qref=u@v.T
  rows.append({'rank':rank,'condition':condition,'finite':bool(torch.isfinite(q).all()),
   'gram_frob_normalized':float(torch.linalg.matrix_norm(q@q.T-eye)/np.sqrt(32)),
   'gram_vs_rank_projector':float(torch.linalg.matrix_norm(q@q.T-projector)),
   'polar_rmse':float((q-qref).square().mean().sqrt()) if rank==32 else None,
   'smallest_singular_value':float(singular[-1]),'ns10_ms':elapsed})
 return {'seed':20261129,'dtype':'float32','steps':10,'rows':rows,
  'fallback':'Deployment FastConditioner has no condition-number fallback; exact SVD remains an explicit alternative.',
  'rank_deficient_scope':'Finite stability and Gram/projector residual only; polar factor not unique.'}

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
 n_wiki=0;selected=[]
 if wiki.exists():
  files=sorted(p for p in wiki.rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png'))
  if files:
    # Deterministic exact cap avoids the floor-step occasionally selecting 501.
    ids=np.linspace(0,len(files)-1,min(max_wikiart,len(files)),dtype=np.int64)
    selected=[files[i] for i in ids]
  entries.extend((f'wikiart::{p.stem}',p) for p in selected)
  n_wiki=len(selected)
 gram_frob=[];gram_spec=[];svd_gram=[];cos=[];rmse=[];cond=[];outliers=[];sigma_min=[]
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
   gram_frob.append(gf);gram_spec.append(sp);svd_gram.append(sg);cos.append(cv);rmse.append(er);cond.append(float(ratio[i]));sigma_min.append(float(singular[i,-1]))
   outliers.append((name,gf,sp,cv,float(ratio[i])))
  del rgb,z,g,q_ns,q_svd,r_ns,r_svd,fl,singular
  if st==0 or (st//batch_size)%10==0:print(f'NS10 {min(st+batch_size,len(entries))}/{len(entries)}',flush=True)
 def stats(x):
  a=np.asarray(x,dtype=np.float64)
  return {'mean':float(a.mean()),'p50':float(np.percentile(a,50)),'p95':float(np.percentile(a,95)),'p99':float(np.percentile(a,99)),'max':float(a.max())}
 outliers.sort(key=lambda x:-x[1])
 rep={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'protocol':'NS10 Newton-Schulz vs FP32 SVD on identical FP16 ConvNeXt feature inputs; no weights changed.','inputs':{'tasks_sha256':sha(ROOT/'eval_protocol/tasks_750.json'),'bundle_manifest_sha256':sha(BUNDLE/'manifest.json'),'n_test_sources':len(tasks['sources']),'n_wikiart_sample':n_wiki,'wikiart_sample_cap':max_wikiart,'batch_size':batch_size},'n_total':len(entries),'ns10_gram_frob_err':stats(gram_frob),'ns10_gram_spectral_err':stats(gram_spec),'svd_gram_frob_err_mean':float(np.mean(svd_gram)),'q16_cosine_vs_svd':{'mean':float(np.mean(cos)),'p05':float(np.percentile(cos,5)),'min':float(np.min(cos))},'q16_rmse_vs_svd':{'mean':float(np.mean(rmse)),'p95':float(np.percentile(rmse,95)),'max':float(np.max(rmse))},'sigma_ratio_s1_over_s32':stats(cond),'worst_5_outliers':[{'stem':n,'gram_frob':f,'gram_spec':s,'cos_vs_svd':c,'cond_ratio':r} for n,f,s,c,r in outliers[:5]],'elapsed_seconds':time.monotonic()-start}
 rep['schema']='r3_ns10_audit_v2'
 rep['normalized_gram_frob_err']=stats(np.asarray(gram_frob)/np.sqrt(32))
 rep['smallest_singular_value']=stats(sigma_min)
 rep['nonfinite_count']=int(sum(not np.isfinite(x) for x in gram_frob+gram_spec+cos+rmse))
 rep['sample_manifest']=[{'id':name,'path':p.relative_to(ROOT).as_posix(),'sha256':sha(p)} for name,p in entries]
 rep['synthetic']=synthetic_audit()
 rep['fp32_scope']='NS10 and exact SVD use identical FP32 centered PCA input from the same FP16 feature extractor; feature precision is held fixed.'
 if OUT.exists() and read(OUT).get('schema')!='r3_ns10_audit_v2':
  import shutil
  legacy=OUT.with_name('stiefel_ns10_audit_650_legacy.json')
  if not legacy.exists():shutil.copy2(OUT,legacy)
 write(OUT,rep);print(json.dumps({k:v for k,v in rep.items() if k!='sample_manifest'},indent=2),flush=True);return rep
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('--max-wikiart',type=int,default=500)
 ap.add_argument('--batch-size',type=int,default=16)
 ap.add_argument('--full-fp32',action='store_true',help='Reuse frozen v2 manifest; add genuine full FP32 feature/SVD control')
 ap.add_argument('--launch',action='store_true',help='Launch only the full FP32 audit in one WSL tmux worker')
 args=ap.parse_args()
 if args.batch_size<1:ap.error('--batch-size must be positive')
 if args.launch:
  if not args.full_fp32:ap.error('--launch requires --full-fp32')
  launch_full_fp32(args.batch_size)
  raise SystemExit(0)
 if args.full_fp32:
  run_full_fp32(batch_size=args.batch_size)
  raise SystemExit(0)
 result=run(max_wikiart=args.max_wikiart,batch_size=args.batch_size)
 if args.max_wikiart and result['inputs']['n_wikiart_sample'] < args.max_wikiart:
  raise SystemExit(f"NS10 audit only sampled {result['inputs']['n_wikiart_sample']} WikiArt images; expected {args.max_wikiart}")
