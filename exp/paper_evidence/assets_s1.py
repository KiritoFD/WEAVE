#!/usr/bin/env python3
"""Start the ready CPU A0/A2 audits immediately; no GPU usage."""
import argparse,csv,hashlib,json,math,os,shutil,subprocess,time
from pathlib import Path
from .common import OUT,ROOT,read,sha,write

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT);p.add_argument('--f7-root',type=Path,required=True);a=p.parse_args();o=a.out.resolve();o.mkdir(parents=True,exist_ok=True)
 styles=['Early_Renaissance','Impressionism','Minimalism','Rococo','Ukiyo_e']
 tasks=read(ROOT/'eval_protocol/tasks_750.json')['tasks']; spec=read(ROOT/'eval_protocol/references_v1.json')['references']
 manifest=ROOT/'docs/baseline/StyleGallery/sg750_manifest.csv'
 with manifest.open(encoding='utf-8-sig',newline='') as f: sg=list(csv.DictReader(f))
 if len(sg)!=750 or len({x['task_id'] for x in sg})!=750: raise ValueError('StyleGallery manifest is not complete unique 750')
 byid={x['task_id']:x for x in tasks}
 if set(byid)!={x['task_id'] for x in sg}: raise ValueError('StyleGallery task set differs from canonical test750')
 if any(len(x['style_paths'].split(';'))!=1 for x in sg): raise ValueError('Expected one fixed style reference per task')
 refhash={r['stem']:sha(ROOT/r['rel_path']) for s,rs in spec.items() for r in rs}
 wrong=[]
 for s,rs in spec.items():
  for r in rs:
   path=ROOT/r['rel_path']
   if not path.is_file() or sha(path)!=r['sha256']: wrong.append({'style':s,'path':str(path),'expected':r['sha256']})
 if wrong: raise ValueError(f'canonical reference hashes fail: {wrong[:3]}')
 from exp.v36_art_foundation import CACHE_DIR
 cache=CACHE_DIR
 candidates={
  'F1_spec':ROOT/'runs/paper_audit/f1_artist_holdout/artist_holdout_750_spec.pt',
  'F1_audit':ROOT/'runs/paper_audit/f1_artist_holdout/artist_holdout_audit.json',
  'F7_summary':a.f7_root/'f7_summary.json','F7_full_quality':a.f7_root/'full_trt_quality.json','F7_s10_quality':a.f7_root/'s10trt_quality.json',
  'V36_eval_assets':cache/'v36_eval_assets.pt','V36_priors':cache/'v36_seen_train_priors.pt','V36_p2':cache.parent/'checkpoints/v36_main_p2_final.pt',
  'A0':ROOT/'runs/a0/a0_encoder_only.pt','V18_pool':ROOT/'runs/v18/cache/ccf_pool_cache.pt','V32_Stiefel':ROOT/'runs/v32_nodino/cache/cnx_stiefel_cache.pt',
  'S10':ROOT/'deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt','SD0_config':ROOT/'deliver/checkpoints/sd0_vae/config.json',
  'CSD':Path(os.environ['WEAVE_EVAL_CACHE_ROOT'])/'hf/models--tomg-group-umd--CSD-ViT-L/snapshots/5bc26a6fb0487f3f00a2a7313135103a005b1b67/pytorch_model.bin',
  'DINO':Path(os.environ['WEAVE_EVAL_CACHE_ROOT'])/'hf/hub/models--facebook--dinov2-small/snapshots'
 }
 findings={}
 for name,path in candidates.items():
  path=Path(path); rows=[]
  if path.is_file(): rows=[{'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path)}]
  elif path.is_dir():
   rows=[{'path':str(x),'bytes':x.stat().st_size,'sha256':sha(x)} for x in path.rglob('*') if x.is_file()]
  findings[name]={'present':bool(rows),'files':rows}
  if name.startswith('F7') and rows: findings[name]['modified_epoch']=min(x['path'] for x in rows)
 f1meta={}
 f1root=ROOT/'runs/paper_audit/f1_artist_holdout/raw'
 for arm in sorted(f1root.glob('F1_CLEAVE_One_*')):
  m=arm/'meta.json'
  if m.is_file():
   d=read(m);ids=[tid for b in d.get('batches',[]) for tid in b['ids']]; f1meta[arm.name]={'n_tasks':d.get('n_tasks'),'unique_ids':len(set(ids)),'complete':d.get('n_tasks')==750 and len(set(ids))==750,'meta_sha256':sha(m)}
 write(o/'A0_manifest.json',{'created_epoch':time.time(),'root':str(ROOT),'GPU_used':False,'canonical_tasks_sha256':sha(ROOT/'eval_protocol/tasks_750.json'),'n_tasks':len(tasks),'n_cross':sum(x['is_cross'] for x in tasks),'n_same':sum(not x['is_cross'] for x in tasks),'sg_manifest_sha256':sha(manifest),'sg_rows':len(sg),'sg_matches_canonical_order':[sg[i]['task_id']==tasks[i]['task_id'] for i in range(750)].count(True),'reference_hashes':refhash,'assets':findings,'existing_F1_arms':f1meta,'F7_paths_resolved':'/mnt/f/WEAVE/runs/paper_audit/f7_3060','status':'inventory_complete'} )
 # A2 only reuses original per-task rows present locally; never invent rows from aggregates.
 comp=read(ROOT/'docs/performance/protocol_comparison/comparison.json'); data={}
 for method in comp.get('ours',[]):
  name=method.get('name');data[name]={'aggregate':method,'row_candidates':[]}
  patterns=[ROOT/'runs/paper_audit',ROOT/'runs/v35_final',ROOT/'runs/v36_art_foundation',ROOT/'docs/baseline']
  if name:
   for root in patterns:
    if root.exists():
     for f in root.rglob('eval.json'):
      if name.lower() in str(f).lower(): data[name]['row_candidates'].append(str(f))
 write(o/'A2_source_inventory.json',{'protocol_comparison_sha256':sha(ROOT/'docs/performance/protocol_comparison/comparison.json'),'methods':data,'note':'No paired CI is inferred from aggregate metrics. Missing per-task rows remain missing.'})
 print(json.dumps({'A0':str(o/'A0_manifest.json'),'A2':str(o/'A2_source_inventory.json'),'F1_existing':f1meta},ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
