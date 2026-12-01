"""CPU-only, immutable R4 asset backup; all content is hashed, symlinks dereferenced."""
from pathlib import Path
import hashlib,json,tarfile,time,sys,os,shutil
os.environ['CUDA_VISIBLE_DEVICES']=''
root=Path('/root/Workspace/WEAVE')
snap=Path('/root/Workspace/WEAVE_r4_cont_20261129_2243')
out=root/'backups/r4_assets_20261129_2303'
out.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(snap))
from exp.r4_recipe_tuning.continuation.assets import cpu_load,build_train_rgb_map
rows=[]; seen=set()
def add(path,arc,role):
    p=Path(path)
    if not p.is_file():raise FileNotFoundError(str(p))
    if arc in seen:return
    seen.add(arc); rows.append({'source':str(p),'member':arc,'bytes':p.stat().st_size,'role':role})
def tree(path,prefix,role):
    for p in sorted(Path(path).rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts:add(p,prefix+'/'+str(p.relative_to(path)),role)
report=json.loads((root/'runs/r4_assets_20261129_223144/assets.json').read_text())
for key,v in report['assets'].items():
    if key in {'raw_condition_cache','raw_pixel_cache','endpoint_gradient_parity'}:continue
    p=Path(v['path'])
    if p.is_file():
        arc='project/'+str(p.relative_to(root)) if p.is_relative_to(root) else 'external/eval_cache/torch/hub/checkpoints/'+p.name
        add(p,arc,key)
add(snap/'runs/r4_recipe_tuning/assets/raw_condition_cache.pt','project/runs/r4_recipe_tuning/assets/raw_condition_cache.pt','rebuilt_raw_conditions')
add(root/'runs/a0/a0_encoder_only.pt','project/runs/a0/a0_encoder_only.pt','encoder')
add(root.parent/'pseudo_gt_24h/csd_proto.pt','external/pseudo_gt_24h/csd_proto.pt','evaluation_prototypes')
for path in ['eval_protocol','data/test','runs/r4_assets_20261129_223144']:
    tree(root/path,'project/'+path,'protocol_or_audit')
for path in ['exp/v18','exp/v19','exp/v20','exp/v22','exp/v28_unified','exp/v32_nodino','exp/v34_frontier','src/utils']:
    for p in sorted((root/path).glob('*.py')):add(p,'project/'+str(p.relative_to(root)),'producer_source')
for p in ['source.tar','exp/r4_recipe_tuning/continuation/source_manifest.json','docs/system/optimization/training/r4_config.json']:
    add(snap/p,'snapshot/'+p,'execution_source_snapshot')
for p in sorted((snap/'runs/r4_continuation/diagnostics').glob('*.json')):add(p,'snapshot/diagnostics/'+p.name,'preparation_diagnostics')
train=cpu_load(root/'runs/v18/cache/ccf_pool_cache.pt')['train']
mapped,audit=build_train_rgb_map(train['ids'],train['sid'],root)
if audit['missing_count']:raise RuntimeError(audit)
image_rows=[]
for i,(sid,p) in enumerate(zip(train['ids'],mapped)):
    arc=f'training_rgb/{i:04d}{Path(p).suffix.lower()}'
    add(p,arc,'training_original_rgb')
    image_rows.append({'row':i,'id':sid,'sid':int(train['sid'][i]),'member':arc,'source':p})
(out/'train_rgb_index.json').write_text(json.dumps({'audit':audit,'rows':image_rows},ensure_ascii=False))
add(out/'train_rgb_index.json','train_rgb_index.json','ordered_image_mapping')
for filename in ['vgg16-397923af.pth','convnext_tiny-983f1562.pth','alexnet-owt-7be5be79.pth','dinov2_vits14_pretrain.pth']:
    add('/root/.cache/torch/hub/checkpoints/'+filename,'external/eval_cache/torch/hub/checkpoints/'+filename,'offline_backbone')
hf=Path('/root/eval_cache/hf')
for model in ['models--tomg-group-umd--CSD-ViT-L','models--openai--clip-vit-base-patch32','models--facebook--dinov2-small']:
    base=hf/model
    for p in sorted((base/'snapshots').rglob('*')):
        if p.is_file() and p.suffix not in {'.h5','.msgpack'}:
            add(p,'external/eval_cache/hf/'+str(p.relative_to(hf)),'offline_referee')
    if (base/'refs').exists():tree(base/'refs','external/eval_cache/hf/'+model+'/refs','offline_model_revision')
tree('/opt/conda/envs/cu121/lib/python3.10/site-packages/lpips/weights','external/lpips/weights','lpips_linear_weights')
size=sum(r['bytes'] for r in rows)
if shutil.disk_usage(out).free<size*1.12+4*1024**3:raise RuntimeError('insufficient backup disk space')
print('BACKUP_PLAN',len(rows),size,flush=True)
(out/'plan.json').write_text(json.dumps({'files':len(rows),'bytes':size,'gpu_used':False}))
manifest={'schema':1,'created_unix':time.time(),'root':str(root),'snapshot':str(snap),'files':rows,'gaps':[
 {'asset':'original_K8_cluster_labels','status':'not_stored_in_original_bank','impact':'existing bank supports ordinary tuning; exact old membership not proven','action':'preserved original bank, core indices and producer; no approximate replacement'},
 {'asset':'raw_teacher_RGB','status':'not_found','impact':'optional raw pixel teacher target unavailable','action':'source RGB and decoded teacher latent are distinct domains; no substituted target'}]}
for i,row in enumerate(rows):
    h=hashlib.sha256()
    with open(row['source'],'rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
    row['sha256']=h.hexdigest()
    if i%500==0:print('HASHED',i,len(rows),flush=True)
(out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
archive=out/'r4_training_assets.tar'
with tarfile.open(archive,'x',dereference=True) as tar:
    for row in rows:tar.add(row['source'],arcname=row['member'],recursive=False)
    tar.add(out/'manifest.json',arcname='manifest.json',recursive=False)
h=hashlib.sha256()
with archive.open('rb') as f:
    for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
result={'archive':str(archive),'bytes':archive.stat().st_size,'sha256':h.hexdigest(),'files':len(rows),'content_bytes':size,'complete_unix':time.time()}
(out/'archive.json').write_text(json.dumps(result,indent=2))
print('BACKUP_COMPLETE',json.dumps(result),flush=True)
