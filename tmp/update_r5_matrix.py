import json
from pathlib import Path
p=Path('configs/training/r5_matrix.json')
d=json.loads(p.read_text(encoding='utf-8'))
d['run_name']='r5_scratch_seed42_all_swd_off'
d['defaults']['p']['batch_size']=384
d['defaults']['p']['micro']=64
d['defaults']['e']['batch_size']=192
d['defaults']['e']['micro']=32
d['defaults']['e']['pixel_micro']=4
for arm in d['arms']:
    if arm['id']=='P06':
        arm['enabled']=False; arm['skip_reason']='Muon deferred by user; do not spend current 4090 matrix time on optimizer experiments.'
        arm.pop('depends_on',None); arm['notes']='Muon deferred to a separate experiment after the SWD-off matrix. No training GPU time allocated.'
    elif arm['id']=='E05':
        arm['enabled']=False; arm['skip_reason']='Muon deferred by user; do not spend current 4090 matrix time on optimizer experiments.'
        arm.pop('depends_on',None); arm['notes']='Muon deferred to a separate experiment after the SWD-off matrix. No training GPU time allocated.'
    if arm['id'] in {'P00','P01'}:
        arm['notes']=arm.get('notes','').replace('batch192/micro64','batch384/micro64').replace('batch192/micro64','batch384/micro64')
    if arm['id']=='E00':
        arm['notes']='Original E recipe from shared random G/D step0; effective batch192/micro32. Batch and micro were smoke-tested on RTX 4090.'
    if arm['id'] in {'P04','P05'}:
        arm['notes']=arm.get('notes','').replace('batch192/micro64','batch384/micro64')
    if arm['id']=='P01':
        arm['notes']=arm.get('notes','').replace('batch192/micro64','batch384/micro64')
d['defaults']['e']['disable_swd']=True
p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
