import hashlib,json,pathlib,shutil,tarfile,tempfile,datetime,os
base=pathlib.Path('/root/Workspace/WEAVE/runs/r4_recipe_tuning')
cont=pathlib.Path('/root/Workspace/WEAVE_r4_day_20261130_0210/runs/r4_day')
out=cont/'report_evidence_20261130'
out.mkdir(parents=True,exist_ok=True)
canonical=json.loads(pathlib.Path('/root/Workspace/WEAVE/eval_protocol/tasks_750.json').read_text())['tasks']
canonical_ids={r['task_id'] for r in canonical}
records=[]
def add_point(family,arm,point,label=None):
 rel=point.get('evaluation_path')
 if not rel:return
 p=pathlib.Path(rel)
 if not p.is_absolute():p=pathlib.Path('/root/Workspace/WEAVE')/p
 if not p.is_file():raise FileNotFoundError(f'{family}/{arm}/{label}: {p}')
 ev=json.loads(p.read_text())
 if (ev.get('n_total'),ev.get('n_cross'),ev.get('n_same'))!=(750,600,150):raise ValueError(f'bad counts: {p}')
 rows=ev.get('rows',[])
 if len(rows)!=750 or {r.get('task_id') for r in rows}!=canonical_ids:raise ValueError(f'noncanonical task IDs: {p}')
 digest=hashlib.sha256(p.read_bytes()).hexdigest()
 key=pathlib.PurePosixPath('evidence')/family/arm/str(label or point.get('level') or 'point')/'eval.json'
 target=out.joinpath(*key.parts)
 target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
 records.append({'bundle_path':str(key),'source_path':str(p),'sha256':digest,'bytes':target.stat().st_size,'rows':len(rows),'counts':[750,600,150]})
def walk_state(statepath,family):
 s=json.loads(statepath.read_text())
 for arm,e in s.get('arms',{}).items():
  result=e.get('result',{})
  for point in result.get('levels',[]):add_point(family,arm,point)
  for point in result.get('points',[]):add_point(family,arm,point,point.get('level') or point.get('arm'))
  for source_arm,weights in result.get('trajectories',{}).items():
   for weight,wresult in weights.items():
    for point in wresult.get('levels',[]):add_point(f'{family}_weights',f'{arm}__{source_arm}__{weight}',point)
walk_state(base/'queue_state.json','pilot')
walk_state(cont/'continuation_state.json','continuation')
# Include concise terminal reports and state metadata, not the huge report JSON that embeds duplicate per-task rows.
for source,name,key in [(base/'REPORT.md','pilot_REPORT.md',pathlib.PurePosixPath('reports/pilot_REPORT.md')),(cont/'REPORT.md','continuation_REPORT.md',pathlib.PurePosixPath('reports/continuation_REPORT.md')),(base/'REPORT.json','pilot_REPORT.json',pathlib.PurePosixPath('reports/pilot_REPORT.json'))]:
 if source.is_file():
  target=out.joinpath(*key.parts);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
manifest={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'protocol':'canonical test750; S10; per-task rows; exact source cluster; no Same150 bypass','evaluations':records,'evaluation_count':len(records),'source_files_sha256_verified':True}
(out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
archive=cont/'report_evidence_20261130.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=5) as tar:tar.add(out,arcname='r4_1_evidence')
print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'evaluations':len(records),'raw_eval_bytes':sum(x['bytes'] for x in records),'items_by_family':{f:sum(x['bundle_path'].split('/')[1]==f for x in records) for f in ['pilot','continuation','pilot_weights','continuation_weights']},'manifest':str(out/'manifest.json')},ensure_ascii=False))
