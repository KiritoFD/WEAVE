"""Build compact reports and plot records strictly from completed R3 evidence."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

from .common import ROOT, read, sha, write

BASE = ROOT/'runs/paper_evidence_r3'
DOC = ROOT/'docs/CLEAVE_PAPER_REVIEW_R3'


def record(path):
    if not path.is_file():return None
    return {'path':path.relative_to(ROOT).as_posix(),'sha256':sha(path),'data':read(path)}


def _contract_summary(contract):
    canonical=json.dumps(contract,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()
    source_rows=sorted(contract.get('source_rgb_sha256',{}).items())
    source_manifest=json.dumps(source_rows,separators=(',',':'),ensure_ascii=True).encode()
    return {'sha256':hashlib.sha256(canonical).hexdigest(),
            'schema':contract.get('schema'),'mode':contract.get('mode'),'knob':contract.get('knob'),
            'tasks_sha256':contract.get('tasks_sha256'),
            'bundle_manifest_sha256':contract.get('bundle_manifest_sha256'),
            'weights_sha256':contract.get('weights_sha256'),
            'source_rgb_count':len(source_rows),
            'source_rgb_manifest_sha256':hashlib.sha256(source_manifest).hexdigest(),
            'solver':contract.get('solver'),'decoder':contract.get('decoder')}


def _scores(path):
    rows=read(path)['rows']
    tasks=read(ROOT/'eval_protocol/tasks_750.json')['tasks']
    task_map={t['task_id']:t for t in tasks}
    if len(task_map)!=750 or len(rows)!=750 or {r['task_id'] for r in rows}!=set(task_map):
        raise ValueError(f'Incomplete test750 scores: {path}')
    for row in rows:
        task=task_map[row['task_id']]
        if bool(row['is_cross'])!=bool(task['is_cross']):
            raise ValueError(f'Wrong Cross/Same label for {row["task_id"]}: {path}')
        if row.get('src_stem') not in (None,task['source_stem']):
            raise ValueError(f'Wrong source cluster for {row["task_id"]}: {path}')
    cross=[r for r in rows if r['is_cross']];same=[r for r in rows if not r['is_cross']]
    if len(cross)!=600 or len(same)!=150:raise ValueError(path)
    def stats(group):
        return {key:float(np.mean([r[key] for r in group])) for key in ('dino_c','dino_s','lpips','target_top1')}
    return {'n_total':750,'cross600':stats(cross),'same150':stats(same)}


def run():
    stamp=dt.datetime.now(dt.timezone.utc).isoformat()
    result={'schema':'r3_verified_results_v2','utc':stamp,'scope':'3060',
      'protocol':'Canonical test750 development set; Cross600 primary; Same150 separate. Full task-ID coverage verified.',
      'b3':{},'deployment':{},'pareto_points':[]}
    b3root=BASE/'s1/capacity_factorial'
    b3lines=['# REVIEW_S2｜B3 容量与起点析因','',f'更新时间：{stamp}','',
      '两个容量使用冻结终点权重，两个起点使用同一 P8 调度。0.85 为主检验，1.00 为复核；每格 750 任务，Cross600 与 Same150 分开。',
      '', '| s | 容量/起点 | DINO-C | DINO-S | Top-1 | LPIPS |', '|---|---|---:|---:|---:|---:|']
    for level,folder in (('s085',b3root),('s100',b3root/'s100')):
        rep=record(folder/'capacity_anchor_factorial.json')
        if not rep:
            result['b3'][level]={'status':'incomplete','missing_summary':str((folder/'capacity_anchor_factorial.json').relative_to(ROOT)),'cells':{}}
            continue
        block={'summary':{k:v for k,v in rep.items() if k!='data'},'interaction':{},'cells':{}}
        for key,value in rep['data']['metrics'].items():
            block['interaction'][key]=value['by_split']['Cross600']['interaction']
        for cell in ('22_raw','22_ea3','44_raw','44_ea3'):
            path=ROOT/'runs/v35_final/measured'/f'R3B3_{cell}_{level}'/'eval.json'
            scores=_scores(path);block['cells'][cell]={'path':path.relative_to(ROOT).as_posix(),'sha256':sha(path),**scores}
            q=scores['cross600'];b3lines.append(f"| {level[1:]} | {cell} | {q['dino_c']:.4f} | {q['dino_s']:.4f} | {q['target_top1']*100:.2f}% | {q['lpips']:.4f} |")
            result['pareto_points'].append({'label':f'B3 {cell} {level}','branch':'r3_factorial',
              'dc':q['dino_c'],'ds':q['dino_s'],'t1':q['target_top1']*100,'lpips':q['lpips'],
              'ips':None,'n_total':750,'n_cross':600,'source':path.relative_to(ROOT).as_posix()})
        block['status']='complete' if set(block['cells'])=={'22_raw','22_ea3','44_raw','44_ea3'} else 'incomplete'
        result['b3'][level]=block
    b3lines+=['','交互量为 `(44,E+A3 − 22,E+A3) − (44,raw − 22,raw)`，按同一 150 源图簇做 2,000 次配对 bootstrap。','',
               '| s | 指标 | 交互均值 | 95% CI |','|---|---|---:|---|']
    for level,block in result['b3'].items():
        for key,q in block['interaction'].items():
            b3lines.append(f"| {level[1:]} | {key} | {q['mean']:+.4f} | [{q['ci95'][0]:+.4f}, {q['ci95'][1]:+.4f}] |")
    b3lines+=['','这些区间只反映评测源图簇，不代表训练 seed 总体。固定强度不等于固定内容。原始 P8/P9c 同合同评分通过资产哈希和调度核验后复用；已启动的新任务保留。s=.85 是主检验，s=1.00 是复核。','',
      'B2 四档同原始参考的完整 750 任务结果见 `evidence/s2_matched_one_instance.json`。F1 原始艺术家隔离名单仍在定向恢复中；本表不冒充 F1。']
    (DOC/'REVIEW_S2.md').write_text('\n'.join(b3lines)+'\n',encoding='utf-8')
    s3lines=['# REVIEW_S3｜3060 部署与数值审计','',f'更新时间：{stamp}','',
       '| 工作点 | 控制 DINO-C/S/Top-1 | TRT DINO-C/S/Top-1 | 非劣 CI 门 |','|---|---|---|---|']
    for mode,tag in (('e','e_l075'),('p','p_s072')):
        path=BASE/'s3'/f'deploy_{mode}_{tag}.json';rep=record(path)
        if not rep:continue
        data=rep['data'];block={'report':{'path':rep['path'],'sha256':rep['sha256'],
            'contract':_contract_summary(data['generation_contract'])},
            'gate':data['gate'],'paired_bootstrap':data['paired_bootstrap'],'variants':{}}
        for variant in ('optimized','a0trt'):
            path=BASE/'s3/measured'/f'{variant}_{tag}'/'eval.json';scores=_scores(path)
            block['variants'][variant]={'path':path.relative_to(ROOT).as_posix(),'sha256':sha(path),**scores}
            q=scores['cross600']
            speedpath=BASE/'s3/speed'/f'{variant}_{tag}_b4.json'
            speed=read(speedpath) if speedpath.is_file() else None
            if speed and (speed.get('mode') != mode or speed.get('variant') != variant
                          or speed.get('batch') != 4
                          or speed.get('generation_contract') != data['generation_contract']
                          or speed.get('scope') != 'resident host float32 RGB->host float32 RGB; includes H2D/D2H; no disk IO'
                          or not np.isfinite(float(speed.get('ips', float('nan'))))
                          or float(speed.get('ips', 0)) <= 0):
                speed=None
            result['pareto_points'].append({'label':f'R3 {variant} {tag}','branch':'r3_deployment',
               'dc':q['dino_c'],'ds':q['dino_s'],'t1':q['target_top1']*100,'lpips':q['lpips'],
               'ips':speed['ips'] if speed else None,'hardware':'3060','batch':4,
               'n_total':750,'n_cross':600,'source':path.relative_to(ROOT).as_posix()})
        a=block['variants']['optimized']['cross600'];b=block['variants']['a0trt']['cross600']
        s3lines.append(f"| {tag} | {a['dino_c']:.4f}/{a['dino_s']:.4f}/{a['target_top1']*100:.2f}% | {b['dino_c']:.4f}/{b['dino_s']:.4f}/{b['target_top1']*100:.2f}% | {data['gate']} |")
        result['deployment'][mode]=block
    audit=record(ROOT/'runs/paper_audit/f7_3060/stiefel_ns10_audit.json')
    result['ns10']=audit
    result['decoder_directional']=record(BASE/'s3/p9b_directional_existing.json')
    result['encoder_existing']=record(BASE/'s3/encoder_sensitivity_existing.json')
    result['speed']=record(BASE/'s3/speed_3060_r3.json')
    if audit:
        q=audit['data'];s3lines+=['',f"NS10：{q['n_total']} 张真实样本，{q['inputs']['n_test_sources']} 张 test 源图与 {q['inputs']['n_wikiart_sample']} 张 WikiArt；非有限项 {q.get('nonfinite_count','旧审计未单列')}。",
        f"NS10 对 exact SVD 的 Q 余弦均值 {q['q16_cosine_vs_svd']['mean']:.7f}。病态矩阵的结果及具体采样 SHA 见审计 JSON；NS10 没有自动回退，不能将良好自然图均值推广到所有矩阵。"]
    missing=[]
    for level in ('s085','s100'):
        if result['b3'].get(level,{}).get('status')!='complete':missing.append(f'B3 {level}: summary or four verified cells incomplete')
    for mode in ('e','p'):
        if mode not in result['deployment']:missing.append(f'deployment {mode}: complete paired gate missing')
    if not audit or audit['data'].get('schema')!='r3_ns10_audit_v2':missing.append('NS10 v2 audit missing')
    result['missing_gates']=missing
    if result['decoder_directional']:
        d=result['decoder_directional']['data']['contrasts'];s3lines+=['','P9B 方向有限差分（S10B − D0，Cross600）：']
        for key in ('s100_csd','s100_dino_s'):
            q=d[key]['D2_s10b_minus_D0_sdvae'];s3lines.append(f"- {key}：{q['mean']:+.4f}，95% CI [{q['ci95'][0]:+.4f}, {q['ci95'][1]:+.4f}]。")
    expected_cells={'22_raw','22_ea3','44_raw','44_ea3'}
    b3_complete=(set(result['b3'])=={'s085','s100'} and all(
        result['b3'][level].get('summary') and set(result['b3'][level].get('cells',{}))==expected_cells
        for level in ('s085','s100')))
    deploy_complete=(set(result['deployment'])=={'e','p'} and all(
        result['deployment'][mode].get('gate') in ('pass','inconclusive','reject')
        and result['deployment'][mode].get('paired_bootstrap')
        and set(result['deployment'][mode].get('variants',{}))=={'optimized','a0trt'}
        for mode in ('e','p')))
    result['core_measurement_complete']=b3_complete and deploy_complete and bool(audit and audit['data'].get('schema')=='r3_ns10_audit_v2')
    result['f1_status']='blocked_missing_original_manifest'
    result['f1']='Original frozen artist_holdout_750 spec, selected records and 38-artist audit were not recovered from local/3060/4090 targeted locations. No substitute split was generated. Historical aggregate is preserved in runs/paper_audit/f1_summary.json.'
    result['measurement_complete']=result['core_measurement_complete'] and result['f1_status']=='complete'
    result['status']='complete' if result['measurement_complete'] else 'partial'
    s3lines+=['','生成和裁判分进程，S10B 解码契约固定。TRT 引擎使用 WSL 当前版本独立构建；不覆盖 Windows 引擎。`pass` 要求所有预注册 95% CI 通过门槛；`inconclusive/reject` 均是完成的实测结论。','',
               'B3、部署两点、NS10 的完成状态和完整来源 SHA 见 `evidence/paper_results_r3.json`。F1 未恢复原始名单，不能声称整个 R3 包的独立外部验证已完成。']
    s3lines+=['','## 3060 速度实测（RGB 输入到 RGB 输出）','',
      '| 点 | Variant | Batch | A0 引擎 Batch | 填充条数 | img/s |','|---|---|---:|---:|---:|---:|']
    speed=read(BASE/'s3/speed_3060_r3.json') if (BASE/'s3/speed_3060_r3.json').is_file() else {}
    for key in sorted(speed):
        q=speed[key]
        s3lines.append(f"| {q.get('mode')} {q.get('knob')} | {q.get('variant')} | {q.get('batch')} | {q.get('a0_engine_batch') or q.get('batch')} | {q.get('a0_input_padding',0)} | {q.get('ips',0):.2f} |")
    s3lines+=['','Batch 1 TRT 测试使用 Linux/TRT 11.4 可加载的 batch 4 A0 引擎，并将单条输入填充到 4；上表保留填充数。这项 throughput 是含填充成本的保守实现读数，不能当作原生 batch 1 引擎性能。其余速度测量使用对应原生 batch。']
    if missing:s3lines+=['', '**状态：部分完成。** 以下门禁尚未取得完整实测结果：', *[f'- {item}' for item in missing]]
    s3lines+=['','F1 Artist-Holdout-750 未完成：原始 frozen spec、selected records 与 38-artist audit 未从本地、3060 或 4090 的定向位置恢复。未重抽替代集。核心 B3、E/P TRT 与 NS10 数值门均已完成，但这不能算作 S1/S2 全计划完成。']
    (DOC/'REVIEW_S3.md').write_text('\n'.join(s3lines)+'\n',encoding='utf-8')
    write(DOC/'evidence/paper_results_r3.json',result)
    write(ROOT/'docs/performance/data/r3_evidence_points.json',{'utc':stamp,'protocol':result['protocol'],'points':result['pareto_points']})
    if result['pareto_points']:
        # The canonical renderer merges Cross600 quality points into all three
        # panels while omitting speed marks for arms without a verified bench.
        from docs.performance.plot_cleave_pareto import main as render_pareto
        render_pareto()
    print('FINALIZED',result['measurement_complete'],len(result['pareto_points']),'full-test750 points',flush=True)
    return result


if __name__=='__main__':run()
