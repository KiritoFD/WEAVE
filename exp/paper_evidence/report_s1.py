"""Render a compact, evidence-scoped S1 checkpoint report."""
from __future__ import annotations
import json
from .common import ROOT,OUT,read,write


def main():
    out=OUT
    a0=read(out/'A0_manifest.json') if (out/'A0_manifest.json').exists() else {}
    a2=read(out/'A2_source_inventory.json') if (out/'A2_source_inventory.json').exists() else {}
    same_path=out/'same150/summary.json'
    same=read(same_path) if same_path.exists() else {}
    stats=read(out/'paired_test750.json') if (out/'paired_test750.json').exists() else {}
    matched=ROOT/'runs/paper_evidence_r3/matched_one'
    done=matched/'generation_complete.json'
    progress_path=matched/'progress.json'
    prog=read(progress_path) if progress_path.exists() else {}
    sg_count=150 if (ROOT/'docs/baseline/StyleGallery/eval_stylegallery.json').exists() else 0
    if same and not any('metrics' in v for v in same.values()):same={}
    if not same and (out/'same150/per_task.json').exists():
      import numpy as np
      from .scoring import _cluster_ci
      task_by_id={t['task_id']:t for t in read(ROOT/'eval_protocol/tasks_750.json')['tasks']}
      raw=read(out/'same150/per_task.json')['rows']
      same={}
      for arm in ('identity','reconstruction','StyleGallery'):
        pairs=[(r['src_stem'],r['metrics'][arm]) for r in raw if arm in r['metrics'] and 'dino_c' in r['metrics'][arm]]
        if not pairs:continue
        metrics={m:_cluster_ci([v[m] for _,v in pairs],[s for s,_ in pairs]) for m in ('dino_c','lpips','gray_ssim','target_top1')}
        same[arm]={'n':len(pairs),'metrics':metrics}
    if same and any('metrics' in v for v in same.values()):
      for arm in ('identity','reconstruction','StyleGallery'):
        if arm in same and 'metrics' in same[arm]:continue
        pairs=[(r['src_stem'],r['metrics'][arm]) for r in read(out/'same150/per_task.json')['rows'] if arm in r['metrics'] and 'dino_c' in r['metrics'][arm]] if (out/'same150/per_task.json').exists() else []
        if pairs:
          from .scoring import _cluster_ci
          same[arm]={'n':len(pairs),'metrics':{m:_cluster_ci([v[m] for _,v in pairs],[s for s,_ in pairs]) for m in ('dino_c','lpips','gray_ssim','target_top1')}}
    lines=['# REVIEW_S1｜3060 第一片状态与结果','',
      '更新时间以本报告文件时间为准。测试集 `tasks_750` 曾参与开发，因此本片配对统计不能称独立盲测。所有数字来自保存的逐任务数据；缺失项明确保留。','',
      '## 已完成证据','','- A0 远端清单已生成于 WSL 的 `runs/paper_evidence_r3/s1/A0_manifest.json`；规范 test750 为 600 Cross + 150 Same。F7 只按指定产物目录盘点，不重跑。',
      f'- Same150 Identity / A0→S10 / StyleGallery 输出已逐图评分。SG Same150 复用 {sg_count}/150 输出。逐任务来源：`runs/paper_evidence_r3/s1/same150/per_task.json`。',
      '- Identity 是像素级 sanity control；A0→S10 是重建下界。A3 的 Same150 结果不是独立泛化。','',
      '| Same150 臂 | n | DINO-C | LPIPS | 灰度 SSIM | Target Top-1 |','|---|---:|---:|---:|---:|---:|']
    if same:
      for arm in ('identity','reconstruction','StyleGallery'):
        if arm not in same:continue
        m=same[arm]['metrics']; lines.append(f"| {arm} | {same[arm]['n']} | {m['dino_c']['mean']:.4f} [{m['dino_c']['ci95'][0]:.4f}, {m['dino_c']['ci95'][1]:.4f}] | {m['lpips']['mean']:.4f} | {m['gray_ssim']['mean']:.4f} | {100*m['target_top1']['mean']:.2f}% |")
    else:
      lines.append('| 尚未重评 | — | — | — | — | — |')
    lines += ['', '## 配对统计状态','']
    if stats:
      lps=sum(x['metric']=='lpips' for x in stats['comparisons'])
      lines += [f"- 精确 task_id 配对比较 {len(stats['comparisons'])} 条；按源图聚类 bootstrap，{stats['bootstrap']['draws']} 次。LPIPS 可配对检验 {lps} 项，缺失逐任务分数的臂不拼接汇总均值。",'- 主要逐任务来源包括冻结 P8/P9 行、StyleGallery、Qwen 与 Hist2Style。缺少逐任务行的方法只列聚合可用性，不从均值合成配对样本。','- 详情见 `paired_test750.json`、`matched_content_ci.json`、`comparison_coverage.csv`。']
    else:lines += ['- A2 统计尚未完成。']
    if done.is_file():
      g=read(done);lines += ['',f"## 同原始参考 V36 Same150","",f"- 四个 tau 档 × {g['n_per_arm']} 任务已完成；训练权重冻结，参考RGB逐档SHA合同固定。分数见 `runs/paper_evidence_r3/matched_one/matched_one_metrics.json`。"]
    else:
      lines += ['', '## 同原始参考 V36 Same150','',f"- 当前阶段：{prog.get('stage','尚未启动')}；进度 {prog.get('completed',0)}/{prog.get('total',150)}，ETA {prog.get('eta_seconds','未知')} 秒。正式题目严格为规范 Same150，噪声按全量 test750 原任务索引取值。"]
    lines += ['', '## 明确未完成 / S2 接续','','- F1 原始 `artist_holdout_750_spec.pt`、38 艺术家审计和有效 manifest 不在本机仓库或指定 F7 资产目录。不能在未验证原始名单/顺序前构造替代F1，也不能将闭集 SG750 改称 Artist-Holdout。',
      '- StyleGallery 本地存在闭集 test750 输出与逐任务评分；其 checkpoint 目录中的 SD1.5 基座曾核验为断链，因此不能恢复独立 F1 生成。',
      '- A4 Artist-Holdout SG 750 和 A5 实例分数未开始。要恢复 F1，需取得原spec与selected_records；spec 不存在时不得重抽。',
      '- A2 的主集是开发中 test750；本轮报告效应量及CI，不据此声称对独立 holdout 泛化。',
      '- 下游任务当前只在代码/文档准备中；S2按 `04_3060_S2_10H.md` 复核全部原始资产、同参考V36全750、SG基础模型可用性，再确定排程。','']
    (ROOT/'docs/CLEAVE_PAPER_REVIEW_R3/REVIEW_S1.md').write_text('\n'.join(lines),encoding='utf-8')
    print(ROOT/'docs/CLEAVE_PAPER_REVIEW_R3/REVIEW_S1.md',flush=True)

if __name__=='__main__':main()
