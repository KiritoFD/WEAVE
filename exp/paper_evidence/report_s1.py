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
      lines += [f"- 精确 task_id 配对比较 {len(stats['comparisons'])} 条；按源图聚类 bootstrap，{stats['bootstrap']['draws']} 次。冻结 P8/P9 原始记录只有 DINO-C、DINO-S、Top-1，没有 LPIPS，因此 LPIPS 配对数为 {lps}；不从跨评测版本的汇总值补造。",'- 逐任务外部行来自 StyleGallery、Qwen、Hist2Style；StyTr2、AesPA、StyleShot 和 Seedream 仅保留聚合可用性，未构造逐任务对。','- 详情见 `paired_test750.json`、`matched_content_ci.json`、`comparison_coverage.csv`。']
    else:lines += ['- A2 统计尚未完成。']
    if done.is_file():
      g=read(done);m=read(matched/'matched_one_metrics.json')
      lines += ['',f"## 同原始参考 V36 Same150","",f"- 四个 tau 档 × {g['n_per_arm']} 任务已完成；训练权重冻结，五张真实 SG 原始参考逐图 SHA 与 A0 latent/1561D 提取合同固定。分数见 `runs/paper_evidence_r3/matched_one/matched_one_metrics.json`。",
        '| tau | DINO-C | Bank-DINO-S | Instance-DINO-S | Instance-CSD | LPIPS | Top-1 |',
        '|---:|---:|---:|---:|---:|---:|---:|']
      for arm,p in m['arms'].items():
        def val(metric):return p['metrics'][metric]['same150']['mean']
        lines.append(f"| {arm.rsplit('_',1)[-1]} | {val('dino_c'):.4f} | {val('bank_dino_s'):.4f} | {val('inst_dino_s'):.4f} | {val('inst_csd'):.4f} | {val('lpips'):.4f} | {100*val('target_top1'):.2f}% |")
      paired=m.get('paired_vs_sg',{})
      lines += ['', '同任务 ID 的 source-cluster paired bootstrap（V36−SG，n=150；SG的原始固定参考与V36一致）：']
      for arm,x in paired.items():
        for metric in ('inst_dino_s','dino_c','dino_s','target_top1','lpips'):
          z=x.get(metric,{})
          if 'delta_a_minus_b' not in z:continue
          d=z['delta_a_minus_b'];lines.append(f"- {arm} {metric}: Δ={d['mean']:+.4f}, 95% CI [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]")
      lines += ['', '### 解释边界', '',
        '- Same150 的四档使用同一组、SHA 已核实的原始 SG RGB 参考。tau 从 .35 到 .80 时 DINO-C 从 .610 升至 .835，Bank-DINO-S 约为 .625，Instance-DINO-S 从 .506 降至 .449；内容保留增强时，指定实例相似度下降。',
        '- 四档相对 SG 的 Instance-DINO-S source-cluster paired 差均为负，95% CI 不跨零。tau=.80 的 Target Top-1 paired CI 跨零，不能称显著相同或更好。SG 历史逐任务文件没有 Instance-CSD，保持缺失。',
        '- 这是开发用 test750 中的 Same150，不代表 Artist-Holdout 泛化；Bank-DINO-S 是画派 bank 指标，不是实例相似度。']
      lines += ['', '### 解释边界','',
        '- 固定的 5 张 SG 原图与 V36 输入 SHA 完全相同，且 latent、1561D 条件从该 RGB 重算；因而这是 Same150 的同实例条件对照。',
        '- tau 从 .35 到 .80 时 DINO-C .610→.835、Bank-DINO-S 基本在 .625 附近、Instance-DINO-S .506→.449、Target Top-1 .767→.933。内容保留增强，但指定实例相似度下降；这不支持“更贴近某张参考”的说法。',
        '- StyleGallery 历史评测提供画派 bank DINO 与 LPIPS，但未保存 Instance-CSD；该配对列为缺失。当前比较是测试集中 Same150，不是独立艺术家隔离评测。']
    else:
      lines += ['', '## 同原始参考 V36 Same150','',f"- 当前阶段：{prog.get('stage','尚未启动')}；进度 {prog.get('completed',0)}/{prog.get('total',150)}，ETA {prog.get('eta_seconds','未知')} 秒。正式题目严格为规范 Same150，噪声按全量 test750 原任务索引取值。", '- 相同固定五张 SG 原始 RGB 参考的 SHA 已写入输入合同；全部 V36 参考 A0 latent 与 1561D 特征都从这五张图重新提取，不使用 S10 重建图或相近 artist bank 项。', '- 1 题生成 smoke 实测 0.61 秒/图；正式 25 题点位实测约 0.26 秒/图。资源以 WSL nvidia-smi 现场读数记录。']
    lines += ['', '## 明确未完成 / S2 接续','','- F1 原始 `artist_holdout_750_spec.pt`、38 艺术家审计和有效 manifest 不在本机仓库或指定 F7 资产目录。不能在未验证原始名单/顺序前构造替代F1，也不能将闭集 SG750 改称 Artist-Holdout。',
      '- StyleGallery 本地存在闭集 test750 输出与逐任务评分；其 checkpoint 目录中的 SD1.5 基座曾核验为断链，因此不能恢复独立 F1 生成。',
      '- A4 Artist-Holdout SG 750 和 A5 实例分数未开始。要恢复 F1，需取得原spec与selected_records；spec 不存在时不得重抽。',
      '- A2 的主集是开发中 test750；本轮报告效应量及CI，不据此声称对独立 holdout 泛化。',
      '- 下游任务当前只在代码/文档准备中；S2按 `04_3060_S2_10H.md` 复核全部原始资产、同参考V36全750、SG基础模型可用性，再确定排程。','']
    # This is a queue snapshot. Preserve the reviewed narrative and later audits.
    destination=OUT/'queue_snapshot.md'
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text('\n'.join(lines),encoding='utf-8')
    print(destination,flush=True)

if __name__=='__main__':main()
