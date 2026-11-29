"""Quality-gated evaluation for E .75 and P .72 on RTX 3060."""
from __future__ import annotations
import argparse,json,time,os
from pathlib import Path
from .common import ROOT,read,write,sha
OUT=ROOT/'runs/paper_evidence_r3/s3'
BUNDLE=ROOT/'runs/deploy_bundle_v35'


def run(mode:str):
 from exp.deploy_v35 import OPT_OUT_DIR,NON_INFERIORITY_LIMITS
 from exp.paper_audit.f7_3060_audit import generate_variant_test750,measure_variant
 from exp.deploy_v35.eval_gate import paired_cluster_bootstrap
 from src.eval.runner import run_measure_batch_subprocess
 if mode not in ('e','p'): raise ValueError(mode)
 gate=OUT/'deploy_quality_gates.json';gate.parent.mkdir(parents=True,exist_ok=True)
 tag='e_l075' if mode=='e' else 'p_s072'; variant='a0_s10_trt'
 out={'mode':mode,'tag':tag,'protocol':'Canonical test750; source-cluster paired bootstrap; S10B; A0 FP16 TRT with PyTorch rest.','assets':{},'gate':None}
 raw=ROOT/'runs/paper_audit/f7_3060/raw'/f'{variant}_{tag}'
 opt_meas=OPT_OUT_DIR/'test750_gate/measured'/'optimized_'+tag/'eval.json'
 out['assets']['bundle_manifest']=sha(BUNDLE/'manifest.json') if (BUNDLE/'manifest.json').is_file() else None
 out['assets']['optimized_control']=str(opt_meas)
 if not (BUNDLE/'manifest.json').is_file(): out['gate']='blocked_missing_bundle';write(OUT/f'deploy_{mode}_{tag}.json',out);return out
 if not opt_meas.is_file():out['gate']='blocked_missing_optimized_control';write(OUT/f'deploy_{mode}_{tag}.json',out);return out
 if not (raw/'meta.json').is_file():
  generate_variant_test750(variant,mode,batch=4)
 meas=ROOT/'runs/paper_audit/f7_3060/measured'/f'{variant}_{tag}'/'eval.json'
 if not meas.is_file():
  run_measure_batch_subprocess([(raw,meas.parent,f'{variant}_{tag}')],write_png=False,micro_batch=4)
  if not meas.is_file():
   candidates=list(meas.parent.glob('**/eval.json'))
   if candidates:meas=candidates[0]
 if not meas.is_file():raise FileNotFoundError(meas)
 ci=paired_cluster_bootstrap(meas,opt_meas)
 checks={}
 cross=ci['cross600'];same=ci['same150']
 checks['dino_c']=cross['dino_c']['ci95_lo']>=NON_INFERIORITY_LIMITS['dino_c_min_delta']
 checks['dino_s']=cross['dino_s']['ci95_lo']>=NON_INFERIORITY_LIMITS['dino_s_min_delta']
 checks['csd_top1']=cross['csd_top1_pp']['ci95_lo']>=NON_INFERIORITY_LIMITS['csd_top1_pp_min_delta']
 checks['same150']=same['csd_top1_pp']['ci95_lo']>=NON_INFERIORITY_LIMITS['same150_pp_min_delta']
 checks['lpips']=cross['lpips']['ci95_hi']<=NON_INFERIORITY_LIMITS['lpips_max_delta']
 out['candidate']=str(meas);out['control']=str(opt_meas);out['paired_bootstrap']=ci;out['checks']=checks;out['gate']='pass' if all(checks.values()) else 'reject_or_inconclusive'
 out['source_sha256']={'candidate':sha(meas),'control':sha(opt_meas)}
 write(OUT/f'deploy_{mode}_{tag}.json',out)
 print(json.dumps(out,indent=2),flush=True);return out

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['e','p'],required=True);run(ap.parse_args().mode)