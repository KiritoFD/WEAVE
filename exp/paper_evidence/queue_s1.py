"""Small tmux queue runner for the S1 Same150 sequence."""
from __future__ import annotations
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/paper_evidence_r3/s1'
LOG=OUT/'logs'
ENV=os.environ.copy()
ENV.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
ENV['TORCH_HOME']=str(ROOT.parent/'eval_cache/torch')
ENV['WEAVE_EVAL_CACHE_ROOT']=str(ROOT.parent/'eval_cache')

def run(name,args):
    p=subprocess.run([sys.executable,'-u','-m',*args],cwd=ROOT,env=ENV,stdout=(LOG/name).open('w',encoding='utf-8'),stderr=subprocess.STDOUT)
    if p.returncode: raise SystemExit(f'{name} failed rc={p.returncode}')

def main():
    OUT.mkdir(parents=True,exist_ok=True);LOG.mkdir(parents=True,exist_ok=True)
    (OUT/'exit_code').unlink(missing_ok=True)
    run('A3_score.log',['exp.paper_evidence.same150','--stage','score'])
    run('B2_smoke.log',['exp.paper_evidence.matched_one','--stage','generate','--resume','--limit','1','--batch','1'])
    # CPU statistics do not contend with the GPU generation process.
    stats=subprocess.Popen([sys.executable,'-u','-m','exp.paper_evidence.stats_s1'],cwd=ROOT,env=ENV,stdout=(LOG/'A2_stats.log').open('w',encoding='utf-8'),stderr=subprocess.STDOUT)
    run('B2_pilot.log',['exp.paper_evidence.matched_one','--stage','generate','--resume','--limit','25','--batch','4'])
    run('B2_generate.log',['exp.paper_evidence.matched_one','--stage','generate','--resume','--limit','150','--batch','4'])
    run('B2_score.log',['exp.paper_evidence.matched_one','--stage','score'])
    rc=stats.wait()
    if rc: raise SystemExit(f'A2 stats failed rc={rc}')
    run('REVIEW_S1.log',['exp.paper_evidence.report_s1'])
    (OUT/'exit_code').write_text('0',encoding='ascii')

def run_s2_b2():
    dest=ROOT/'runs/paper_evidence_r3/s2/matched_one'
    env=ENV.copy();env['WEAVE_MATCHED_ONE_DEST']=str(dest)
    dest.mkdir(parents=True,exist_ok=True);(LOG/'S2').mkdir(parents=True,exist_ok=True)
    def task(name,args):
        p=subprocess.run([sys.executable,'-u','-m',*args],cwd=ROOT,env=env,stdout=((LOG/'S2')/name).open('w',encoding='utf-8'),stderr=subprocess.STDOUT)
        if p.returncode:raise SystemExit(f'S2 {name} failed rc={p.returncode}')
    task('B2_smoke_resume.log',['exp.paper_evidence.matched_one','--stage','generate','--resume','--full-test750','--limit','153','--batch','4'])
    task('B2_generate.log',['exp.paper_evidence.matched_one','--stage','generate','--resume','--full-test750','--limit','750','--batch','4'])
    task('B2_score.log',['exp.paper_evidence.matched_one','--stage','score','--full-test750'])
    (ROOT/'docs/CLEAVE_PAPER_REVIEW_R3/REVIEW_S2.md').write_text('S2 B2 completed; see runs/paper_evidence_r3/s2/matched_one/matched_one_metrics.json.\n',encoding='utf-8')

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--s2-b2':run_s2_b2()
    else:main()
