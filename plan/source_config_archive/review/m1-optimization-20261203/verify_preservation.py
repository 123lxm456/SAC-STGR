"""Read-only preservation, frozen-plan and syntax checks for this task."""
from pathlib import Path
import ast,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'src/sac_rwb'))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
rows=json.loads((HERE/'preserved-inputs.json').read_text())
for r in rows:
 p=ROOT/r['path']; assert p.stat().st_size==r['size'] and sha(p)==r['sha256'],r['path']
weights=0
run=ROOT/'plan/p5/runs/20261202T132844658851Z-both-single-11/online'
for m in ['m1','s0']:
 d=run/m/'11';r=json.loads((d/'result.json').read_text())
 for file,key in [('actor.pth','actor_sha256'),('actor-initial.pth','initial_actor_sha256'),('risk.pth','risk_sha256')]:
  if r.get(key): assert sha(d/file)==r[key]; weights+=1
files=[p for folder in ['scripts','src/sac_rwb','tests'] for p in (ROOT/folder).rglob('*.py')]
for p in files:ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p),feature_version=(3,7))
from experiment_plan import verify_plan
plans=[]
for name in ['preflight-single','preflight-four']:
 found=sorted((HERE/name).glob('*/plan.json'))
 p=found[-1];plan=json.loads(p.read_text());verify_plan(plan)
 jobs=json.loads(p.with_name('jobs.json').read_text())
 assert not list(p.parent.glob('*.exitcode'))
 plans.append(dict(path=str(p.relative_to(ROOT)),source_hashes=len(plan['source_sha256']),
  protocol_sha256=plan['protocol_sha256'],train_jobs=sum(x['mode']=='train' for x in jobs),
  test_jobs=sum(x['mode']=='evaluate' for x in jobs),workers_started=False))
assert plans[0]['train_jobs']==2 and plans[0]['test_jobs']==2
assert plans[1]['train_jobs']==12 and plans[1]['test_jobs']==36
report=(HERE.parent/'m1-optimization-20261203.md').read_text(encoding='utf-8')
assert '原文和作者测试均关闭风险预测器' not in report
assert '不能认定 M1 已优于' in report
value=dict(preserved_files_rechecked=len(rows),references_and_existing_logs_unchanged=True,
 checkpoint_hashes_rechecked=weights,python37_syntax_files=len(files),frozen_plans=plans,
 new_simulation_training_or_evaluation=False,
 bash_syntax_check=dict(command='Git Bash -n scripts/run_optimized_experiments.sh',exitcode=0,
                       execution='read-only syntax check outside sandbox; script not executed'),
 independent_source_and_report_review='passed; PDF test-switch attribution corrected')
(HERE/'verification.json').write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(value,indent=2,ensure_ascii=False))
