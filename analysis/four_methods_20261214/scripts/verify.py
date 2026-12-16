"""Independent post-extraction checks; no training or testing."""
from pathlib import Path
import sys,json,hashlib,gzip,importlib.util
import numpy as np
import pandas as pd
from PIL import Image
O=Path(__file__).resolve().parents[1];R=O.parents[1];D=O/'data'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for v in iter(lambda:f.read(1048576),b''):h.update(v)
 return h.hexdigest()
def check(v,s):
 if not v:raise AssertionError(s)
 checks.append(s)
checks=[]
tr=pd.read_csv(D/'training_per_seed.csv');te=pd.read_csv(D/'test_per_seed.csv');cu=pd.read_csv(D/'test_cumulative_per_seed.csv')
check(len(tr)==1800 and len(te)==12 and len(cu)==12000,'1800 training epochs, 12 full test runs, 12000 cumulative rows')
check(set(tr.method)=={'m1','ppo','wang'} and set(te.method)=={'m1','fcfs','ppo','wang'},'FCFS excluded from training; all four methods included in testing')
for (m,s),g in tr.groupby(['method','seed']):check(set(g.epoch)==set(range(1,201)) and len(g)==200,f'{m}/{s}: complete 200 epochs')
for (m,s),g in cu.groupby(['method','seed']):check(set(g.simulation_steps)==set(range(1,1001)) and len(g)==1000,f'{m}/{s}: complete 1000 steps')
# Recompute independent aggregation from CSV using pandas mean/std and compare all fields.
for fname,raw,x in [('training_mean_std.csv',tr,'epoch'),('test_cumulative_mean_std.csv',cu,'simulation_steps'),('test_final_mean_std.csv',te,None)]:
 agg=pd.read_csv(D/fname)
 for k,rows in agg.groupby('metric'):
  keys=['method']+([x] if x else [])
  q=raw.groupby(keys)[k].agg(['mean','std','count']).reset_index()
  merge=rows.merge(q,on=keys,suffixes=('_saved','_new'),validate='one_to_one')
  check(len(merge)==len(rows),fname+'/'+k+': matching groups')
  ok=merge['count'].eq(3)
  check(np.array_equal(merge.n.to_numpy(),merge['count'].to_numpy()),fname+'/'+k+': seed counts')
  for f in ['mean','std']:
   expected=merge[f+'_new'].where(ok)
   check(np.allclose(merge[f+'_saved'],expected,equal_nan=True,rtol=1e-10,atol=1e-10),fname+'/'+k+': '+f)
for (m,s),g in cu.groupby(['method','seed']):
 row=te[(te.method==m)&(te.seed==s)].iloc[0];last=g.sort_values('simulation_steps').iloc[-1]
 for k in ['aql','awt','reference_cr_percent','mean_speed','arrived','successful_arrivals']:
  check(np.isclose(last[k],row[k],rtol=1e-12,atol=1e-12),f'{m}/{s}/{k}: curve endpoint equals complete-run metric')
 check((g.sort_values('simulation_steps').arrived.diff().dropna()>=0).all(),f'{m}/{s}: cumulative completed count monotonic')
check(tr[tr.method=='wang'].efficiency_reward_sum.isna().all(),'Wang unrecorded efficiency component remains missing')
check(tr[tr.method!='m1'].risk_loss.isna().all(),'Risk loss not fabricated for other methods')
for m in ['m1','ppo','fcfs','wang']:
 run=R/('experiments/wang-common-200-v1' if m=='wang' else 'experiments/joint-20261208T141950408833973');internal='mixed' if m=='wang' else m
 for seed in [11,23,37]:
  p=run/'closed-loop'/internal/str(seed)/'nominal'/str(seed)
  res=json.loads((p/'result.json').read_text())
  for k,v in res['metrics'].items():
   if isinstance(v,(int,float)) and k in te:
    actual=te[(te.method==m)&(te.seed==seed)][k].item()
    check(np.isclose(actual,v,rtol=1e-12,atol=1e-12),f'{m}/{seed}: original '+k)
  if m!='fcfs':
   p=run/'online'/internal/str(seed);res=json.loads((p/'result.json').read_text())
   if m=='wang':items=res['checkpoint_files'].items()
   else:items=[('actor.pth',res['actor_sha256'])]+([('risk.pth',res['risk_sha256'])] if m=='m1' else [])
   for fn,h in items:check(sha(p/fn)==h,f'{m}/{seed}: final checkpoint SHA256 '+fn)

# Aggregate reward summaries must reconcile to original complete-run accounting.
for m in ['m1','ppo']:
 for seed in [11,23,37]:
  directory=R/'experiments/joint-20261208T141950408833973/online'/m/str(seed)
  original=json.loads((directory/'result.json').read_text())['rewards']
  rows=tr[(tr.method==m)&(tr.seed==seed)]
  for key in ['reward_sum','reward_count','efficiency_reward_sum','efficiency_reward_count','risk_reward_sum','collision_reward_sum']:
   check(np.isclose(rows[key].sum(),original[key],rtol=1e-9,atol=1e-7),f'{m}/{seed}: epoch '+key+' reconciles to full run')
  if m=='m1':
   bucket={k:[] for k in range(1,201)}
   with (directory/'training.jsonl').open(encoding='utf-8') as stream:
    for line in stream:
     row=json.loads(line)
     if row.get('risk_loss') is not None:bucket[(row['decision_steps']-1)//1000+1].append(row['risk_loss'])
   for epoch,values in bucket.items():
    expected=np.mean(values) if values else np.nan
    stored=rows[rows.epoch==epoch].risk_loss.item()
    check(np.isclose(expected,stored,equal_nan=True,rtol=1e-12,atol=1e-12),f'{m}/{seed}/{epoch}: actual risk-update BCE average')

imp=pd.read_csv(D/'relative_improvements.csv')
for _,r in imp.iterrows():
 exp=100*((r.baseline_mean-r.m1_mean) if r.direction=='lower' else (r.m1_mean-r.baseline_mean))/abs(r.baseline_mean) if r.baseline_mean else np.nan
 check(np.isclose(exp,r.relative_improvement_percent,equal_nan=True),r.metric+'/'+r.baseline+': improvement formula')
# Explicitly exercise the zero-denominator rule without adding synthetic experimental observations.
from analyze import relative_improvement
for lower in [True,False]:
 check(np.isnan(relative_improvement(te[te.method=='m1'].aql.mean(),0,lower)),'Actual improvement function: zero baseline is undefined, direction='+str(lower))
manifest=json.loads((D/'source_manifest.json').read_text())
for i,r in enumerate(manifest):
 p=R/r['path'];check(p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],'unchanged input: '+r['path'])
 if i%1000==0:print('Verified input hashes:',i,'/',len(manifest),flush=True)
font=json.loads((D/'font.json').read_text());check(font['family']=='Times New Roman' and sha(Path(font['path']))==font['sha256'],'Times New Roman exact font file')
figures=[]
for p in sorted(list((O/'figures').rglob('*.png'))+list((O/'tables').glob('*.png'))):
 with Image.open(p) as im:
  dpi=im.info.get('dpi',(0,0));check(all(abs(a-600)<.1 for a in dpi),str(p.relative_to(O))+': 600 DPI')
  figures.append(dict(path=p.relative_to(O).as_posix(),pixels=im.size,dpi=dpi))
 pdf=p.with_suffix('.pdf');check(pdf.exists() and pdf.read_bytes().startswith(b'%PDF'),str(pdf.relative_to(O))+': PDF exists')
 blob=pdf.read_bytes();check(b'/FontFile2' in blob and b'/Subtype /Image' not in blob,str(pdf.relative_to(O))+': embedded TrueType, no raster image')
check(len(figures)==20,'18 figure pairs and 2 three-line table pairs')
# Freeze final artifact hashes; source manifest is independently checked above.
result=dict(status='pass',check_count=len(checks),input_files_verified=len(manifest),
    source_hashes_unchanged=True,checks=checks,figures=figures,
    undefined_test_points=cu[['aql','awt','reference_cr_percent','mean_speed','arrived']].isna().sum().to_dict(),
    note='Descriptive statistics only; no significance claim. Simulator and learners were never executed.')
(D/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k not in ['checks','figures']},ensure_ascii=False,indent=2))
