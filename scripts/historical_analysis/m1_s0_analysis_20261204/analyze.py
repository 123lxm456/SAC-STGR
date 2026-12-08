"""Offline read-only experiment analysis. Only writes within this output folder."""
from pathlib import Path
import sys,json,hashlib,gzip,bisect
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
RUN=ROOT/'plan/p5/runs/m1-s0-300ep-20261203T090407826661977'
sys.path.insert(0,str(ROOT/'src/sac_rwb'))
from algos.p5_metrics import PhysicalMetrics
SEEDS=[11,23,37]
COLORS={'m1':'#0077BB','s0':'#EE7733'}
FIELDS=[('reference_cr_percent','CR (%)'),('reward_sum','Total Reward (sum)'),('efficiency_reward_sum','Efficiency Reward (sum)'),('risk_loss','Risk Model Loss (BCE)'),('aql','AQL (veh)'),('awt','AWT (s)')]
manifest=[]
checks=dict(training_epochs=0,physical_steps=0,test_steps=0,update_rows=0)
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
def track(p): manifest.append(dict(path=p.relative_to(ROOT).as_posix(),sha256=digest(p),bytes=p.stat().st_size))
def read(p):
 track(p)
 return json.loads(p.read_text(encoding='utf-8'))
def same(a,b):
 if a is None or b is None:return a is None and b is None
 if isinstance(a,(int,float)) and isinstance(b,(int,float)):return bool(np.isclose(a,b,rtol=1e-10,atol=1e-12))
 return a==b
def audit(p,expected,curve=None,logical=None):
 track(p); acc=PhysicalMetrics(); h=hashlib.sha256()
 with gzip.open(p,'rb') as f:
  for line in f:
   h.update(line); acc.add(json.loads(line))
   if curve is not None:
    r=curve.iloc[acc.steps-1]; values=acc.summary()
    for k in curve.columns: assert same(None if pd.isna(r[k]) else r[k],values[k]),(str(p),acc.steps,k)
 got=acc.summary()
 assert all(same(v,got[k]) for k,v in expected.items()),str(p)
 if logical: assert h.hexdigest()==logical
 checks['physical_steps']+=acc.steps
 return got
def csv(df,name):df.to_csv(OUT/'data'/name,index=False,float_format='%.15g')
def panel(ax,data,field,label,xkey,smooth=False):
 for method in ['m1','s0']:
  s=data[data.method==method]
  if not s[field].notna().any():continue
  p=s.pivot(index=xkey,columns='seed',values=field)
  q=p.rolling(10,min_periods=10).mean().where(p.notna()) if smooth else p
  n=q.notna().sum(axis=1); mean=q.mean(axis=1).where(n==3); sd=q.std(axis=1,ddof=1).where(n==3)
  c=COLORS[method]
  if smooth:ax.plot(p.index,p.mean(axis=1).where(p.notna().sum(axis=1)==3),color=c,alpha=.22,lw=.5)
  ax.fill_between(mean.index,mean-sd,mean+sd,color=c,alpha=.13,linewidth=0)
  ax.plot(mean.index,mean,color=c,lw=1.25,ls='-' if method=='m1' else '--',label=method.upper())
 ax.set(xlabel='Epoch' if xkey=='epoch' else 'Simulation Steps',ylabel=label)
 ax.grid(alpha=.2,lw=.5); ax.xaxis.set_major_locator(MaxNLocator(6,integer=True)); ax.legend(frameon=False,fontsize=8)
 ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,4),useMathText=True)
def savefig(fig,name):
 for ext in ['png','svg','pdf']:fig.savefig(OUT/'figures'/(name+'.'+ext),dpi=450)
 plt.close(fig)
def main():
 for f in ['data','figures','tables']:(OUT/f).mkdir(exist_ok=True)
 summary=read(RUN/'summary.json'); read(ROOT/'plan/p5/m1_s0_paired.json')
 assert summary['completed'] and summary['training_seeds']==SEEDS
 train=[]; tests=[]; endpoints=[]; updates=[]
 for method in ['m1','s0']:
  for seed in SEEDS:
   d=RUN/'online'/method/str(seed); result=read(d/'result.json')
   assert result['completed'] and result['decision_steps']==300000
   assert result['protocol_sha256']==summary['protocol_sha256']
   files=sorted(d.glob('metrics-episode-*.json')); assert len(files)==300
   records=[]
   for i,f in enumerate(files):
    assert f.name==f'metrics-episode-{i:04d}.json'
    m=read(f); r=read(d/f'reward-episode-{i:04d}.json')
    assert r['episode']==i+1 and r['decision_steps']==(i+1)*1000
    assert r['reward_count']==r['efficiency_reward_count']
    assert same(r['reward_sum'],r['efficiency_reward_sum']+r['risk_reward_sum']+r['collision_reward_sum'])
    audit(d/f'physical-episode-{i:04d}.jsonl.gz',m)
    records.append(dict(method=method,seed=seed,epoch=i+1,**m,**{k:v for k,v in r.items() if k!='episode'},risk_loss=np.nan,risk_loss_count=0))
   f=d/'training.jsonl'; track(f); buckets=[[] for _ in records]; prev=0
   ends=[r['decision_steps'] for r in records]
   with f.open(encoding='utf-8') as stream:
    for line in stream:
     r=json.loads(line); step=r['decision_steps']; assert prev<step<=300000; prev=step
     epoch=bisect.bisect_left(ends,step)+1; assert r['epoch']==epoch
     loss=r.get('risk_loss')
     if loss is not None:
      assert method=='m1' and np.isfinite(loss)
      buckets[epoch-1].append(loss); updates.append(dict(method=method,seed=seed,epoch=epoch,decision_steps=step,risk_loss=loss))
     checks['update_rows']+=1
   for r,v in zip(records,buckets):
    if v:r.update(risk_loss=float(np.mean(v)),risk_loss_count=len(v))
   for k in ['reward_sum','reward_count','efficiency_reward_sum','risk_reward_sum','collision_reward_sum']:
    assert same(sum(r[k] for r in records),result['rewards'][k]),(method,seed,k)
   train.extend(records); checks['training_epochs']+=300
   d=RUN/'closed-loop'/method/str(seed)/'nominal'/str(seed); test=read(d/'result.json')
   assert test['completed'] and test['protocol_sha256']==summary['protocol_sha256']
   assert test.get('inference',{}).get('calls',0)==0
   for k in ['sac_updates','risk_updates','policy_updates']:assert test.get(k,0)==0
   f=d/'test-curves.csv'; track(f); curve=pd.read_csv(f); assert len(curve)==1500
   got=audit(d/'physical.jsonl.gz',test['metrics'],curve,test['physical_sha256'])
   original=next(r for r in summary['per_seed'] if r['method']==method and r['seed']==seed)
   for k in got:
    if k in original:assert same(got[k],original[k]),k
   tests.append(curve.assign(method=method,seed=seed)); endpoints.append(dict(method=method,seed=seed,**got));checks['test_steps']+=1500
   print(f'Audited {method.upper()} seed {seed}: 300 epochs + 1500 test steps',flush=True)
 tr=pd.DataFrame(train); te=pd.concat(tests,ignore_index=True); ep=pd.DataFrame(endpoints)
 csv(tr,'training_epochs.csv');csv(te,'test_cumulative.csv');csv(ep,'test_per_seed.csv');csv(pd.DataFrame(updates),'risk_updates.csv')
 stats=[]
 for field in ['aql','awt','reference_cr_percent','collision_events_per_1000_departed','collision_vehicle_fraction','completion_fraction','mean_speed','reference_conflicts','intersection_entries','collision_pair_events','collision_vehicles','successful_arrivals','unfinished_departed_vehicles']:
  a,b=[ep[ep.method==m][field].to_numpy() for m in ['m1','s0']]
  stats.append(dict(metric=field,m1_mean=a.mean(),m1_sd=a.std(ddof=1),s0_mean=b.mean(),s0_sd=b.std(ddof=1),difference=a.mean()-b.mean(),relative_reduction_percent=100*(b.mean()-a.mean())/b.mean(),paired_differences=';'.join(map(str,a-b))))
 pd.DataFrame(stats).to_csv(OUT/'tables/test_summary.csv',index=False)
 windows=[]
 for method in ['m1','s0']:
  for seed in SEEDS:
   s=tr[(tr.method==method)&(tr.seed==seed)]
   for lo,hi in [(1,50),(51,100),(101,150),(151,200),(201,250),(251,300)]:
    for field,_ in FIELDS+[('reward_mean',''),('efficiency_reward_mean','')]:
     v=s[s.epoch.between(lo,hi)][field].dropna()
     if len(v):windows.append(dict(method=method,seed=seed,first_epoch=lo,last_epoch=hi,metric=field,mean=v.mean(),within_seed_sd=v.std(ddof=1),n=len(v)))
 pd.DataFrame(windows).to_csv(OUT/'tables/training_windows.csv',index=False)
 plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42,'savefig.bbox':'tight','axes.formatter.useoffset':False})
 fig,axes=plt.subplots(3,2,figsize=(7.2,8.2),layout='constrained')
 for ax,(field,label) in zip(axes.flat,FIELDS):panel(ax,tr,field,label,'epoch',True)
 savefig(fig,'training_overview')
 tf=[(k,dict(FIELDS)[k]) for k in ['aql','awt','reference_cr_percent']]
 fig,axes=plt.subplots(1,3,figsize=(9.4,2.7),layout='constrained')
 for ax,(f,l) in zip(axes,tf):panel(ax,te,f,l,'simulation_steps')
 savefig(fig,'test_overview')
 for mode,data,fields,xkey in [('training',tr,FIELDS,'epoch'),('test',te,tf,'simulation_steps')]:
  for f,l in fields:
   fig,ax=plt.subplots(figsize=(3.5,2.7),layout='constrained');panel(ax,data,f,l,xkey,mode=='training');savefig(fig,mode+'_'+f)
  fig,axes=plt.subplots(len(fields),3,figsize=(10,2*len(fields)),squeeze=False,layout='constrained')
  for i,(f,l) in enumerate(fields):
   for j,seed in enumerate(SEEDS):
    ax=axes[i,j]
    for method in ['m1','s0']:
     s=data[(data.method==method)&(data.seed==seed)]
     if s[f].notna().any():ax.plot(s[xkey],s[f],color=COLORS[method],ls='-' if method=='m1' else '--',lw=.75,label=method.upper())
    ax.set(xlabel='Epoch' if mode=='training' else 'Simulation Steps',ylabel=l,title=f'Seed {seed}');ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=7)
  savefig(fig,mode+'_all_seeds_raw')
 fig,axes=plt.subplots(1,2,figsize=(7.2,2.6),layout='constrained')
 for ax,f,l in zip(axes,['reward_mean','efficiency_reward_mean'],['Total Reward / vehicle-action','Efficiency Reward / vehicle-action']):panel(ax,tr,f,l,'epoch',True)
 savefig(fig,'training_normalized_reward')
 agg=[]
 for mode,data,xkey,fields in [('training',tr,'epoch',[f for f,_ in FIELDS]+['reward_mean','efficiency_reward_mean']),('test',te,'simulation_steps',[f for f,_ in tf])]:
  for field in fields:
   for (method,x),g in data.groupby(['method',xkey]):
    v=g[field].dropna();agg.append(dict(split=mode,method=method,metric=field,x=x,n=len(v),mean=v.mean(),sd=v.std(ddof=1)))
 csv(pd.DataFrame(agg),'curve_mean_sd_raw.csv')
 (OUT/'data/source_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 checks.update(source_files=len(manifest),figures=len(list((OUT/'figures').glob('*.png'))),protocol_sha256=summary['protocol_sha256'],python=sys.version,numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__,status='passed')
 (OUT/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8');print(json.dumps(checks,indent=2))
if __name__=='__main__':main()
