from pathlib import Path
import json,numpy as np,pandas as pd
run=Path('plan/p5/runs/m1-s0-300ep-20261203T090407826661977')
for method in ['m1','s0']:
 print(method)
 seed_rows=[]
 for seed in [11,23,37]:
  d=run/'online'/method/str(seed)
  rows=[]
  for i in range(300):
   m=json.loads((d/f'metrics-episode-{i:04d}.json').read_text());r=json.loads((d/f'reward-episode-{i:04d}.json').read_text());rows.append(dict(epoch=i+1,**m,**r))
  seed_rows.append(pd.DataFrame(rows).assign(seed=seed))
 df=pd.concat(seed_rows)
 for k in ['reference_cr_percent','reward_sum','efficiency_reward_sum','reward_mean','efficiency_reward_mean','aql','awt']:
  vals=[]
  for lo,hi in [(1,50),(51,100),(101,150),(151,200),(201,250),(251,300)]:
   b=df[df.epoch.between(lo,hi)]
   means=b.groupby('seed')[k].mean();sd=b.groupby('seed')[k].std()
   vals.append(f'{means.mean():.6g}(seedSD={means.std():.4g},withinSD={sd.mean():.4g})')
  print(k,' | '.join(vals))
 for seed in [11,23,37]:
  d=run/'online'/method/str(seed); bucket={}
  with (d/'training.jsonl').open() as f:
   for l in f:
    r=json.loads(l)
    if r.get('risk_loss') is not None:bucket.setdefault(r['epoch'],[]).append(r['risk_loss'])
  if bucket:
   for lo,hi in [(1,50),(251,300)]:
    means=[np.mean(v) for e,v in bucket.items() if lo<=e<=hi]
    print('loss',seed,lo,hi,np.mean(means),np.std(means,ddof=1))
