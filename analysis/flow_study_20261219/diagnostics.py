from pathlib import Path
import pandas as pd
import numpy as np

d=Path(__file__).resolve().parent/'data'
t=pd.read_csv(d/'training.csv')
wang=pd.read_csv(d/'wang_components.csv').assign(method='mixed')
idx=['method','seed','epoch']
t=t.set_index(idx)
t.update(wang.set_index(idx)[['count','collision','efficiency']])
t=t.reset_index()
t['common']=t.efficiency+t.collision
t['common_mean']=t.common/t['count']
np.testing.assert_allclose(t.common+t.risk.fillna(0),t.total,atol=1e-6)
t.to_csv(d/'epochs.csv',index=False)
u=pd.read_csv(d/'curves.csv')
z=pd.read_csv(d/'endpoints.csv')
keys=['reference_cr_percent','awt','arrived','mean_speed','aql']
# Non-overlapping windows. Compute temporal variation within each run first.
t['window']=((t.epoch-1)//20+1)*20
w=t.groupby(['method','window','seed'])[keys+['total','loss','efficiency','risk','simulation_steps']]
byseed=w.mean()
a=byseed.groupby(level=[0,1])
win=pd.concat({'mean':a.mean(),'seed_sd':a.std(),'within_sd':w.std().groupby(level=[0,1]).mean()},axis=1)
win.to_csv(d/'windows.csv')
print(win.loc[(slice(None),[20,40,100,180,200]),'mean'].round(3).to_string())
print(win.xs(200,level=1)[['seed_sd','within_sd']].T.round(3).to_string())
print(t.groupby('method').simulation_steps.agg(['min','max']))
print(t.groupby('method').loss.count())
snap=u[u.simulation_steps.isin([500,1000,1500,2000])].groupby(['flow','method','simulation_steps'])[keys].mean()
snap.to_csv(d/'snapshots.csv')
print(snap.loc[(slice(None),['m1','ppo'],slice(None)),:].round(4))
q=z.set_index(['flow','method','seed'])[keys+['successful_arrivals','collision_events_per_1000_departed','completion_fraction']]
delta=q.sub(q.xs('m1',level=1).reindex(q.index.droplevel(1)).values)
delta.to_csv(d/'baseline_minus_m1.csv')
print(delta.reference_cr_percent.unstack().round(4))
print(z[z.method=='m1'][['flow','seed']+keys+['completion_fraction']].round(4))
print(z.groupby(['flow','method'])[keys].std().round(4))
