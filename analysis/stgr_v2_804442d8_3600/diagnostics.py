from pathlib import Path
import numpy as np
import pandas as pd
d=Path(__file__).resolve().parent/'data'
t=pd.read_csv(d/'epochs.csv')
z=pd.read_csv(d/'endpoints.csv')
u=pd.read_csv(d/'curves.csv')
k=['aql','awt','reference_cr_percent','mean_speed','arrived']
train=k+['total','loss','objective','natural','efficiency','common_mean','simulation_steps']
t['cycle']=(t.epoch-1)//9+1
assert (t[t.cycle<=22].groupby(['method','seed','cycle','copies','offset']).size()==1).all()
g=t.groupby(['method','seed','cycle'])[train].mean()
g.to_csv(d/'cycles.csv')
rows=[]
for m,a in g.groupby(level=0):
    for start in (1,6,11,16,18):
        block=a.loc[(m,slice(None),slice(start,start+4)),:]
        avg=block.groupby(level='seed').mean()
        within=block.groupby(level='seed').std().mean()
        for col in train:
            rows.append([m,start,(start-1)*9+1,(start+4)*9,col,avg[col].mean(),avg[col].std(),within[col]])
w=pd.DataFrame(rows,columns=['method','first_cycle','start','end','metric','mean','seed_sd','cycle_sd'])
w.to_csv(d/'windows.csv',index=False)
q=z.set_index(['flow','method','seed'])[k+['successful_arrivals','collision_events_per_1000_departed','completion_fraction']]
diff=q-q.xs('m1',level=1).reindex(q.index.droplevel(1)).values
diff.to_csv(d/'baseline_minus_m1.csv')
snap=u[u.simulation_steps.isin([900,1800,2700,3600])].groupby(['flow','method','simulation_steps'])[k].mean()
snap.to_csv(d/'snapshots.csv')
print(w[w.first_cycle.isin([1,6,18])].pivot(index=['method','start'],columns='metric',values='mean')[['common_mean','efficiency','total','loss','objective','reference_cr_percent']].round(4).to_string())
print(w[(w.first_cycle==18)&w.metric.isin(['reference_cr_percent','common_mean'])].round(5).to_string(index=False))
print(diff.reference_cr_percent.unstack().round(4))
print(t.simulation_steps.agg(['min','max']),t.groupby('method').loss.count())
print(snap.loc[('flow-2',['m1','ppo'],slice(None)),:].round(4).to_string())

