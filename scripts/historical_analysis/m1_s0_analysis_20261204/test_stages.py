from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent;r=p.parents[1]/'plan/p5/runs/m1-s0-300ep-20261203T090407826661977'
rows=[]; blocks=[]
for method in ['m1','s0']:
 for seed in [11,23,37]:
  df=pd.read_csv(r/'closed-loop'/method/str(seed)/'nominal'/str(seed)/'test-curves.csv').set_index('simulation_steps')
  for t in [500,1000,1500]:rows.append(dict(method=method,seed=seed,step=t,**df.loc[t].to_dict()))
  for lo,hi in [(1,500),(501,1000),(1001,1500)]:
   end=df.loc[hi];begin=df.loc[lo-1] if lo>1 else end*0
   n=end.reference_conflicts-begin.reference_conflicts;den=end.intersection_entries-begin.intersection_entries
   blocks.append(dict(method=method,seed=seed,first_step=lo,last_step=hi,aql=(end.aql*hi-begin.aql*(lo-1))/(hi-lo+1),awt=(end.awt*hi-begin.awt*(lo-1))/(hi-lo+1),reference_cr_percent=100*n/den if den else None,reference_conflicts=n,intersection_entries=den))
a=pd.DataFrame(rows);b=pd.DataFrame(blocks)
a.to_csv(p/'tables/test_checkpoints.csv',index=False);b.to_csv(p/'tables/test_blocks.csv',index=False)
print('CUMULATIVE CHECKPOINT MEANS');print(a.groupby(['method','step'])[['aql','awt','reference_cr_percent']].mean().to_string())
print('NONOVERLAPPING BLOCK MEANS');print(b.groupby(['method','first_step'])[['aql','awt','reference_cr_percent']].mean().to_string())
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42,'savefig.bbox':'tight'})
fig,axes=plt.subplots(1,3,figsize=(9.4,2.7),layout='constrained')
for ax,field,label in zip(axes,['aql','awt','reference_cr_percent'],['AQL (veh)','AWT (s)','CR (%)']):
 for method,color,style in [('m1','#0077BB','-'),('s0','#EE7733','--')]:
  z=b[b.method==method].groupby('last_step')[field];v=z.mean();s=z.std(ddof=1)
  ax.errorbar(v.index,v,yerr=s,color=color,ls=style,marker='o',ms=3,lw=1,capsize=3,label=method.upper())
 ax.set(xlabel='Simulation Steps (block end)',ylabel=label,xticks=[500,1000,1500]);ax.grid(alpha=.2);ax.legend(frameon=False)
for ext in ['png','svg','pdf']:fig.savefig(p/'figures'/('test_nonoverlapping_blocks.'+ext),dpi=450)
plt.close(fig)
