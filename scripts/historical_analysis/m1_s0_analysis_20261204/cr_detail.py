from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
x=pd.read_csv(p/'data/test_cumulative.csv')
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42,'savefig.bbox':'tight'})
fig,axes=plt.subplots(1,2,figsize=(7.2,2.8),layout='constrained')
for ax,start,title in zip(axes,[1,300],['Full horizon','Detail: steps 300-1500']):
 for method,c,ls in [('m1','#0077BB','-'),('s0','#EE7733','--')]:
  z=x[(x.method==method)&(x.simulation_steps>=start)].pivot(index='simulation_steps',columns='seed',values='reference_cr_percent')
  v=z.mean(axis=1).where(z.notna().sum(axis=1)==3);s=z.std(axis=1,ddof=1)
  ax.plot(v.index,v,color=c,ls=ls,lw=1.2,label=method.upper());ax.fill_between(v.index,v-s,v+s,color=c,alpha=.13,lw=0)
 ax.set(xlabel='Simulation Steps',ylabel='CR (%)',title=title);ax.legend(frameon=False);ax.grid(alpha=.2)
for ext in ['png','svg','pdf']:fig.savefig(p/'figures'/('test_cr_detail.'+ext),dpi=450)
plt.close(fig)
