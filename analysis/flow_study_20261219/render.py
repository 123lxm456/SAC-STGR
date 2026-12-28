"""Generate group figures, tables and diagnostics from extracted records."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
import numpy as np
import pandas as pd

base=Path(__file__).resolve().parent
data=base/'data'
findfont('Times New Roman',fallback_to_default=False)
mpl.rcParams.update({'font.family':'Times New Roman','font.size':10,'pdf.fonttype':42,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.edgecolor':'#485463',
 'axes.labelcolor':'#142235','text.color':'#142235','xtick.labelsize':9,'ytick.labelsize':9,
 'legend.frameon':False,'path.simplify':False,'axes.formatter.useoffset':False})
groups={'comparison':['m1','ppo','fcfs','mixed'],'ablation':['m1','s0','b0','a_b']}
names=dict(m1='M1',ppo='PPO',fcfs='FCFS',mixed='Wang',s0='w/o Risk Predictor',
           b0='w/o Spatial Interaction',a_b='w/o Biased Attention')
colors=dict(zip(names,['#005BA8','#CE5415','#008565','#8953A5','#CE5415','#008565','#8953A5']))
labels={'aql':'AQL (veh)','awt':'AWT (s)','reference_cr_percent':'CR (%)','mean_speed':'Mean Speed (m/s)',
        'arrived':'Completed Vehicles (veh)','total':'Total Reward (physical sum)',
        'efficiency':'Efficiency Reward (sum)','loss':'Risk Model Loss (BCE)','author':'Wang Training Reward (sum)'}
keys=list(labels)[:5]
sign=np.array([-1,-1,-1,1,1])
train=pd.read_csv(data/'epochs.csv')
test=pd.read_csv(data/'curves.csv')
ends=pd.read_csv(data/'endpoints.csv')
assert len(train)==3600 and len(test)==126000
assert train[keys].notna().all().all()
def save(fig,path):
    for fmt in ['pdf','png']:
        fig.savefig(path.with_suffix('.'+fmt),dpi=600,facecolor='white')
    plt.close(fig)

def plot(folder,ms,df,training):
    folder.mkdir(exist_ok=True,parents=True)
    x='epoch' if training else 'simulation_steps'
    cols=keys+(['total','efficiency','loss'] if training else [])
    if training and 'mixed' in ms:
        cols+=['author']
    n=3 if training else 2
    fig,axes=plt.subplots(n,3,figsize=(10.5,2.77*n+.42))
    fig.subplots_adjust(left=.073,right=.982,top=1-.48/fig.get_figheight(),bottom=.49/fig.get_figheight(),wspace=.33,hspace=.53)
    handles={}
    stats=[]
    for i,(ax,key) in enumerate(zip(axes.flat,cols)):
        for m in ms:
            part=df[df.method==m]
            if part.empty or part[key].isna().all():
                continue
            y=part.pivot(index=x,columns='seed',values=key)[[11,23,37]]
            mu=y.mean(axis=1,skipna=False)
            sd=y.std(axis=1,ddof=1,skipna=False)
            stats.append(pd.DataFrame({x:y.index,'method':m,'metric':key,'mean':mu,'sd':sd,'n':y.count(axis=1)}))
            ax.fill_between(y.index,mu-sd,mu+sd,color=colors[m],alpha=.14,lw=0)
            handles[m],=ax.plot(y.index,mu,color=colors[m],lw=1.15 if m=='m1' else .97,
                                 label=names[m],zorder=4 if m=='m1' else 3)
        ax.set_title(f'({chr(97+i)})  '+labels[key],loc='left',fontweight='bold',fontsize=11,pad=7)
        ax.set_xlim(1,200 if training else 2000)
        ax.set_xticks([1,50,100,150,200] if training else [1,500,1000,1500,2000])
        ax.set_xlabel('Epoch' if training else 'Simulation Steps',labelpad=2)
        ax.grid(axis='y',color='#DCE2E8',lw=.55)
        ax.set_axisbelow(True)
        ax.tick_params(length=3,width=.65)
    for ax in list(axes.flat)[len(cols):]:
        ax.axis('off')
        ax.legend(handles=list(handles.values()),loc='upper left',bbox_to_anchor=(.02,.96),fontsize=11)
        ax.text(.06,.14,'Mean ± 1 sample SD  |  3 seeds\n'+('Loss excludes w/o Risk Predictor' if training else 'Cumulative through each step'),transform=ax.transAxes,linespacing=1.45)
    if len(cols)==9:
        fig.legend(handles=list(handles.values()),loc='upper center',ncol=3,bbox_to_anchor=(.5,1.006))
    pd.concat(stats).to_csv(folder/'statistics.csv',index=False)
    save(fig,folder/'curves')

def tables(folder,ms,f,group):
    d=ends[ends.flow==f].groupby('method')[keys]
    mu=d.mean().loc[ms]
    sd=d.std().loc[ms]
    best=(mu*sign).eq((mu*sign).max())
    diff=(mu.loc['m1']-mu)*sign
    pct=100*diff/mu.replace(0,np.nan)
    pd.concat({'mean':mu,'sd':sd,'best':best,'gain_pct':pct.drop('m1'),
               'oriented_delta':diff.drop('m1')},axis=1).stack(level=1,future_stack=True).rename_axis(['method','metric']).to_csv(folder/'results.csv')
    fig=plt.figure(figsize=(10.5,4.35))
    ax=fig.add_axes([.02,0,.96,1],xlim=(0,1),ylim=(0,1))
    ax.axis('off')
    xx=[.01,.288,.451,.61,.765,.919]
    for top,gain in [(.89,False),(.36,True)]:
        title='Relative improvement of M1 (%)' if gain else group.title()+'  /  '+f+'     '+ 'Mean ± sample SD across three seeds'
        ax.text(.001,top+.049,title,weight='bold',fontsize=12)
        head=['Baseline' if gain else 'Method','AQL (veh)','AWT (s)','CR (%)','Speed (m/s)','Arrived (veh)']
        rows=ms[1:] if gain else ms
        for j,name in enumerate(head):
            ax.text(xx[j],top-.039,name,ha='center' if j else 'left',va='center',weight='bold')
        ax.hlines([top,top-.078,top-.078*(len(rows)+1)],0,1,lw=[1.15,.55,1.15],color='#142235')
        for i,m in enumerate(rows):
            y=top-.117-i*.078
            ax.text(xx[0],y,names[m],va='center')
            for j,k in enumerate(keys):
                digits=[5,3,4,3,2][j]
                v=pct.loc[m,k]
                string=('N/A' if pd.isna(v) else f'{v:+.2f}') if gain else f'{mu.loc[m,k]:.{digits}f} ± {sd.loc[m,k]:.{digits}f}'
                ax.text(xx[j+1],y,string,ha='center',va='center',weight='bold' if best.loc[m,k] and not gain else 'normal')
    ax.text(.001,.012,'Lower AQL, AWT and CR are preferred. Higher speed and arrival counts are preferred. Positive gains favor M1.',fontsize=9)
    save(fig,folder/'tables')

for group,ms in groups.items():
    dest=base/group
    dest.mkdir(exist_ok=True)
    plot(dest/'training',ms,train,True)
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.25))
    fig.subplots_adjust(left=.105,right=.976,top=.755,bottom=.18,wspace=.35)
    for ax,key,title in zip(axes,['common','common_mean'],['(a)  Common Reward per Epoch','(b)  Common Reward per Action']):
        for m in ms:
            if m=='fcfs':
                continue
            g=train[train.method==m].groupby('epoch')[key]
            y,s=g.mean(),g.std()
            ax.fill_between(y.index,y-s,y+s,color=colors[m],alpha=.14,lw=0)
            ax.plot(y.index,y,color=colors[m],lw=1,label=names[m])
        ax.set(xlim=(1,200),xlabel='Epoch',xticks=[1,50,100,150,200])
        ax.set_title(title,fontsize=11,weight='bold',loc='left')
        ax.grid(axis='y',lw=.5,alpha=.4)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=4,fontsize=9)
    save(fig,dest/'training/common_reward')
    for f,df in test.groupby('flow'):
        plot(dest/f,ms,df,False)
        tables(dest/f,ms,f,group)
        print(group,f,flush=True)

