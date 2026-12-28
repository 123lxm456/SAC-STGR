"""Render only the audited v2 records, with vector paths and embedded Times."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
import pandas as pd
import numpy as np
base=Path(__file__).resolve().parent
d=base/'data'
findfont('Times New Roman',fallback_to_default=False)
mpl.rcParams.update({'font.family':'Times New Roman','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.edgecolor':'#43576A','axes.labelcolor':'#172C42','text.color':'#172C42','xtick.labelsize':9,'ytick.labelsize':9,'legend.frameon':False,'path.simplify':False,'axes.formatter.useoffset':False,'axes.unicode_minus':True})
groups={'comparison':['m1','ppo','fcfs','mixed'],'ablation':['m1','s0','b0','a_b']}
names=dict(m1='M1',ppo='PPO',fcfs='FCFS',mixed='Wang',s0='w/o Risk Predictor',b0='w/o Spatial Interaction',a_b='w/o Biased Attention')
colors=dict(zip(names,['#005DA9','#CE5315','#00856C','#8D4DA2','#CE5315','#00856C','#8D4DA2']))
titles=dict(aql='AQL (veh/group)',awt='AWT (s)',reference_cr_percent='CR (%)',mean_speed='Mean Speed (m/s)',arrived='Completed Vehicles (veh)',total='Total Reward (SAC / PPO)',efficiency='Efficiency Reward (sum)',loss='Risk Model Loss (balanced BCE)',physical='Wang Physical Reward (sum)',author='Wang Training Reward (sum)',common_mean='Base Reward / Action (SAC / PPO)',objective='Risk Optimization Objective',natural='Natural-Sample BCE')
keys=list(titles)[:5]
t=pd.read_csv(d/'epochs.csv')
u=pd.read_csv(d/'curves.csv')
z=pd.read_csv(d/'endpoints.csv')
assert (len(t),len(u),len(z))==(3600,226800,63)
def save(fig,path):
    for ext in ['pdf','png']:fig.savefig(path.with_suffix('.'+ext),dpi=600,facecolor='white')
    plt.close(fig)
def plot(folder,ms,df,train,cycles=False):
    folder.mkdir(parents=True,exist_ok=True)
    x='epoch' if train else 'simulation_steps'
    ticks=[1,50,100,150,200] if train else [1,900,1800,2700,3600]
    if cycles:
        ticks=[9,54,99,144,198]
        df=df[df.epoch<=198].copy()
        df.epoch=9*((df.epoch-1)//9+1)
        df=df.groupby(['method','seed','epoch'],as_index=False).mean(numeric_only=True)
    metrics=keys+(['total','efficiency','loss','objective','natural','common_mean'] if train else [])
    if train and 'mixed' in ms:
        metrics.remove('natural')
        metrics+=['physical','author']
        df=df.copy()
        df['physical']=df.total.where(df.method=='mixed')
        df.loc[df.method=='mixed',['total','common_mean']]=np.nan
    n=4 if train else 2
    fig,axs=plt.subplots(n,3,figsize=(11,2.73*n+.73))
    H=fig.get_figheight()
    fig.subplots_adjust(left=.073,right=.981,top=1-.90/H,bottom=.48/H,wspace=.335,hspace=.57)
    handles={}
    stats=[]
    for i,(ax,k) in enumerate(zip(axs.flat,metrics)):
        for m in ms:
            part=df[df.method==m]
            if part[k].dropna().empty:continue
            y=part.pivot(index=x,columns='seed',values=k)[[11,23,37]]
            mu=y.mean(axis=1,skipna=False)
            sd=y.std(axis=1,ddof=1,skipna=False)
            stats.append(pd.DataFrame({x:y.index,'method':m,'metric':k,'mean':mu,'sd':sd,'n':y.count(axis=1)}))
            ax.fill_between(y.index,mu-sd,mu+sd,color=colors[m],alpha=.145,lw=0)
            handles[m],=ax.plot(y.index,mu,color=colors[m],lw=1.08 if m=='m1' else .88,zorder=4 if m=='m1' else 3,label=names[m])
        ax.set_title('('+chr(97+i)+')  '+titles[k],loc='left',fontsize=10.6,weight='bold',pad=6)
        ax.set(xlim=(1,ticks[-1]),xticks=ticks,xlabel='Epoch (cycle end)' if cycles else ('Epoch' if train else 'Simulation Steps'))
        ax.grid(axis='y',color='#DDE5EC',lw=.55)
        ax.set_axisbelow(True)
        ax.tick_params(length=3,width=.65)
    for ax in list(axs.flat)[len(metrics):]:
        ax.axis('off')
        note=('Predictor metrics exclude the model\nwithout a risk predictor.\n\nEach epoch uses 1,000 decisions.' if train else 'All values cover steps 1 through t.\nArrivals are cumulative unique IDs.\n\nUndefined ratios are left blank.')
        ax.text(.06,.78,note,transform=ax.transAxes,va='top',linespacing=1.6)
    fig.text(.073,1-.18/H,folder.parent.name.title()+'   /   '+('Nine-Epoch Means' if cycles else folder.name.title()),weight='bold',fontsize=13,va='center')
    fig.text(.98,1-.18/H,'Mean ± 1 sample SD     /     3 seeds',ha='right',va='center')
    fig.legend(handles=list(handles.values()),ncol=4,loc='upper center',bbox_to_anchor=(.5,1-.27/H))
    pd.concat(stats).to_csv(folder/('cycle_statistics.csv' if cycles else 'statistics.csv'),index=False)
    save(fig,folder/('cycles' if cycles else 'curves'))
def tables(folder,ms,f):
    g=z[z.flow==f].groupby('method')[keys]
    mu=g.mean().loc[ms]
    sd=g.std().loc[ms]
    sign=np.array([-1,-1,-1,1,1])
    best=(mu*sign).eq((mu*sign).max())
    delta=((mu.loc['m1']-mu)*sign).drop('m1')
    pct=100*delta/mu.drop('m1').replace(0,np.nan)
    pd.concat({'mean':mu,'sd':sd,'best':best,'gain_pct':pct,'oriented_delta':delta},axis=1).stack(level=1,future_stack=True).rename_axis(['method','metric']).to_csv(folder/'results.csv')
    fig=plt.figure(figsize=(11.2,4.7))
    ax=fig.add_axes([.024,0,.952,1],xlim=(0,1),ylim=(0,1))
    ax.axis('off')
    xx=[.004,.282,.443,.598,.752,.916]
    for top,gain in [(.89,False),(.37,True)]:
        title='Relative improvement of M1 (%)' if gain else folder.parent.name.title()+'  /  '+f+'     Mean ± sample SD at step 3,600'
        ax.text(.001,top+.049,title,weight='bold',fontsize=12)
        head=['Baseline' if gain else 'Method','AQL (veh/group)','AWT (s)','CR (%)','Speed (m/s)','Arrived (veh)']
        rows=ms[1:] if gain else ms
        for j,label in enumerate(head):ax.text(xx[j],top-.037,label,ha='center' if j else 'left',va='center',weight='bold')
        ax.hlines([top,top-.074,top-.074*(len(rows)+1)],0,1,lw=[1.15,.55,1.15],color='#172C42')
        for i,m in enumerate(rows):
            y=top-.111-i*.074
            ax.text(xx[0],y,names[m],va='center')
            for j,k in enumerate(keys):
                prec=[4,2,4,3,2][j]
                val=mu.loc[m,k]
                string=f'{val:.{prec}f} ± {sd.loc[m,k]:.{prec}f}'
                if gain:
                    v=pct.loc[m,k]
                    string='N/A' if pd.isna(v) else f'{v:+.2f}'
                ax.text(xx[j+1],y,string,ha='center',va='center',weight='bold' if best.loc[m,k] and not gain else 'normal')
    ax.text(.001,.027,'Lower AQL, AWT and CR are preferred. Higher speed and arrivals are preferred. Positive improvements favor M1.',fontsize=9)
    save(fig,folder/'tables')
if __name__=='__main__':
 for group,ms in groups.items():
    dest=base/group
    dest.mkdir(exist_ok=True)
    for f,df in u.groupby('flow'):
        plot(dest/f,ms,df,False)
        tables(dest/f,ms,f)
        print(group,f,flush=True)
    plot(dest/'training',ms,t,True)
    plot(dest/'training',ms,t,True,True)
    print(group,'training',flush=True)

