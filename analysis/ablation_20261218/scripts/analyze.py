"""Summaries and publication figures only from the validated local extracts."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from PIL import Image
O=Path(__file__).resolve().parents[1]
D=O/'data';F=O/'figures';B=O/'tables'
for path in [F,F/'training',F/'test',B]:
    path.mkdir(exist_ok=True)
N=dict(m1='M1',s0='w/o Risk Predictor',b0='w/o Spatial Interaction',a_b='w/o Biased Attention')
C=dict(zip(N,['#0077BB','#EE7733','#009988','#CC3311']))
K=['aql','awt','reference_cr_percent','mean_speed','arrived']
TRAIN=[K[2],'reward_sum','efficiency_reward_sum','risk_loss',K[0],K[1],*K[3:]]
SUP=['successful_arrivals','collision_pair_events','collision_events_per_1000_departed','reference_conflicts','intersection_entries']
labels=dict(zip(TRAIN,['CR (%)','Total Reward (sum)','Efficiency Reward (sum)','Risk Model Loss (BCE)','AQL (veh)','AWT (s)','Mean Speed (m/s)','Completed Vehicles (veh)']))
labels.update(base_reward='Base Reward (sum)',arrivals_rate='Arrivals / 1,000 Simulation Steps',successful_arrivals='Collision-free Arrivals (veh)',efficiency_reward_mean='Efficiency Reward per Vehicle Decision')
def csv(df,name):df.to_csv(D/(name+'.csv'),index=False,encoding='utf-8-sig')
def aggregate(df,x,keys,name):
    assert not df.duplicated(['method','seed',x]).any()
    a=df.melt(['method','seed',x],value_vars=keys,var_name='metric').groupby(['method','metric',x]).value.agg(['count','mean','std']).reset_index()
    a.loc[a['count']!=3,['mean','std']]=np.nan
    csv(a,name)
    return a
train=pd.read_csv(D/'training_per_seed.csv')
test=pd.read_csv(D/'test_per_seed.csv')
final=test[test.simulation_steps==1000].copy()
csv(final,'test_final_per_seed')
ta=aggregate(train,'epoch',TRAIN+['base_reward','arrivals_rate','efficiency_reward_mean'],'training_mean_sd')
ca=aggregate(test,'simulation_steps',K+SUP,'test_mean_sd')
ends=ca[ca.simulation_steps==1000]
csv(ends,'test_final_mean_sd')
windows=[]
for l,r in [(1,20),(21,50),(51,100),(101,150),(151,180),(181,200),(151,200)]:
    block=train[train.epoch.between(l,r)]
    for (m,s),g in block.groupby(['method','seed']):
        for k in TRAIN+['base_reward','arrivals_rate','simulation_steps','efficiency_reward_mean','brier','log_loss','balanced_score_recall','balanced_score_false_alarm','positives','risk_reward_sum']:
            v=g[k].dropna()
            windows.append(dict(start=l,end=r,method=m,seed=s,metric=k,n=len(v),avg=v.mean(),within_sd=v.std()))
w=pd.DataFrame(windows)
csv(w,'windows_per_seed')
csv(w.groupby(['start','end','method','metric']).agg(mean=('avg','mean'),seed_sd=('avg','std'),mean_temporal_sd=('within_sd','mean'),n=('avg','count')).reset_index(),'windows')
csv(ca[ca.simulation_steps.isin([100,250,500,750,900,1000])],'test_milestones')
delta=[]
for m in list(N)[1:]:
    for k in K+SUP[:3]:
        aa,bb=[final[final.method==j].set_index('seed')[k].sort_index() for j in ['m1',m]]
        sign=-1 if k in K[:3]+SUP[1:3] else 1
        dif=aa-bb
        delta.append(dict(baseline=m,metric=k,absolute=dif.mean(),paired_sd=dif.std(),improvement_pct=sign*dif.mean()*100/bb.mean() if bb.mean()!=0 else np.nan,
           wins=(sign*dif>0).sum(),ties=(dif==0).sum(),**{'diff_'+str(i):d for i,d in dif.items()}))
delta=pd.DataFrame(delta)
csv(delta,'relative_improvements')
fontpaths=[Path(fm.findfont(fm.FontProperties(family='Times New Roman',weight=weight),fallback_to_default=False)) for weight in ['normal','bold']]
(D/'fonts.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in fontpaths},indent=2))
mpl.rcParams.update({'font.family':'Times New Roman','font.size':10,'axes.labelsize':10,'axes.titlesize':10,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'grid.linewidth':.5,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':600,'axes.formatter.useoffset':False,'path.simplify':False})
(F/'data-manifest.md').write_text("""# Figure sources

All panels use real observations. The SHA-256 inventory is in ../data/inputs.json.

| Panels | Per seed | Plotted estimates | Generator |
|---|---|---|---|
| training/*.png, *.pdf | training_per_seed.csv | training_mean_sd.csv | scripts/analyze.py |
| test/*.png, *.pdf | test_per_seed.csv | test_mean_sd.csv | scripts/analyze.py |
| tables | test_final_per_seed.csv | test_final_mean_sd.csv, relative_improvements.csv | scripts/analyze.py |

CSV paths are relative to ../data. No smoothing. Bands show sample SD for three seeds.
""",encoding='utf-8')
def save(fig,p):
    for ext in ['pdf','png']:
        fig.savefig(p.with_suffix('.'+ext),dpi=600,bbox_inches='tight',pad_inches=.09)
    plt.close(fig)
    pdf=p.with_suffix('.pdf').read_bytes()
    assert b'TimesNewRoman' in pdf and b'/FontFile2' in pdf and b'/Subtype /Image' not in pdf
    with Image.open(p.with_suffix('.png')) as im:
        assert abs(im.info['dpi'][0]-600)<.1
        im.verify()
def legend(fig,methods):
    handles=[Line2D([],[],color=C[m],lw=1.6,label=N[m]) for m in methods]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,1),ncol=len(handles),frameon=False,handlelength=1.7,columnspacing=1.3,handletextpad=.5)
def draw(ax,k,testing,small=False):
    x='simulation_steps' if testing else 'epoch'
    a=ca if testing else ta
    methods=[m for m in N if k!='risk_loss' or m!='s0']
    detail=None
    if testing and k in [K[2],K[3],K[4],'successful_arrivals']:
        pos={K[2]:[.39,.45,.57,.40],K[3]:[.37,.14,.60,.40],K[4]:[.09,.53,.48,.39],'successful_arrivals':[.09,.53,.48,.39]}
        detail=ax.inset_axes(pos[k])
        start=250 if k==K[2] else 700 if k==K[3] else 945
    for m in reversed(methods):
        g=a[(a.method==m)&(a.metric==k)]
        xx=g[x].to_numpy();y=g['mean'].to_numpy();s=g['std'].to_numpy()
        for sub in [ax]+([detail] if detail is not None else []):
            mask=xx>=(1 if sub is ax else start)
            sub.fill_between(xx[mask],(y-s)[mask],(y+s)[mask],alpha=.16,lw=0,color=C[m])
            sub.plot(xx[mask],y[mask],color=C[m],lw=1.15 if sub is ax and not small else .85,ls='-')
    if detail is not None:
        detail.tick_params(labelsize=7,pad=1,length=2)
        detail.set_xlim(start,1000)
        detail.set_xticks([start,(start+1000)//2,1000])
        detail.yaxis.set_major_locator(MaxNLocator(3))
        detail.set_title('Steps '+str(start)+'–1000',fontsize=8,pad=2)
    ax.set_xlim(1,1000 if testing else 200)
    ax.set_xticks([1,200,400,600,800,1000] if testing else [1,40,80,120,160,200])
    ax.set_xlabel('Simulation Steps' if testing else 'Epoch')
    ax.set_ylabel(('Cumulative ' if testing and k in ['arrived','successful_arrivals'] else '')+labels[k])
    ax.yaxis.set_major_locator(MaxNLocator(6))
    return methods
def figures():
    for testing,folder,keys,extras in [(False,'training',TRAIN,['base_reward','efficiency_reward_mean','arrivals_rate']),(True,'test',K,['successful_arrivals'])]:
        for k in keys+extras:
            fig,ax=plt.subplots(figsize=(6.9,3.8))
            methods=draw(ax,k,testing);legend(fig,methods)
            fig.subplots_adjust(top=.87,bottom=.16,left=.13,right=.97)
            save(fig,F/folder/k)
        panels=keys+extras if testing else keys
        fig,axes=plt.subplots(len(panels)//2,2,figsize=(11.2,2.74*(len(panels)//2)+.42))
        for i,(ax,k) in enumerate(zip(axes.flat,panels)):
            draw(ax,k,testing,True)
            ax.set_title('('+chr(97+i)+') '+('Risk Model Loss  ·  Risk Models Only' if k=='risk_loss' else labels[k].split(' (')[0]),loc='left')
        legend(fig,N)
        fig.tight_layout(rect=[0,0,1,.953],h_pad=1.25,w_pad=1.55)
        save(fig,F/folder/(folder+'_overview'))
def table(name,keys,headers,digits,lower,relative=False):
    rows=[];best=[]
    for m in list(N)[int(relative):]:
        row=[N[m]];bold=[False]
        for k,n in zip(keys,digits):
            sel=ends[ends.metric==k].set_index('method')
            v=sel.loc[m,'mean'];sd=sel.loc[m,'std']
            if relative:
                z=delta[(delta.metric==k)&(delta.baseline==m)].improvement_pct.item()
                row.append(f'{z:+.2f}%' if pd.notna(z) else 'N/A')
            else:row.append(f'{v:.{n}f} ± {sd:.{n}f}')
            bold.append(not relative and k not in SUP[3:] and v==(sel['mean'].min() if k in lower else sel['mean'].max()))
        rows.append(row);best.append(bold)
    fig,ax=plt.subplots(figsize=(10.4,.38*(len(rows)+1)+.1))
    ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,len(rows)+1)
    for i,row in enumerate([headers]+rows):
        for j,txt in enumerate(row):
            ax.text(.008 if j==0 else .23+.154*(j-.5),len(rows)+.5-i,txt,va='center',ha='left' if j==0 else 'center',weight='bold' if not i or best[i-1][j] else 'normal',fontsize=10.8)
    for y,lw in [(0,1.3),(len(rows),.65),(len(rows)+1,1.3)]:ax.axhline(y,color='black',lw=lw,clip_on=False)
    fig.subplots_adjust(0,.03,1,.97);save(fig,B/name)
    md=['| '+' | '.join(headers)+' |','|---|'+'---:|'*len(keys)]
    tex=[r'\begin{tabular}{lccccc}',r'\toprule']
    def escape(t):return t.replace('%',r'\%').replace('±',r'$\pm$').replace('↓',r'$\downarrow$').replace('↑',r'$\uparrow$')
    tex.extend([' & '.join(map(escape,headers))+r' \\',r'\midrule'])
    for row,flags in zip(rows,best):
        md.append('| '+' | '.join('**'+v+'**' if b else v for v,b in zip(row,flags))+' |')
        tex.append(' & '.join(r'\textbf{'+escape(v)+'}' if b else escape(v) for v,b in zip(row,flags))+r' \\')
    for ext,lines in [('md',md),('tex',tex+[r'\bottomrule',r'\end{tabular}'])]:
        (B/(name+'.'+ext)).write_text('\n'.join(lines)+'\n',encoding='utf-8')
table('main_results',K,['Method','AQL (veh) ↓','AWT (s) ↓','CR (%) ↓','Speed (m/s) ↑','Arrivals (veh) ↑'],[4,3,4,3,2],K[:3])
table('safety',SUP,['Method','Crash-free trips ↑','Pair events ↓','Events / 1,000 ↓','Reports','Entries'],[2]*5,SUP[1:3])
table('improvements',K,['M1 vs. baseline','AQL','AWT','CR','Speed','Arrivals'],[2]*5,[],True)
figures()
print('All panels and tables exported.')
