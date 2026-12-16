"""Read-only four-method extraction, aggregation and publication figures.
Run from any directory: python -B <this script>. No simulator/learner is imported.
"""
from pathlib import Path
import sys,json,hashlib,gzip,platform,io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import baseline_reader as b
OUT=Path(__file__).resolve().parents[1]
ROOT=OUT.parents[1]
WANG=ROOT/'experiments/wang-common-200-v1'
SEEDS=(11,23,37)
METHODS=('m1','fcfs','ppo','wang')
LEARN=('m1','ppo','wang')
LABELS=dict(m1='M1',fcfs='FCFS',ppo='PPO',wang='Wang')
COLORS=dict(m1='#0077BB',fcfs='#EE7733',ppo='#009988',wang='#CC3311')
TRAIN=['reference_cr_percent','reward_sum','efficiency_reward_sum','risk_loss','aql','awt','mean_speed','arrived','arrivals_per_1000_steps','efficiency_reward_mean']
PRIMARY=['aql','awt','reference_cr_percent','mean_speed','arrived']
SUPP=['successful_arrivals','collision_pair_events','collision_events_per_1000_departed','collision_vehicle_fraction','completion_fraction','departed','reference_conflicts','intersection_entries']
FIELDS={**b.FIELDS,'completion_fraction':'Collision-free Completion Fraction (0-1)','collision_vehicle_fraction':'Collision Vehicle Fraction (0-1)','reference_cr_percent':'CR (%)','efficiency_reward_mean':'Efficiency Reward per Vehicle Decision','arrivals_per_1000_steps':'Completed Vehicles / 1,000 Simulation Steps'}

def relative_improvement(a,z,lower):
    return np.nan if z==0 else 100*((z-a) if lower else (a-z))/abs(z)

def write(df,name):df.to_csv(OUT/'data'/name,index=False,encoding='utf-8-sig')
def read(p,role='metadata'):return b.read(p,role)
def journal(p):
    p=b.journal_path(p); b.register(p,'Wang physical trajectory')
    with b.open_journal(p,text=False) as f:
        for line in f:yield line

def extract():
    # Vendored, inspectable reader recomputes all 1,200 M1/PPO epochs and 9 tests.
    b.render_plots=lambda *args:None
    b.main()
    train=pd.read_csv(OUT/'data/training_per_seed.csv')
    test=pd.read_csv(OUT/'data/test_per_seed.csv')
    curve=pd.read_csv(OUT/'data/test_cumulative_per_seed.csv')
    summaries=json.loads((OUT/'data/training_run_summary.json').read_text())
    plan=read(WANG/'plan.json','Wang frozen protocol')
    base=read(b.RUN/'plan.json','baseline frozen protocol')
    assert plan['protocol']['training_seeds']==list(SEEDS)
    for split in ['train','test-nominal']:
        assert plan['scenarios'][split]['scenario_id']==base['scenarios'][split]['scenario_id']
    for rel,expected in plan['baseline_files'].items():
        assert b.sha(b.RUN/rel)==expected,rel
    tr=[]; te=[]; cu=[]
    for seed in SEEDS:
        d=WANG/'online/mixed'/str(seed)
        result=read(d/'result.json','Wang completed training')
        assert result['completed'] and result['completed_epochs']==200 and result['decision_steps']==200000
        assert result['protocol_sha256']==plan['protocol_sha256'] and result['seed']==seed
        b.register(d/'checkpoint.pkl','Wang final frozen model')
        assert b.manifest[-1]['sha256']==result['checkpoint_files']['checkpoint.pkl']
        history=read(d/'training-summary.json','committed Wang epoch directories')
        assert [r['epoch'] for r in history]==list(range(1,201))
        for r in history:
            e=d/r['directory']; assert e.resolve().is_relative_to(d.resolve())
            assert read(e/'summary.json','committed Wang epoch summary')==r
            physical=b.PhysicalMetrics()
            for line in journal(e/'physical.jsonl'):physical.add(json.loads(line))
            assert physical.summary()==r['metrics'],str(e)
            tr.append(dict(method='wang',seed=seed,epoch=r['epoch'],**r['metrics'],
                decision_steps=r['decision_steps'],reward_sum=r['author_reward_sum'],
                reward_count=r['agent_transitions'],physical_reward_sum=r['physical_reward_sum'],
                shield_overrides=r['shield_overrides'],epsilon=r['epsilon'],
                risk_loss=np.nan,efficiency_reward_sum=np.nan,efficiency_reward_mean=np.nan,
                arrivals_per_1000_steps=1000*r['metrics']['arrived']/r['metrics']['simulation_steps']))
        summaries.append(dict(method='wang',seed=seed,policy_updates=result['policy_updates'],
            training_seconds_this_attempt=result['elapsed_this_attempt_seconds'],risk_updates=0))
        d=WANG/'closed-loop/mixed'/str(seed)/'nominal'/str(seed)
        ev=read(d/'result.json','Wang frozen evaluation')
        assert ev['completed'] and ev['evaluation_seed']==seed and ev['protocol_sha256']==plan['protocol_sha256']
        assert ev['scenario_id']==base['scenarios']['test-nominal']['scenario_id']
        assert ev['checkpoint_sha256']==result['checkpoint_files']['checkpoint.pkl']
        assert all(ev[k]==0 for k in ['policy_updates','sac_updates','ppo_updates','risk_updates'])
        p=b.journal_path(d/'physical.jsonl');assert b.sha(p)==ev['physical_storage_sha256']
        physical=b.PhysicalMetrics(); h=hashlib.sha256()
        for line in journal(p):
            h.update(line);physical.add(json.loads(line)); s=physical.summary()
            cu.append(dict(method='wang',seed=seed,**{k:s[k] for k in ['simulation_steps',*PRIMARY,*SUPP]}))
        assert physical.steps==1000 and physical.summary()==ev['metrics'] and h.hexdigest()==ev['physical_sha256']
        te.append(dict(method='wang',seed=seed,shield_overrides=ev['shield_overrides'],**physical.summary()))
        print('Audited Wang seed',seed,': 200 epochs and frozen 1000-step test',flush=True)
    train=pd.concat([train,pd.DataFrame(tr)],ignore_index=True)
    test=pd.concat([test,pd.DataFrame(te)],ignore_index=True)
    curve=pd.concat([curve,pd.DataFrame(cu)],ignore_index=True)
    # Supplementary safety curves need not be present in the legacy baseline curve export.
    # Core requested metrics and successful_arrivals are complete for all four methods.
    write(train,'training_per_seed.csv');write(test,'test_per_seed.csv');write(curve,'test_cumulative_per_seed.csv')
    ta=b.aggregate(train,'epoch',TRAIN);ca=b.aggregate(curve,'simulation_steps',PRIMARY+['successful_arrivals'])
    fa=b.aggregate(test.assign(endpoint=1000),'endpoint',PRIMARY+SUPP).drop(columns='endpoint')
    write(ta,'training_mean_std.csv');write(ca,'test_cumulative_mean_std.csv');write(fa,'test_final_mean_std.csv')
    changes=[]
    for k in PRIMARY+SUPP[:5]:
        a=fa.query('method=="m1" and metric==@k')['mean'].item()
        for m in ('fcfs','ppo','wang'):
            z=fa.query('method==@m and metric==@k')['mean'].item()
            low=k in ['aql','awt','reference_cr_percent','collision_pair_events','collision_events_per_1000_departed','collision_vehicle_fraction']
            changes.append(dict(metric=k,baseline=m,m1_mean=a,baseline_mean=z,absolute_change=a-z,
                direction='lower' if low else 'higher',relative_improvement_percent=relative_improvement(a,z,low),
                zero_baseline_status='undefined; use absolute change' if z==0 else 'defined'))
    write(pd.DataFrame(changes),'relative_improvements.csv')
    # All windows and seeds; not a selected best window or a formal convergence claim.
    windows=[]
    for m in LEARN:
        for seed in SEEDS:
            for lo,hi in [(1,20),(21,50),(51,100),(101,150),(151,180),(181,200)]:
                g=train[(train.method==m)&(train.seed==seed)&train.epoch.between(lo,hi)]
                for k in TRAIN:
                    windows.append(dict(method=m,seed=seed,window=f'{lo}-{hi}',metric=k,n=g[k].count(),
                        mean=g[k].mean(),epoch_std=g[k].std(ddof=1)))
    write(pd.DataFrame(windows),'training_window_diagnostics.csv')
    write(curve[curve.simulation_steps.isin([250,500,750,1000])],'test_checkpoints_per_seed.csv')
    (OUT/'data/training_run_summary.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2),encoding='utf-8')
    for pattern in ['src/sac_rwb/algos/p5_metrics.py','src/sac_rwb/algos/journal_io.py','src/sac_rwb/algos/main_risk.py','experiments/wang-common-200-v1/online/mixed/*/effective-rllib-config.json','src/sac_rwb/algos/joint_risk.py','src/sac_rwb/algos/risk_optimization.py','src/sac_rwb/algos/original_models.py','src/sac_rwb/algos/system_baselines.py','src/sac_rwb/Env.py','src/sac_rwb/core/physical_reward.py','src/sac_rwb/core/sumo_interface.py','src/sac_rwb/sac/SAC.py','scripts/p5_worker.py','scripts/reward_logging.py','src/sac_rwb/algos/mixed_author/*.py']:
        for p in ROOT.glob(pattern):b.register(p,'metric/algorithm implementation evidence')
    for run in [b.RUN,WANG]:
        for p in (run/'scenarios').rglob('*'):
            if p.is_file():b.register(p,'frozen scenario configuration')
    # Deduplicate files registered in multiple roles, preserving the full audit paths.
    manifest={r['path']:r for r in b.manifest}
    (OUT/'data/source_manifest.json').write_text(json.dumps(list(manifest.values()),ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'data/environment.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__),indent=2),encoding='utf-8')
    return ta,ca,fa

def style():
    font=fm.findfont('Times New Roman',fallback_to_default=False)
    plt.rcParams.update({'font.family':'Times New Roman','font.size':10,'axes.labelsize':10,'axes.titlesize':10,
        'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,
        'grid.linewidth':.5,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':600,'axes.formatter.useoffset':False})
    (OUT/'data/font.json').write_text(json.dumps(dict(family='Times New Roman',path=font,sha256=b.sha(Path(font))),indent=2),encoding='utf-8')

def panel(ax,agg,k,x,methods):
    for m in methods:
        g=agg[(agg.method==m)&(agg.metric==k)].sort_values(x)
        if not g['mean'].notna().any():continue
        xx=g[x].to_numpy();y=g['mean'].to_numpy();s=g['std'].to_numpy()
        ax.plot(xx,y,color=COLORS[m],lw=1.15,label=LABELS[m],ls='-')
        ax.fill_between(xx,y-s,y+s,color=COLORS[m],alpha=.16,lw=0)
    ax.set_xlabel('Epoch' if x=='epoch' else 'Simulation Steps');ax.set_ylabel(FIELDS[k])
    ax.set_xlim(1,200 if x=='epoch' else 1000)
    if ax.lines:ax.legend(frameon=False,ncol=min(4,len(ax.lines)),loc='best')

def save(fig,path):
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(OUT/(str(path)+'.'+ext),dpi=600,bbox_inches='tight')
    plt.close(fig)

def plots(ta,ca):
    style()
    for k in TRAIN:
        if k in ['reward_sum','arrived']:
            fig,axes=plt.subplots(3,1,figsize=(6.6,7.5),sharex=True,sharey=k=='arrived')
            for ax,m in zip(axes,LEARN):panel(ax,ta,k,'epoch',[m]);ax.set_title(LABELS[m])
            fig.suptitle('Method-specific Training Objectives' if k=='reward_sum' else 'Epoch Counts: Different Simulation Horizons',fontsize=11)
        else:
            fig,ax=plt.subplots(figsize=(6.5,3.7));panel(ax,ta,k,'epoch',LEARN)
            if k=='risk_loss':ax.set_title('M1: Mean BCE over Actual Updates per Epoch')
            if k.startswith('efficiency'):ax.set_title('M1 / PPO: Wang Component Not Recorded')
        save(fig,'figures/training/train_'+k)
    for k in PRIMARY+['successful_arrivals']:
        fig,ax=plt.subplots(figsize=(6.5,3.7));panel(ax,ca,k,'simulation_steps',METHODS)
        ax.set_title('Cumulative Statistics from Step 1')
        if k in ['arrived','successful_arrivals']:ax.set_ylabel('Cumulative '+FIELDS[k])
        if k=='reference_cr_percent':
            small=ax.inset_axes([.42,.38,.55,.39])
            for m in METHODS:
                g=ca[(ca.method==m)&(ca.metric==k)&(ca.simulation_steps>=250)]
                xx=g.simulation_steps.to_numpy(); yy=g['mean'].to_numpy();ss=g['std'].to_numpy()
                small.plot(xx,yy,color=COLORS[m],lw=.9);small.fill_between(xx,yy-ss,yy+ss,color=COLORS[m],alpha=.16,lw=0)
            small.set_title('Detail: Steps 250-1000',fontsize=7);small.tick_params(labelsize=6)
        save(fig,'figures/test/test_'+k)
    for folder,agg,x,ks,ms in [('training',ta,'epoch',['reference_cr_percent','aql','awt','mean_speed','efficiency_reward_mean','arrivals_per_1000_steps'],LEARN),('test',ca,'simulation_steps',PRIMARY+['successful_arrivals'],METHODS)]:
        fig,axes=plt.subplots(2,3,figsize=(13,7))
        for ax,k in zip(axes.flat,ks):panel(ax,agg,k,x,ms)
        save(fig,'figures/'+folder+'/'+folder+'_overview')

def tables(fa):
    style()
    specs=[('main_results',PRIMARY),('safety_audit',SUPP[:5])]
    for name,ks in specs:
        data=[];best=[]
        for k in ks:
            vals=[fa.query('method==@m and metric==@k').iloc[0] for m in METHODS]
            low=k in ['aql','awt','reference_cr_percent','collision_pair_events','collision_events_per_1000_departed','collision_vehicle_fraction']
            opt=(min if low else max)(v['mean'] for v in vals)
            data.append([FIELDS.get(k,k)]+[f"{v['mean']:.4f} ± {v['std']:.4f}" for v in vals])
            best.append([np.isclose(v['mean'],opt,rtol=0,atol=1e-12) for v in vals])
        cols=['Metric']+[LABELS[m] for m in METHODS]
        fig,ax=plt.subplots(figsize=(11,2.6));ax.axis('off')
        tab=ax.table(cellText=data,colLabels=cols,loc='center',cellLoc='center',colWidths=[.28,.18,.18,.18,.18])
        tab.auto_set_font_size(False);tab.set_fontsize(10);tab.scale(1,1.8)
        for (r,c),cell in tab.get_celld().items():
            cell.visible_edges='';cell.set_linewidth(.7)
            if r==0:cell.visible_edges='TB';cell.set_text_props(weight='bold')
            if r==len(data):cell.visible_edges='B'
            if r>0 and c>0 and best[r-1][c-1]:cell.set_text_props(weight='bold')
        ax.set_title('Mean ± Sample SD across Three Seeds',pad=5)
        save(fig,'tables/'+name)
        md=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
        tex=['% Requires booktabs; best means are bold; n=3, ddof=1.',r'\begin{tabular}{lrrrr}',r'\toprule',' & '.join(cols)+r' \\',r'\midrule']
        for row,bs in zip(data,best):
            md.append('| '+row[0]+' | '+' | '.join('**'+v+'**' if flag else v for v,flag in zip(row[1:],bs))+' |')
            cells=[v.replace('±',r'$\pm$') for v in row]
            cells[0]=cells[0].replace('%',r'\%').replace('_',r'\_')
            tex.append(cells[0]+' & '+' & '.join(r'\textbf{'+v+'}' if flag else v for v,flag in zip(cells[1:],bs))+r' \\')
        tex.extend([r'\bottomrule',r'\end{tabular}'])
        (OUT/'tables'/(name+'.md')).write_text('\n'.join(md)+'\n',encoding='utf-8')
        (OUT/'tables'/(name+'.tex')).write_text('\n'.join(tex)+'\n',encoding='utf-8')
    imp=pd.read_csv(OUT/'data/relative_improvements.csv')
    lines=['| Metric | M1 vs FCFS (%) | M1 vs PPO (%) | M1 vs Wang (%) |','|---|---:|---:|---:|']
    for k in PRIMARY+SUPP[:5]:
        cells=[]
        for m in METHODS[1:]:
            v=imp.query('metric==@k and baseline==@m').relative_improvement_percent.item()
            cells.append(f'{v:+.2f}' if np.isfinite(v) else 'N/A (zero baseline)')
        lines.append('| '+FIELDS.get(k,k)+' | '+' | '.join(cells)+' |')
    (OUT/'tables/relative_improvements.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

if __name__=='__main__':
    if '--render-only' in sys.argv:
        ta=pd.read_csv(OUT/'data/training_mean_std.csv');ca=pd.read_csv(OUT/'data/test_cumulative_mean_std.csv');fa=pd.read_csv(OUT/'data/test_final_mean_std.csv')
    else:ta,ca,fa=extract()
    plots(ta,ca);tables(fa)
    print('Finished figures/tables:',len(list((OUT/'figures').rglob('*.png'))),'figure pairs',flush=True)
