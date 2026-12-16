"""Read-only analysis of the frozen three-method experiment. Never runs SUMO."""
from pathlib import Path
import sys, json, hashlib, gzip, bisect, platform
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
RUN = ROOT / 'experiments/joint-20261208T141950408833973'
sys.path.insert(0, str(ROOT / 'src/sac_rwb'))
from algos.p5_metrics import PhysicalMetrics
from algos.journal_io import open_journal, journal_path

SEEDS = (11,23,37)
METHODS = ('m1','fcfs','ppo')
COLORS = dict(m1='#0077BB', fcfs='#EE7733', ppo='#009988')
LABELS = dict(m1='M1',fcfs='FCFS',ppo='PPO')
FIELDS = {'aql':'AQL (veh / group)', 'awt':'AWT (s)',
 'reference_cr_percent':'Reference CR (%)', 'mean_speed':'Average Speed (m/s)',
 'arrived':'Completed Vehicles (veh)', 'successful_arrivals':'Collision-free Arrivals (veh)',
 'reward_sum':'Total Reward (sum)', 'efficiency_reward_sum':'Efficiency Reward (sum)',
 'risk_loss':'Risk Model Loss (BCE)', 'arrivals_per_1000_steps':'Arrivals / 1,000 simulation steps',
 'efficiency_reward_mean':'Efficiency Reward / vehicle decision',
 'collision_pair_events':'Collision Pair Events', 'collision_vehicle_fraction':'Collision Vehicle Fraction',
 'collision_events_per_1000_departed':'Collision events / 1,000 departures'}
manifest=[]

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def register(p, role):
    manifest.append(dict(path=p.relative_to(ROOT).as_posix(), role=role, bytes=p.stat().st_size,
                         sha256=sha(p), mtime_ns=p.stat().st_mtime_ns))

def read(p, role='metadata'):
    register(p,role)
    return json.loads(p.read_text(encoding='utf-8'))

def csv(df, name):
    df.to_csv(OUT/'data'/name,index=False,encoding='utf-8-sig')

def aggregate(df, x, fields):
    rows=[]
    for (m,t), g in df.groupby(['method',x],sort=True):
        for k in fields:
            a=g[k].dropna().to_numpy(dtype=float)
            # No missing seed substitution; full 3-seed means and SD only.
            rows.append(dict(method=m, **{x:t}, metric=k, n=len(a),
                mean=float(a.mean()) if len(a)==3 else np.nan,
                std=float(a.std(ddof=1)) if len(a)==3 else np.nan))
    return pd.DataFrame(rows)

def style():
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,
        'axes.labelsize':10,'axes.titlesize':10,'legend.fontsize':9,
        'axes.spines.top':False,'axes.spines.right':False,
        'axes.grid':True,'grid.alpha':.2,'grid.linewidth':.5,
        'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':450,
        'axes.formatter.useoffset':False})

def panel(ax, agg, metric, x, methods):
    for m in methods:
        g=agg[(agg.method==m)&(agg.metric==metric)].sort_values(x)
        if g['mean'].notna().any():
            xx=g[x].to_numpy(); y=g['mean'].to_numpy(); sd=g['std'].to_numpy()
            ax.plot(xx,y,color=COLORS[m],lw=1.25,label=LABELS[m],
                    ls={'m1':'-','fcfs':'--','ppo':'-.'}[m])
            # Actual +/- SD; never clamp to a nonnegative boundary.
            ax.fill_between(xx,y-sd,y+sd,color=COLORS[m],alpha=.17,linewidth=0)
    ax.set_ylabel(FIELDS[metric]); ax.set_xlabel('Epoch' if x=='epoch' else 'Simulation Steps')
    if ax.lines: ax.legend(frameon=False)

def save(fig, name):
    fig.tight_layout()
    for ext in ('png','pdf'): fig.savefig(OUT/'figures'/f'{name}.{ext}',bbox_inches='tight')
    plt.close(fig)

def main():
    for sub in ('data','figures','plan/review','tables'): (OUT/sub).mkdir(parents=True,exist_ok=True)
    plan=read(RUN/'plan.json','frozen protocol'); protocol=plan['protocol']
    assert protocol['training_seeds']==list(SEEDS)
    protocol_id=plan['protocol_sha256']
    training=[]; risk=[]; results=[]; curves=[]; diagnostics=[]; summaries=[]
    for method in METHODS:
        if method!='fcfs':
            for seed in SEEDS:
                d=RUN/'online'/method/str(seed)
                result=read(d/'result.json','training result')
                assert result['completed'] and result['decision_steps']==200000
                assert result['protocol_sha256']==protocol_id
                endpoints=[]; epoch_rows=[]
                for i in range(200):
                    metrics=read(d/f'metrics-episode-{i:04d}.json','training epoch metrics')
                    reward=read(d/f'reward-episode-{i:04d}.json','training epoch rewards')
                    assert reward['episode']==i+1 and reward['decision_steps']==(i+1)*1000
                    assert reward['reward_count']==reward['efficiency_reward_count']
                    p=journal_path(d/f'physical-episode-{i:04d}.jsonl')
                    register(p,'training physical trajectory')
                    physical=PhysicalMetrics()
                    with open_journal(p,text=True) as f:
                        for line in f: physical.add(json.loads(line))
                    assert physical.summary()==metrics, str(p)
                    r=dict(method=method,seed=seed,epoch=i+1,**metrics,**{k:v for k,v in reward.items() if k!='episode'})
                    r['arrivals_per_1000_steps']=1000*r['arrived']/r['simulation_steps']
                    r['risk_loss']=np.nan
                    endpoints.append(reward['decision_steps']); epoch_rows.append(r)
                p=d/'training.jsonl'; register(p,'training update telemetry')
                buckets=[[] for _ in range(200)]; previous=0
                with p.open(encoding='utf-8') as f:
                    for line in f:
                        u=json.loads(line); t=u['decision_steps']; assert previous<t<=200000
                        previous=t; ix=bisect.bisect_left(endpoints,t)
                        assert u.get('epoch',ix+1)==ix+1
                        if u.get('risk_loss') is not None:
                            assert method=='m1' and np.isfinite(u['risk_loss'])
                            buckets[ix].append(u['risk_loss'])
                        if 'risk_prequential' in u:
                            diagnostics.append(dict(method=method,seed=seed,epoch=ix+1,decision_steps=t,
                                risk_weight=u.get('risk_weight'),**u['risk_prequential']))
                for r,b in zip(epoch_rows,buckets):
                    r['risk_loss']=float(np.mean(b)) if b else np.nan
                    r['risk_loss_count']=len(b)
                training.extend(epoch_rows)
                summaries.append(dict(method=method,seed=seed,training_seconds=result['training_seconds'],
                    risk_updates=result.get('risk_updates',0),policy_updates=result.get('sac_updates') or result.get('ppo_updates'),
                    final_risk_weight=result.get('final_risk_weight'),
                    risk_prequential=result.get('risk_prequential')))
                print(f'Audited training {method} seed {seed}: 200 full epochs',flush=True)
        for seed in SEEDS:
            # FCFS shares the seed directory layout but has no trained model.
            d=RUN/'closed-loop'/method/str(seed)/'nominal'/str(seed)
            result=read(d/'result.json','frozen evaluation result')
            assert result['completed'] and result['protocol_sha256']==protocol_id
            assert result['evaluation_seed']==seed
            assert result['scenario_id']==plan['scenarios']['test-nominal']['scenario_id']
            assert all(result.get(k,0)==0 for k in ('sac_updates','ppo_updates','risk_updates','policy_updates'))
            if method!='fcfs':
                assert result['actor_sha256']==json.loads((RUN/'online'/method/str(seed)/'result.json').read_text())['actor_sha256']
            p=journal_path(d/'physical.jsonl'); register(p,'complete test physical trajectory')
            assert sha(p)==result['physical_storage_sha256']
            h=hashlib.sha256(); physical=PhysicalMetrics()
            with open_journal(p,text=False) as f:
                for line in f:
                    h.update(line); physical.add(json.loads(line)); s=physical.summary()
                    curves.append(dict(method=method,seed=seed,**{k:s[k] for k in
                        ('simulation_steps','aql','awt','reference_cr_percent','mean_speed','arrived','successful_arrivals')}))
            assert h.hexdigest()==result['physical_sha256']
            assert physical.steps==1000 and physical.summary()==result['metrics']
            results.append(dict(method=method,seed=seed,**physical.summary()))
            print(f'Audited test {method} seed {seed}: 1,000 steps, hashes match',flush=True)
    train=pd.DataFrame(training); test=pd.DataFrame(results); curve=pd.DataFrame(curves)
    train_fields=['reference_cr_percent','reward_sum','efficiency_reward_sum','risk_loss','aql','awt','mean_speed','arrived',
                  'arrivals_per_1000_steps','efficiency_reward_mean']
    test_fields=['aql','awt','reference_cr_percent','mean_speed','arrived','successful_arrivals']
    ta=aggregate(train,'epoch',train_fields); ca=aggregate(curve,'simulation_steps',test_fields)
    csv(train,'training_per_seed.csv'); csv(ta,'training_mean_std.csv')
    csv(test,'test_per_seed.csv'); csv(curve,'test_cumulative_per_seed.csv'); csv(ca,'test_cumulative_mean_std.csv')
    # Final statistics come exclusively from each complete per-seed test.
    final_fields=test_fields+['collision_pair_events','collision_events_per_1000_departed','collision_vehicle_fraction','departed','reference_conflicts','intersection_entries','completion_fraction']
    fa=aggregate(test.assign(endpoint=1000),'endpoint',final_fields).drop(columns='endpoint')
    csv(fa,'test_final_mean_std.csv')
    changes=[]
    for k in final_fields:
        if k not in FIELDS and k!='completion_fraction': continue
        lower=k in ('aql','awt','reference_cr_percent','collision_pair_events','collision_events_per_1000_departed','collision_vehicle_fraction')
        a=fa[(fa.method=='m1')&(fa.metric==k)]['mean'].iloc[0]
        for b in ('fcfs','ppo'):
            z=fa[(fa.method==b)&(fa.metric==k)]['mean'].iloc[0]
            changes.append(dict(metric=k,baseline=b,direction='lower' if lower else 'higher',
                m1_mean=a,baseline_mean=z,absolute_change=a-z,
                relative_improvement_percent=100*((z-a) if lower else (a-z))/abs(z) if z else np.nan))
    csv(pd.DataFrame(changes),'relative_improvements.csv')
    csv(pd.DataFrame(diagnostics),'risk_prequential_updates.csv')
    # Descriptive windows are explicitly not formal convergence tests.
    windows=[]
    for m in ('m1','ppo'):
        for seed in SEEDS:
            for lo,hi in ((1,20),(21,50),(51,100),(101,150),(151,180),(181,200)):
                g=train[(train.method==m)&(train.seed==seed)&train.epoch.between(lo,hi)]
                row=dict(method=m,seed=seed,window=f'{lo}-{hi}')
                for k in train_fields:
                    row[k]=g[k].mean()
                    row[k+'_epoch_std']=g[k].std(ddof=1)
                windows.append(row)
    csv(pd.DataFrame(windows),'training_window_diagnostics.csv')
    (OUT/'data/training_run_summary.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'data/source_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    render_plots(ta,ca)
    print('Undefined early test points:',curve[test_fields].isna().sum().to_dict(),flush=True)
    print(f'Generated {len(list((OUT/"figures").glob("*.png")))} PNG/PDF pairs.',flush=True)
    print(fa.to_string(index=False),flush=True)
    print(pd.DataFrame(changes).to_string(index=False),flush=True)

def cr_detail(ax,ca):
    """Keep the full initial spike and show late differences without clipping it."""
    small=ax.inset_axes([.40,.38,.57,.40])
    for m in METHODS:
        g=ca[(ca.method==m)&(ca.metric=='reference_cr_percent')&(ca.simulation_steps>=250)]
        x=g.simulation_steps.to_numpy(); y=g['mean'].to_numpy(); s=g['std'].to_numpy()
        small.plot(x,y,color=COLORS[m],lw=1,ls={'m1':'-','fcfs':'--','ppo':'-.'}[m])
        small.fill_between(x,y-s,y+s,color=COLORS[m],alpha=.17,lw=0)
    small.set_title('Detail: steps 250-1000',fontsize=7)
    small.tick_params(labelsize=6); small.grid(alpha=.2)

def render_plots(ta,ca):
    train_fields=list(ta.metric.unique()); test_fields=list(ca.metric.unique())
    style()
    for k in train_fields:
        if k in ('reward_sum','arrived'):
            fig,axes=plt.subplots(2,1,figsize=(6.6,5.6),sharex=True,sharey=True)
            for ax,m in zip(axes,('m1','ppo')):
                panel(ax,ta,k,'epoch',[m])
            fig.suptitle('Different reward objectives' if k=='reward_sum' else 'Episode counts: variable simulation horizons',fontsize=10)
        else:
            fig,ax=plt.subplots(figsize=(6.3,3.6)); panel(ax,ta,k,'epoch',['m1','ppo'])
            if k=='risk_loss': ax.set_title('M1 only; no risk model for FCFS / PPO')
        save(fig,'train_'+k)
    for k in test_fields:
        fig,ax=plt.subplots(figsize=(6.3,3.6)); panel(ax,ca,k,'simulation_steps',METHODS)
        if k=='arrived': ax.set_ylabel('Cumulative Completed Vehicles (veh)')
        if k=='reference_cr_percent': cr_detail(ax,ca)
        save(fig,'test_'+k)
    fig,axes=plt.subplots(2,3,figsize=(13,7.2))
    for ax,k in zip(axes.flat,test_fields):
        panel(ax,ca,k,'simulation_steps',METHODS)
        if k=='reference_cr_percent': cr_detail(ax,ca)
    save(fig,'test_overview')
    fig,axes=plt.subplots(2,3,figsize=(13,7.2))
    for ax,k in zip(axes.flat,['reference_cr_percent','aql','awt','mean_speed','efficiency_reward_mean','arrivals_per_1000_steps']):
        panel(ax,ta,k,'epoch',['m1','ppo'])
    save(fig,'training_comparable_overview')
if __name__=='__main__':
    if '--plot-only' in sys.argv:
        render_plots(pd.read_csv(OUT/'data/training_mean_std.csv'),pd.read_csv(OUT/'data/test_cumulative_mean_std.csv'))
    else: main()
