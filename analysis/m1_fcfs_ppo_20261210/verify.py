"""Independent artifact, aggregation, endpoint and source immutability checks."""
from pathlib import Path
import json, hashlib, math, re
import numpy as np
import pandas as pd
from PIL import Image

O=Path(__file__).resolve().parent
R=O.parents[1]

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def main():
    train=pd.read_csv(O/'data/training_per_seed.csv')
    per=pd.read_csv(O/'data/test_per_seed.csv')
    curves=pd.read_csv(O/'data/test_cumulative_per_seed.csv')
    agg=pd.read_csv(O/'data/test_cumulative_mean_std.csv')
    final=pd.read_csv(O/'data/test_final_mean_std.csv')
    train_agg=pd.read_csv(O/'data/training_mean_std.csv')
    changes=pd.read_csv(O/'data/relative_improvements.csv')
    manifest=json.loads((O/'data/source_manifest.json').read_text(encoding='utf-8'))
    assert len(train)==1200 and len(per)==9 and len(curves)==9000
    assert set(train.method)=={'m1','ppo'}
    assert not train[train.method=='ppo'].risk_loss.notna().any()
    for (m,s),g in train.groupby(['method','seed']):
        assert list(g.epoch)==list(range(1,201))
        assert g.decision_steps.iloc[-1]==200000
        assert np.allclose(g.reward_sum,g.efficiency_reward_sum+g.risk_reward_sum+g.collision_reward_sum)
    for (m,s),g in curves.groupby(['method','seed']):
        assert list(g.simulation_steps)==list(range(1,1001))
        assert (g.arrived.diff().dropna()>=0).all()
        row=per[(per.method==m)&(per.seed==s)].iloc[0]
        for k in ('aql','awt','reference_cr_percent','mean_speed','arrived','successful_arrivals'):
            assert math.isclose(g[k].iloc[-1],row[k],rel_tol=1e-12,abs_tol=1e-12)
    for _,a in final.iterrows():
        values=per[per.method==a.method][a.metric].to_numpy()
        assert a.n==3
        np.testing.assert_allclose([a['mean'],a['std']],[values.mean(),values.std(ddof=1)],rtol=1e-12,atol=1e-12)
    for _,a in changes.iterrows():
        factor=-1 if a.direction=='lower' else 1
        expected=100*factor*(a.m1_mean-a.baseline_mean)/abs(a.baseline_mean) if a.baseline_mean else np.nan
        assert np.isclose(a.relative_improvement_percent,expected,equal_nan=True)
    for _,a in agg[agg.simulation_steps==1000].iterrows():
        f=final[(final.method==a.method)&(final.metric==a.metric)].iloc[0]
        np.testing.assert_allclose([a['mean'],a['std']],[f['mean'],f['std']],rtol=1e-12,atol=1e-12)
    for raw,aggregated,x in ((train,train_agg,'epoch'),(curves,agg,'simulation_steps')):
        fields=list(aggregated.metric.unique())
        lookup={(m,t):g for (m,t),g in raw.groupby(['method',x])}
        for _,a in aggregated.iterrows():
            values=lookup[(a.method,a[x])][a.metric].dropna().to_numpy()
            assert a.n==len(values)
            expected=[values.mean(),values.std(ddof=1)] if len(values)==3 else [np.nan,np.nan]
            np.testing.assert_allclose([a['mean'],a['std']],expected,rtol=1e-11,atol=1e-12,equal_nan=True)
    images=[]
    for p in sorted((O/'figures').glob('*.png')):
        with Image.open(p) as im:
            assert im.width>2000 and im.height>1000
            assert min(im.info.get('dpi',(0,0)))>=449
            images.append(dict(name=p.stem,width=im.width,height=im.height,dpi=im.info['dpi']))
        pdf=p.with_suffix('.pdf').read_bytes()
        assert pdf.startswith(b'%PDF-') and pdf.rstrip().endswith(b'%%EOF')
        assert len(re.findall(rb'/Type\s*/Page\b',pdf))==1
        assert b'/FontFile2' in pdf  # Embedded TrueType fonts, same figure as PNG.
    assert len(images)==18
    changed=[]
    for entry in manifest:
        p=R/entry['path']
        if p.stat().st_size!=entry['bytes'] or sha(p)!=entry['sha256']:
            changed.append(entry['path'])
    assert not changed, changed
    frozen=json.loads((R/'experiments/joint-20261208T141950408833973/plan.json').read_text())
    sources=['src/sac_rwb/Env.py','src/sac_rwb/core/sumo_interface.py','src/sac_rwb/core/physical_reward.py',
        'src/sac_rwb/algos/p5_metrics.py','src/sac_rwb/algos/joint_risk.py',
        'src/sac_rwb/algos/original_models.py','src/sac_rwb/sac/SAC.py',
        'src/sac_rwb/algos/system_baselines.py','scripts/p5_worker.py','scripts/original_worker.py']
    source_checks={p:sha(R/p)==frozen['source_sha256'].get(p) for p in sources}
    assert all(source_checks.values()),source_checks
    # Match the preexisting summary, but do not use it as the source of statistics.
    old=json.loads((R/'experiments/joint-20261208T141950408833973/summary.json').read_text())
    for m in ('m1','fcfs','ppo'):
        for k in ('aql','awt','reference_cr_percent','mean_speed','arrived'):
            f=final[(final.method==m)&(final.metric==k)].iloc[0]
            np.testing.assert_allclose([f['mean'],f['std']],[old['methods'][m][k]['mean'],old['methods'][m][k]['sample_std']],rtol=1e-12)
    report=(O/'analysis.md').read_text(encoding='utf-8')
    assert len(report)>6000 and '\ufffd' not in report
    assert all(s in report for s in ('指标定义','训练演化','风险预测','安全性','统计显著性'))
    assert not any(s in report for s in ('[待真实实验替换]','[TODO]','首先','其次','最后，','值得注意的是'))
    artifact_paths=list((O/'figures').glob('*.png'))+list((O/'figures').glob('*.pdf'))
    artifact_paths += [O/'analysis.md',O/'tables/results.md',O/'analyze.py',O/'write_report.py',O/'verify.py']
    evidence=dict(status='passed',train_epochs=1200,test_runs=9,test_steps=9000,
        source_files_checked=len(manifest),source_changed=changed,
        artifact_sha256={p.relative_to(O).as_posix():sha(p) for p in artifact_paths},
        frozen_implementation_checks=source_checks,figures=images,
        checks=['full raw physical audit in analyze.py','test raw/storage SHA256',
        'independent per-seed mean and ddof=1 SD','all training/test plotted means and SD',
        'final cumulative endpoint equality',
        'relative improvement direction and magnitude','reward component identity',
        '450 dpi PNG and one-page PDF structure with embedded TrueType','source content unchanged',
        'agreement with existing summary; no raw writes'])
    (O/'data/verification.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in evidence.items() if k not in ('figures','artifact_sha256')},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
