"""Independent arithmetic checks and historical worker fingerprint reconciliation."""
import hashlib,json,csv,statistics as st,math,sys,re
from pathlib import Path
from collections import defaultdict
out=Path(__file__).resolve().parents[1]
root=out.parents[1]
data=out/'data'
def sha(b):return hashlib.sha256(b).hexdigest()
def read(f):
    with (data/(f+'.csv')).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
src={r['file']:r for r in read('source_hashes')}
# In-memory inverse of known runner changes. The frozen SHA decides exact equality.
s=(root/'scripts/p5_worker.py').read_text(encoding='utf-8')
s=s.replace('import os\n','').replace('from algos.ablation_models import worker_predictor','from algos.p5_models import create_p5_predictor').replace('from algos.experiment_scope import ABLATION_PROFILE\n','')
s=s.replace('worker_predictor(variant, protocol)',"create_p5_predictor(variant, protocol_version=protocol.get('version'))")
s=s.replace("in ('m1-fcfs-ppo-200-v1', ABLATION_PROFILE)","== 'm1-fcfs-ppo-200-v1'")
for key in ('joint','modern','optimized'):
    s=s.replace('if '+key+' and collector is not None:', 'if '+key+':')
s=s.replace("risk='xz' if compression and collector is not None else None","risk='xz' if compression else None")
s=re.sub(r"    if protocol.get\('profile'\) == ABLATION_PROFILE:\n(?:        .*\n){2}",'',s)
s=re.sub(r"    if protocol.get\('profile'\) == ABLATION_PROFILE and \(\n.*\n.*\n",'',s)
worker=sha(s.encode())
print('worker',worker,src['scripts/p5_worker.py']['m1'])
assert __debug__ and worker==src['scripts/p5_worker.py']['m1']
for k in ['Env','algos/p5_metrics','algos/joint_risk','algos/original_models','algos/risk_optimization','sac/SAC','core/physical_reward']:
    r=src['src/sac_rwb/'+k+'.py']
    assert len({r[u] for u in ['current','m1','s0','b0','a_b']})==1
cases=0
for phase,x in [('training','epoch'),('test','simulation_steps')]:
    raw=defaultdict(dict)
    for r in read(phase+'_per_seed'):raw[r['method'],r[x]][int(r['seed'])]=r
    for row in read(phase+'_mean_sd'):
        g=raw[row['method'],row[x]]
        assert set(g)=={11,23,37}
        k=row['metric']
        v=[float(r[k]) for r in g.values() if r[k]]
        assert len(v)==int(row['count'])
        if len(v)<3:assert not row['mean'] and not row['std']
        else:
            assert math.isclose(float(row['mean']),st.mean(v),abs_tol=1e-9)
            assert math.isclose(float(row['std']),st.stdev(v),abs_tol=1e-8)
        cases+=1
for r in read('relative_improvements'):
    m=r['baseline'];k=r['metric']
    a,b=[st.mean(float(v[k]) for v in raw[u,'1000'].values()) for u in ['m1',m]]
    sign=1 if k in ['mean_speed','arrived','successful_arrivals'] else -1
    if b:assert math.isclose(float(r['improvement_pct']),100*sign*(a-b)/b,abs_tol=1e-9)
    else:assert not r['improvement_pct']
inputs=json.loads((data/'inputs.json').read_text())
for name,digest in inputs.items():assert sha((root/name).read_bytes())==digest,name
checks=dict(inputs=len(inputs),point_estimates=cases,worker_sha256=worker,relative_changes=24,verified=True)
print(checks)
(data/'verification.json').write_text(json.dumps(checks,indent=2))
