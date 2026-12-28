"""Offline verification. No training, simulation or model deserialization."""
from pathlib import Path
import json,hashlib,io,gzip
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parent
root=base.parents[1]
r=root/'experiments/stgr-v2-804442d8'
out=base/'data'
out.mkdir(exist_ok=True)
manifest={}
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):
    b=p.read_bytes()
    manifest[p.relative_to(root).as_posix()]=sha(b)
    return b
def textsha(b):return sha(b.replace(b'\r\n',b'\n'))
def obj(p):return json.loads(read(p))
def canon(d):return sha(json.dumps(d,sort_keys=True).encode())
plan=obj(r/'plan.json')
sig=plan.pop('digest')
assert canon(plan)==sig
p=plan['protocol']
sc=plan['scenarios']
schedule=sc['train']['train_schedule']
seeds=[11,23,37]
flows=['flow-0','flow-1','flow-2']
assert p['training_seeds']==p['evaluation']['seeds']==seeds and p['evaluation']['simulation_steps']==3600
assert p['evaluation']['densities']==dict(zip(flows,[1,.75,1.25]))
assert len(schedule)==200 and canon(schedule)==sc['train']['scenario_id']
assert p['online']['episode_decisions']==1000 and p['online']['decision_steps']==200000
for path,h in plan['files'].items():
    assert textsha(read(r/path))==h,path
for x in schedule+[sc['test-'+f] for f in flows]:
    assert plan['files']['scenarios/'+Path(x['config']).parent.name+'/routes.xml']==x['scenario_id']
assert textsha(read(root/'src/sac_rwb/real_data'/Path(sc['train']['network']).name))==plan['network_sha256']
src=[]
for k,h in plan['source_sha256'].items():
    q=root/k
    raw=read(q)
    actual=sha(raw) if sha(raw)==h else textsha(raw)
    src.append((k,h,actual,actual==h))
pd.DataFrame(src,columns=['path','planned','local','matches']).to_csv(out/'source.csv',index=False)
print('Source differences:',[v[0] for v in src if not v[-1]],flush=True)
assert all(v[-1] for v in src)
parts=obj(r/'scenarios/scenarios.json')['scenarios']
assert not set(parts['train']['route_hashes']) & set(parts['test']['route_hashes'])
pd.DataFrame(schedule)[['offset','copies','scenario_id']].rename_axis('index').assign(epoch=range(1,201)).to_csv(out/'schedule.csv',index=False)
keys=['aql','awt','reference_cr_percent','mean_speed','arrived']
def result(d,m):
    a=obj(d/'result.json')
    assert a['completed'] and a['variant']==m and a['metric_schema']==p['metric_schema']=='reference-cr-v2' and a['protocol_sha256']==canon(p),d
    return a
models={}
info=[]
for m in p['policy_variants']:
    for s in seeds:
        d=r/'online'/m/str(s)
        a=result(d,m)
        assert a['seed']==s and a['decision_steps']==200000
        files={'checkpoint.pkl':a['checkpoint_files']['checkpoint.pkl']} if m=='mixed' else {'actor.pth':a['actor_sha256']}
        if m in p['risk_variants']:files['risk.pth']=a['risk_sha256']
        for file,h in files.items():assert sha(read(d/file))==h
        models[m,s]=a
        info.append(dict(method=m,seed=s,**{k:a.get(k) for k in ['decision_steps','sac_updates','ppo_updates','policy_updates','risk_updates','risk_parameter_count','initial_actor_sha256','actor_sha256','risk_sha256','checkpoint_files','network_config','risk_prequential','collision_credit']}))
assert len(models)==18
pd.DataFrame(info).to_csv(out/'models.csv',index=False)
def test(job):
    m,s,f=job
    d=r/'test'/m/f/str(s)
    a=result(d,m)
    assert a['density']==f and a['evaluation_seed']==s and a['scenario_id']==sc['test-'+f]['scenario_id']
    assert all(a.get(k+'_updates',0)==0 for k in ('risk','sac','ppo','policy'))
    if m=='mixed':assert a['checkpoint_sha256']==models[m,s]['checkpoint_files']['checkpoint.pkl']
    elif m!='fcfs':
        for k in ('actor_sha256','risk_sha256'):assert a.get(k)==models[m,s].get(k)
    z=a['metrics']
    assert z['simulation_steps']==3600 and z['group_time_samples']==115200
    c=pd.read_csv(io.BytesIO(read(d/'test-curves.csv')))
    assert np.array_equal(c.simulation_steps,np.arange(1,3601))
    arrived=set()
    records=[]
    for i,line in enumerate(gzip.decompress(read(d/'physical.jsonl.gz')).splitlines(),1):
        row=json.loads(line)
        assert row['step']==i and row['groups']==32
        arrived.update(row['arrived'])
        records.append([row[k] for k in ['queue_sum','wait_sum','reference_conflicts','intersection_entries','speed_sum','vehicles']]+[len(arrived)])
    arr=np.asarray(records)
    q,w,h,n,v,b=arr[:,:6].cumsum(axis=0).T
    with np.errstate(invalid='ignore'):
        expected=np.column_stack([q/(32*c.simulation_steps),w/(32*c.simulation_steps),100*h/n,v/b,arr[:,6]])
    np.testing.assert_allclose(c[keys],expected,equal_nan=True,atol=1e-10)
    np.testing.assert_allclose(c[keys].iloc[-1],[z[k] for k in keys])
    return c.assign(method=m,seed=s,flow=f),dict(method=m,seed=s,flow=f,**{k:v for k,v in z.items() if k!='definitions'})
jobs=[(m,s,f) for m in p['experiments'] for s in seeds for f in flows]
assert len(jobs)==63
with ThreadPoolExecutor(6) as pool:curves,ends=zip(*pool.map(test,jobs))
pd.DataFrame(ends).to_csv(out/'endpoints.csv',index=False)
pd.concat(curves).to_csv(out/'curves.csv',index=False)
print('63 complete tests verified',flush=True)
wang=pd.read_csv(io.BytesIO(read(out/'wang.csv'))).set_index(['seed','epoch'])
assert len(wang)==600
def train(job):
    m,s=job
    d=r/'online'/m/str(s)
    logs=[]
    if m in p['risk_variants']:
        for line in read(d/'training.jsonl').splitlines():
            x=json.loads(line)
            if x['risk_loss'] is not None:
                diag=x['risk_batch_diagnostics']
                logs.append((x['epoch'],x['risk_loss'],diag['natural_bce'],diag['objective']))
        assert len(logs)==models[m,s]['risk_updates']
    loss=pd.DataFrame(logs,columns=['epoch','loss','natural','objective']).groupby('epoch').mean().to_dict('index')
    if m=='mixed':summary=obj(d/'training-summary.json')
    rows=[]
    for i,scene in enumerate(schedule):
        e=i+1
        if m=='mixed':
            w=summary[i]
            z=w['metrics']
            h=wang.loc[(s,e)]
            assert w['epoch']==e and h.file==(d/w['directory']/'actions.jsonl.gz').relative_to(r).as_posix()
            a=dict(author=w['author_reward_sum'],total=w['physical_reward_sum'],efficiency=h.efficiency,collision=h.collision,count=h['count'],overrides=w['shield_overrides'])
        else:
            z=obj(d/f'metrics-episode-{i:04}.json')
            w=obj(d/f'reward-episode-{i:04}.json')
            assert w['episode']==e
            a=dict(total=w['reward_sum'],efficiency=w['efficiency_reward_sum'],collision=w['collision_reward_sum'],risk=w['risk_reward_sum'],count=w['reward_count'])
        assert w['decision_steps']==1000*e and w['traffic']==scene['scenario_id'] and w['simulation_seed']==s+1009*i,(m,s,e)
        a['common']=a['efficiency']+a['collision']
        a['common_mean']=a['common']/a['count']
        assert abs(a['common']+a.get('risk',0)-a['total'])<1e-5
        assert abs(z['reference_cr_percent']-100*z['reference_conflicts']/z['intersection_entries'])<1e-8
        rows.append(dict(method=m,seed=s,epoch=e,simulation_seed=w['simulation_seed'],copies=scene['copies'],offset=scene['offset'],**a,**loss.get(e,{}),**{k:z[k] for k in keys+['simulation_steps','departed','successful_arrivals','reference_conflicts','intersection_entries']}))
    return rows
with ThreadPoolExecutor(12) as pool:blocks=list(pool.map(train,models))
pd.DataFrame(sum(blocks,[])).to_csv(out/'epochs.csv',index=False)
(out/'sha256.txt').write_text(''.join(f'{v}  {k}\n' for k,v in sorted(manifest.items())),encoding='utf8')
print('3600 epochs verified')
