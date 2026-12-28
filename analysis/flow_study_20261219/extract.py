"""Offline audit and extraction. No project code is imported."""
import hashlib, json, io, sys
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
root = here.parents[1]
out = here/'data'
out.mkdir(exist_ok=True)
test = root/'experiments/flow-tests-20261218T092305577531205'
manifest = {}
sha = lambda b: hashlib.sha256(b).hexdigest()

def read(p):
    raw = p.read_bytes()
    manifest[p.relative_to(root).as_posix()] = sha(raw)
    return raw

def obj(p):
    return json.loads(read(p))

def route(p, scene):
    assert sha(read(p/'routes.xml').replace(b'\r\n',b'\n')) == scene['scenario_id'],p
    read(p/'osm.sumocfg')

plan = obj(test/'plan.json')
base = root/'experiments/joint-20261208T141950408833973'
ref = obj(base/'plan.json')
train = ref['scenarios']['train']
nominal = ref['scenarios']['test-nominal']
assert not set(train['route_hashes']).intersection(nominal['route_hashes'])
assert plan['scenes']['flow-0']['scenario_id']==nominal['scenario_id']
net=root/'src/sac_rwb/real_data/CSeditClean_1.net_threelegs.xml'
assert sha(read(net).replace(b'\r\n',b'\n'))==ref['input_sha256'][net.name]
for i,scale in enumerate([1,.75,1.25]):
    f=f'flow-{i}'
    sc=plan['scenes'][f]
    assert sc['evaluation_steps']==2000 and sc['density_multiplier']==scale and sc['split']=='test'
    route(test/'scenarios'/f,sc)

keys=['aql','awt','reference_cr_percent','mean_speed','arrived']
summary=pd.read_csv(io.BytesIO(read(test/'test-per-seed.csv'))).set_index(['method','flow','seed'])
assert len(plan['jobs'])==len(summary)==63
assert set((j['method'],j['flow'],j['seed']) for j in plan['jobs'])=={
    (m,f,s) for m in 'm1 ppo fcfs mixed s0 b0 a_b'.split() for f in plan['scenes'] for s in [11,23,37]}
curves=[]
models={}
audit=[]
for j in plan['jobs']:
    m,f,s=j['method'],j['flow'],j['seed']
    d=test/j['output']
    r=obj(d/'result.json')
    a=r['metrics']
    assert r['completed'] and (r['variant'],r['density'],r['evaluation_seed'])==(m,f,s)
    assert r['scenario_id']==plan['scenes'][f]['scenario_id'] and a['simulation_steps']==2000
    assert r['protocol_sha256']==j['protocol_sha256'] and r['metric_schema']=='reference-cr-v1'
    assert all(r.get(k+'_updates',0)==0 for k in ['risk','sac','ppo','policy'])
    for file,h in j['files'].items():
        assert r[Path(file).stem+'_sha256']==h
    if m!='fcfs':
        path=root/'experiments'/j['model_dir'].split('/experiments/')[1]
        model=(path,j['files'],j['protocol_sha256'])
        assert models.setdefault((m,s),model)==model
    else:
        assert not j['files'] and j['model_dir'] is None
    c=pd.read_csv(io.BytesIO(read(d/'test-curves.csv')))
    assert np.array_equal(c.simulation_steps,np.arange(1,2001)) and c.arrived.is_monotonic_increasing
    np.testing.assert_allclose(c.reference_cr_percent,100*c.reference_conflicts/c.intersection_entries,equal_nan=True)
    for k in keys:
        np.testing.assert_allclose([c[k].iloc[-1],summary.loc[(m,f,s),k]],a[k])
    curves.append(c.assign(method=m,flow=f,seed=s))
    audit.append(dict(method=m,flow=f,seed=s,**{k:v for k,v in a.items() if k!='definitions'}))
print('Verified 63 tests',flush=True)
rows=[]
info=[]
for (m,s),(d,files,signature) in models.items():
    print(m,s,flush=True)
    run=d.parents[2]
    b=obj(run/'plan.json')
    p=b['protocol']
    assert sha(json.dumps(p,sort_keys=True).encode())==signature==b['protocol_sha256']
    assert p['training_seeds']==[11,23,37] and p['online']['episode_decisions']==1000 and p['online']['episodes']==200
    for split in ['train','test-nominal']:
        scene=b['scenarios'][split]
        assert scene['scenario_id']==ref['scenarios'][split]['scenario_id']
        route(run/'scenarios'/split,scene)
    r=obj(d/'result.json')
    assert r['completed'] and r['variant']==m and r['seed']==s and r['decision_steps']==200000
    assert r['protocol_sha256']==signature
    for file,h in files.items():
        assert sha(read(d/file))==h,(d,file)
        assert (r['checkpoint_files'][file] if m=='mixed' else r[Path(file).stem+'_sha256'])==h
    info.append(dict(method=m,seed=s,run=run.name,protocol=signature,train_scene=train['scenario_id'],
                     **{k:r.get(k) for k in ['risk_parameter_count','decision_steps','risk_updates','sac_updates','ppo_updates','policy_updates','risk_prequential','network_config']}))
    losses={i:[] for i in range(1,201)}
    if m in ['m1','b0','a_b']:
        for line in read(d/'training.jsonl').splitlines():
            event=json.loads(line)
            if event['risk_loss'] is not None:
                losses[event['epoch']].append(event['risk_loss'])
        assert sum(map(len,losses.values()))==r['risk_updates']
    if m=='mixed':
        wang=obj(d/'training-summary.json')
        assert len(wang)==200
    for e in range(1,201):
        if m=='mixed':
            w=wang[e-1]
            assert w['epoch']==e and w['decision_steps']==1000*e
            a=w['metrics']
            rewards=dict(author=w['author_reward_sum'],total=w['physical_reward_sum'])
        else:
            a=obj(d/f'metrics-episode-{e-1:04}.json')
            w=obj(d/f'reward-episode-{e-1:04}.json')
            assert w['episode']==e and w['decision_steps']==1000*e
            rewards=dict(total=w['reward_sum'],efficiency=w['efficiency_reward_sum'],risk=w['risk_reward_sum'],
                         collision=w['collision_reward_sum'],count=w['reward_count'])
            np.testing.assert_allclose(rewards['total'],sum(rewards[k] for k in ['efficiency','risk','collision']),atol=1e-6)
        rows.append(dict(method=m,seed=s,epoch=e,**rewards,loss=np.mean(losses[e]) if losses[e] else None,
                         **{k:a[k] for k in keys+['simulation_steps','departed','successful_arrivals']}))
for name,df in [('training',pd.DataFrame(rows)),('models',pd.DataFrame(info)),('endpoints',pd.DataFrame(audit)),('curves',pd.concat(curves))]:
    df.to_csv(out/(name+'.csv'),index=False)
(out/'sha256.txt').write_text(''.join(f'{h}  {k}\n' for k,h in sorted(manifest.items())),encoding='utf8')

