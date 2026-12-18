"""Offline audit and extraction. No learner or simulator imports."""
import csv,gzip,hashlib,json,math,statistics,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
OUT=Path(__file__).resolve().parents[1]
ROOT=OUT.parents[1]
DATA=OUT/'data'
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'src/sac_rwb'))
from algos.p5_metrics import PhysicalMetrics
RUN=dict(m1='joint-20261208T141950408833973',s0='ablation-s0-20261216T121037410995Z',
 b0='ablation-b0-rwb-20261217T015456962014Z',a_b='ablation-a_b-20261217T122904084226Z')
SEEDS=[11,23,37]
def sha(b):return hashlib.sha256(b).hexdigest()
def write(name,rows):
    with (DATA/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
def audit(m,s):
    d=ROOT/'experiments'/RUN[m]
    tr=d/'online'/m/str(s)
    ev=d/'closed-loop'/m/str(s)/'nominal'/str(s)
    files={}
    def raw(p):
        b=p.read_bytes()
        files[p.relative_to(ROOT).as_posix()]=sha(b)
        return b
    def obj(p):return json.loads(raw(p))
    a=obj(d/'plan.json')
    p=a['protocol']
    base=ROOT/'experiments'/RUN['m1']
    r=obj(base/'plan.json')
    h=sha(json.dumps(p,sort_keys=True).encode())
    assert h==a['protocol_sha256']
    for k in 'online evaluation training_seeds metric_schema reward_version storage label_protocol risk_training_mode checkpoint_selection implementation_revision version'.split():
        assert p[k]==r['protocol'][k],(m,k)
    assert p['training_seeds']==SEEDS==p['evaluation']['seeds']
    assert a['input_sha256']==r['input_sha256']
    for split in ['train','test-nominal']:
        xml=raw(d/'scenarios'/split/'routes.xml')
        assert sha(xml.replace(b'\r\n',b'\n'))==a['scenarios'][split]['scenario_id']==r['scenarios'][split]['scenario_id']
    jobs=[j for j in obj(d/'jobs.json') if j['variant']==m and j['seed']==s]
    assert [j['mode'] for j in jobs]==['train','evaluate']
    for j in jobs:
        assert j['argv'][j['argv'].index('--device')+1]=='cuda' and raw(d/(j['name']+'.exitcode')).strip()==b'0'
    assert jobs[1]['argv'][jobs[1]['argv'].index('--model-dir')+1]==jobs[0]['output']
    t=obj(tr/'result.json');e=obj(ev/'result.json')
    for u in (t,e):assert u['completed'] and u['variant']==m and u['protocol_sha256']==h and u['metric_schema']==p['metric_schema']
    assert t['online_hyperparameters']==p['online'] and t['initialized_from_scratch'] and t['reward_version']==p['reward_version']
    assert t['seed']==e['evaluation_seed']==s and e['density']=='nominal' and e['scenario_id']==a['scenarios']['test-nominal']['scenario_id']
    assert t['decision_steps']==200000 and t['sac_updates']==19801 and e['sac_updates']==e['risk_updates']==e['inference']['calls']==e['rewards']['risk_reward_sum']==0
    assert sha(raw(tr/'actor-initial.pth'))==t['initial_actor_sha256']==obj(base/'online/m1'/str(s)/'result.json')['initial_actor_sha256']
    for k in ['actor','risk']:
        v=t[k+'_sha256']
        assert v==e[k+'_sha256']
        if v:assert sha(raw(tr/(k+'.pth')))==v
        else:assert k=='risk' and m=='s0'
    ids=dict(method=m,seed=s)
    info=dict(**ids,run=d.name,protocol=h,train_scene=a['scenarios']['train']['scenario_id'],test_scene=e['scenario_id'],network=json.dumps(t['network_config']),
       **{k:t[k] for k in 'initial_actor_sha256 actor_sha256 risk_sha256 decision_steps sac_updates risk_updates policy_parameter_count critic_parameter_count risk_parameter_count training_seconds'.split()},**t.get('risk_prequential',{}))
    print('controls',m,s,flush=True)
    loss={};diag={}
    for i,line in enumerate(raw(tr/'training.jsonl').splitlines(),1):
        q=json.loads(line);ep=q['epoch']
        assert q['decision_steps']==1990+10*i and ep==(q['decision_steps']+999)//1000 and q['sac_updates']==i
        if q['risk_loss'] is not None:
            loss.setdefault(ep,[]).append(q['risk_loss'])
            diag[ep]=q['risk_prequential']
    assert i==19801 and sum(map(len,loss.values()))==t['risk_updates'] and bool(loss)==(m!='s0')
    train=[];test=[]
    for n in range(201):
        testing=n==200
        b=raw(ev/'physical.jsonl.gz' if testing else tr/('physical-episode-%04d.jsonl.gz'%n))
        if testing:assert sha(b)==e['physical_storage_sha256']
        acc=PhysicalMetrics()
        for line in gzip.decompress(b).splitlines():
            acc.add(json.loads(line))
            if testing:test.append(dict(**ids,**acc.summary()))
        z=acc.summary()
        assert z==(e['metrics'] if testing else obj(tr/('metrics-episode-%04d.json'%n))),(m,s,n)
        if testing:break
        rw=obj(tr/('reward-episode-%04d.json'%n))
        assert rw['episode']==n+1 and rw['decision_steps']==(n+1)*1000 and rw['reward_decisions']==1000
        assert math.isclose(rw['reward_sum'],sum(rw[k+'_reward_sum'] for k in ['collision','risk','efficiency']),abs_tol=1e-6)
        ll=loss.get(n+1,[])
        train.append(dict(**ids,epoch=n+1,**z,**rw,risk_loss=statistics.mean(ll) if ll else None,updates=len(ll),
          base_reward=rw['reward_sum']-rw['risk_reward_sum'],arrivals_rate=z['arrived']*1000/z['simulation_steps'],**diag.get(n+1,{})))
    assert len(test)==1000
    for k in 'reward_sum efficiency_reward_sum risk_reward_sum collision_reward_sum reward_count'.split():
        assert math.isclose(sum(x[k] for x in train),t['rewards'][k],abs_tol=1e-6)
    curves=list(csv.DictReader(raw(ev/'test-curves.csv').decode('utf-8-sig').splitlines()))
    assert len(curves)==1000
    for x,y in zip(test,curves):
        for k,v in y.items():assert (not v and x[k] is None) or (v and math.isclose(float(v),x[k],abs_tol=1e-10)),(m,s,k,v,x[k])
    for x in train+test:del x['definitions']
    summary=obj(d/'summary.json')['methods'][m]
    for k in 'aql awt reference_cr_percent arrived mean_speed'.split():
        assert test[-1][k]==summary[k]['values'][SEEDS.index(s)]
    print('recomputed',m,s,flush=True)
    return train,test,info,files

if __name__=='__main__':
    assert __debug__
    DATA.mkdir(exist_ok=True)
    plans={m:json.loads((ROOT/'experiments'/d/'plan.json').read_bytes()) for m,d in RUN.items()}
    sources=[]
    for path in sorted(set.union(*(set(a['source_sha256']) for a in plans.values()))):
        f=ROOT/path
        sources.append(dict(file=path,current=sha(f.read_bytes()) if f.exists() else '',**{m:a['source_sha256'].get(path) for m,a in plans.items()}))
    write('source_hashes',sources)
    with ProcessPoolExecutor(4) as pool:
        tasks=[pool.submit(audit,m,s) for m in RUN for s in SEEDS]
        results=[f.result() for f in tasks]
    for j,key in enumerate(['training','test']):write(key+'_per_seed',[x for result in results for x in result[j]])
    write('control_audit',[r[2] for r in results])
    (DATA/'inputs.json').write_text(json.dumps({k:v for r in results for k,v in r[3].items()},indent=2))
