"""Reconstruct efficiency only from this run's logged physical actions."""
from pathlib import Path
import gzip,re,hashlib,json,csv,math
from concurrent.futures import ThreadPoolExecutor
base=Path(__file__).resolve().parent
r=base.parents[1]/'experiments/stgr-v2-804442d8'
out=base/'data'
out.mkdir(exist_ok=True)
def extract(task):
    seed,w=task
    p=r/'online/mixed'/str(seed)/w['directory']/'actions.jsonl.gz'
    raw=p.read_bytes()
    b=gzip.decompress(raw)
    vals=[float(v) for v in re.findall(rb'"physical_reward":\s*([0-9.eE+\-]+)',b)]
    assert len(vals)==b.count(b'"physical_reward"')==w['agent_transitions'],(p,len(vals),w['agent_transitions'])
    assert all(-11<=x<=-10 or -1<=x<=0 for x in vals)
    assert math.isclose(math.fsum(vals),w['physical_reward_sum'],abs_tol=1e-5)
    hits=sum(x<=-10 for x in vals)
    return [seed,w['epoch'],len(vals),math.fsum(vals)+10*hits,-10*hits,p.relative_to(r).as_posix(),hashlib.sha256(raw).hexdigest()]
jobs=[(s,w) for s in (11,23,37) for w in json.loads((r/'online/mixed'/str(s)/'training-summary.json').read_bytes())]
with ThreadPoolExecutor(5) as pool,(out/'wang.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow('seed epoch count efficiency collision file sha256'.split())
    for i,row in enumerate(pool.map(extract,jobs),1):
        writer.writerow(row)
        if i%100==0:print(i,flush=True)

