"""Recover the physical efficiency component from recorded Wang action rewards."""
import hashlib, gzip, json
import numpy as np
import pandas as pd
from pathlib import Path

base=Path(__file__).resolve().parent
root=base.parents[1]
rows=[]
for seed in [11,23,37]:
    d=root/f'experiments/wang-common-200-v1/online/mixed/{seed}'
    for w in json.loads((d/'training-summary.json').read_bytes()):
        path=d/w['directory']/'actions.jsonl.gz'
        raw=path.read_bytes()
        values=[]
        author=[]
        lines=gzip.decompress(raw).splitlines()
        assert len(lines)==1000
        for line in lines:
            for action in json.loads(line)['actions'].values():
                values.append(action['physical_reward'])
                author.append(action['author_reward'])
        v=np.array(values)
        assert len(v)==w['agent_transitions']
        assert (((-1<=v)&(v<=0))|((-11<=v)&(v<=-10))).all()
        np.testing.assert_allclose([v.sum(),sum(author)],[w['physical_reward_sum'],w['author_reward_sum']],atol=1e-7)
        collision=-10*(v<=-10).sum()
        rows.append(dict(seed=seed,epoch=w['epoch'],efficiency=v.sum()-collision,collision=collision,
                         count=len(v),source=path.relative_to(root).as_posix(),sha256=hashlib.sha256(raw).hexdigest()))
    print(seed,flush=True)
pd.DataFrame(rows).to_csv(base/'data/wang_components.csv',index=False)
