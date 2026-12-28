"""Verify every cumulative series against physical journals and all final tables."""
from pathlib import Path
import json, gzip, hashlib
from PIL import Image
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
root=here.parents[1]
d=here/'data'
test=root/'experiments/flow-tests-20261218T092305577531205'
cols=['aql','awt','reference_cr_percent','mean_speed','arrived']
logs=[]
for job in json.loads((test/'plan.json').read_bytes())['jobs']:
    path=test/job['output']
    res=json.loads((path/'result.json').read_bytes())
    file=path/'physical.jsonl.gz'
    raw=file.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    assert digest==res['physical_storage_sha256']
    events=gzip.decompress(raw)
    assert hashlib.sha256(events).hexdigest()==res['physical_sha256']
    logs.append(digest+'  '+file.relative_to(root).as_posix())
    arrived=set()
    groups=queue=wait=vehicles=speed=conflicts=entries=0
    rows=[]
    for line in events.splitlines():
        r=json.loads(line)
        arrived.update(r['arrived'])
        groups+=r['groups']
        queue+=r['queue_sum']
        wait+=r['wait_sum']
        vehicles+=r['vehicles']
        speed+=r['speed_sum']
        conflicts+=r['reference_conflicts']
        entries+=r['intersection_entries']
        rows.append([queue/groups,wait/groups,100*conflicts/entries if entries else np.nan,
                     speed/vehicles if vehicles else np.nan,len(arrived)])
    assert len(rows)==2000 and groups==64000
    np.testing.assert_allclose(rows,pd.read_csv(path/'test-curves.csv')[cols].values,atol=1e-10,equal_nan=True)
(d/'physical_sha256.txt').write_text('\n'.join(logs)+'\n',encoding='utf8')
print('All 126000 physical steps verified.')
end=pd.read_csv(d/'endpoints.csv')
for f in here.glob('*/flow-*/results.csv'):
    t=pd.read_csv(f)
    assert len(t)==20 and t.gain_pct.count()==15
    for row in t.itertuples():
        block=end[end.flow==f.parent.name]
        x=block[block.method==row.method][row.metric]
        assert len(x)==3
        np.testing.assert_allclose([x.mean(),x.std()], [row.mean,row.sd])
        m=block[block.method=='m1'][row.metric].mean()
        if row.method!='m1' and x.mean()!=0:
            np.testing.assert_allclose((m/x.mean()-1)*100*(1 if row.metric in cols[-2:] else -1),row.gain_pct,atol=1e-8)
        u=t[t.metric==row.metric]['mean']
        assert row.best==(row.mean==(u.max() if row.metric in cols[-2:] else u.min()))
files=list(here.glob('*/*/*.png'))
assert len(files)==16
for p in files:
    with Image.open(p) as im:
        assert all(abs(x-600)<.1 for x in im.info['dpi'])
        im.verify()
    pdf=p.with_suffix('.pdf').read_bytes()
    assert b'TimesNewRoman' in pdf and b'/Subtype /Image' not in pdf and b'/FontFile2' in pdf,p
print('16 PNG/PDF pairs, six tables, 90 relative gains verified.')
