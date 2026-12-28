from pathlib import Path
import numpy as np
import pandas as pd
import PIL,matplotlib,sys
from PIL import Image
base=Path(__file__).resolve().parent
d=base/'data'
pdf=list(base.glob('*/*/*.pdf'))
assert len(pdf)==16
for f in pdf:
    raw=f.read_bytes()
    assert b'/FontFile2' in raw and b'TimesNewRoman' in raw and b'/Subtype /Image' not in raw
    with Image.open(f.with_suffix('.png')) as im:
        assert all(abs(x-600)<.1 for x in im.info['dpi'])
        im.verify()
z=pd.read_csv(d/'endpoints.csv')
t=pd.read_csv(d/'epochs.csv')
u=pd.read_csv(d/'curves.csv')
count=0
for path in base.glob('*/*/results.csv'):
    a=pd.read_csv(path)
    for k,g in a.groupby('metric'):
        sign=1 if k in ('mean_speed','arrived') else -1
        vals=z[z.flow==path.parent.name].groupby('method')[k]
        m=vals.mean()['m1']
        for rec in g.itertuples():
            b=vals.mean()[rec.method]
            np.testing.assert_allclose([b,vals.std()[rec.method]],[rec.mean,rec.sd])
            assert rec.best==(b*sign==(vals.mean()[g.method]*sign).max())
            if rec.method!='m1':
                if b:np.testing.assert_allclose(rec.gain_pct,sign*100*(m/b-1),atol=1e-9)
                else:assert pd.isna(rec.gain_pct)
                count+=1
assert count==90
paths=list(base.glob('*/*/*statistics.csv'))
assert len(paths)==10
for path in paths:
    train=path.parent.name=='training'
    df=t if train else u[u.flow==path.parent.name]
    x='epoch' if train else 'simulation_steps'
    stats=pd.read_csv(path)
    if train:assert 'fcfs' not in set(stats.method)
    for (m,k),rows in stats.groupby(['method','metric']):
        y=df[df.method==m].pivot(index=x,columns='seed',values='total' if k=='physical' else k)
        if path.name.startswith('cycle'):
            y=y.loc[:198].groupby((np.arange(198)//9+1)*9).mean()
        assert y.shape[1]==3 and np.array_equal(y.index,rows[x])
        np.testing.assert_allclose(rows['mean'],np.mean(y.values,axis=1),atol=1e-9,equal_nan=True)
        np.testing.assert_allclose(rows.sd,np.std(y.values,axis=1,ddof=1),atol=1e-9,equal_nan=True)
assert pd.read_csv(d/'source.csv').matches.all()
print('OK: 16 pairs, 90 improvements, all point estimates and SD')
print(sys.version,pd.__version__,np.__version__,matplotlib.__version__,PIL.__version__)
