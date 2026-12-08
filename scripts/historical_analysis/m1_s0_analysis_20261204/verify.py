"""Independent deliverable checks; never modifies input experiments."""
from pathlib import Path
import json,hashlib,re,sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
import xml.etree.ElementTree as ET
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
manifest=json.loads((P/'data/source_manifest.json').read_text())
def check_source(r):
 p=ROOT/r['path'];h=hashlib.sha256(p.read_bytes()).hexdigest()
 assert h==r['sha256'] and p.stat().st_size==r['bytes'],r['path']
with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(check_source,manifest))
tr=pd.read_csv(P/'data/training_epochs.csv');te=pd.read_csv(P/'data/test_cumulative.csv');ep=pd.read_csv(P/'data/test_per_seed.csv')
assert len(tr)==1800 and len(te)==9000 and len(ep)==6
for (method,seed),g in tr.groupby(['method','seed']):
 assert g.epoch.tolist()==list(range(1,301))
 assert g[g.epoch==1].risk_loss.isna().all()
 if method=='s0':assert g.risk_loss.isna().all() and (g.risk_loss_count==0).all()
 else:assert g.risk_loss.notna().sum()==299
for (method,seed),g in te.groupby(['method','seed']):
 assert g.simulation_steps.tolist()==list(range(1,1501))
 assert g[g.intersection_entries==0].reference_cr_percent.isna().all()
stats=pd.read_csv(P/'tables/test_summary.csv').set_index('metric')
units={'aql':'veh','awt':'s','reference_cr_percent':'%'}
main=[]
for field,unit in units.items():
 a,b=[ep[ep.method==m][field].to_numpy() for m in ['m1','s0']]
 r=stats.loc[field]
 for key,value in [('m1_mean',a.mean()),('s0_mean',b.mean()),('m1_sd',a.std(ddof=1)),('s0_sd',b.std(ddof=1)),('relative_reduction_percent',100*(b.mean()-a.mean())/b.mean())]:assert np.isclose(r[key],value)
 main.append(dict(metric=field,unit=unit,n_per_method=3,m1_mean=a.mean(),m1_sample_sd=a.std(ddof=1),s0_mean=b.mean(),s0_sample_sd=b.std(ddof=1),m1_relative_improvement_percent=r.relative_reduction_percent,definition='Seed-equal mean and sample SD (ddof=1), one full 1500-step evaluation per seed'))
pd.DataFrame(main).to_csv(P/'tables/main_test_results.csv',index=False)
blocks=pd.read_csv(P/'tables/test_blocks.csv')
for (m,s),g in blocks.groupby(['method','seed']):
 final=ep[(ep.method==m)&(ep.seed==s)].iloc[0]
 for k in ['aql','awt']:assert np.isclose(g[k].mean(),final[k])
 assert np.isclose(100*g.reference_conflicts.sum()/g.intersection_entries.sum(),final.reference_cr_percent)
images=[]
for p in sorted((P/'figures').glob('*.png')):
 with Image.open(p) as im:
  assert all(abs(v-450)<.1 for v in im.info['dpi']),str(p)
  images.append(dict(name=p.name,width=im.width,height=im.height,dpi=im.info['dpi']))
 ET.parse(p.with_suffix('.svg'))
 assert p.with_suffix('.pdf').read_bytes().startswith(b'%PDF')
report=(P/'report.md').read_text(encoding='utf-8')
links=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',report)
for r in links:assert (P/r).exists(),r
assert '持续上升' not in report
assert len(images)==16
result=dict(status='passed',source_hashes_rechecked=len(manifest),training_rows=len(tr),test_rows=len(te),complete_test_runs=len(ep),risk_missing_epoch1=True,s0_loss_not_fabricated=True,main_table_independently_recomputed=True,block_reconstruction_checked=True,figure_count=len(images),report_image_links=len(links),images=images)
(P/'quality_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='images'},indent=2))
