"""Supplementary block summaries, with equal seed weights."""
from pathlib import Path
import pandas as pd
D=Path(__file__).resolve().parents[1]/'data'
t=pd.read_csv(D/'training_per_seed.csv')
keys=['efficiency_reward_sum','reward_sum','base_reward','reference_cr_percent','risk_loss','awt','aql','mean_speed','arrived','arrivals_rate']
q=t.groupby(['method','seed',(t.epoch-1)//20*20+1])[keys].mean().reset_index()
q.to_csv(D/'blocks_by_seed.csv',index=False)
q.groupby(['method','epoch'])[keys].agg(['mean','std']).to_csv(D/'blocks.csv')
t.loc[t.groupby('method').awt.idxmax()].to_csv(D/'peak_training_awt.csv',index=False)
a=pd.read_csv(D/'control_audit.csv')
z=a[a.resolved.notna()].copy()
p=z.positives/z.resolved
z['constant_brier']=p*(1-p)
z['brier_difference']=z.brier-z.constant_brier
z['fpr']=z.balanced_score_false_alarm
z['recall']=z.balanced_score_recall
k=['positives','brier','constant_brier','brier_difference','log_loss','recall','fpr']
z[['method','seed']+k].to_csv(D/'risk_final_per_seed.csv',index=False)
print(z.groupby('method')[k].mean().round(7).to_string())
z.groupby('method')[k].agg(['mean','std']).to_csv(D/'risk_final.csv')
