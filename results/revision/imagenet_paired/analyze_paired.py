"""Secondary matched-static contrasts. Paired cluster bootstrap by original batch."""
from pathlib import Path
import json, numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest
p=Path(__file__).parent
im=pd.read_csv(p/'eval.csv');cfg=json.loads((p/'config.json').read_text())
ci=pd.read_csv(p.parent/'multistart'/'eval.csv');ci=ci[ci.method.isin(['feedback_cross','static_cross'])].copy();ci['solver']='anderson05'
assert set(im['sample'])==set(cfg['eval_ids']) and not set(cfg['fit_ids'])&set(cfg['eval_ids'])
assert not im.duplicated(['sample','method','solver','budget']).any()
assert (im.total_map_calls==im.budget).all() and np.isfinite(im.rel_residual).all()
rows=[]
for dataset,d in [('ImageNet',im),('CIFAR-10',ci)]:
 for (solver,budget),group in d.groupby(['solver','budget']):
  a=group[group.method=='feedback_cross'].set_index('sample').sort_index()
  for method in ['static_cross','learned2','matched_local']:
   b=group[group.method==method].set_index('sample').sort_index()
   if b.empty: continue
   assert a.index.equals(b.index) and a.index.is_unique and a.target.equals(b.target) and a.batch.equals(b.batch)
   x,y=a.rel_residual.to_numpy(),b.rel_residual.to_numpy()
   z=pd.DataFrame({'x':x,'y':y,'batch':a.batch.to_numpy()}).groupby('batch').sum()
   idx=np.random.default_rng(20261207).integers(0,len(z),(10000,len(z)))
   low,high=np.quantile(100*(1-z.x.to_numpy()[idx].sum(1)/z.y.to_numpy()[idx].sum(1)),[.025,.975])
   win=int(((a.correct==1)&(b.correct==0)).sum());loss=int(((a.correct==0)&(b.correct==1)).sum())
   rows.append(dict(dataset=dataset,solver=solver,budget=budget,control=method,n=len(a),batches=len(z),rfi_mean=x.mean(),control_mean=y.mean(),reduction_pct=100*(1-x.mean()/y.mean()),ci_low=low,ci_high=high,wins=int((x<y).sum()),losses=int((x>y).sum()),wilcoxon_batch_p=wilcoxon(z.y-z.x).pvalue,wilcoxon_image_p=wilcoxon(y-x).pvalue,rfi_accuracy=a.correct.mean(),control_accuracy=b.correct.mean(),accuracy_wins=win,accuracy_losses=loss,mcnemar_p=binomtest(win,win+loss).pvalue if win+loss else 1))
pd.DataFrame(rows).to_csv(p/'paired_secondary.csv',index=False)
