"""Secondary analyses of existing records; no new model evaluations."""
from pathlib import Path
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
O=P/'secondary_stage45';O.mkdir(exist_ok=True)
c=pd.read_csv(P/'products_calibration_all.csv').set_index(['model_seed','method'])
e=pd.read_csv(P/'products_eval_all.csv');t=e[(e.solver=='anderson05')&(e.target==.001)]
assert len(t)==54 and t.target_success.eq(1).all() and t.relative_residual.le(.001).all()
assert c.index.is_unique and len(c)==18
assert np.allclose(c.total_calibration_seconds,c.fit_seconds+c.induced_setup_seconds)
assert (c[c.fit_nodes>0].reference_rr<=1e-6).all()
assert (c[c.fit_nodes>0].fit_nfe==c[c.fit_nodes>0].reference_nfe+2).all()
a=c[['total_calibration_seconds','fit_nfe']].join(t.groupby(['model_seed','method']).seconds.median().rename('median_online_seconds'))
a['sum_seconds']=a.total_calibration_seconds+a.median_online_seconds
a['rfi_relative_saving_pct']=[100*(1-a.loc[(i,'rfi_graph'),'sum_seconds']/v) for (i,m),v in a.sum_seconds.items()]
a.to_csv(O/'products_one_solve.csv')
g=[]
for graph,file in [('arxiv','ignn_test_all.csv'),('products','products_eval_all.csv')]:
 d=pd.read_csv(P/file);d=d[d.target.isna()];k=d.groupby(['model_seed','solver','budget','method'])[['relative_residual','state_error_to_reference']].median().unstack();r=k.relative_residual
 low=r[r.index.get_level_values('budget').isin([4,8])];assert len(low)==12 and (low.rfi_graph<low.static_graph).all()
 for seed,row in k.loc[(slice(None),'anderson05',4),:].state_error_to_reference.iterrows():
  for m in ['static_graph','learned2']:
   g.append(dict(graph=graph,model_seed=seed[0],comparator=m,rfi_error=row.rfi_graph,comparator_error=row[m],reduction_pct=100*(1-row.rfi_graph/row[m])))
pd.DataFrame(g).to_csv(O/'graph_state_error.csv',index=False)
q=[]
for family in ['query','pointwise']:
 for ds in ['cifar','imagenet']:
  d=pd.read_csv(P/'adaptive_query'/f'rfi_{family}_{ds}_full'/'eval.csv');suffix='_local' if family=='pointwise' else ''
  a=d[d.method=='adaptive_residual'+suffix].set_index('sample');s=d[d.method=='static_residual'+suffix].set_index('sample');assert len(a)==512 and a.index.is_unique and set(a.index)==set(s.index)
  v=a[(a.eligible==1)&(s.eligible==1)].copy();v['static_rr']=s.final_rr;v['q']=pd.qcut(v.delta_sq,4,labels=False)
  for ix,w in v.groupby('q'):q.append(dict(family=family,dataset=ds,quartile=ix+1,n=len(w),reduction_pct=100*(1-w.final_rr.mean()/w.static_rr.mean())))
  if family=='query' and ds=='imagenet':
   b=d[d.method=='learned2'].set_index('sample').loc[a.index];assert (a.batch==b.batch).all();assert (a.target_success==(a.target_rr<=.01)).all() and (b.target_success==(b.target_rr<=.01)).all()
   x=a.target_success;y=b.target_success;diff=(x-y).groupby(a.batch).mean().to_numpy();rng=np.random.default_rng(92813);lo,hi=np.quantile(diff[rng.integers(len(diff),size=(10000,len(diff)))].mean(1),[.025,.975])*100
   pd.DataFrame([dict(n=len(a),both_success=int(((x==1)&(y==1)).sum()),rfi_only=int(((x==1)&(y==0)).sum()),learned2_only=int(((x==0)&(y==1)).sum()),both_fail=int(((x==0)&(y==0)).sum()),success_delta_pp=100*(x-y).mean(),ci_low=lo,ci_high=hi,relative_failure_reduction_pct=100*(1-(1-x).sum()/(1-y).sum()),rfi_nfe=a.target_calls.mean(),learned2_nfe=b.target_calls.mean())]).to_csv(O/'imagenet_target_pairs.csv',index=False)
pd.DataFrame(q).to_csv(O/'query_error_quartiles.csv',index=False)
s=pd.read_csv(P/'scalar_summary.csv').pivot(index=['condition','budget'],columns='method',values='rel_residual');out=100*(1-s[['feedback_cross','matched_local']].div(s.learned2,axis=0));assert len(out)==12 and (out>0).all().all();out.to_csv(O/'degradation_contrasts.csv')
s=pd.read_csv(P/'cifar_summary.csv').set_index(['budget','method']);a=s.loc[(8,'feedback_cross')];b=s.loc[(10,'zero')];pd.DataFrame([dict(rfi_nfe=8,zero_nfe=10,rfi_residual=a.rel_residual,zero_residual=b.rel_residual,reduction_pct=100*(1-a.rel_residual/b.rel_residual),rfi_accuracy=a.correct,zero_accuracy=b.correct)]).to_csv(O/'cifar_cross_budget.csv',index=False)
print('PASS: graph calibration/solve, paired target, state error, quartiles, degradation, cross-budget summaries')
