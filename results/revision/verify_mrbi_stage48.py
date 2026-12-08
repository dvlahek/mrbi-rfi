"""Recompute secondary MRBI geometry and rescue contrasts from archived records."""
from pathlib import Path
import pandas as pd
import json
D=Path(__file__).resolve().parent
E=D/'mrbi_extensions'
ids=['dataset','seed','sample']
g=pd.read_csv(E/'E2/geometry.csv').query('budget == 512 and method == "four"')
p=g.pivot(index=ids,columns='kind',values=['newton_norm','sigma_min','initial_residual','short_residual'])
assert len(p)==172 and not p.isna().any().any()
q={}
for comp in ['random_first','zero_endpoint']:
    q[comp]={}
    for metric in p.columns.levels[0]:
        a,b=p[metric]['candidate'],p[metric][comp]
        q[comp][metric]={'candidate_mean':float(a.mean()),'comparator_mean':float(b.mean()),'candidate_median':float(a.median()),'comparator_median':float(b.median()),'candidate_better':int((a>b).sum() if metric=='sigma_min' else (a<b).sum()),'relative_mean_reduction_percent':float(100*(1-a.mean()/b.mean()))}
assert q['random_first']['newton_norm']['candidate_better']==q['zero_endpoint']['newton_norm']['candidate_better']==169
assert round(q['random_first']['newton_norm']['relative_mean_reduction_percent'],2)==91.02
assert round(q['zero_endpoint']['newton_norm']['relative_mean_reduction_percent'],2)==97.22
assert q['zero_endpoint']['sigma_min']['candidate_better']==172
assert q['random_first']['short_residual']['candidate_better']==q['random_first']['initial_residual']['candidate_better']==172
x=pd.read_csv(E/'E1/eval.csv').pivot(index=ids,columns='method',values='success')
assert len(x)==800
r={'zero_success':int(x.zero.sum()),'hybrid_ag_success':int(x.hybrid.sum()),'rescue':int(((x.zero==0)&(x.hybrid==1)).sum()),'hurt':int(((x.zero==1)&(x.hybrid==0)).sum())}
assert r==dict(zero_success=455,hybrid_ag_success=467,rescue=12,hurt=0)
w=pd.read_csv(D/'weight_grid_summary.csv').pivot(index=['family','scale'],columns='method',values='success')
n=(160*(w.v1_hybrid-w.zero)).round().astype(int)
assert n.sum()==16 and n.loc['goe'].sum()==13
z={'all_net_additional_successes':int(n.sum()),'goe_net_additional_successes':int(n.loc['goe'].sum()),'goe_zero_success':int(round(w.loc['goe'].zero.sum()*160)),'goe_hybrid_success':int(round(w.loc['goe'].v1_hybrid.sum()*160))}
assert z['goe_zero_success']==353 and z['goe_hybrid_success']==366
print(json.dumps({'geometry_172_cases':q,'E1_paired_rescue':r,'weight_grid_aggregate':z},indent=2))
