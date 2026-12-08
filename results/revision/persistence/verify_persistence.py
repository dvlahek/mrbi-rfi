"""Recompute the locked calibration-persistence experiment from its raw CSV.
Run from anywhere. No checkpoint execution or recalibration is required.
"""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import torch
P=Path(__file__).resolve().parent
c=json.loads((P/'config.json').read_text())
g=json.loads((P/'gates.json').read_text())
e=pd.read_csv(P/'eval.csv'); a=pd.read_csv(P/'calibration.csv'); d=pd.read_csv(P/'drift.csv'); old=pd.read_csv(P/'comparisons.csv'); summary=pd.read_csv(P/'summary.csv')
M='adaptive_residual_local'; S='static_residual_local'; L='learned2'; seeds=range(1,6)
assert c['completed'] and c['mode']=='full' and c['completed_seeds']==list(seeds) and c['primary_budget']==10 and c['cap']==40 and c['target']==.01 and c['batch']==8
assert c['git_commit']=='077f4f18934e57e726e46bad01fc788f12b3c0db' and c['upstream_revision']=='4f6bd5fa66dd991cad74fcc847c88061764cf8db'
ids=torch.randperm(10000,generator=torch.Generator().manual_seed(97153)).tolist()[8512:9024]; assert ids==c['eval_ids']
fit=torch.randperm(50000,generator=torch.Generator().manual_seed(70439)).tolist()[:64]
assert all(c['source_runs'][str(s)]['fit_ids']==fit and c['source_runs'][str(s)]['path'].endswith(f'mdeq_warmup_s{s}') for s in seeds)
assert len(e)==28160 and not e.isna().any().any() and not e.duplicated(['seed','stage','method','age','sample']).any()
assert np.isfinite(e.select_dtypes('number')).all().all()
assert (e.fixed_calls==10).all() and (e.init_calls==np.where(e.method=='zero',0,2)).all() and (e.target_calls<=40).all()
assert (e.target_success==(e.target_rr<=.01)).all() and (e.target_success==1).all()
assert (e.first_hit>0).all() and (e.first_hit<e.target_calls).all()
assert len(a)==10 and (a.samples==64).all() and (a.eligible==64).all() and (a.parameters==174560).all()
assert (a.actual_joint_map_sample_calls==a.reference_map_sample_calls+3*a.samples).all()
assert (a.nominal_per_arm_map_sample_calls==a.reference_map_sample_calls+2*a.samples).all()
assert len(d)==5 and d.warmup_sha256.nunique()==5 and d.late_sha256.nunique()==5 and (d.warmup_sha256!=d.late_sha256).all()
for (s,t),v in e.groupby(['seed','stage']):
    arms={('zero','none')}|{(m,'fresh') for m in (M,S,L)}
    if t=='late':arms|={(m,'stale') for m in (M,S,L)}
    assert set(zip(v.method,v.age))==arms
    for _,w in v.groupby(['method','age']):
        w=w.sort_values(['batch','sample']); assert len(w)==512 and set(w['sample'])==set(ids)
        for b,bv in w.groupby('batch'):
            assert set(bv['sample'])==set(ids[b*8:b*8+8]);assert bv.target_calls.nunique()==1 and bv.fixed_batch_seconds.nunique()==1 and bv.target_batch_seconds.nunique()==1

def data(s,t,m,age):
    return e[(e.seed==s)&(e.stage==t)&(e.method==m)&(e.age==age)].sort_values(['batch','sample'])
def batch(v):return v.groupby('batch').final_rr.mean().to_numpy()
def ci(arr,fn):
    rng=np.random.default_rng(92813); vals=[]
    for i in range(0,10000,256):
        ix=rng.integers(64,size=(min(256,10000-i),64));vals.extend(fn(*(v[ix].mean(axis=1) for v in arr)).tolist())
    return np.quantile(vals,[.025,.975])
red=lambda x,y:100*(1-x/y)
aging=lambda a,b,c,d:np.log(a/b)-np.log(c/d)
checked=[]; per=[]
for s in seeds:
    for t in ['warmup','late']:
        for age in ['fresh','stale'] if t=='late' else ['fresh']:
            for m in [S,L]:
                x,y=[batch(data(s,t,k,age)) for k in [M,m]]
                checked.append(dict(seed=s,stage=t,contrast=age+'_advantage',comparator=m,estimate=red(x.mean(),y.mean()),ci_low=ci([x,y],red)[0],ci_high=ci([x,y],red)[1]))
    for m in [S,L]:
        q=[batch(data(s,'late',k,h)) for k,h in [(m,'stale'),(m,'fresh'),(M,'stale'),(M,'fresh')]]
        bounds=ci(q,aging); checked.append(dict(seed=s,stage='late',contrast='aging_log_ratio_difference',comparator=m,estimate=aging(*(v.mean() for v in q)),ci_low=bounds[0],ci_high=bounds[1]))
    vals={}
    for age in ['stale','fresh']:
        for m in [M,S,L]:
            v=data(s,'late',m,age);vals[m+'_'+age]=v.final_rr.mean()
    v=data(s,'late',M,'stale'); row=dict(seed=s,**vals,implicit_drift_pct=100*d.loc[d.seed==s,'relative_implicit'].iloc[0],all_drift_pct=100*d.loc[d.seed==s,'relative_all'].iloc[0])
    for m,age,label in [(S,'stale','static'),(L,'stale','learned2'),('zero','none','zero')]:
        w=data(s,'late',m,age); row.update({label+'_stale_residual_reduction_pct':red(v.final_rr.mean(),w.final_rr.mean()),label+'_stale_residual_wins':int((v.final_rr.to_numpy()<w.final_rr.to_numpy()).sum()),label+'_stale_target_nfe_reduction_pct':red(v.target_calls.mean(),w.target_calls.mean()),label+'_stale_target_time_reduction_pct':red(v.target_batch_seconds.mean(),w.target_batch_seconds.mean())})
    for m in [M,S,L]:row[m+'_aging_ratio']=vals[m+'_stale']/vals[m+'_fresh']
    per.append(row)
new=pd.DataFrame(checked); k=['seed','stage','contrast','comparator']; both=old.merge(new,on=k,validate='one_to_one',suffixes=('_original','_audit'));assert len(both)==len(old)==len(new)==40
for col in ['estimate','ci_low','ci_high']: assert np.allclose(both[col+'_original'],both[col+'_audit'],rtol=0,atol=1e-10)
for _,r in summary.iterrows():
    v=data(r.seed,r.stage,r.method,r.age)
    for orig,col in [('mean_final_rr','final_rr'),('accuracy','correct'),('target_success','target_success'),('target_calls','target_calls'),('fixed_batch_seconds','fixed_batch_seconds'),('target_batch_seconds','target_batch_seconds')]:assert np.isclose(r[orig],v[col].mean(),rtol=0,atol=1e-12)
values=lambda k,m=S:new[(new.stage=='late')&(new.contrast==k)&(new.comparator==m)].estimate.to_numpy()
stale=values('stale_advantage'); fresh=values('fresh_advantage'); age=values('aging_log_ratio_difference'); assert np.allclose(stale,g['stale_advantage_values']) and np.allclose(fresh,g['fresh_advantage_values']) and np.allclose(age,g['aging_values'])
assert (stale>0).all() and np.median(stale)>=5 and (fresh>0).all() and np.median(fresh)>=5 and sum(age>0)>=4 and np.median(age)>0 and all(g[k] for k in ['complete_full','stale_advantage_gate','fresh_generalization_gate','persistence_gate','positive_persistence_claim'])
new.to_csv(P/'recomputed_comparisons.csv',index=False); p=pd.DataFrame(per);p.to_csv(P/'secondary_by_seed.csv',index=False)
print('VERIFIED',len(e),'rows, 55 arms, 40 contrasts and bootstrap intervals, 10 calibrations, all gates')
print(new.groupby(['stage','contrast','comparator']).estimate.agg(['min','median','max']).to_string())
print(p.drop(columns=[x for x in p if x.endswith('_fresh') or x.endswith('_stale')]).to_string(index=False))
print(p.median(numeric_only=True).to_string())
print('Target all successful',e.target_success.sum())
