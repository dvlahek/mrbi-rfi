"""Recompute fixed-budget means, paired effects, CI, reference error and timing projections from supplied records. No GPU inference."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).parent

def same(x,y):
    assert np.isclose(x,y,rtol=1e-8,atol=1e-9,equal_nan=True),(x,y)

def bootstrap(a,b=None):
    rng=np.random.default_rng(92813); out=[]
    for i in range(0,10000,256):
        idx=rng.integers(len(a),size=(min(256,10000-i),len(a)))
        v=a[idx].mean(1)
        out.extend(v if b is None else 100*(1-v/b[idx].mean(1)))
    return np.quantile(out,[.025,.975])

runs={}; interactions=[]; timing=[]; nrows=ncomp=nsum=0
for folder in sorted(ROOT.glob('*_full')):
    c=json.loads((folder/'config.json').read_text()); a=pd.read_csv(folder/'eval.csv'); s=pd.read_csv(folder/'summary.csv'); p=pd.read_csv(folder/'comparisons.csv'); methods=c['methods']; dataset=c['dataset']; cross='pointwise' not in folder.name
    assert c['completed'] and c['mode']=='full' and c['primary_budget']==10
    assert len(a)==512*len(methods) and not a.duplicated(['sample','method']).any() and set(a['sample'])==set(c['eval_ids'])
    assert set(a.method)==set(methods) and (a.groupby('sample').size()==len(methods)).all()
    assert (a.fixed_calls==10).all() and (a.init_calls==2).all() and np.isfinite(a.final_rr).all()
    assert hashlib.sha256((folder/'corrections.pt').read_bytes()).hexdigest()==c['corrections_sha256']
    assert a.loc[a.eligible==1,'gain_identity_error'].max()<1e-5
    if cross:
        assert (a.target_calls<=40).all() and (a.target_success==(a.target_rr<=c['target'])).all()
    for _,r in s.iterrows():
        v=a[a.method==r.method];e=v[v.eligible==1]; batches=v.drop_duplicates('batch')
        assert len(v)==r.n and len(e)==r.eligible
        same(v.final_rr.mean(),r.mean_final_rr);same(v.final_rr.median(),r.median_final_rr);same(v.correct.mean(),r.accuracy);same(v.initial_rr.mean(),r.mean_initial_rr)
        same(e.state_error_ratio.mean(),r.mean_error_ratio);same(100*(1-e.error_sq.sum()/e.delta_sq.sum()),r.mse_gain_pct)
        assert (e.error_sq<e.delta_sq).sum()==r.state_improved and (e.error_sq>e.delta_sq).sum()==r.state_hurt
        same(batches.fixed_seconds.mean(),r.mean_fixed_batch_seconds)
        if cross:
            same(v.target_success.mean(),r.target_success);same(v.target_calls.mean(),r.mean_target_calls);same(batches.target_seconds.mean(),r.mean_target_batch_seconds)
            same(r.calibration_seconds+c['horizon']/c['batch']*r.mean_target_batch_seconds,r.projected_total_seconds)
            same(r.calibration_map_sample_calls+c['horizon']*r.mean_target_calls,r.projected_total_map_sample_calls)
    q=a.pivot(index=['batch','sample'],columns='method',values='final_rr');err=a.pivot(index=['batch','sample'],columns='method',values='error_sq')
    for _,r in p.iterrows():
        x,y=q[r.method],q[r.comparator];same(100*(1-x.mean()/y.mean()),r.reduction_pct)
        lo,hi=bootstrap(x.groupby('batch').mean().values,y.groupby('batch').mean().values);same(lo,r.ci_low);same(hi,r.ci_high)
        assert (x<y).sum()==r.wins and (x>y).sum()==r.losses and (x==y).sum()==r.ties
        e=err[[r.method,r.comparator]].dropna();assert len(e)==r.common_eligible
        same(100*(1-e[r.method].sum()/e[r.comparator].sum()),r.state_mse_reduction_pct)
        assert (e[r.method]<e[r.comparator]).sum()==r.state_wins and (e[r.method]>e[r.comparator]).sum()==r.state_losses
    if cross:
        v=((q.adaptive_map-q.adaptive_residual)-(q.static_map-q.static_residual)).groupby('batch').mean().values
        lo,hi=bootstrap(v);interactions.append(dict(dataset=dataset,interaction=v.mean(),ci_low=lo,ci_high=hi))
        z=s.set_index('method'); aa=z.loc['adaptive_residual'];bb=z.loc['learned2']; caldiff=aa.calibration_seconds-bb.calibration_seconds;tdiff=bb.mean_target_batch_seconds-aa.mean_target_batch_seconds
        break_even=caldiff*c['batch']/tdiff if tdiff>0 else None
        timing.append(dict(dataset=dataset,adaptive_total_seconds=aa.projected_total_seconds,learned2_total_seconds=bb.projected_total_seconds,break_even_images=break_even))
    primary=p[(p.method==c['primary']['method'])&(p.comparator==c['primary']['comparator'])].iloc[0]
    assert c['primary_gate']==bool(primary.reduction_pct>=5 and primary.ci_low>0)
    assert c['mechanism_gate']==bool(primary.common_eligible/512>=.8 and primary.state_mse_reduction_pct>0)
    runs[(dataset,cross)]=(c,q);nrows+=len(a);ncomp+=len(p);nsum+=len(s)
for ds in ('cifar10','imagenet'):
    a,x=runs[ds,True];b,y=runs[ds,False]
    assert all(a[k]==b[k] for k in ('fit_ids','eval_ids','checkpoint_sha256','predictors_sha256','feedback_sha256','upstream_revision'))
    assert x.index.equals(y.index) and np.array_equal(x.learned2.values,y.learned2.values)
pd.DataFrame(interactions).to_csv(ROOT/'interaction.csv',index=False)
pd.DataFrame(timing).to_csv(ROOT/'timing_projection_check.csv',index=False)
print(f'PASS: {nrows} records, {nsum} summaries, {ncomp} contrasts; four primary and mechanism gates verified.')
