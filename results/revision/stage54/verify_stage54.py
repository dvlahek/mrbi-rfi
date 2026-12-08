"""Recompute Stage 54 aggregate metrics and paired contrasts from the archived CSV records.
Run from any directory with Python, numpy and pandas. No GPU or network required.
The interrupted seed 4 in cifar10_first.zip is deliberately excluded.
"""
from pathlib import Path
import hashlib, json, zipfile
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARCHIVES = {k: zipfile.ZipFile(HERE / (k + '.zip')) for k in ('imagenet','cifar10_first','cifar10_last','other')}
def member(key,suffix):
    found = [n for n in ARCHIVES[key].namelist() if n.endswith(suffix)]
    assert len(found) == 1, (key,suffix,found)
    return found[0]
def table(key,suffix):
    return pd.read_csv(ARCHIVES[key].open(member(key,suffix)))
def cfg(key,suffix):
    return json.loads(ARCHIVES[key].read(member(key,suffix)))
def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9)
def ratio(a,b):
    return 100*(1-a/b)

def paired_contrasts(eval_rows, contrasts, adaptive):
    groups={}
    for (stage,method,age),d in eval_rows.groupby(['stage','method','age']):
        d=d.sort_values(['batch','sample'])
        groups[stage,method,age]=(d[['batch','sample']].to_numpy(),d.groupby('batch').final_rr.mean().to_numpy())
    for r in contrasts.itertuples():
        age,other=r.contrast,r.comparator
        if age=='aging_log_ratio_difference':
            keys=[(r.stage,other,'stale'),(r.stage,other,'fresh'),(r.stage,adaptive,'stale'),(r.stage,adaptive,'fresh')]
            def statistic(a,b,c,d):return np.log(a/b)-np.log(c/d)
        else:
            ag=age.split('_')[0];keys=[(r.stage,adaptive,ag),(r.stage,other,'fresh' if age=='stale_vs_fresh_control' else ag)]
            statistic=ratio
        pairs, arrays=zip(*(groups[k] for k in keys))
        for p in pairs[1:]: np.testing.assert_array_equal(p,pairs[0])
        close(statistic(*(a.mean() for a in arrays)),r.estimate)
        if np.isfinite(r.ci_low):
            rng=np.random.default_rng(92813); vals=[];n=len(arrays[0]);assert n>=2
            for i in range(0,10000,256):
                idx=rng.integers(n,size=(min(256,10000-i),n))
                vals.extend(statistic(*(a[idx].mean(axis=1) for a in arrays)))
            close(np.quantile(vals,[.025,.975]),[r.ci_low,r.ci_high])
    return len(contrasts)

def main():
    # ImageNet: independently reconstruct the final summary from all 6,000 steps
    root=ARCHIVES['imagenet'].namelist()[0].split('/')[0]
    meta=json.loads(ARCHIVES['imagenet'].read(root+'/config.json'))
    assert meta['completed'] and meta['steps']==1000 and meta['seeds']==[1,2]
    result=[]
    for seed in [1,2]:
        base=f'/seed{seed}/'; c=cfg('imagenet',base+'config.json');assert c['completed'];assert len(c['train_ids'])==len(set(c['train_ids']))==2000;assert not set(c['train_ids'])&set(meta['fit_ids'])
        s=table('imagenet',base+'summary.csv');v=table('imagenet',base+'validation.csv')
        for m in ['zero','learned2','adaptive_residual_local']:
            d=table('imagenet',base+m+'/steps.csv');r=s[(s.stage=='final')&(s.method==m)].iloc[0];assert len(d)==1000;assert np.isfinite(d.select_dtypes('number')).all().all();n=d.samples.sum();assert n==2000
            close([n,(d.solve_calls*d.samples).sum()/n,d.target_success.sum()/n,d.seconds.sum(),(d.total_forward_map_calls*d.samples).sum(),d.correct.sum()/n],[r.train_samples,r.mean_solve_calls,r.train_target_success,r.train_seconds,r.training_map_sample_calls,r.train_accuracy]);assert (d.total_forward_map_calls==d.solve_calls+6).all()
            vv=v[(v.stage=='final')&(v.owner==m)];assert len(vv)==512;assert set(vv['sample'])==set(meta['val_ids']);close([vv.correct.mean(),vv.correct5.mean(),vv.loss.mean(),vv.rr.mean()],[r.top1,r.top5,r.loss,r.rr]);close(r.train_seconds+r.calibration_seconds,r.total_seconds);close(r.training_map_sample_calls+r.calibration_map_sample_calls,r.total_map_sample_calls)
            if m!='zero':
                cal=table('imagenet',base+m+'/calibration.csv').iloc[0];close([cal.fit_seconds,cal.fit_map_sample_calls],[r.calibration_seconds,r.calibration_map_sample_calls]);assert cal.parameters==174560 and cal.eligible==63
            result.append(dict(r,seed=seed))
    avg=pd.DataFrame(result).groupby('method').mean(numeric_only=True);r=avg.loc['adaptive_residual_local'];z=avg.loc['zero'];l=avg.loc['learned2'];print('ImageNet mean NFE, success, top1, top5, train s, total s:');print(avg[['mean_solve_calls','train_target_success','top1','top5','train_seconds','total_seconds']].to_string());print('RFI vs zero: NFE reduction, time reduction, total time reduction',ratio(r.mean_solve_calls,z.mean_solve_calls),ratio(r.train_seconds,z.train_seconds),ratio(r.total_seconds,z.total_seconds));print('RFI vs Learned2: NFE reduction, total time reduction',ratio(r.mean_solve_calls,l.mean_solve_calls),ratio(r.total_seconds,l.total_seconds))
    # Extended checkpoint study: verify every recorded paired contrast (including bootstrap)
    all_c=[];ncontr=0;original=pd.read_csv(HERE.parent/'persistence'/'drift.csv').set_index('seed')
    for dataset,seeds in [('cifar10',range(1,6)),('cifar100',range(1,4)),('ogbn-arxiv',range(3))]:
        for seed in seeds:
            k=('cifar10_first' if seed<=3 else 'cifar10_last') if dataset=='cifar10' else 'other';p=f'{dataset}/seed{seed}/';c=cfg(k,p+'config.json');assert c['completed']
            if dataset=='cifar10':assert c['anchor_sha256']==original.loc[seed,'warmup_sha256']
            raw=table(k,p+'eval.csv');contr=table(k,p+'comparisons.csv');ncontr+=paired_contrasts(raw,contr,'adaptive_residual_local');all_c.append(contr.assign(dataset=dataset,seed=seed,context='local'))
            if dataset=='ogbn-arxiv':
                ct=table(k,p+'context/comparisons.csv');ncontr+=paired_contrasts(raw,ct,'adaptive_residual_graph');all_c.append(ct.assign(dataset=dataset,seed=seed,context='graph'))
            else:
                for sub in ['input_shift']+(['perturbations'] if dataset=='cifar10' and seed<=3 else []):
                    ncontr+=paired_contrasts(table(k,p+sub+'/eval.csv'),table(k,p+sub+'/comparisons.csv'),'adaptive_residual_local')
    all_c=pd.concat(all_c)
    for ds in ['cifar10','cifar100','ogbn-arxiv']:
        q=all_c.query('dataset==@ds and context=="local" and stage=="epoch3"');s=q[q.contrast=='stale_advantage'].groupby('comparator').estimate.median();a=q[(q.contrast=='aging_log_ratio_difference')&(q.comparator=='static_residual_local')].estimate
        print(ds,'median stale advantages',s.to_dict(),'static aging positives',int((a>0).sum()),'of',len(a))
    print('Recomputed',ncontr,'paired contrasts; source hashes and training/validation arithmetic checked. PASS')
if __name__=='__main__':main()
