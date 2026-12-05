"""Weight-ensemble sensitivity of equilibrium-state initialization."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from experiments.historical_cost import run as historical_run
from mrbi import v1_1

FAMILIES=("gaussian","orthogonal","goe")
SCALES=(0.3,0.7,1.0,1.6)
METHODS=("zero","v1_base","v1_hybrid","v1_1_base","v1_1_hybrid",
         "learned2","feedback")
SEEDS=(0,1,2,3,4)


def weight_matrix(a,family,scale):
    d=len(a)
    if family=="gaussian":
        return scale*a/np.sqrt(d)
    if family=="goe":
        return scale*(a+a.T)/np.sqrt(2*d)
    if family=="orthogonal":
        q,r=np.linalg.qr(a)
        sign=np.where(np.diag(r)>=0,1.,-1.)
        return scale*q*sign[None,:]
    raise ValueError(family)


def ridge(x,y,intercept):
    if intercept:
        x=np.column_stack((x,np.ones(len(x))))
    gram=x.T@x
    n=len(gram)-int(intercept)
    reg=np.eye(len(gram))*(0.01*max(np.mean(np.diag(gram)[:n]),1e-12))
    if intercept:
        reg[-1,-1]=0.
    return np.linalg.solve(gram+reg,x.T@y)


def predict(x,c):
    return np.append(x,1.)@c


def fit(w,offsets,seed):
    start=time.perf_counter()
    d=len(w)
    refs=[]
    valid=[]
    calls=jcalls=0
    eye=np.eye(d)
    rng=np.random.default_rng(seed)
    cfg=v1_1.RootSolveConfig(method="hybr",tol=1e-10,success_residual_tol=1e-8)
    for i,b in enumerate(offsets):
        def residual(z,x):
            nonlocal calls
            calls+=1
            return z-np.tanh(w@z+x)
        def jac(z,x):
            nonlocal jcalls
            jcalls+=1
            return eye-(1-np.tanh(w@z+x)**2)[:,None]*w
        for z in (np.zeros(d),rng.uniform(-1,1,d),rng.uniform(-1,1,d)):
            result=v1_1.solve_root(residual,jac,b,z,cfg)
            if result.success:
                valid.append(i)
                refs.append(result.z_star)
                break
    meta=dict(fit_samples=len(offsets),fit_valid=len(valid),reference_F=calls,
              reference_J=jcalls,feature_F=0)
    if len(valid)<0.8*len(offsets):
        meta["fit_seconds"]=time.perf_counter()-start
        return None,meta
    b=offsets[valid]
    ref=np.stack(refs)
    x1=np.tanh(b)
    x2=np.tanh(x1@w.T+b)
    c1=ridge(x1,ref,True)
    c2=ridge(np.column_stack((x1,x2)),ref,True)
    z=np.column_stack((x1,np.ones(len(x1))))@c1
    r=np.tanh(z@w.T+b)-z
    correction=ridge(r,ref-z,False)
    meta.update(feature_F=3*len(valid),fit_seconds=time.perf_counter()-start)
    return (c1,c2,correction),meta


def learned_run(method,w,b,coef):
    n_f=n_j=0
    eye=np.eye(len(b))
    def f(z):
        nonlocal n_f
        n_f+=1
        return np.tanh(w@z+b)
    def residual(z,x):
        return z-f(z)
    def jac(z,x):
        nonlocal n_j
        n_j+=1
        return eye-(1-np.tanh(w@z+b)**2)[:,None]*w
    t=time.perf_counter()
    c1,c2,c=coef
    x1=f(np.zeros(len(b)))
    if method=="learned2":
        z=predict(np.concatenate((x1,f(x1))),c2)
    else:
        z=predict(x1,c1)
        z=z+(f(z)-z)@c
    n_init=n_f
    cfg=v1_1.RootSolveConfig(method="hybr",tol=1e-10,success_residual_tol=1e-8)
    res=v1_1.solve_root(residual,jac,b,z,cfg)
    return res.z_star,dict(success=int(res.success),residual=res.residual,
        init_residual_calls=n_init,total_residual_calls=n_f,jacobian_calls=n_j,
        objective_calls=0,reported_final_nfev=res.nfev,seconds=time.perf_counter()-t,
        trigger="not_applicable",used_mrbi=0)


def write_rows(path,rows):
    with path.open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("outputs/weight_initialization"))
    p.add_argument("--dim",type=int,default=24)
    p.add_argument("--limit",type=int,default=32)
    p.add_argument("--fit-limit",type=int,default=128)
    p.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    a=p.parse_args()
    if not (2<=a.dim<=128 and 1<=a.limit<=114 and 1<=a.fit_limit<=455 and len(set(a.seeds))==len(a.seeds)):
        p.error("Invalid experiment sizes")
    a.out.mkdir(parents=True,exist_ok=True)
    if any((a.out/v).exists() for v in ("config.json","eval.csv","fit.csv")):
        raise FileExistsError("Use a new output directory")
    data=load_breast_cancer()
    fit_ids,test_ids=train_test_split(np.arange(len(data.data)),test_size=0.2,
                  random_state=41591,stratify=data.target)
    fit_ids=fit_ids[:a.fit_limit]
    test_ids=test_ids[:a.limit]
    # Skaliranje se računa isključivo na podacima za kalibraciju.
    scaler=StandardScaler().fit(data.data[fit_ids])
    train=scaler.transform(data.data[fit_ids])
    test=scaler.transform(data.data[test_ids])
    meta=dict(dataset="breast_cancer",dim=a.dim,families=FAMILIES,scales=SCALES,
              methods=METHODS,seeds=a.seeds,fit_ids=fit_ids.tolist(),eval_ids=test_ids.tolist(),
              input_scale=0.25,reference_rule="first successful root from zero then two uniform starts",
              solver="scipy hybr",tol=1e-10,success_tol=1e-8,
              historical_config="experiments.historical_cost.config",
              primary="v1_base vs zero within each ensemble and scale",
              budget="unrestricted; all F and J calls and solver-region seconds reported",
              weight_normalization="none beyond ensemble definition")
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    fits=[]
    with (a.out/"eval.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=None
        for seed in a.seeds:
            rng=np.random.default_rng(seed)
            g=rng.standard_normal((a.dim,a.dim))
            u=rng.standard_normal((a.dim,train.shape[1]))*0.25/np.sqrt(train.shape[1])
            bias=rng.normal(0,0.05,a.dim)
            bfit=train@u.T+bias
            btest=test@u.T+bias
            for family in FAMILIES:
                for scale in SCALES:
                    w=weight_matrix(g,family,scale)
                    radius=float(np.max(np.abs(np.linalg.eigvals(w))))
                    norm=float(np.linalg.norm(w,2))
                    rms=float(np.linalg.norm(w,"fro")/np.sqrt(a.dim))
                    common=dict(seed=seed,family=family,scale=scale,
                                spectral_radius=radius,spectral_norm=norm,rms_singular=rms)
                    coef,info=fit(w,bfit,10000+seed)
                    fits.append(dict(**common,**info))
                    write_rows(a.out/"fit.csv",fits)
                    for i,b in enumerate(btest):
                        order=np.random.default_rng(90000+seed*1000+i).permutation(METHODS)
                        for method in order:
                            if method in ("learned2","feedback"):
                                if coef is None:
                                    stats=dict(success=0,residual=float("nan"),init_residual_calls=0,
                                        total_residual_calls=0,jacobian_calls=0,objective_calls=0,
                                        reported_final_nfev=-1,seconds=0.,trigger="fit_coverage_failed",
                                        used_mrbi=0)
                                    executed=0
                                else:
                                    _,stats=learned_run(method,w,b,coef)
                                    executed=1
                            else:
                                _,stats=historical_run(method,w,b,8000+seed*1000+i,"hybr")
                                executed=1
                            row=dict(**common,sample=int(test_ids[i]),method=method,executed=executed,**stats)
                            if writer is None:
                                writer=csv.DictWriter(handle,fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                        handle.flush()
                    print(f"seed={seed} family={family} scale={scale} fit={info['fit_valid']}/{info['fit_samples']}",flush=True)
    print(a.out)


if __name__=="__main__":
    main()
