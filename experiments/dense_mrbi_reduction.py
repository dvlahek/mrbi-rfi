"""Dense Gaussian 1.6: paired scale-law operator reduction and capped solve trial."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np
from scipy.optimize import root
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from experiments.weight_initialization import weight_matrix,ridge

SEED=40328
SEEDS=(0,1,2,3,4)
FIT=128
DEV=128
D=24
SCALES=(.25,.5,1.)
RMS=math.sqrt(sum(a*a for a in SCALES)/3)
T_VALUES=(.125,.25,.5,1.)
DIRECTIONS=6
BUDGETS=(40,80,160)
METHODS=("zero","learned2","beta","rfi","rms","multi")
TOL=1e-8
ROOT_DISTANCE=1e-4
RIDGE=.01


def write_rows(path,rows):
    if not rows:
        raise ValueError("No rows to write")
    with path.open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reference(w,b,rng):
    calls=jcalls=0
    def fun(z):
        nonlocal calls
        calls+=1
        return z-np.tanh(w@z+b)
    def jac(z):
        nonlocal jcalls
        jcalls+=1
        return np.eye(len(w))-(1-np.tanh(w@z+b)**2)[:,None]*w
    # Draw all starts before solving, as in the screening script.
    for attempt,z in enumerate((np.zeros(len(w)),rng.uniform(-1,1,len(w)),rng.uniform(-1,1,len(w))),1):
        sol=root(fun,z,jac=jac,method="hybr",tol=1e-10)
        if np.isfinite(sol.x).all() and np.linalg.norm(fun(sol.x))<=TOL:
            return sol.x.copy(),calls,jcalls,attempt
    return None,calls,jcalls,3


def moments(r,d):
    # Row-vector convention: residual @ C approximates target correction.
    return r.T@r,r.T@d


def add(a,b):
    return tuple(x+y for x,y in zip(a,b))


def mul(a,s):
    return tuple(x*s for x in a)


def operator(m):
    g,h=m
    lam=RIDGE*max(float(np.trace(g)/len(g)),1e-12)
    mat=g+lam*np.eye(len(g))
    return np.linalg.solve(mat,h),mat,lam


def pair_moments(residual,z,delta,u,a):
    p=a*u
    rp,rm=residual(z+p),residual(z-p)
    return mul(add(moments(rp,delta-p),moments(rm,delta+p)),.5)


def paired_banks(residual,z,r,delta,us,assign,t):
    """Mechanism: same directions at every scale. Performance: six pairs per arm."""
    base=moments(r,delta)
    accum={k:(np.zeros_like(base[0]),np.zeros_like(base[1]))
           for k in ("paired_multi","paired_rms","matched_multi")}
    for k,u in enumerate(us):
        for j,a in enumerate(SCALES):
            m=pair_moments(residual,z,delta,u,t*a)
            accum["paired_multi"]=add(accum["paired_multi"],mul(m,1/3))
            if assign[k]==j:
                accum["matched_multi"]=add(accum["matched_multi"],m)
        m=pair_moments(residual,z,delta,u,t*RMS)
        accum["paired_rms"]=add(accum["paired_rms"],m)
    # one nominal state and 2*DIRECTIONS augmented states; identical scaling
    return {k:add(base,mul(v,2)) for k,v in accum.items()}


def rel_norm(x,y):
    return float(np.linalg.norm(x-y,"fro")/max(np.linalg.norm(y,"fro"),1e-15))


def compare_moments(multi,rms):
    cm,hm,lm=operator(multi)
    cs,hs,ls=operator(rms)
    dh=hm-hs
    dg=multi[1]-rms[1]
    # H_m (C_m-C_s) = (G_m-G_s) - (H_m-H_s) C_s.
    emin=float(np.linalg.eigvalsh(hm).min())
    bound=(np.linalg.norm(dg,"fro")+np.linalg.norm(dh,2)*np.linalg.norm(cs,"fro"))/emin
    diff=float(np.linalg.norm(cm-cs,"fro"))
    if diff>bound+1e-10*max(1.,bound):
        raise AssertionError("Operator perturbation bound violated")
    return dict(gram_gap=rel_norm(multi[0],rms[0]),cross_gap=rel_norm(multi[1],rms[1]),
        h_gap=rel_norm(hm,hs),operator_gap=rel_norm(cm,cs),operator_abs_gap=diff,
        operator_bound=float(bound),lambda_multi=lm,lambda_rms=ls,min_eigenvalue=emin)


class StopSolve(Exception):
    pass


def capped_solve(w,b,z0,allowance):
    """Derivative-free MINPACK trajectory, hard cap, best evaluated finite state.

    One residual call is reserved externally to verify the returned state.
    No uncounted analytic Jacobian. Early convergence may leave budget unused.
    """
    if allowance<1:
        raise ValueError("Positive solve allowance required")
    calls=0
    best=z0.copy()
    best_norm=np.inf
    def fun(z):
        nonlocal calls,best,best_norm
        if calls>=allowance:
            raise StopSolve
        calls+=1
        r=z-np.tanh(w@z+b)
        val=np.linalg.norm(r)
        if np.isfinite(z).all() and np.isfinite(val) and val<best_norm:
            best=z.copy()
            best_norm=val
        if best_norm<=TOL:
            raise StopSolve
        return r
    try:
        root(fun,z0,method="hybr",tol=1e-10,options={"maxfev":allowance})
    except StopSolve:
        pass
    return best,calls


def fit(w,b,rng,seed):
    start=time.perf_counter()
    refs=[]
    valid=[]
    fc=jc=0
    for i,bi in enumerate(b):
        target,n,j,_=reference(w,bi,rng)
        fc+=n
        jc+=j
        if target is not None:
            refs.append(target)
            valid.append(i)
    info=dict(seed=seed,fit_size=len(b),fit_valid=len(valid),reference_F=fc,reference_J=jc,
              feature_F=0,shared_probe_F=0,fit_seconds=0.,beta=None,executed=int(len(valid)>=.8*len(b)))
    if not info["executed"]:
        info["fit_seconds"]=time.perf_counter()-start
        return None,info,[]
    ref=np.stack(refs)
    b=b[valid]
    x1=np.tanh(b)
    x2=np.tanh(x1@w.T+b)
    c1=ridge(x1,ref,True)
    c2=ridge(np.column_stack((x1,x2)),ref,True)
    z=np.column_stack((x1,np.ones(len(x1))))@c1
    def residual(p):
        return np.tanh(p@w.T+b)-p
    r=residual(z)
    delta=ref-z
    c0,_,_=operator(moments(r,delta))
    beta=float(np.sum(r*delta)/np.sum(r*r))
    info.update(feature_F=3*len(b),beta=beta)
    probe_rng=np.random.default_rng(SEED+seed)
    # Actual conditional Gaussian, not a normalized fixed-norm direction.
    us=probe_rng.standard_normal((DIRECTIONS,len(b),len(w)))*np.linalg.norm(delta,axis=1)[None,:,None]/math.sqrt(len(w))
    assign=probe_rng.permutation(np.tile(np.arange(3),DIRECTIONS//3))
    rows=[]
    for t in T_VALUES:
        bank=paired_banks(residual,z,r,delta,us,assign,t)
        info["shared_probe_F"]+=DIRECTIONS*4*2*len(b)
        for name in ("paired_multi","matched_multi"):
            rows.append(dict(seed=seed,t=t,comparison=name+"_vs_rms",**compare_moments(bank[name],bank["paired_rms"])))
        if t==1.:
            cr,_,_=operator(bank["paired_rms"])
            cm,_,_=operator(bank["matched_multi"])
    info["fit_seconds"]=time.perf_counter()-start
    return dict(c1=c1,c2=c2,rfi=c0,rms=cr,multi=cm,beta=beta),info,rows


def initializer(f,method,coef,d):
    if method=="zero":
        return np.zeros(d)
    x1=f(np.zeros(d))
    if method=="learned2":
        return np.append(np.concatenate((x1,f(x1))),1.)@coef["c2"]
    z=np.append(x1,1.)@coef["c1"]
    r=f(z)-z
    return z+(coef["beta"]*r if method=="beta" else r@coef[method])


def evaluate(w,b,method,coef,budget):
    init_calls=0
    def f(z):
        nonlocal init_calls
        init_calls+=1
        return np.tanh(w@z+b)
    start=time.perf_counter()
    z=initializer(f,method,coef,len(b))
    state,solver_calls=capped_solve(w,b,z,budget-init_calls-1)
    final=float(np.linalg.norm(state-np.tanh(w@state+b)))
    total=init_calls+solver_calls+1
    if not np.isfinite(final) or total>budget:
        raise RuntimeError("Invalid residual or budget")
    return state,dict(init_F=init_calls,solver_F=solver_calls,final_F=1,total_F=total,
        online_J=0,residual=final,success=int(final<=TOL),seconds=time.perf_counter()-start)


def sorted_ids(values):
    """Return sorted native Python integers for JSON cohort metadata."""
    return sorted(map(int, values))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("outputs/dense_mrbi_reduction_dev"))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()):
        raise FileExistsError("Use empty output directory")
    ds=load_breast_cancer()
    fit_ids,remaining=train_test_split(np.arange(len(ds.data)),train_size=FIT,
        random_state=41591,stratify=ds.target)
    # Keep development inputs distinct from the earlier weight-initialization
    # fit and evaluation subsets. Reserve unused inputs for later confirmation.
    old_fit,old_test=train_test_split(np.arange(len(ds.data)),test_size=.2,
        random_state=41591,stratify=ds.target)
    excluded=set(old_fit[:128])|set(old_test[:32])
    pool=np.array([i for i in remaining if i not in excluded])
    if len(pool)<DEV:
        raise RuntimeError("Insufficient disjoint development inputs")
    dev_ids=np.random.default_rng(SEED).permutation(pool)[:DEV]
    scaler=StandardScaler().fit(ds.data[fit_ids])
    x=scaler.transform(ds.data[fit_ids])
    xd=scaler.transform(ds.data[dev_ids])
    meta=dict(completed=False,regime="breast_gaussian16",dim=D,seeds=SEEDS,seed=SEED,
        fit_ids=fit_ids.tolist(),eval_ids=dev_ids.tolist(),excluded_previous_ids=sorted_ids(excluded),
        reserve_ids=sorted_ids(set(remaining)-set(dev_ids)-excluded),scales=SCALES,rms=RMS,t_values=T_VALUES,
        directions=DIRECTIONS,methods=METHODS,budgets=BUDGETS,primary_budget=80,
        primary_contrast="multi versus rms",success_tol=TOL,root_distance_tol=ROOT_DISTANCE,
        primary_gate="mean seed success gain >= .02 and mean paired log10 residual reduction >= .05; no confirmation unless both pass",
        ridge_factor=RIDGE,coverage_gate=.8,solver="derivative-free scipy hybr with actual call cap; best evaluated state; final check reserved",
        numpy_version=np.__version__,fit_note="same calibration inputs and map seeds as screen; new disjoint development inputs")
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    fits=[]
    diagnostics=[]
    rows=[]
    weights={}
    root_rows=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        w=weight_matrix(rng.standard_normal((D,D)),"gaussian",1.6)
        u=rng.standard_normal((D,x.shape[1]))*.25/np.sqrt(x.shape[1])
        bias=rng.normal(0,.05,D)
        b=x@u.T+bias
        bd=xd@u.T+bias
        coef,info,diag=fit(w,b,rng,seed)
        fits.append(info)
        write_rows(a.out/"fit.csv",fits)
        diagnostics.extend(diag)
        if diagnostics:
            write_rows(a.out/"moments.csv",diagnostics)
        if coef is None:
            print(f"seed={seed} failed fit coverage",flush=True)
            continue
        for key,val in coef.items():
            weights[f"s{seed}_{key}"]=np.asarray(val)
        for i,bi in enumerate(bd):
            target,n,j,attempt=reference(w,bi,np.random.default_rng(SEED+100000+seed*1000+i))
            root_rows.append(dict(seed=seed,sample=int(dev_ids[i]),reference_valid=int(target is not None),
                reference_F=n,reference_J=j,reference_attempts=attempt))
            for budget in BUDGETS:
                states={}
                stats={}
                order=np.random.default_rng(SEED+seed*100000+i*100+budget).permutation(METHODS)
                for method in order:
                    states[method],stats[method]=evaluate(w,bi,method,coef,budget)
                # Diagnostic cluster of successful numerical roots, deterministic order.
                reps=[] if target is None else [target]
                for method in METHODS:
                    state=states[method]
                    s=stats[method]
                    distance=None if target is None else float(np.linalg.norm(state-target))
                    cluster=-1
                    if s["success"]:
                        for k,rep in enumerate(reps):
                            if np.linalg.norm(state-rep)<=ROOT_DISTANCE:
                                cluster=k
                                break
                        if cluster==-1:
                            cluster=len(reps)
                            reps.append(state)
                    rows.append(dict(seed=seed,sample=int(dev_ids[i]),budget=budget,method=method,
                        reference_valid=int(target is not None),reference_distance=distance,
                        same_reference=int(distance<=ROOT_DISTANCE) if distance is not None and s["success"] else None,
                        root_cluster=cluster,**s))
        write_rows(a.out/"eval.csv",rows)
        write_rows(a.out/"references.csv",root_rows)
        np.savez_compressed(a.out/"operators.npz",**weights)
        print(f"seed={seed} fit={info['fit_valid']}/{FIT} evaluated={len(dev_ids)}",flush=True)
    meta["completed"]=True
    meta["eligible_seeds"]=[r["seed"] for r in fits if r["executed"]]
    if weights:
        meta["operators_sha256"]=hashlib.sha256((a.out/"operators.npz").read_bytes()).hexdigest()
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
