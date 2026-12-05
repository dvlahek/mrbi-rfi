"""MRBI and multistart with matched evaluation limits."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import argparse
import csv
import json
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.optimize import root
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from experiments.historical_cost import run as historical_run
from experiments.weight_initialization import weight_matrix
from original.code02 import mrbi as v1
from mrbi import v1_1

SEEDS=(0,1,2,3,4)
REGIMES=(("gaussian",1.6),("goe",1.0))
HISTORICAL=("v1_base","v1_hybrid","v1_1_base","v1_1_hybrid")
TOL=1e-8
D=24
LIMIT=32
FIT=128


class BudgetExhausted(Exception):
    pass


def audited_historical(method,w,b,seed):
    module=v1_1 if method.startswith("v1_1") else v1
    svd_calls=attempts=0
    original_svd=np.linalg.svd
    original_solve=module.solve_root
    def svd(*args,**kwargs):
        nonlocal svd_calls
        svd_calls+=1
        return original_svd(*args,**kwargs)
    def solve(*args,**kwargs):
        nonlocal attempts
        attempts+=1
        return original_solve(*args,**kwargs)
    start=time.perf_counter()
    with patch.object(np.linalg,"svd",svd),patch.object(module,"solve_root",solve):
        z,s=historical_run(method,w,b,seed,"hybr")
    # Common additional independent verification; counted in total F.
    res=float(np.linalg.norm(z-np.tanh(w@z+b)))
    return dict(total_F=s["total_residual_calls"]+1,total_J=s["jacobian_calls"],
        svd_calls=svd_calls,solver_attempts=attempts,objective_calls=s["objective_calls"],
        success=int(np.isfinite(res) and res<=TOL),historical_success=s["success"],
        residual=res,seconds=time.perf_counter()-start,
        trigger=s["trigger"],used_mrbi=s["used_mrbi"])


def multistart(w,b,seed,cap_f,cap_j=None):
    """First zero, then uniform restarts; hard F cap incl. final check.
    Optional independent J cap; all attempts share one resource envelope.
    Stop after first measured success, return best actually evaluated state.
    """
    if cap_f<2 or (cap_j is not None and cap_j<0):
        raise ValueError("Invalid resource cap")
    rng=np.random.default_rng(seed)
    n_f=n_j=attempts=0
    best=np.zeros(len(b))
    best_res=np.inf
    eye=np.eye(len(b))
    def fun(z):
        nonlocal n_f,best,best_res
        # Jedna evaluacija ostaje za završnu provjeru reziduala.
        if n_f>=cap_f-1:
            raise BudgetExhausted
        n_f+=1
        r=z-np.tanh(w@z+b)
        val=np.linalg.norm(r)
        if np.isfinite(val) and val<best_res:
            best_res=float(val)
            best=z.copy()
        if best_res<=TOL:
            raise BudgetExhausted
        return r
    def jac(z):
        nonlocal n_j
        if cap_j is not None and n_j>=cap_j:
            raise BudgetExhausted
        n_j+=1
        return eye-(1-np.tanh(w@z+b)**2)[:,None]*w
    start=time.perf_counter()
    while n_f<cap_f-1 and best_res>TOL:
        if cap_j is not None and n_j>=cap_j:
            break
        z0=np.zeros(len(b)) if attempts==0 else rng.uniform(-1,1,len(b))
        attempts+=1
        before=n_f
        try:
            root(fun,z0,jac=jac,method="hybr",tol=1e-10,
                 options={"maxfev":max(1,cap_f-1-n_f)})
        except BudgetExhausted:
            break
        if n_f==before:
            raise RuntimeError("Solver did not evaluate residual")
    res=float(np.linalg.norm(best-np.tanh(w@best+b)))
    n_f+=1
    assert n_f<=cap_f and (cap_j is None or n_j<=cap_j)
    return dict(total_F=n_f,total_J=n_j,svd_calls=0,solver_attempts=attempts,
        objective_calls=0,success=int(np.isfinite(res) and res<=TOL),
        historical_success=None,residual=res,seconds=time.perf_counter()-start,
        trigger="not_applicable",used_mrbi=0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("outputs/historical_multistart_matched"))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()):
        raise FileExistsError("Use empty output directory")
    ds=load_breast_cancer()
    fit_ids,test_ids=train_test_split(np.arange(len(ds.data)),test_size=.2,
        random_state=41591,stratify=ds.target)
    fit_ids=fit_ids[:FIT]
    test_ids=test_ids[:LIMIT]
    sc=StandardScaler().fit(ds.data[fit_ids])
    test=sc.transform(ds.data[test_ids])
    meta=dict(completed=False,fit_ids=fit_ids.tolist(),eval_ids=test_ids.tolist(),
        seeds=SEEDS,regimes=REGIMES,dim=D,methods=HISTORICAL,
        reference_config="experiments.historical_cost.config (compact historical audit, not original full grid)",
        paired_budget="each historical run supplies its own observed total F; second baseline also capped by its total J",
        solver="scipy hybr analytic Jacobian",tol=TOL,
        primary="v1_1_hybrid versus its F-capped multistart; both regimes reported separately",
        evaluation="same weight-grid inputs; development diagnostic, not new independent test",
        timing="single-pass, descriptive, not wall-clock matched")
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    with (a.out/"eval.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=None
        for seed in SEEDS:
            rng=np.random.default_rng(seed)
            g=rng.standard_normal((D,D))
            u=rng.standard_normal((D,test.shape[1]))*.25/np.sqrt(test.shape[1])
            bias=rng.normal(0,.05,D)
            for family,scale in REGIMES:
                w=weight_matrix(g,family,scale)
                for i,b in enumerate(test@u.T+bias):
                    common=dict(seed=seed,family=family,scale=scale,sample=int(test_ids[i]))
                    for method in HISTORICAL:
                        hist=audited_historical(method,w,b,8000+seed*1000+i)
                        if hist["total_F"]<2:
                            raise RuntimeError("Unexpected historical F count")
                        cf,cj=hist["total_F"],hist["total_J"]
                        variants=[("historical",hist),("multistart_F",multistart(w,b,90000+seed*1000+i,cf)),
                            ("multistart_FJ",multistart(w,b,90000+seed*1000+i,cf,cj))]
                        for arm,stats in variants:
                            row=dict(**common,paired_method=method,arm=arm,cap_F=cf,
                                     cap_J=cj if arm=="multistart_FJ" else None,**stats)
                            if writer is None:
                                writer=csv.DictWriter(handle,fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                    handle.flush()
                print(f"seed={seed} family={family} scale={scale}",flush=True)
    meta["completed"]=True
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
