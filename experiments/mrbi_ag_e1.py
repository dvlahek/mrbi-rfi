"""E1: analytic vs finite-difference MRBI on the fixed Extreme development cohort."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import csv
import hashlib
import json
import subprocess
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from mrbi import v1_1 as mrbi
from mrbi.analytic_optimizer import AnalyticMRBIOptimizer
from experiments.mrbi_ag_check import check_gradients
FDOptimizer=mrbi.MRBIOptimizer
from experiments.historical_cost import config
from experiments.historical_multistart_matched import multistart

DATASETS=("breast_cancer","mnist","fashion_mnist","usps","wine_red")
SEEDS=tuple(range(5))
DIM=24
RADIUS=2.8
TOL=1e-8
METHODS=("zero","mrbi_fd","mrbi_ag","hybrid_fd","hybrid","hybrid_residual","multistart_F","multistart_FJ")
ROOT=mrbi.RootSolveConfig(method="hybr",tol=1e-10,success_residual_tol=TOL)
HYBRID=mrbi.HybridConfig(tau_r=1e-6,tau_sigma=.08,residual_trigger_scale=.05)

def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def select(ids,y,n,seed):
    if len(ids)<=n:return ids
    chosen,_=train_test_split(ids,train_size=n,stratify=y[ids],random_state=seed)
    return chosen

def load_data(name,root):
    if name in ("breast_cancer","wine_red"):
        if name=="breast_cancer":
            ds=load_breast_cancer()
            x,y=ds.data,ds.target
        else:
            p=root/"winequality-red.csv"
            if not p.exists():
                tmp=p.with_suffix(".tmp")
                urllib.request.urlretrieve("https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv",tmp)
                tmp.replace(p)
            a=np.loadtxt(p,delimiter=";",skiprows=1)
            if a.shape!=(1599,12) or not np.isfinite(a).all():
                raise RuntimeError("Unexpected Wine Quality Red data")
            x,y=a[:,:-1],(a[:,-1]>=6).astype(int)
        fit,test=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=41591)
        xt,yt=x,y
        k=None
    else:
        from torchvision.datasets import MNIST,FashionMNIST,USPS
        cls,pair,k={"mnist":(MNIST,(3,8),64),"fashion_mnist":(FashionMNIST,(0,6),64),
                    "usps":(USPS,(3,8),32)}[name]
        a=cls(str(root),train=True,download=True)
        b=cls(str(root),train=False,download=True)
        x=np.asarray(a.data).reshape(len(a),-1)
        y=np.asarray(a.targets)
        xt=np.asarray(b.data).reshape(len(b),-1)
        yt=np.asarray(b.targets)
        fit=np.flatnonzero(np.isin(y,pair))
        test=np.flatnonzero(np.isin(yt,pair))
    fit=select(fit,y,1000,41592)
    test=select(test,yt,32,41593)
    sc=StandardScaler().fit(x[fit])
    train=sc.transform(x[fit])
    z=sc.transform(xt[test])
    if k is not None:
        pca=PCA(n_components=k,svd_solver="full").fit(train)
        train=pca.transform(train)
        z=pca.transform(z)
        z=StandardScaler().fit(train).transform(z)
    z=np.ascontiguousarray(z,dtype=np.float64)
    return z,test,yt[test],dict(fit_ids=fit.tolist(),eval_ids=test.tolist(),
        eval_labels=yt[test].tolist(),fit_raw_sha256=sha(x[fit]),eval_raw_sha256=sha(xt[test]),
        eval_features_sha256=sha(z),features=z.shape[1],pca=k)

def solve(method,w,b,seed):
    nf=nj=svds=attempts=0
    eye=np.eye(len(b))
    def F(z,x):
        nonlocal nf
        nf+=1
        return z-np.tanh(w@z+x)
    def J(z,x):
        nonlocal nj
        nj+=1
        return eye-(1-np.tanh(w@z+x)**2)[:,None]*w
    original_svd=np.linalg.svd
    original_solve=mrbi.solve_root
    def svd(*a,**kw):
        nonlocal svds
        svds+=1
        return original_svd(*a,**kw)
    def counted(*a,**kw):
        nonlocal attempts
        attempts+=1
        return original_solve(*a,**kw)
    rng=np.random.default_rng(seed)
    objective=0
    trigger="not_applicable"
    used=0
    start=time.perf_counter()
    optimizer=AnalyticMRBIOptimizer if method in ("mrbi_ag","hybrid","hybrid_residual") else FDOptimizer
    with patch.object(np.linalg,"svd",svd),patch.object(mrbi,"solve_root",counted),patch.object(mrbi,"MRBIOptimizer",optimizer):
        if method.startswith("hybrid"):
            h=mrbi.hybrid_mrbi_solve(F,J,b,dim=len(b),mrbi_cfg=config(mrbi,method!="hybrid_residual"),
                                     root_cfg=ROOT,hybrid_cfg=HYBRID,rng=rng)
            res=h.final_result
            trigger=h.trigger_reason
            used=int(h.used_mrbi)
            if h.mrbi_candidate is not None:objective=h.mrbi_candidate.n_objective_calls
        elif method=="multistart8":
            best=None
            best_rr=np.inf
            for i in range(8):
                r=mrbi.solve_root(F,J,b,np.zeros(len(b)) if i==0 else rng.uniform(-1,1,len(b)),ROOT)
                rr=float(np.linalg.norm(F(r.z_star,b)))
                if best is None or (np.isfinite(rr) and rr<best_rr):
                    best,best_rr=r,rr if np.isfinite(rr) else np.inf
                if np.isfinite(rr) and rr<=TOL:break
            res=best
        else:
            z=np.zeros(len(b))
            if method in ("mrbi_fd","mrbi_ag"):
                candidate=mrbi.MRBIOptimizer(F,J,b,len(b),config(mrbi),rng).optimize()
                z=candidate.z_init
                objective=candidate.n_objective_calls
                used=1
            res=mrbi.solve_root(F,J,b,z,ROOT)
    rr=float(np.linalg.norm(F(res.z_star,b)))
    return dict(total_F=nf,total_J=nj,svd_calls=svds,solver_attempts=attempts,
                objective_calls=objective,success=int(np.isfinite(rr) and rr<=TOL),
                historical_success=int(res.success),solver_flag=int(res.solver_success_flag),
                residual=rr,seconds=time.perf_counter()-start,trigger=trigger,used_mrbi=used)

def run_group(task):
    name,seed,z,ids,labels=task
    rng=np.random.default_rng(seed)
    g=rng.standard_normal((DIM,DIM))
    w=g*(RADIUS/np.max(np.abs(np.linalg.eigvals(g))))
    u=rng.standard_normal((DIM,z.shape[1]))*.25/np.sqrt(z.shape[1])
    bias=rng.normal(0,.05,DIM)
    rows=[]
    for i,b in enumerate(z@u.T+bias):
        s=8000+DATASETS.index(name)*100000+seed*1000+i
        restart_seed=s+900000
        stats={method:solve(method,w,b,restart_seed if method=="multistart8" else s)
               for method in METHODS[:6]}
        cf,cj=stats["hybrid"]["total_F"],stats["hybrid"]["total_J"]
        for method,cap in (("multistart_F",None),("multistart_FJ",cj)):
            stats[method]=dict(multistart(w,b,restart_seed,cf,cap),solver_flag=None)
        for method in METHODS:
            rows.append(dict(dataset=name,seed=seed,sample=int(ids[i]),target=int(labels[i]),
                             method=method,spectral_radius=float(np.max(np.abs(np.linalg.eigvals(w)))),
                             cap_F=cf if method.startswith("multistart_F") else None,
                             cap_J=cj if method=="multistart_FJ" else None,**stats[method]))
    return rows

def summarize(rows,by_seed=False):
    groups={}
    for r in rows:
        groups.setdefault((r["dataset"],r["seed"],r["sample"]),{})[r["method"]]=r
    out=[]
    for name,seed in (sorted({(r["dataset"],r["seed"]) for r in rows}) if by_seed else [(name,None) for name in sorted({r["dataset"] for r in rows})+["ALL"]]):
        cases=[v for k,v in groups.items() if (name=="ALL" or k[0]==name) and (seed is None or k[1]==seed)]
        for method in METHODS:
            a=[v[method] for v in cases]
            b=[v["zero"] for v in cases]
            rescue=sum(x["success"] and not y["success"] for x,y in zip(a,b))
            hurt=sum(y["success"] and not x["success"] for x,y in zip(a,b))
            out.append(dict(dataset=name,seed=seed,method=method,n=len(a),success=np.mean([v["success"] for v in a]),
                reported_success=(np.mean([v["historical_success"] for v in a]) if all(v["historical_success"] is not None for v in a) else None),
                rescue=rescue,hurt=hurt,net_pp=100*(rescue-hurt)/len(a),
                hybrid_wins=sum(x["success"] and not v["hybrid"]["success"] for x,v in zip(a,cases)),
                hybrid_losses=sum(v["hybrid"]["success"] and not x["success"] for x,v in zip(a,cases)),
                mean_F=np.mean([v["total_F"] for v in a]),mean_J=np.mean([v["total_J"] for v in a]),
                mean_F_plus_J=np.mean([v["total_F"]+v["total_J"] for v in a]),
                mean_seconds=np.mean([v["seconds"] for v in a]),
                trigger_rate=np.mean([v["trigger"] not in ("none","not_applicable") for v in a])))
    return out

def write_csv(p,rows):
    with p.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("preflight","full"),default="preflight")
    p.add_argument("--data",type=Path,default=Path("../data/mrbi_extreme"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    gradient_checks=check_gradients()
    if a.workers<1:p.error("workers must be positive")
    a.data.mkdir(parents=True,exist_ok=True)
    a.out.mkdir(parents=True,exist_ok=False)
    names=DATASETS if a.mode=="full" else DATASETS[:1]
    seeds=SEEDS if a.mode=="full" else SEEDS[:1]
    meta=dict(completed=False,experiment="E1 analytic gradient",gradient_checks=gradient_checks,mode=a.mode,dim=DIM,radius=RADIUS,seeds=seeds,methods=METHODS,
              datasets={},workers=a.workers,root=asdict(ROOT),hybrid=asdict(HYBRID),
              mrbi=asdict(config(mrbi)),git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__)
    tasks=[]
    for name in names:
        z,ids,labels,info=load_data(name,a.data)
        if a.mode=="preflight":z,ids,labels=z[:4],ids[:4],labels[:4]
        info["run_ids"]=ids.tolist()
        meta["datasets"][name]=info
        for seed in seeds:tasks.append((name,seed,z,ids,labels))
    def save(): (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    save()
    all_rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool, (a.out/"eval.csv").open("w",newline="",encoding="utf-8") as f:
        writer=None
        for task,rows in zip(tasks,pool.map(run_group,tasks)):
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            all_rows.extend(rows)
            print(f"{task[0]} seed={task[1]} rows={len(all_rows)}",flush=True)
    expected=(800 if a.mode=="full" else 4)*len(METHODS)
    if len(all_rows)!=expected:raise RuntimeError("Incomplete evaluation")
    keys={(r["dataset"],r["seed"],r["sample"],r["method"]) for r in all_rows}
    if len(keys)!=expected:raise RuntimeError("Duplicate case/method rows")
    if any(abs(r["spectral_radius"]-RADIUS)>1e-10 for r in all_rows):raise RuntimeError("Radius mismatch")
    if any((r["cap_F"] is not None and r["total_F"]>r["cap_F"]) or (r["cap_J"] is not None and r["total_J"]>r["cap_J"]) for r in all_rows):raise RuntimeError("Resource cap exceeded")
    write_csv(a.out/"summary.csv",summarize(all_rows))
    write_csv(a.out/"summary_by_seed.csv",summarize(all_rows,by_seed=True))
    meta.update(completed=True,rows=len(all_rows),cases=len(all_rows)//len(METHODS))
    save()
    print("MRBI_AG_E1_COMPLETED",meta["cases"],flush=True)

if __name__=="__main__":
    main()
