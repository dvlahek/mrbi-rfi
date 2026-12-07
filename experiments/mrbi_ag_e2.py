"""Locked E2 holdout, all arms and all budget levels."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import csv
import hashlib
import json
import subprocess
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import scipy
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from experiments.mrbi_ag_check import check_gradients
from experiments.mrbi_ag_e2_core import evaluate,CAPS,METHODS,VARIANTS,TOL

DATASETS=("breast_cancer","mnist","fashion_mnist","usps","wine_red")
SEEDS=(5,6,7,8,9)
DIM=24
RADIUS=2.8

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
    dev=select(test,yt,32,41593)
    test=select(test[~np.isin(test,dev)],yt,32,41594)
    sc=StandardScaler().fit(x[fit])
    train=sc.transform(x[fit])
    z=sc.transform(xt[test])
    if k is not None:
        pca=PCA(n_components=k,svd_solver="full").fit(train)
        train=pca.transform(train)
        z=pca.transform(z)
        z=StandardScaler().fit(train).transform(z)
    z=np.ascontiguousarray(z,dtype=np.float64)
    return z,test,yt[test],dict(fit_ids=fit.tolist(),development_ids=dev.tolist(),eval_ids=test.tolist(),
        eval_labels=yt[test].tolist(),fit_raw_sha256=sha(x[fit]),eval_raw_sha256=sha(xt[test]),
        eval_features_sha256=sha(z),features=z.shape[1],pca=k)


def run_group(task):
    name,seed,z,ids,labels=task
    rng=np.random.default_rng(seed)
    g=rng.standard_normal((DIM,DIM))
    w=g*(RADIUS/np.max(np.abs(np.linalg.eigvals(g))))
    u=rng.standard_normal((DIM,z.shape[1]))*.25/np.sqrt(z.shape[1])
    bias=rng.normal(0,.05,DIM)
    rows,geom,traces=[],[],[]
    for i,b in enumerate(z@u.T+bias):
        s=8000+DATASETS.index(name)*100000+seed*1000+i
        for cap in CAPS:
            case=dict(dataset=name,seed=seed,sample=int(ids[i]),target=int(labels[i]),
                      spectral_radius=float(np.max(np.abs(np.linalg.eigvals(w)))),budget=cap)
            # Rotate execution order independently of outcomes.
            shift=(i+seed)%len(METHODS)
            for method in METHODS[shift:]+METHODS[:shift]:
                stats,geometry,trace=evaluate(w,b,s,method,cap)
                rows.append(dict(**case,**stats))
                for kind,g in geometry.items():
                    geom.append(dict(**case,method=method,kind=kind,**g))
                for stage in trace:
                    traces.append(dict(**case,method=method,**stage))
    return rows,geom,traces

def summarize(rows,by_seed=False):
    pairs={}
    for r in rows:
        key=(r["dataset"],r["seed"],r["sample"],r["budget"])
        if r["method"] in pairs.setdefault(key,{}):raise RuntimeError("Duplicate method row")
        pairs[key][r["method"]]=r
    out=[]
    labels=sorted({(r["dataset"],r["seed"] if by_seed else None) for r in rows})
    if not by_seed:labels.append(("ALL",None))
    for cap in CAPS:
        for name,seed in labels:
            cases=[v for k,v in pairs.items() if k[3]==cap and
                   (name=="ALL" or k[0]==name) and (seed is None or k[1]==seed)]
            if not cases:continue
            for method in METHODS:
                a=[v[method] for v in cases]
                row=dict(dataset=name,seed=seed,budget=cap,method=method,n=len(a),
                         success=np.mean([v["success"] for v in a]),
                         mean_residual=np.mean([v["residual"] for v in a]),
                         median_residual=np.median([v["residual"] for v in a]),
                         mean_F=np.mean([v["total_F"] for v in a]),
                         mean_J=np.mean([v["total_J"] for v in a]),
                         mean_seconds=np.mean([v["seconds"] for v in a]),
                         mean_init_F=np.mean([v["init_F"] for v in a]),
                         mean_init_J=np.mean([v["init_J"] for v in a]),
                         mean_accepted_iterations=np.mean([v["accepted_iterations"] for v in a]),
                         triggered=sum(not v["first_success"] for v in a),
                         interrupted_cases=sum(v["interrupted_stages"]>0 for v in a))
                for other in ("zero_stage","zero_full","multistart","residual","single"):
                    win=sum(v[method]["success"]>v[other]["success"] for v in cases)
                    loss=sum(v[method]["success"]<v[other]["success"] for v in cases)
                    row.update({f"wins_vs_{other}":win,f"losses_vs_{other}":loss,
                                f"net_pp_vs_{other}":100*(win-loss)/len(cases)})
                out.append(row)
    return out

def summarize_geometry(rows):
    pairs={}
    for r in rows:
        key=(r["dataset"],r["seed"],r["sample"],r["budget"],r["method"])
        pairs.setdefault(key,{})[r["kind"]]=r
    out=[]
    for cap in CAPS:
        for dataset in list(DATASETS)+["ALL"]:
            for method in VARIANTS:
                cases=[v for k,v in pairs.items() if k[3]==cap and k[4]==method and
                       (dataset=="ALL" or k[0]==dataset)]
                if not cases:continue
                for other in ("random_first","zero_endpoint"):
                    for metric in ("initial_residual","sigma_min","newton_norm","short_residual","short_success"):
                        vals=[(v["candidate"][metric],v[other][metric]) for v in cases]
                        vals=[(a,b) for a,b in vals if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)]
                        a=np.array([v[0] for v in vals])
                        b=np.array([v[1] for v in vals])
                        higher=metric in ("sigma_min","short_success")
                        out.append(dict(dataset=dataset,budget=cap,method=method,comparison=other,
                            metric=metric,n=len(vals),missing=len(cases)-len(vals),
                            candidate_mean=float(a.mean()) if len(a) else None,
                            comparator_mean=float(b.mean()) if len(b) else None,
                            candidate_median=float(np.median(a)) if len(a) else None,
                            comparator_median=float(np.median(b)) if len(b) else None,
                            candidate_better=int(np.sum(a>b if higher else a<b)),
                            comparator_better=int(np.sum(a<b if higher else a>b)),
                            ties=int(np.sum(a==b))))
    return out

def append_csv(f,writer,rows):
    if not rows:return writer
    if writer is None:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
    writer.writerows(rows)
    f.flush()
    return writer

def write_csv(p,rows):
    with p.open("w",newline="",encoding="utf-8") as f:
        append_csv(f,None,rows)

def validate(rows,geometry,traces,expected_cases):
    if len(rows)!=expected_cases*len(CAPS)*len(METHODS):raise RuntimeError("Incomplete evaluation")
    keys={}
    for r in rows:
        key=(r["dataset"],r["seed"],r["sample"],r["budget"])
        group=keys.setdefault(key,{})
        if r["method"] in group:raise RuntimeError("Duplicate row")
        group[r["method"]]=r
        if not (1<=r["total_F"]<=r["cap_F"] and 0<=r["total_J"]<=r["cap_J"]):
            raise RuntimeError("Budget violation")
        if abs(r["spectral_radius"]-RADIUS)>1e-10:raise RuntimeError("Radius mismatch")
        if r["success"]!=int(np.isfinite(r["residual"]) and r["residual"]<=TOL):
            raise RuntimeError("Invalid success")
    expected_geom=set()
    expected_traces=0
    for key,v in keys.items():
        if set(v)!=set(METHODS):raise RuntimeError("Missing method")
        base=v["zero_stage"]
        for method,r in v.items():
            if method=="zero_full":continue
            if (r["first_F"],r["first_J"],r["first_success"])!=(base["first_F"],base["first_J"],base["first_success"]) or not np.isclose(r["first_residual"],base["first_residual"],rtol=1e-12,atol=1e-12):
                raise RuntimeError("Common zero-stage mismatch")
            if r["success"]<base["success"]:raise RuntimeError("Lost successful zero-stage result")
            if method in VARIANTS and not base["first_success"]:
                expected_geom.update((*key,method,k) for k in ("candidate","random_first","zero_endpoint"))
                expected_traces+=2*(len(VARIANTS[method][0])+1)
    actual_geom={(g["dataset"],g["seed"],g["sample"],g["budget"],g["method"],g["kind"]) for g in geometry}
    if actual_geom!=expected_geom or len(actual_geom)!=len(geometry):raise RuntimeError("Incomplete geometry")
    if len(traces)!=expected_traces:raise RuntimeError("Incomplete stage traces")
    if any(g["diagnostic_F"]>9 or g["diagnostic_J"]>5 for g in geometry):raise RuntimeError("Diagnostic cap violated")
    return dict(cases=expected_cases,rows=len(rows),geometry_rows=len(geometry),stage_rows=len(traces),
                unique_case_budget_pairs=len(keys),caps_valid=True,common_zero_valid=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("preflight","full"),default="preflight")
    p.add_argument("--data",type=Path,default=Path("../data/mrbi_extreme"))
    p.add_argument("--development-config",type=Path,default=Path("../outputs/mrbi_ag_e1_full/config.json"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    if a.workers<1:p.error("workers must be positive")
    gradient=check_gradients()
    raw=a.development_config.read_bytes()
    dev=json.loads(raw)
    if not dev.get("completed") or dev.get("experiment")!="E1 analytic gradient" or dev.get("cases")!=800:
        raise RuntimeError("Supply the completed E1 config.json")
    a.data.mkdir(parents=True,exist_ok=True)
    a.out.mkdir(parents=True,exist_ok=False)
    names=DATASETS if a.mode=="full" else DATASETS[:1]
    seeds=SEEDS if a.mode=="full" else SEEDS[:1]
    meta=dict(completed=False,experiment="E2 capped holdout",mode=a.mode,
              gradient_checks=gradient,development_config_sha256=hashlib.sha256(raw).hexdigest(),
              seeds=seeds,dim=DIM,radius=RADIUS,budgets=CAPS,methods=METHODS,variants=VARIANTS,
              datasets={},workers=a.workers,git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              tracked_git_status=subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True),
              numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
              per_attempt_F=64,per_attempt_J=16,primary_budget=512,diagnostic_excluded_online=True)
    tasks=[]
    for name in names:
        z,ids,labels,info=load_data(name,a.data)
        old=dev["datasets"][name]
        if info["fit_ids"]!=old["fit_ids"] or info["fit_raw_sha256"]!=old["fit_raw_sha256"] or info["development_ids"]!=old["eval_ids"]:
            raise RuntimeError(f"E1 cohort mismatch {name}")
        if set(info["eval_ids"])&set(old["eval_ids"]) or len(set(info["eval_ids"]))!=32:
            raise RuntimeError("Holdout overlap or size mismatch")
        if a.mode=="preflight":z,ids,labels=z[:4],ids[:4],labels[:4]
        info["run_ids"]=ids.tolist()
        meta["datasets"][name]=info
        for seed in seeds:tasks.append((name,seed,z,ids,labels))
    def save(): (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    save()
    all_rows,all_geom,all_traces=[],[],[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool, (a.out/"eval.csv").open("w",newline="",encoding="utf-8") as f, (a.out/"geometry.csv").open("w",newline="",encoding="utf-8") as g, (a.out/"stages.csv").open("w",newline="",encoding="utf-8") as h:
        fw=gw=hw=None
        for task,(rows,geom,traces) in zip(tasks,pool.map(run_group,tasks)):
            fw=append_csv(f,fw,rows)
            gw=append_csv(g,gw,geom)
            hw=append_csv(h,hw,traces)
            all_rows.extend(rows)
            all_geom.extend(geom)
            all_traces.extend(traces)
            print(f"{task[0]} seed={task[1]} rows={len(all_rows)}",flush=True)
    meta.update(validate(all_rows,all_geom,all_traces,800 if a.mode=="full" else 4))
    write_csv(a.out/"summary.csv",summarize(all_rows))
    write_csv(a.out/"summary_by_seed.csv",summarize(all_rows,by_seed=True))
    write_csv(a.out/"geometry_summary.csv",summarize_geometry(all_geom))
    meta["completed"]=True
    save()
    print("MRBI_AG_E2_COMPLETED",meta["cases"],flush=True)

if __name__=="__main__":
    main()
