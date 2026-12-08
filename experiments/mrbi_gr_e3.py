"""E3 guided restart on new disjoint holdout; no parameter tuning."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import argparse,csv,hashlib,json,subprocess,urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import scipy,sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from experiments.mrbi_ag_check import check_gradients
from experiments.mrbi_gr_core import evaluate,CAPS,METHODS,PRIMARY,STEP,GATE,TOL

DATASETS=("breast_cancer","mnist","fashion_mnist","usps","wine_red")
SEEDS=(10,11,12,13,14)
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
    e2=select(test[~np.isin(test,dev)],yt,32,41594)
    test=select(test[~np.isin(test,np.concatenate((dev,e2)))],yt,32,41595)
    sc=StandardScaler().fit(x[fit])
    train=sc.transform(x[fit])
    z=sc.transform(xt[test])
    if k is not None:
        pca=PCA(n_components=k,svd_solver="full").fit(train)
        train=pca.transform(train)
        z=pca.transform(z)
        z=StandardScaler().fit(train).transform(z)
    z=np.ascontiguousarray(z,dtype=np.float64)
    return z,test,yt[test],dict(fit_ids=fit.tolist(),development_ids=dev.tolist(),e2_ids=e2.tolist(),eval_ids=test.tolist(),
        eval_labels=yt[test].tolist(),fit_raw_sha256=sha(x[fit]),eval_raw_sha256=sha(xt[test]),
        eval_features_sha256=sha(z),features=z.shape[1],pca=k)



def run_group(task):
    name,seed,z,ids,labels=task
    rng=np.random.default_rng(seed)
    g=rng.standard_normal((DIM,DIM))
    w=g*(RADIUS/np.max(np.abs(np.linalg.eigvals(g))))
    u=rng.standard_normal((DIM,z.shape[1]))*.25/np.sqrt(z.shape[1])
    bias=rng.normal(0,.05,DIM)
    rows,traces=[],[]
    for i,b in enumerate(z@u.T+bias):
        s=8000+DATASETS.index(name)*100000+seed*1000+i
        for cap in CAPS:
            case=dict(dataset=name,seed=seed,sample=int(ids[i]),target=int(labels[i]),
                      spectral_radius=float(np.max(np.abs(np.linalg.eigvals(w)))),budget=cap)
            shift=(i+seed)%len(METHODS)
            for method in METHODS[shift:]+METHODS[:shift]:
                stats,trace=evaluate(w,b,s,method,cap)
                rows.append(dict(**case,**stats))
                traces.extend(dict(**case,method=method,**t) for t in trace)
    return rows,traces

def pair_key(r):
    return (r["dataset"],r["seed"],r["sample"],r["budget"])

def summarize(rows,by_seed=False):
    pairs={}
    for r in rows:
        k=pair_key(r)
        if r["method"] in pairs.setdefault(k,{}):raise RuntimeError("Duplicate method")
        pairs[k][r["method"]]=r
    out=[]
    labels=sorted({(r["dataset"],r["seed"] if by_seed else None) for r in rows})
    if not by_seed:labels.append(("ALL",None))
    for cap in CAPS:
        for name,seed in labels:
            cases=[v for k,v in pairs.items() if k[3]==cap and
                   (name=="ALL" or k[0]==name) and (seed is None or k[1]==seed)]
            if not cases:continue
            for cohort in ("all","zero_failed"):
                c=[v for v in cases if cohort=="all" or not v["multistart"]["first_success"]]
                if not c:continue
                for m in METHODS:
                    a=[v[m] for v in c]
                    row=dict(dataset=name,seed=seed,budget=cap,cohort=cohort,method=m,n=len(a),
                        success=np.mean([v["success"] for v in a]),
                        mean_residual=np.mean([v["residual"] for v in a]),
                        median_residual=np.median([v["residual"] for v in a]),
                        mean_F=np.mean([v["total_F"] for v in a]),
                        mean_J=np.mean([v["total_J"] for v in a]),
                        mean_seconds=np.mean([v["seconds"] for v in a]),
                        restricted_mean_F=np.mean([v["restricted_F"] for v in a]),
                        mean_restarts=np.mean([v["restarts"] for v in a]),
                        mean_corrected_restarts=np.mean([v["corrected_restarts"] for v in a]),
                        mean_init_F=np.mean([v["init_F"] for v in a]),
                        mean_init_J=np.mean([v["init_J"] for v in a]),
                        first_restart_successes=sum(v["first_restart_success"]==1 for v in a),
                        first_restart_attempts=sum(v["first_restart_success"] is not None for v in a))
                    for other in ("multistart","residual_gr","single_gr"):
                        b=[v[other] for v in c]
                        win=sum(x["success"]>y["success"] for x,y in zip(a,b))
                        loss=sum(x["success"]<y["success"] for x,y in zip(a,b))
                        common=[(x,y) for x,y in zip(a,b) if x["success"] and y["success"]]
                        row.update({f"wins_vs_{other}":win,f"losses_vs_{other}":loss,
                          f"net_pp_vs_{other}":100*(win-loss)/len(a),
                          f"common_success_vs_{other}":len(common),
                          f"common_mean_F_delta_vs_{other}":np.mean([x["total_F"]-y["total_F"] for x,y in common]) if common else None,
                          f"common_mean_J_delta_vs_{other}":np.mean([x["total_J"]-y["total_J"] for x,y in common]) if common else None,
                          f"common_mean_seconds_delta_vs_{other}":np.mean([x["seconds"]-y["seconds"] for x,y in common]) if common else None})
                    out.append(row)
    return out

def validate(rows,traces,expected_cases):
    if len(rows)!=expected_cases*len(CAPS)*len(METHODS):raise RuntimeError("Incomplete evaluation")
    groups={}
    for r in rows:
        d=groups.setdefault(pair_key(r),{})
        if r["method"] in d:raise RuntimeError("Duplicate row")
        d[r["method"]]=r
        if not (1<=r["total_F"]<=r["cap_F"] and 0<=r["total_J"]<=r["cap_J"]):
            raise RuntimeError("Budget violation")
        if abs(r["spectral_radius"]-RADIUS)>1e-10:raise RuntimeError("Radius mismatch")
        if r["success"]!=int(np.isfinite(r["residual"]) and r["residual"]<=TOL):raise RuntimeError("Success mismatch")
    trace_groups={}
    for t in traces:
        trace_groups.setdefault((*pair_key(t),t["method"]),[]).append(t)
    for k,d in groups.items():
        if set(d)!=set(METHODS):raise RuntimeError("Missing arm")
        b=d["multistart"]
        for m,r in d.items():
            if (r["first_F"],r["first_J"],r["first_success"],r["first_residual"])!=(b["first_F"],b["first_J"],b["first_success"],b["first_residual"]):
                raise RuntimeError("Common zero mismatch")
            if r["success"]<b["first_success"]:raise RuntimeError("Lost zero success")
            ts=trace_groups.pop((*k,m),[])
            if len(ts)!=r["restarts"] or [t["restart"] for t in ts]!=list(range(1,len(ts)+1)):
                raise RuntimeError("Missing restart traces")
            f,j=r["first_F"],r["first_J"]
            for t in ts:
                f+=t["correction_F"]+t["solver_F"]
                j+=t["correction_J"]+t["solver_J"]
                if f!=t["total_F"] or j!=t["total_J"]:raise RuntimeError("Trace ledger mismatch")
                if t["solver_F"]>64 or t["solver_J"]>16:raise RuntimeError("Attempt cap violated")
                if t["corrected"]:
                    cf,cj=(3,2) if m=="residual_gr" else (7,6+int(m=="selective_gr"))
                    if (t["correction_F"],t["correction_J"],t["steps"])!=(cf,cj,2):raise RuntimeError("Correction cost mismatch")
            if (f+1,j)!=(r["total_F"],r["total_J"]):raise RuntimeError("Final check ledger mismatch")
    if trace_groups:raise RuntimeError("Orphan traces")
    return dict(cases=expected_cases,rows=len(rows),restart_rows=len(traces),
                unique_case_budget_pairs=len(groups),caps_valid=True,common_zero_valid=True,ledger_valid=True)

def append_csv(f,writer,rows):
    if not rows:return writer
    if writer is None:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
    writer.writerows(rows)
    f.flush()
    return writer

def write_csv(p,rows):
    with p.open("w",newline="",encoding="utf-8") as f:append_csv(f,None,rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("preflight","full"),default="preflight")
    p.add_argument("--data",type=Path,default=Path("../data/mrbi_extreme"))
    p.add_argument("--e2-config",type=Path,default=Path("../outputs/mrbi_ag_e2_full/config.json"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    if a.workers<1:p.error("workers must be positive")
    gradient=check_gradients()
    raw=a.e2_config.read_bytes()
    old=json.loads(raw)
    if not old.get("completed") or old.get("experiment")!="E2 capped holdout" or old.get("cases")!=800:
        raise RuntimeError("Supply completed E2 config.json")
    a.data.mkdir(parents=True,exist_ok=True)
    a.out.mkdir(parents=True,exist_ok=False)
    names=DATASETS if a.mode=="full" else DATASETS[:1]
    seeds=SEEDS if a.mode=="full" else SEEDS[:1]
    meta=dict(completed=False,experiment="E3 guided restart",mode=a.mode,gradient_checks=gradient,
              e2_config_sha256=hashlib.sha256(raw).hexdigest(),seeds=seeds,dim=DIM,radius=RADIUS,
              budgets=CAPS,primary_budget=PRIMARY,methods=METHODS,step=STEP,gate=GATE,
              per_attempt_F=64,per_attempt_J=16,probes=2,steps=2,datasets={},workers=a.workers,
              git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              tracked_git_status=subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True),
              numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__)
    tasks=[]
    for name in names:
        z,ids,labels,info=load_data(name,a.data)
        prev=old["datasets"][name]
        if (info["fit_ids"]!=prev["fit_ids"] or info["fit_raw_sha256"]!=prev["fit_raw_sha256"] or
            info["development_ids"]!=prev["development_ids"] or info["e2_ids"]!=prev["eval_ids"]):
            raise RuntimeError(f"Previous cohort mismatch: {name}")
        if len(set(ids))!=32 or set(ids)&(set(info["development_ids"])|set(info["e2_ids"])):
            raise RuntimeError("Holdout overlap or size mismatch")
        if a.mode=="preflight":z,ids,labels=z[:4],ids[:4],labels[:4]
        info["run_ids"]=ids.tolist()
        meta["datasets"][name]=info
        for seed in seeds:tasks.append((name,seed,z,ids,labels))
    def save(): (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    save()
    all_rows,all_traces=[],[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool, (a.out/"eval.csv").open("w",newline="",encoding="utf-8") as f, (a.out/"restarts.csv").open("w",newline="",encoding="utf-8") as g:
        fw=gw=None
        for task,(rows,traces) in zip(tasks,pool.map(run_group,tasks)):
            fw=append_csv(f,fw,rows)
            gw=append_csv(g,gw,traces)
            all_rows.extend(rows)
            all_traces.extend(traces)
            print(f"{task[0]} seed={task[1]} rows={len(all_rows)}",flush=True)
    meta.update(validate(all_rows,all_traces,800 if a.mode=="full" else 4))
    write_csv(a.out/"summary.csv",summarize(all_rows))
    write_csv(a.out/"summary_by_seed.csv",summarize(all_rows,by_seed=True))
    meta["completed"]=True
    save()
    print("MRBI_GR_E3_COMPLETED",meta["cases"],flush=True)

if __name__=="__main__":
    main()
