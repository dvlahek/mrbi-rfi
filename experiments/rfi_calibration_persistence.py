"""Actual MDEQ checkpoint drift, no new training. See locked protocol."""
import argparse, csv, json, math, random, subprocess, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from experiments.mdeq_headroom import Map, metrics, reference_state, sync, REVISION
from experiments.mdeq_learned import Ridge, predict
from experiments.mdeq_feedback import Correction
from experiments.mdeq_warmup_training import build_model
from experiments.rfi_pointwise_query import LOCAL, count_parameters, init
from experiments.rfi_adaptive_query_core import cluster_ci
from experiments.rfi_adaptive_query import digest, write_json, write_csv
from experiments.mdeq_transport import controlled_solver
from experiments.mdeq_target import solve_target

SEEDS=(1,2,3,4,5)
METHODS=("learned2",)+LOCAL
RIDGE=.01
BATCH=8
PRIMARY=10
CAP=40
TARGET=.01

def manifest(path):
    c=json.loads((path/"config.json").read_text())
    required=dict(upstream_revision=REVISION,warmup_epochs=2,epochs=3,train_limit=4096,
                  fit_limit=64,val_limit=512,split_seed=70439,completed=True,all_methods_succeeded=True)
    if any(c.get(k)!=v for k,v in required.items()) or c.get("seed") not in SEEDS:
        raise ValueError("Not the locked warm-up experiment")
    perm=torch.randperm(50000,generator=torch.Generator().manual_seed(70439)).tolist()
    if c["fit_ids"]!=perm[:64] or c["val_ids"]!=perm[64:576] or c["train_ids"]!=perm[576:4672]:
        raise ValueError("Original split mismatch")
    for p in ("warmup.pt","zero_latest.pt"):
        if not (path/p).is_file():raise FileNotFoundError(path/p)
    if digest(path/"warmup.pt")!=c["warmup_sha256"]:
        raise ValueError("Warm-up checkpoint SHA mismatch")
    return c

def discover(roots,runs):
    candidates=set(Path(p).resolve() for p in runs)
    if not runs:
        for root in roots:
            if root.exists():
                for p in root.rglob("warmup.pt"):
                    candidates.add(p.parent.resolve())
    found={}; rejected=[]
    for p in sorted(candidates):
        try:
            c=manifest(p);found.setdefault(c["seed"],[]).append((p,c))
        except Exception as e:
            rejected.append(dict(path=str(p),reason=str(e)))
    return found,rejected

def loader(data,ids):
    return DataLoader(Subset(data,ids),batch_size=BATCH,shuffle=False,num_workers=0)

@torch.no_grad()
def fit(model,dl,reset,broyden,device,iterations=80):
    a=[Ridge() for _ in range(model.num_branches)]
    b=[Ridge() for _ in a]
    cache=[];n=good=refs=0
    sync(device);start=time.perf_counter()
    for x,_ in dl:
        x=x.to(device)
        ref,ar,rr,calls=reference_state(model,x,reset,broyden,iterations)
        valid=torch.isfinite(ref).all(dim=1)&torch.isfinite(ar)&torch.isfinite(rr)&(rr<=1e-3)
        f=Map(model,x,reset);s=f(f.zero);t=f(s)
        if f.calls!=2:raise RuntimeError("Calibration first pass count")
        for j,(u,v,y) in enumerate(zip(f.unpack(s),f.unpack(t),f.unpack(ref))):
            if bool(valid.any()):
                a[j].add([u[valid]],y[valid])
                b[j].add([u[valid],v[valid]],y[valid])
        cache.append(tuple(v.cpu() for v in (x,s,t,ref,valid)))
        refs+=calls*len(x);n+=len(x);good+=int(valid.sum())
    if good<.8*n:raise RuntimeError(f"Reference coverage {good}/{n} below 80%")
    coef={"learned1":[v.finish(device,RIDGE) for v in a],"learned2":[v.finish(device,RIDGE) for v in b]}
    banks={m:[Correction() for _ in a] for m in LOCAL}
    for x,s,t,ref,valid in cache:
        x,s,t,ref,valid=(v.to(device) for v in (x,s,t,ref,valid))
        f=Map(model,x,reset)
        h=f.pack([predict([v],w) for v,w in zip(f.unpack(s),coef["learned1"])])
        residuals=(t-s,f(h)-h)
        if f.calls!=1:raise RuntimeError("Calibration second pass count")
        for m,r in zip(LOCAL,residuals):
            if bool(valid.any()):
                for j,(u,y) in enumerate(zip(f.unpack(r),f.unpack(ref-h))):
                    banks[m][j].add([u[valid]],y[valid])
    new={m:[v.finish(device,RIDGE) for v in bank] for m,bank in banks.items()}
    _,counts=count_parameters(coef,new)
    if any(counts[m]!=174560 for m in METHODS):raise RuntimeError("Parameter count mismatch")
    sync(device)
    return (coef,new),dict(samples=n,eligible=good,coverage=good/n,
        shared_fit_seconds=time.perf_counter()-start,reference_map_sample_calls=refs,
        actual_joint_map_sample_calls=refs+3*n,nominal_per_arm_map_sample_calls=refs+2*n,
        parameters=174560)

def initial(f,m,weights):
    if m=="zero":return f.zero
    return init(f,m,*weights)

@torch.no_grad()
def evaluate(model,dl,ids,reset,broyden,device,seed,stage,fresh,stale,out,order_seed=0):
    arms=[("zero","none",None)]+[(m,"fresh",fresh) for m in METHODS]
    if stale is not None:arms += [(m,"stale",stale) for m in METHODS]
    rows=[]
    for bi,(x,y) in enumerate(dl):
        x,y=x.to(device),y.to(device)
        order=arms.copy();random.Random(92813+seed*10000+bi+order_seed).shuffle(order)
        for m,age,weights in order:
            sync(device);t=time.perf_counter()
            f=Map(model,x,reset);z=initial(f,m,weights);ic=f.calls
            if ic!=(0 if m=="zero" else 2):raise RuntimeError("Initializer call count")
            state,_=controlled_solver(f,z,PRIMARY-ic-1,"fixed05")
            _,rr=metrics(f,state)
            sync(device);seconds=time.perf_counter()-t
            if f.calls!=PRIMARY or not torch.isfinite(rr).all():raise RuntimeError("Invalid fixed solve")
            pred=model.decode(f.unpack(state)).argmax(1)
            sync(device);t=time.perf_counter()
            f2=Map(model,x,reset);z2=initial(f2,m,weights)
            state2,hit=solve_target(f2,z2,"anderson05",broyden,CAP,TARGET)
            _,rr2=metrics(f2,state2)
            sync(device);target_seconds=time.perf_counter()-t
            if f2.calls>CAP or not torch.isfinite(rr2).all():raise RuntimeError("Invalid target solve")
            for k,sid in enumerate(ids[bi*BATCH:bi*BATCH+len(x)]):
                rows.append(dict(seed=seed,stage=stage,batch=bi,sample=sid,method=m,age=age,
                    fixed_calls=PRIMARY,init_calls=ic,final_rr=float(rr[k]),correct=int(pred[k]==y[k]),
                    fixed_batch_seconds=seconds,target_rr=float(rr2[k]),target_success=int(rr2[k]<=TARGET),
                    first_hit=int(hit[k]),target_calls=f2.calls,target_batch_seconds=target_seconds))
        if (bi+1)%8==0 or bi+1==len(dl):
            print(f"seed={seed} {stage} eval {(bi+1)*BATCH}/{len(ids)}",flush=True)
    keys={(r["sample"],r["method"],r["age"]) for r in rows}
    if keys!={(i,m,a) for i in ids for m,a,_ in arms} or len(keys)!=len(rows):
        raise RuntimeError("Missing or duplicate evaluations")
    return rows

def append_rows(path,rows):
    if not rows:return
    exists=path.exists()
    with path.open("a",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        if not exists:w.writeheader()
        w.writerows(rows)

def batch_means(rows):
    groups={}
    for r in rows:groups.setdefault(r["batch"],[]).append(r["final_rr"])
    if any(len(x)!=BATCH for x in groups.values()):raise RuntimeError("Unequal batch")
    return np.array([np.mean(groups[i]) for i in sorted(groups)])

def logcontrast(a,b,c,d):
    # a,b = stale/fresh comparator; c,d = stale/fresh adaptive.
    return np.log(np.maximum(a,1e-30)/np.maximum(b,1e-30))-np.log(np.maximum(c,1e-30)/np.maximum(d,1e-30))

def aging_ci(a,b,c,d):
    if len(a)<2:return None,None
    rng=np.random.default_rng(92813)
    vals=[]
    for i in range(0,10000,256):
        idx=rng.integers(len(a),size=(min(256,10000-i),len(a)))
        vals.extend(logcontrast(*(v[idx].mean(1) for v in (a,b,c,d))).tolist())
    return tuple(map(float,np.quantile(vals,[.025,.975])))

def summarize(rows,seed):
    summary=[];contrasts=[]
    for stage in ("warmup","late"):
        sub=[r for r in rows if r["stage"]==stage]
        groups={}
        for r in sub:groups.setdefault((r["method"],r["age"]),[]).append(r)
        for (m,age),v in groups.items():
            batches={r["batch"]:r for r in v}
            summary.append(dict(seed=seed,stage=stage,method=m,age=age,n=len(v),
                mean_final_rr=float(np.mean([r["final_rr"] for r in v])),
                accuracy=float(np.mean([r["correct"] for r in v])),
                target_success=float(np.mean([r["target_success"] for r in v])),
                target_calls=float(np.mean([r["target_calls"] for r in v])),
                fixed_batch_seconds=float(np.mean([r["fixed_batch_seconds"] for r in batches.values()])),
                target_batch_seconds=float(np.mean([r["target_batch_seconds"] for r in batches.values()]))))
        for age in ("fresh","stale") if stage=="late" else ("fresh",):
            for other in (LOCAL[0],"learned2"):
                aa=groups[(LOCAL[1],age)];bb=groups[(other,age)]
                if [(r["batch"],r["sample"]) for r in aa]!=[(r["batch"],r["sample"]) for r in bb]:
                    raise RuntimeError("Pair mismatch")
                a,b=batch_means(aa),batch_means(bb)
                lo,hi=cluster_ci(a,b)
                contrasts.append(dict(seed=seed,stage=stage,contrast=age+"_advantage",comparator=other,
                    estimate=float(100*(1-a.mean()/max(b.mean(),1e-30))),ci_low=lo,ci_high=hi))
        if stage=="late":
            for other in (LOCAL[0],"learned2"):
                a,b,c,d=(batch_means(groups[k]) for k in ((other,"stale"),(other,"fresh"),(LOCAL[1],"stale"),(LOCAL[1],"fresh")))
                lo,hi=aging_ci(a,b,c,d)
                contrasts.append(dict(seed=seed,stage=stage,contrast="aging_log_ratio_difference",
                    comparator=other,estimate=float(logcontrast(a.mean(),b.mean(),c.mean(),d.mean())),ci_low=lo,ci_high=hi))
    return summary,contrasts

def gates(contrasts,full):
    def values(kind):
        return [r["estimate"] for r in contrasts if r["stage"]=="late" and r["contrast"]==kind and r["comparator"]==LOCAL[0]]
    def screen(v,n,threshold):
        return bool(full and len(v)==5 and sum(x>0 for x in v)>=n and np.median(v)>=threshold)
    stale=values("stale_advantage");fresh=values("fresh_advantage");aging=values("aging_log_ratio_difference")
    out=dict(complete_full=full,stale_advantage_values=stale,fresh_advantage_values=fresh,aging_values=aging,
             stale_advantage_gate=screen(stale,5,5),fresh_generalization_gate=screen(fresh,5,5),
             persistence_gate=screen(aging,4,0) and bool(aging and np.median(aging)>0))
    out["positive_persistence_claim"]=out["stale_advantage_gate"] and out["persistence_gate"]
    return out

def drift(model,early,late):
    result={}
    for name,p in model.named_parameters():
        if name not in early or name not in late:raise RuntimeError("Parameter missing in checkpoints")
        a=early[name].double();b=late[name].double()
        for key in ("all","implicit") if name.startswith("full_stage.") else ("all",):
            n,d=result.get(key,(0.,0.))
            result[key]=(n+float((b-a).square().sum()),d+float(a.square().sum()))
    return {k:math.sqrt(n/max(d,1e-30)) for k,(n,d) in result.items()}

@torch.no_grad()
def run_seed(path,c,a,train,test,ids,device):
    seed=c["seed"]
    e=torch.load(path/"warmup.pt",map_location="cpu",weights_only=True)
    l=torch.load(path/"zero_latest.pt",map_location="cpu",weights_only=True)
    if e["seed"]!=seed or l["seed"]!=seed or l["method"]!="zero" or l["epoch"]!=3:
        raise RuntimeError("Checkpoint metadata mismatch")
    model,reset,broyden=build_model(a.upstream.resolve(),device)
    model.eval().requires_grad_(False)
    d=drift(model,e["model"],l["model"])
    append_rows(a.out/"drift.csv",[dict(seed=seed,warmup_sha256=digest(path/"warmup.pt"),
        late_sha256=digest(path/"zero_latest.pt"),relative_all=d["all"],relative_implicit=d["implicit"])])
    fit_ids=c["fit_ids"][:8] if a.mode=="preflight" else c["fit_ids"]
    dl=loader(train,fit_ids);ev=loader(test,ids)
    rows=[];stale=None
    for stage,ck in (("warmup",e),("late",l)):
        model.load_state_dict(ck["model"],strict=True)
        model.eval().requires_grad_(False)
        fresh,stat=fit(model,dl,reset,broyden,device)
        append_rows(a.out/"calibration.csv",[dict(seed=seed,stage=stage,**stat)])
        print(f"seed={seed} {stage} calibration {stat}",flush=True)
        torch.save(fresh,a.out/f"seed{seed}_{stage}_coefficients.pt")
        v=evaluate(model,ev,ids,reset,broyden,device,seed,stage,fresh,stale,a.out)
        append_rows(a.out/"eval.csv",v);rows.extend(v)
        if stage=="warmup":stale=fresh
    return summarize(rows,seed)

def selftest():
    a=np.array([2.,4.]);b=np.array([1.,2.])
    assert abs(float(logcontrast(a.mean(),b.mean(),b.mean(),b.mean()))-math.log(2))<1e-12
    lo,hi=aging_ci(a,b,b,b);assert abs(lo-math.log(2))<1e-12 and abs(hi-lo)<1e-12
    rows=[dict(seed=s,stage="late",contrast=k,comparator=LOCAL[0],estimate=v)
          for s in SEEDS for k,v in (("stale_advantage",6.),("fresh_advantage",7.),("aging_log_ratio_difference",.1))]
    assert gates(rows,True)["positive_persistence_claim"] and not gates(rows,False)["positive_persistence_claim"]
    rows[2]["estimate"]=-1.;rows[5]["estimate"]=-1.
    assert not gates(rows,True)["positive_persistence_claim"]
    print("RFI_PERSISTENCE_SELFTEST_PASS")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("discover","selftest","preflight","full"),default="preflight")
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    p.add_argument("--search-root",type=Path,action="append")
    p.add_argument("--run",type=Path,action="append",default=[])
    p.add_argument("--data",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    a=p.parse_args()
    if a.mode=="selftest":selftest();return
    found,rejected=discover(a.search_root or [Path("../outputs")],a.run)
    print(json.dumps(dict(found={k:[str(p) for p,c in v] for k,v in found.items()},
                          missing=[s for s in SEEDS if s not in found],rejected=rejected),indent=2),flush=True)
    if a.mode=="discover":return
    if not found or any(len(v)!=1 for v in found.values()):
        p.error("No valid runs or duplicate seed. Use explicit --run paths.")
    if a.mode=="full" and set(found)!=set(SEEDS):p.error("Full requires all five original seeds")
    if a.out is None:p.error("--out required")
    device=torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_available():p.error("CUDA unavailable")
    torch.manual_seed(3241);torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest");torch.backends.cudnn.benchmark=False
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import Compose,Normalize,ToTensor
    data=a.data or a.upstream/"deq-zoo"/"mdeq"/"mdeq_cifar"/"data"/"cifar10"
    trans=Compose([ToTensor(),Normalize((.4914,.4822,.4465),(.2023,.1994,.2010))])
    train=CIFAR10(str(data),train=True,download=True,transform=trans)
    test=CIFAR10(str(data),train=False,download=True,transform=trans)
    ids=torch.randperm(len(test),generator=torch.Generator().manual_seed(97153))[8512:9024].tolist()
    seeds=sorted(found)
    if a.mode=="preflight":ids=ids[:8];seeds=seeds[:1]
    a.out.mkdir(parents=True,exist_ok=False)
    meta=dict(completed=False,mode=a.mode,seeds=seeds,eval_ids=ids,batch=BATCH,primary_budget=PRIMARY,target=TARGET,cap=CAP,
        ridge=RIDGE,reference_iterations=80,upstream_revision=REVISION,
        torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
        git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        tracked_git_status=subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True),
        source_runs={str(s):dict(path=str(found[s][0][0]),manifest_sha256=digest(found[s][0][0]/"config.json"),
                           fit_ids=found[s][0][1]["fit_ids"][:8] if a.mode=="preflight" else found[s][0][1]["fit_ids"]) for s in seeds})
    write_json(a.out/"config.json",meta)
    contrasts=[];done=[]
    for seed in seeds:
        path,c=found[seed][0]
        try:
            summary,comparison=run_seed(path,c,a,train,test,ids,device)
            append_rows(a.out/"summary.csv",summary);append_rows(a.out/"comparisons.csv",comparison)
            contrasts.extend(comparison);done.append(seed)
        except Exception as exc:
            append_rows(a.out/"failures.csv",[dict(seed=seed,error=repr(exc))])
            print(f"FAILED seed={seed}: {exc!r}",flush=True)
        if device.type=="cuda":torch.cuda.empty_cache()
    g=gates(contrasts,a.mode=="full" and done==list(SEEDS))
    write_json(a.out/"gates.json",g)
    meta.update(completed=done==seeds,completed_seeds=done)
    write_json(a.out/"config.json",meta)
    if done!=seeds:raise RuntimeError("Incomplete run; see failures.csv")
    print("RFI_CALIBRATION_PERSISTENCE_COMPLETED",json.dumps(g),flush=True)

if __name__=="__main__":main()
