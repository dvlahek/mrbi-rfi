"""Pointwise addendum: shared A, identical per-channel C, only query changes."""
import argparse,csv,json,random,subprocess,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from experiments.mdeq_feedback import Correction,one_call
from experiments.mdeq_learned import predict,initialize
from experiments.mdeq_headroom import Map,metrics,reference_state,sync,REVISION
from experiments.mdeq_transport import controlled_solver
from experiments.rfi_adaptive_query import load,digest,write_json,write_csv
from experiments.rfi_adaptive_query_core import diagnostics,cluster_ci,RIDGE,PRIMARY

LOCAL=("static_residual_local","adaptive_residual_local")
METHODS=("learned2",)+LOCAL

def residual(f,s,h,m):
    if m not in LOCAL:raise ValueError(m)
    q=s if m==LOCAL[0] else h
    return f(q)-q

def correction(f,r,weights):
    return f.pack([predict([v],w) for v,w in zip(f.unpack(r),weights)])

def init(f,m,coef,new):
    if m=="learned2":return initialize(f,m,coef)
    s,h=one_call(f,coef)
    return h+correction(f,residual(f,s,h,m),new[m])

def count_parameters(coef,new):
    a=sum(w.numel() for w in coef["learned1"])
    b=sum(w.numel() for w in coef["learned2"])
    channels=[int(w.shape[1]) for w in coef["learned1"]]
    if any(w.shape!=(c+1,c) for w,c in zip(coef["learned1"],channels)):
        raise RuntimeError("Unexpected predictor shape")
    if len(coef["learned2"])!=len(channels) or any(w.shape!=(2*c+1,c) for w,c in zip(coef["learned2"],channels)):
        raise RuntimeError("Unexpected Learned2 shape")
    counts={"learned1":a,"learned2":b}
    for m in LOCAL:
        if len(new[m])!=len(channels) or any(w.shape!=(c+1,c) or torch.count_nonzero(w[-1]).item()!=0 for w,c in zip(new[m],channels)):
            raise RuntimeError("Pointwise correction shape or intercept mismatch")
        n=sum(c*c for c in channels)
        counts[m]=a+n
        if a+n!=b:raise RuntimeError("Learned parameter mismatch")
    return channels,counts

@torch.no_grad()
def fit_local(model,loader,reset,broyden,device,coef,iters):
    banks={m:[Correction() for _ in range(model.num_branches)] for m in LOCAL}
    shared_s=0.;shared_n=0;good=total=0
    arm_s={m:0. for m in LOCAL};arm_n={m:0 for m in LOCAL}
    for images,_ in loader:
        images=images.to(device)
        sync(device);t=time.perf_counter()
        ref,ar,rr,calls=reference_state(model,images,reset,broyden,iters)
        valid=torch.isfinite(ref).all(dim=1)&torch.isfinite(ar)&torch.isfinite(rr)&(rr<=1e-3)
        f=Map(model,images,reset);s,h=one_call(f,coef)
        if f.calls!=1:raise RuntimeError("Shared query count")
        delta=f.unpack(ref-h)
        sync(device);shared_s+=time.perf_counter()-t;shared_n+=(calls+1)*len(images)
        good+=int(valid.sum());total+=len(images)
        for m in LOCAL:
            sync(device);t=time.perf_counter()
            r=residual(f,s,h,m)
            if bool(valid.any()):
                for j,v in enumerate(f.unpack(r)):
                    banks[m][j].add([v[valid]],delta[j][valid])
            sync(device);arm_s[m]+=time.perf_counter()-t;arm_n[m]+=len(images)
        if f.calls!=3:raise RuntimeError("Calibration query count")
        print(f"pointwise calibration {total}/{len(loader.dataset)} eligible={good}",flush=True)
    if good/total<.8:raise RuntimeError("Calibration reference coverage below .8")
    new={}
    for m in LOCAL:
        sync(device);t=time.perf_counter()
        new[m]=[b.finish(device,RIDGE) for b in banks[m]]
        sync(device);arm_s[m]+=time.perf_counter()-t
    channels,counts=count_parameters(coef,new)
    return new,dict(samples=total,valid=good,coverage=good/total,channels=channels,
        learned_parameters=counts,shared_seconds=shared_s,shared_map_sample_calls=shared_n,
        arm_seconds=arm_s,arm_map_sample_calls=arm_n)

def fixed_run(f,m,coef,new):
    z=init(f,m,coef,new)
    if f.calls!=2:raise RuntimeError("Initializer call count")
    state,_=controlled_solver(f,z,PRIMARY-3,"fixed05")
    ar,rr=metrics(f,state)
    if f.calls!=PRIMARY or not torch.isfinite(rr).all():raise RuntimeError("Fixed budget invalid")
    return z,state,ar,rr

def summarize(rows,fit,old):
    by={m:sorted([r for r in rows if r["method"]==m],key=lambda r:r["sample"]) for m in METHODS}
    summary=[]
    for m in METHODS:
        v=by[m];e=[r for r in v if r["eligible"]]
        batches={r["batch"]:r["fixed_seconds"] for r in v}
        before=sum(r["delta_sq"] for r in e);after=sum(r["error_sq"] for r in e)
        inc_s=fit["shared_seconds"]+fit["arm_seconds"][m] if m in LOCAL else 0.
        inc_n=fit["shared_map_sample_calls"]+fit["arm_map_sample_calls"][m] if m in LOCAL else 0
        summary.append(dict(method=m,n=len(v),eligible=len(e),parameters=fit["learned_parameters"][m],
            mean_final_rr=float(np.mean([r["final_rr"] for r in v])),median_final_rr=float(np.median([r["final_rr"] for r in v])),
            accuracy=float(np.mean([r["correct"] for r in v])),mean_initial_rr=float(np.mean([r["initial_rr"] for r in v])),
            mean_error_ratio=float(np.mean([r["state_error_ratio"] for r in e])) if e else None,
            mse_gain_pct=100*(1-after/before) if before else None,
            state_improved=sum(r["error_sq"]<r["delta_sq"] for r in e),state_hurt=sum(r["error_sq"]>r["delta_sq"] for r in e),
            mean_fixed_batch_seconds=float(np.mean(list(batches.values()))),
            incremental_calibration_seconds=inc_s,incremental_calibration_map_sample_calls=inc_n,
            calibration_seconds=old["predictor_seconds"]+inc_s,calibration_map_sample_calls=old["predictor_map_sample_calls"]+inc_n))
    comparisons=[]
    for m,other in ((LOCAL[1],LOCAL[0]),(LOCAL[1],"learned2"),(LOCAL[0],"learned2")):
        a,b=by[m],by[other]
        if [r["sample"] for r in a]!=[r["sample"] for r in b] or [r["batch"] for r in a]!=[r["batch"] for r in b]:
            raise RuntimeError("Pair mismatch")
        x=np.array([r["final_rr"] for r in a]);y=np.array([r["final_rr"] for r in b])
        batches=sorted({r["batch"] for r in a})
        xa=[np.mean([r["final_rr"] for r in a if r["batch"]==i]) for i in batches]
        ya=[np.mean([r["final_rr"] for r in b if r["batch"]==i]) for i in batches]
        lo,hi=cluster_ci(xa,ya)
        e=[(r,s) for r,s in zip(a,b) if r["eligible"] and s["eligible"]]
        er1=sum(r["error_sq"] for r,s in e);er2=sum(s["error_sq"] for r,s in e)
        comparisons.append(dict(method=m,comparator=other,n=len(a),reduction_pct=100*(1-x.mean()/y.mean()),
            ci_low=lo,ci_high=hi,wins=int((x<y).sum()),losses=int((x>y).sum()),ties=int((x==y).sum()),
            common_eligible=len(e),state_mse_reduction_pct=100*(1-er1/er2) if er2 else None,
            state_wins=sum(r["error_sq"]<s["error_sq"] for r,s in e),state_losses=sum(r["error_sq"]>s["error_sq"] for r,s in e)))
    return summary,comparisons

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("cifar10","imagenet"),default="cifar10")
    p.add_argument("--mode",choices=("preflight","full"),default="preflight")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    for name in ("checkpoint","predictors","feedback","data","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    batch=8 if a.dataset=="cifar10" else 2
    device=torch.device(a.device)
    torch.manual_seed(3241);torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest");torch.backends.cudnn.benchmark=False
    model,reset,broyden,train,test,fit_ids,ids,iters,coef,frozen,hashes,old=load(a,device)
    if a.mode=="preflight":fit_ids=fit_ids[:8];ids=ids[:8]
    a.out.mkdir(parents=True,exist_ok=False)
    meta=dict(completed=False,experiment="pointwise adaptive query",dataset=a.dataset,mode=a.mode,batch=batch,
        fit_ids=fit_ids,eval_ids=ids,eval_split="test" if a.dataset=="cifar10" else "val",
        checkpoint_sha256=hashes[0],predictors_sha256=hashes[1],feedback_sha256=hashes[2],
        upstream_revision=REVISION,reference_iterations=iters,ridge=RIDGE,methods=METHODS,primary_budget=PRIMARY,
        original_calibration=old,torch=str(torch.__version__),cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
        git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        tracked_git_status=subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True))
    write_json(a.out/"config.json",meta)
    def loader(data,idx):return DataLoader(Subset(data,idx),batch_size=batch,shuffle=False,num_workers=0)
    new,fit=fit_local(model,loader(train,fit_ids),reset,broyden,device,coef,iters)
    torch.save({m:[w.cpu() for w in ws] for m,ws in new.items()},a.out/"corrections.pt")
    meta["calibration"]=fit;meta["corrections_sha256"]=digest(a.out/"corrections.pt")
    write_json(a.out/"config.json",meta)
    all_rows=[];reference_good=0
    with (a.out/"eval.csv").open("w",newline="",encoding="utf-8") as file:
        writer=None
        for bi,(images,labels) in enumerate(loader(test,ids)):
            images,labels=images.to(device),labels.to(device)
            ref,ar,rr,calls=reference_state(model,images,reset,broyden,iters)
            valid=torch.isfinite(ref).all(dim=1)&torch.isfinite(ar)&torch.isfinite(rr)&(rr<=1e-3)
            reference_good+=int(valid.sum())
            fd=Map(model,images,reset);_,h=one_call(fd,coef)
            order=list(METHODS);random.Random(92813+bi).shuffle(order)
            for m in order:
                sync(device);t=time.perf_counter()
                f=Map(model,images,reset);z,state,fa,fr=fixed_run(f,m,coef,new)
                sync(device);seconds=time.perf_counter()-t
                pred=model.decode(f.unpack(state)).argmax(1)
                g=diagnostics(fd,h,z,ref,valid)
                for k,sid in enumerate(ids[bi*batch:bi*batch+len(images)]):
                    v=bool(g["eligible"][k])
                    row=dict(dataset=a.dataset,batch=bi,sample=sid,method=m,label=int(labels[k]),prediction=int(pred[k]),
                        correct=int(pred[k]==labels[k]),init_calls=2,fixed_calls=PRIMARY,final_abs=float(fa[k]),
                        final_rr=float(fr[k]),fixed_seconds=seconds,reference_rr=float(rr[k]),reference_calls=calls,
                        diagnostic_common_calls=1,diagnostic_arm_calls=1,reference_eligible=int(valid[k]),eligible=int(v),
                        initial_rr=float(g["initial_rr"][k]))
                    for key in ("delta_sq","error_sq","state_error_ratio","correction_norm_ratio","cosine","gain","gain_identity_error"):
                        row[key]=float(g[key][k]) if v else None
                    if writer is None:writer=csv.DictWriter(file,fieldnames=list(row));writer.writeheader()
                    writer.writerow(row);all_rows.append(row)
            file.flush()
            print(f"{a.dataset} pointwise eval {(bi+1)*batch}/{len(ids)} reference eligible={reference_good}",flush=True)
    keys={(r["sample"],r["method"]) for r in all_rows}
    if keys!={(i,m) for i in ids for m in METHODS} or len(all_rows)!=len(keys):raise RuntimeError("Missing or duplicate evaluations")
    if any(r["fixed_calls"]!=10 or r["init_calls"]!=2 for r in all_rows):raise RuntimeError("Budget mismatch")
    if any(r["eligible"] and r["gain_identity_error"]>1e-5 for r in all_rows):raise RuntimeError("Gain identity check failed")
    summary,comparisons=summarize(all_rows,fit,old)
    write_csv(a.out/"summary.csv",summary);write_csv(a.out/"comparisons.csv",comparisons)
    primary=comparisons[0]
    meta.update(completed=True,rows=len(all_rows),reference_coverage=reference_good/len(ids),
        mechanism_coverage=primary["common_eligible"]/len(ids),primary=primary,
        primary_gate=bool(a.mode=="full" and primary["reduction_pct"]>=5 and primary["ci_low"] is not None and primary["ci_low"]>0),
        mechanism_gate=bool(a.mode=="full" and primary["common_eligible"]/len(ids)>=.8 and primary["state_mse_reduction_pct"] is not None and primary["state_mse_reduction_pct"]>0))
    write_json(a.out/"config.json",meta)
    print("RFI_POINTWISE_QUERY_COMPLETED",len(ids),json.dumps(primary),flush=True)

if __name__=="__main__":
    main()
