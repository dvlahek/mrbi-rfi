"""Two-call residual-feedback initialization of a frozen MDEQ."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.mdeq_headroom import Map, load_reference, sync, metrics, reference_state, REVISION
from experiments.mdeq_learned import Ridge, design, predict, initialize
from experiments.mdeq_transport import controlled_solver, upstream_best_state

METHODS = ("zero", "picard2", "learned1", "learned2", "static_cross",
           "feedback_half", "feedback_picard", "feedback_local", "feedback_cross",
           "learned2_unit", "upstream_corrected")


def context(parts, target, groups=8):
    """Fixed coarse channel-group means from the other resolutions."""
    other = []
    for j, p in enumerate(parts):
        if j == target:
            continue
        b,c,h,w = p.shape
        if c % groups:
            raise ValueError("Group count must divide branch channels")
        v = p.reshape(b,groups,c//groups,h,w).mean(2)
        other.append(F.interpolate(v,size=parts[target].shape[-2:],
                                   mode="bilinear",align_corners=False))
    return torch.cat(other,dim=1)


class Correction:
    """Linear ridge fit without intercept: zero residual gives zero update."""
    def __init__(self):
        self.gram = self.cross = None
    def add(self,parts,target):
        x=design([v.cpu().double() for v in parts])[:,:-1].contiguous()
        y=target.cpu().double().permute(0,2,3,1).reshape(-1,target.shape[1])
        g,c=x.T@x,x.T@y
        self.gram=g if self.gram is None else self.gram+g
        self.cross=c if self.cross is None else self.cross+c
    def finish(self,device,ridge):
        if self.gram is None:
            raise RuntimeError("No valid reference for correction fit")
        scale=self.gram.diag().mean().clamp_min(1e-12)
        w=torch.linalg.solve(self.gram+ridge*scale*torch.eye(len(self.gram),dtype=self.gram.dtype),
                             self.cross)
        if not torch.isfinite(w).all():
            raise FloatingPointError("Nonfinite correction")
        # predict uses an affine design; append exactly zero intercept.
        return torch.cat((w,torch.zeros_like(w[:1])),dim=0).to(device=device,dtype=torch.float32)


def one_call(f,coef):
    x=f(f.zero)
    z=f.pack([predict([v],w) for v,w in zip(f.unpack(x),coef["learned1"])])
    return x,z


@torch.no_grad()
def fit_feedback(model,loader,reset_norm,solver,device,coef,iterations,ridge):
    banks={name:[Ridge() if name=="static_cross" else Correction()
                 for _ in range(model.num_branches)]
           for name in ("static_cross","feedback_local","feedback_cross")}
    total=valid_count=map_calls=0
    start=time.perf_counter()
    for i,(images,_) in enumerate(loader):
        images=images.to(device)
        ref,ar,rr,calls=reference_state(model,images,reset_norm,solver,iterations)
        valid=torch.isfinite(ref).all(dim=1)&torch.isfinite(ar)&(rr<=1e-3)
        f=Map(model,images,reset_norm)
        x1,z=one_call(f,coef)
        x2=f(x1)
        y=f(z)
        aa,bb,zz,rrr,tt=[f.unpack(v) for v in (x1,x2,z,y-z,ref)]
        static_res=[b-a for a,b in zip(aa,bb)]
        n=int(valid.sum())
        valid_count+=n
        total+=len(images)
        map_calls+=(calls+f.calls)*len(images)
        if n:
            for j in range(len(aa)):
                delta=tt[j]-zz[j]
                banks["static_cross"][j].add([aa[j][valid],bb[j][valid],
                    context(static_res,j)[valid]],tt[j][valid])
                banks["feedback_local"][j].add([rrr[j][valid]],delta[valid])
                banks["feedback_cross"][j].add([rrr[j][valid],context(rrr,j)[valid]],delta[valid])
        print(f"fit batch={i+1}/{len(loader)} valid={valid_count}/{total}",flush=True)
    fitted={k:[b.finish(device,ridge) for b in bank] for k,bank in banks.items()}
    sync(device)
    return fitted,dict(fit_samples=total,fit_valid=valid_count,
                       additional_fit_map_sample_calls=map_calls,additional_fit_seconds=time.perf_counter()-start)


# Prva evaluacija daje predikciju, druga rezidual u predviđenom stanju.
def feedback_initialize(f,method,coef,new):
    if method in ("zero","picard2","learned1","learned2","learned2_unit","upstream_corrected"):
        return initialize(f,"learned2" if method in ("learned2_unit","upstream_corrected") else method,coef)
    x1,z=one_call(f,coef)
    if method=="static_cross":
        x2=f(x1)
        a,b=f.unpack(x1),f.unpack(x2)
        r=[v-u for u,v in zip(a,b)]
        return f.pack([predict([a[j],b[j],context(r,j)],w)
                       for j,w in enumerate(new[method])])
    r=f(z)-z
    if method=="feedback_half":
        return z+.5*r
    if method=="feedback_picard":
        return z+r
    parts=f.unpack(r)
    update=f.pack([predict([v,context(parts,j)] if method=="feedback_cross" else [v],w)
                   for j,(v,w) in enumerate(zip(parts,new[method]))])
    return z+update

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    p.add_argument("--checkpoint",type=Path,default=Path.home()/"Downloads"/"mdeq_cifar.pth")
    p.add_argument("--predictors",type=Path,default=Path("outputs/mdeq_learned/predictors.pt"))
    p.add_argument("--history-config",type=Path,default=Path("outputs/mdeq_history/config.json"))
    p.add_argument("--localized-config",type=Path,default=Path("outputs/mdeq_localized/config.json"))
    p.add_argument("--transport-config",type=Path,default=Path("outputs/mdeq_transport/config.json"))
    p.add_argument("--reference-iterations",type=int,default=80)
    p.add_argument("--ridge",type=float,default=0.01)
    p.add_argument("--data",type=Path,default=None)
    p.add_argument("--out",type=Path,default=Path("outputs/mdeq_feedback"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--limit",type=int,default=128)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--budgets",type=int,nargs="+",default=[8,10,14,20,40])
    a=p.parse_args()
    if not 1<=a.limit<=44752 or min(a.budgets)<8 or a.batch<1 or a.reference_iterations<1 or not 0<a.ridge<1:
        p.error("Invalid sizes or budgets")
    a.upstream=a.upstream.resolve()
    a.checkpoint=a.checkpoint.resolve()
    source=json.loads(a.predictors.with_name("config.json").read_text())
    previous=json.loads(a.history_config.read_text())
    localized=json.loads(a.localized_config.read_text())
    transport=json.loads(a.transport_config.read_text())
    sha=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    pred_sha=hashlib.sha256(a.predictors.read_bytes()).hexdigest()
    if source["checkpoint_sha256"]!=sha or source["upstream_revision"]!=REVISION or source["split"]!="train":
        raise RuntimeError("Predictor provenance mismatch")
    if previous["checkpoint_sha256"]!=sha or previous["predictors_sha256"]!=pred_sha or previous["upstream_revision"]!=REVISION:
        raise RuntimeError("History provenance mismatch")
    if localized["checkpoint_sha256"]!=sha or localized["predictors_sha256"]!=pred_sha or localized["upstream_revision"]!=REVISION:
        raise RuntimeError("Localized provenance mismatch")
    if transport["checkpoint_sha256"]!=sha or transport["predictors_sha256"]!=pred_sha or transport["upstream_revision"]!=REVISION:
        raise RuntimeError("Transport provenance mismatch")
    device=torch.device(a.device)
    torch.manual_seed(3241)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark=False
    model,reset_norm,broyden=load_reference(a.upstream,a.checkpoint,device)
    from torchdeq.solver.anderson import anderson_solver
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import Compose,Normalize,ToTensor
    from torch.utils.data import DataLoader,Subset
    coef=torch.load(a.predictors,map_location=device,weights_only=True)
    root=a.data or a.upstream/"deq-zoo"/"mdeq"/"mdeq_cifar"/"data"/"cifar10"
    data=CIFAR10(root=str(root),train=True,download=True,
        transform=Compose([ToTensor(),Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010))]))
    perm=torch.randperm(len(data),generator=torch.Generator().manual_seed(41591)).tolist()
    ids=perm[5248:5248+a.limit]
    if set(ids)&(set(source["fit_ids"])|set(source["eval_ids"])|set(previous["eval_ids"])|set(localized["eval_ids"])|set(transport["eval_ids"])|set(perm[:128])):
        raise RuntimeError("Development cohort overlap")
    loader=DataLoader(Subset(data,ids),batch_size=a.batch,shuffle=False,num_workers=0)
    a.out.mkdir(parents=True,exist_ok=True)
    fit_loader=DataLoader(Subset(data,source["fit_ids"]),batch_size=a.batch,shuffle=False,num_workers=0)
    new,fit_stats=fit_feedback(model,fit_loader,reset_norm,broyden,device,coef,a.reference_iterations,a.ridge)
    torch.save({k:[v.cpu() for v in vs] for k,vs in new.items()},a.out/"feedback.pt")
    meta=dict(vars(a),upstream=str(a.upstream),checkpoint=str(a.checkpoint),predictors=str(a.predictors),
        history_config=str(a.history_config),localized_config=str(a.localized_config),transport_config=str(a.transport_config),data=str(root),out=str(a.out),upstream_revision=REVISION,
        checkpoint_sha256=sha,predictors_sha256=pred_sha,eval_ids=ids,
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
        split="train",sample_seed=41591,methods=METHODS,fit_ids=source["fit_ids"],
        previous_fit_map_sample_calls=source["fit_map_sample_calls"],**fit_stats)
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    def run(images,method,budget):
        f=Map(model,images,reset_norm)
        z=feedback_initialize(f,method,coef,new)
        n=f.calls
        stats=(1.0,0.0,0)
        if method=="upstream_corrected":
            state=upstream_best_state(f,z,anderson_solver,budget-n-1,True)
        elif method=="learned2_unit":
            state,_=controlled_solver(f,z,budget-n-1,"absolute_guard")
        else:
            state,stats=controlled_solver(f,z,budget-n-1,"fixed05")
        ar,rr=metrics(f,state)
        pred=model.decode(f.unpack(state)).argmax(dim=1)
        if f.calls>budget or not torch.isfinite(ar).all() or not torch.isfinite(rr).all():
            raise RuntimeError(f"Invalid result for {method} at budget {budget}")
        return f.calls,n,ar,rr,pred,stats
    with (a.out/"eval.csv").open("w",newline="") as handle:
        writer=None
        for bi,(images,labels) in enumerate(loader):
            images,labels=images.to(device),labels.to(device)
            if bi==0:
                for method in METHODS:
                    run(images,method,min(a.budgets))
                sync(device)
            for budget in a.budgets:
                order=METHODS[bi%len(METHODS):]+METHODS[:bi%len(METHODS)]
                for method in order:
                    sync(device)
                    start=time.perf_counter()
                    calls,n,ar,rr,pred,stats=run(images,method,budget)
                    sync(device)
                    elapsed=time.perf_counter()-start
                    for j,(aa,rel,pp,yy) in enumerate(zip(ar.tolist(),rr.tolist(),pred.tolist(),labels.tolist())):
                        row=dict(batch=bi,sample=ids[bi*a.batch+j],method=method,budget=budget,
                            init_map_calls=n,solver_map_calls=calls-n-1,final_check_calls=1,total_map_calls=calls,
                            abs_residual=aa,rel_residual=rel,success_abs=int(aa<=1e-3),
                            success_rel=int(rel<=1e-3),prediction=pp,target=yy,correct=int(pp==yy),batch_seconds=elapsed,
                            mean_beta=stats[0],mean_abs_beta_deviation=stats[1],beta_steps=stats[2])
                        if writer is None:
                            writer=csv.DictWriter(handle,fieldnames=row.keys())
                            writer.writeheader()
                        writer.writerow(row)
            handle.flush()
            print(f"batch={bi+1}/{len(loader)}",flush=True)
    print(a.out)


if __name__=="__main__":
    main()
