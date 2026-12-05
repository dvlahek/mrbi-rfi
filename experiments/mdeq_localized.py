"""Matched controls for recycled and localized residual-history initialization."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import torch

from experiments.mdeq_headroom import Map, load_reference, sync, metrics, REVISION
from experiments.mdeq_learned import predict
from experiments.mdeq_history import mix, history_solver

METHODS = (
    "anderson_zero", "anderson_learned", "history_zero", "history_learned",
    "absolute_learned", "recycle_learned", "local_zero", "local_learned",
    "recycle_local", "recycle_multiscale",
)


def localized_weights(x, y, sizes, policy):
    r = y-x
    g = r @ r.mT
    scale = g.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    displacement = x-x[:, -1:, :]
    if policy == "absolute":
        diagonal = torch.full_like(g.diagonal(dim1=-2,dim2=-1),1e-4)
    elif policy == "local":
        denom = r[:, -1, :].square().sum(-1).clamp_min(1e-12)
        distance = displacement.square().sum(-1)/denom[:,None]
        diagonal = 1e-4*scale[:,None]*(1+distance.clamp(max=1000))
    elif policy == "multiscale":
        distances = []
        for dx, rr in zip(displacement.split(sizes,dim=-1),r.split(sizes,dim=-1)):
            denom = rr[:,-1,:].square().sum(-1).clamp_min(1e-12)
            distances.append(dx.square().sum(-1)/denom[:,None])
        distance = torch.stack(distances,dim=-1).mean(-1)
        diagonal = 1e-4*scale[:,None]*(1+distance.clamp(max=1000))
    else:
        raise ValueError(policy)
    w, info = torch.linalg.solve_ex(g+torch.diag_embed(diagonal),torch.ones_like(g[..., :1]))
    denom = w.sum(-2,keepdim=True)
    valid = (info==0)&torch.isfinite(w).all(dim=(-2,-1))&(denom[...,0,0]>1e-12)
    fallback = torch.zeros_like(w)
    fallback[:,-1,0] = 1
    return torch.where(valid[:,None,None],w/denom.clamp_min(1e-12),fallback).squeeze(-1)


def learned_start(f, coef):
    x0 = f.zero
    x1 = f(x0)
    x2 = f(x1)
    z = f.pack([predict([v,u],c) for v,u,c in zip(f.unpack(x1),f.unpack(x2),coef["learned2"])])
    return z, [x0,x1], [x1,x2]


@torch.no_grad()
def localized_solver(f, z, calls, policy, seed_x=(), seed_y=(), memory=6):
    xs, ys = list(seed_x), list(seed_y)
    best = z.clone()
    best_norm = torch.full((len(z),),torch.inf,device=z.device,dtype=z.dtype)
    # Retain previously evaluated states, including their measured residuals.
    for a,b in zip(xs,ys):
        n = (b-a).norm(dim=1)
        best = torch.where((n<best_norm)[:,None],a,best)
        best_norm = torch.minimum(best_norm,n)
    for i in range(calls):
        y = f(z)
        n = (y-z).norm(dim=1)
        best = torch.where((n<best_norm)[:,None],z,best)
        best_norm = torch.minimum(best_norm,n)
        xs, ys = (xs+[z])[-memory:],(ys+[y])[-memory:]
        if i+1==calls:
            break
        if len(xs)==1:
            proposal = y
        elif policy=="history":
            proposal = mix(xs,ys,f.sizes,"history")
        else:
            x, yy = torch.stack(xs,1),torch.stack(ys,1)
            w = localized_weights(x,yy,f.sizes,policy)
            proposal = (w[...,None]*yy).sum(1)
        finite = torch.isfinite(proposal).all(dim=1)
        radius = 4*(y-z).norm(dim=1).clamp_min(1e-8)
        step = proposal-z
        step = step*(radius/step.norm(dim=1).clamp_min(1e-12)).clamp(max=1)[:,None]
        z = torch.where(finite[:,None],z+step,y)
    return best


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    p.add_argument("--checkpoint",type=Path,default=Path.home()/"Downloads"/"mdeq_cifar.pth")
    p.add_argument("--predictors",type=Path,default=Path("outputs/mdeq_learned/predictors.pt"))
    p.add_argument("--history-config",type=Path,default=Path("outputs/mdeq_history/config.json"))
    p.add_argument("--data",type=Path,default=None)
    p.add_argument("--out",type=Path,default=Path("outputs/mdeq_localized"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--limit",type=int,default=128)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--budgets",type=int,nargs="+",default=[10,14,20,32,40])
    a=p.parse_args()
    if not 1<=a.limit<=46800 or min(a.budgets)<8 or a.batch<1:
        p.error("Invalid sizes or budgets")
    a.upstream=a.upstream.resolve()
    a.checkpoint=a.checkpoint.resolve()
    source=json.loads(a.predictors.with_name("config.json").read_text())
    previous=json.loads(a.history_config.read_text())
    sha=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    pred_sha=hashlib.sha256(a.predictors.read_bytes()).hexdigest()
    if source["checkpoint_sha256"]!=sha or source["upstream_revision"]!=REVISION or source["split"]!="train":
        raise RuntimeError("Predictor provenance mismatch")
    if previous["checkpoint_sha256"]!=sha or previous["predictors_sha256"]!=pred_sha or previous["upstream_revision"]!=REVISION:
        raise RuntimeError("History provenance mismatch")
    device=torch.device(a.device)
    torch.manual_seed(3241)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark=False
    model,reset_norm,_=load_reference(a.upstream,a.checkpoint,device)
    from torchdeq.solver.anderson import anderson_solver
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import Compose,Normalize,ToTensor
    from torch.utils.data import DataLoader,Subset
    coef=torch.load(a.predictors,map_location=device,weights_only=True)
    root=a.data or a.upstream/"deq-zoo"/"mdeq"/"mdeq_cifar"/"data"/"cifar10"
    data=CIFAR10(root=str(root),train=True,download=True,
        transform=Compose([ToTensor(),Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010))]))
    perm=torch.randperm(len(data),generator=torch.Generator().manual_seed(41591)).tolist()
    ids=perm[3200:3200+a.limit]
    if set(ids)&(set(source["fit_ids"])|set(source["eval_ids"])|set(previous["eval_ids"])|set(perm[:128])):
        raise RuntimeError("Development cohort overlap")
    loader=DataLoader(Subset(data,ids),batch_size=a.batch,shuffle=False,num_workers=0)
    a.out.mkdir(parents=True,exist_ok=True)
    meta=dict(vars(a),upstream=str(a.upstream),checkpoint=str(a.checkpoint),predictors=str(a.predictors),
        history_config=str(a.history_config),data=str(root),out=str(a.out),upstream_revision=REVISION,
        checkpoint_sha256=sha,predictors_sha256=pred_sha,eval_ids=ids,
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
        split="train",sample_seed=41591,methods=METHODS)
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    def run(images,method,budget):
        f=Map(model,images,reset_norm)
        if method.endswith("_zero"):
            z,xs,ys=f.zero,[],[]
        else:
            z,xs,ys=learned_start(f,coef)
        n=f.calls
        if method.startswith("anderson"):
            state,_,_=anderson_solver(f,z,max_iter=budget-n-1,tol=1e-3,stop_mode="abs")
        elif method.startswith("history"):
            state=history_solver(f,z,budget-n-1,"history")
        else:
            policy=("absolute" if method=="absolute_learned" else "history" if method=="recycle_learned"
                    else "multiscale" if method=="recycle_multiscale" else "local")
            recycle=method.startswith("recycle")
            state=localized_solver(f,z,budget-n-1,policy,xs if recycle else (),ys if recycle else ())
        ar,rr=metrics(f,state)
        pred=model.decode(f.unpack(state)).argmax(dim=1)
        if f.calls>budget or not torch.isfinite(ar).all() or not torch.isfinite(rr).all():
            raise RuntimeError(f"Invalid result for {method} at budget {budget}")
        return f.calls,n,ar,rr,pred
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
                    calls,n,ar,rr,pred=run(images,method,budget)
                    sync(device)
                    elapsed=time.perf_counter()-start
                    for j,(aa,rel,pp,yy) in enumerate(zip(ar.tolist(),rr.tolist(),pred.tolist(),labels.tolist())):
                        row=dict(batch=bi,sample=ids[bi*a.batch+j],method=method,budget=budget,
                            init_map_calls=n,solver_map_calls=calls-n-1,final_check_calls=1,total_map_calls=calls,
                            abs_residual=aa,rel_residual=rel,success_abs=int(aa<=1e-3),
                            success_rel=int(rel<=1e-3),prediction=pp,target=yy,correct=int(pp==yy),batch_seconds=elapsed)
                        if writer is None:
                            writer=csv.DictWriter(handle,fieldnames=row.keys())
                            writer.writeheader()
                        writer.writerow(row)
            handle.flush()
            print(f"batch={bi+1}/{len(loader)}",flush=True)
    print(a.out)


if __name__=="__main__":
    main()
