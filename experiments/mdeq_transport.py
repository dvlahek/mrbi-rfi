"""Matched Anderson return-state controls and multiscale secant transport."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import torch

from experiments.mdeq_headroom import Map, load_reference, sync, metrics, REVISION
from experiments.mdeq_history import weights, history_solver
from experiments.mdeq_localized import learned_start, localized_weights

METHODS = (
    "anderson_zero", "anderson_learned", "upstream_state", "upstream_allstate",
    "absolute_unbounded", "absolute_guard", "history_zero", "history_learned",
    "fixed05", "fixed15", "transport_global", "transport_branch", "transport_branch_zero",
)


def transport_directions(dx, dr, q, ridge=1e-4):
    # Residual Jacobian: -I outside the observed displacement span.
    # dx, dr: [B,D,M]; q: [B,D,K].
    gram = dx.mT @ dx
    scale = gram.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    eye = torch.eye(gram.shape[-1], dtype=dx.dtype, device=dx.device)
    c, info = torch.linalg.solve_ex(gram+ridge*scale[:,None,None]*eye,dx.mT @ q)
    valid = (info==0)&torch.isfinite(c).all(dim=(-2,-1))
    c = torch.where(valid[:,None,None],c,torch.zeros_like(c))
    return -q+(dr+dx)@c


def transport_beta(dx, dr, q, residual, ridge=0.05):
    d=transport_directions(dx,dr,q)
    gram=d.mT@d
    scale=gram.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-12)
    eye=torch.eye(gram.shape[-1],dtype=q.dtype,device=q.device)
    one=torch.ones_like(gram[...,:1])
    rhs=-(d.mT@residual.unsqueeze(-1))+ridge*scale[:,None,None]*one
    beta,info=torch.linalg.solve_ex(gram+ridge*scale[:,None,None]*eye,rhs)
    valid=(info==0)&torch.isfinite(beta).all(dim=(-2,-1))
    beta=torch.where(valid[:,None,None],beta,one).clamp(0.25,1.75)
    # Clipping is not an exact box-constrained solve. Require nonincrease
    # in the regularized *model* objective relative to the unit step.
    base=(residual.unsqueeze(-1)+d@one).square().sum(dim=(-2,-1))
    trial=(residual.unsqueeze(-1)+d@beta).square().sum(dim=(-2,-1))
    trial=trial+ridge*scale*(beta-one).square().sum(dim=(-2,-1))
    return torch.where((trial<=base)[:,None,None],beta,one)


def branch_directions(r,sizes):
    return torch.stack([torch.cat([p if i==j else torch.zeros_like(p)
                        for i,p in enumerate(r.split(sizes,dim=1))],dim=1)
                        for j in range(len(sizes))],dim=-1)


@torch.no_grad()
def controlled_solver(f,z,calls,policy,memory=6):
    xs,ys=[],[]
    best=z.clone()
    best_norm=torch.full((len(z),),torch.inf,device=z.device,dtype=z.dtype)
    beta_sum=torch.zeros((),device=z.device)
    beta_dev=torch.zeros_like(beta_sum)
    beta_steps=0
    for i in range(calls):
        y=f(z)
        n=(y-z).norm(dim=1)
        best=torch.where((n<best_norm)[:,None],z,best)
        best_norm=torch.minimum(best_norm,n)
        xs,ys=(xs+[z])[-memory:],(ys+[y])[-memory:]
        if i+1==calls:
            break
        if len(xs)==1:
            proposal=y
        else:
            x,yy=torch.stack(xs,1),torch.stack(ys,1)
            r=yy-x
            if policy.startswith("absolute"):
                w=localized_weights(x,yy,f.sizes,"absolute")
            else:
                w=weights(r@r.mT)
            proposal=(w[...,None]*yy).sum(1)
            if policy.startswith("transport") or policy.startswith("fixed"):
                xbar=(w[...,None]*x).sum(1)
                rbar=(w[...,None]*r).sum(1)
                if policy.startswith("fixed"):
                    beta=torch.full_like(rbar[:,:1,None],0.5 if policy=="fixed05" else 1.5)
                    q=rbar.unsqueeze(-1)
                else:
                    q=branch_directions(rbar,f.sizes) if policy=="transport_branch" else rbar.unsqueeze(-1)
                    dx=(x[:,:-1]-x[:,-1:]).mT
                    dr=(r[:,:-1]-r[:,-1:]).mT
                    beta=transport_beta(dx,dr,q,rbar)
                proposal=xbar+(q@beta).squeeze(-1)
                beta_sum=beta_sum+beta.mean()
                beta_dev=beta_dev+(beta-1).abs().mean()
                beta_steps+=1
        finite=torch.isfinite(proposal).all(dim=1)
        if policy!="absolute_unbounded":
            radius=4*(y-z).norm(dim=1).clamp_min(1e-8)
            step=proposal-z
            step=step*(radius/step.norm(dim=1).clamp_min(1e-12)).clamp(max=1)[:,None]
            proposal=z+step
        z=torch.where(finite[:,None],proposal,y)
    stats=(float(beta_sum/max(beta_steps,1)) if beta_steps else 1.0,
           float(beta_dev/max(beta_steps,1)),beta_steps)
    return best,stats


def upstream_best_state(f,z,solver,calls,include_initial):
    # Run the actual upstream trajectory. Only change which evaluated
    # state is returned; the solver itself is untouched.
    best=z.clone()
    best_norm=torch.full((len(z),),torch.inf,device=z.device,dtype=z.dtype)
    index=0
    def trace(x):
        nonlocal best,best_norm,index
        y=f(x)
        if include_initial or index>=2:
            n=(y-x).norm(dim=1)
            best=torch.where((n<best_norm)[:,None],x,best)
            best_norm=torch.minimum(best_norm,n)
        index+=1
        return y
    solver(trace,z,max_iter=calls,tol=1e-3,stop_mode="abs")
    if index<3:
        raise RuntimeError("Insufficient upstream history")
    return best

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    p.add_argument("--checkpoint",type=Path,default=Path.home()/"Downloads"/"mdeq_cifar.pth")
    p.add_argument("--predictors",type=Path,default=Path("outputs/mdeq_learned/predictors.pt"))
    p.add_argument("--history-config",type=Path,default=Path("outputs/mdeq_history/config.json"))
    p.add_argument("--localized-config",type=Path,default=Path("outputs/mdeq_localized/config.json"))
    p.add_argument("--data",type=Path,default=None)
    p.add_argument("--out",type=Path,default=Path("outputs/mdeq_transport"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--limit",type=int,default=128)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--budgets",type=int,nargs="+",default=[10,20,40])
    a=p.parse_args()
    if not 1<=a.limit<=45776 or min(a.budgets)<8 or a.batch<1:
        p.error("Invalid sizes or budgets")
    a.upstream=a.upstream.resolve()
    a.checkpoint=a.checkpoint.resolve()
    source=json.loads(a.predictors.with_name("config.json").read_text())
    previous=json.loads(a.history_config.read_text())
    localized=json.loads(a.localized_config.read_text())
    sha=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    pred_sha=hashlib.sha256(a.predictors.read_bytes()).hexdigest()
    if source["checkpoint_sha256"]!=sha or source["upstream_revision"]!=REVISION or source["split"]!="train":
        raise RuntimeError("Predictor provenance mismatch")
    if previous["checkpoint_sha256"]!=sha or previous["predictors_sha256"]!=pred_sha or previous["upstream_revision"]!=REVISION:
        raise RuntimeError("History provenance mismatch")
    if localized["checkpoint_sha256"]!=sha or localized["predictors_sha256"]!=pred_sha or localized["upstream_revision"]!=REVISION:
        raise RuntimeError("Localized provenance mismatch")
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
    ids=perm[4224:4224+a.limit]
    if set(ids)&(set(source["fit_ids"])|set(source["eval_ids"])|set(previous["eval_ids"])|set(localized["eval_ids"])|set(perm[:128])):
        raise RuntimeError("Development cohort overlap")
    loader=DataLoader(Subset(data,ids),batch_size=a.batch,shuffle=False,num_workers=0)
    a.out.mkdir(parents=True,exist_ok=True)
    meta=dict(vars(a),upstream=str(a.upstream),checkpoint=str(a.checkpoint),predictors=str(a.predictors),
        history_config=str(a.history_config),localized_config=str(a.localized_config),data=str(root),out=str(a.out),upstream_revision=REVISION,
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
        stats=(1.0,0.0,0)
        if method.startswith("anderson"):
            state,_,_=anderson_solver(f,z,max_iter=budget-n-1,tol=1e-3,stop_mode="abs")
        elif method.startswith("upstream"):
            state=upstream_best_state(f,z,anderson_solver,budget-n-1,method=="upstream_allstate")
        elif method.startswith("history"):
            state=history_solver(f,z,budget-n-1,"history")
        else:
            policy=method.removesuffix("_zero")
            state,stats=controlled_solver(f,z,budget-n-1,policy)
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
