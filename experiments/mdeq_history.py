"""Multiscale residual-history mixing without additional map probes."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import torch

from experiments.mdeq_headroom import Map, load_reference, sync, metrics, REVISION
from experiments.mdeq_learned import initialize

METHODS = ("broyden_zero", "anderson_zero", "anderson_learned",
           "history_zero", "history_learned", "balanced_zero", "balanced_learned",
           "branch_zero", "branch_learned")


def weights(gram, ridge=1e-4):
    m = gram.shape[-1]
    eye = torch.eye(m, dtype=gram.dtype, device=gram.device)
    scale = gram.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    w, info = torch.linalg.solve_ex(gram + (ridge*scale)[..., None, None]*eye,
                                    torch.ones_like(gram[..., :1]))
    denom = w.sum(-2, keepdim=True)
    good = (info == 0) & torch.isfinite(w).all(dim=(-2,-1)) & (denom[...,0,0] > 1e-12)
    out = w / denom.clamp_min(1e-12)
    fallback = torch.zeros_like(out)
    fallback[..., -1, 0] = 1
    return torch.where(good[...,None,None],out,fallback).squeeze(-1)


def mix(xs, fs, sizes, policy, blend=0.5):
    x, y = torch.stack(xs,dim=1), torch.stack(fs,dim=1)
    r = y-x
    g = r @ r.mT
    if policy == "history":
        w = weights(g)
        return (w[...,None]*y).sum(1)
    rs = r.split(sizes,dim=-1)
    grams = torch.stack([p@p.mT for p in rs],dim=1)
    scale = grams.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-12)
    normalized = grams / scale[...,None,None]
    shared = weights(normalized.mean(1))
    if policy == "balanced":
        return (shared[...,None]*y).sum(1)
    if policy != "branch":
        raise ValueError(policy)
    local = weights(normalized)
    w = (1-blend)*shared[:,None,:]+blend*local
    return torch.cat([(w[:,j,:,None]*p).sum(1) for j,p in enumerate(y.split(sizes,dim=-1))],dim=-1)


@torch.no_grad()
def history_solver(f, z, calls, policy, memory=6):
    xs, fs = [], []
    best = z.clone()
    best_norm = torch.full((len(z),),torch.inf,device=z.device,dtype=z.dtype)
    for i in range(calls):
        y = f(z)
        norm = (y-z).norm(dim=1)
        good = norm < best_norm
        best = torch.where(good[:,None],z,best)
        best_norm = torch.minimum(best_norm,norm)
        xs,fs = (xs+[z])[-memory:],(fs+[y])[-memory:]
        if i+1 == calls:
            break
        proposal = mix(xs,fs,f.sizes,policy) if len(xs)>1 else y
        # Identical safeguard for every history policy.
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
    p.add_argument("--data",type=Path,default=None)
    p.add_argument("--out",type=Path,default=Path("outputs/mdeq_history"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--limit",type=int,default=128)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--budgets",type=int,nargs="+",default=[10,14,20,32,40])
    a=p.parse_args()
    if not 1<=a.limit<=47824 or min(a.budgets)<8 or a.batch<1:
        p.error("Invalid sizes or budgets")
    a.upstream=a.upstream.resolve()
    a.checkpoint=a.checkpoint.resolve()
    source=json.loads(a.predictors.with_name("config.json").read_text())
    sha=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    if source["checkpoint_sha256"]!=sha or source["upstream_revision"]!=REVISION or source["split"]!="train":
        raise RuntimeError("Predictor provenance mismatch")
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
    ids=perm[2176:2176+a.limit]
    if set(ids)&(set(source["fit_ids"])|set(source["eval_ids"])|set(perm[:128])):
        raise RuntimeError("Development cohort overlap")
    loader=DataLoader(Subset(data,ids),batch_size=a.batch,shuffle=False,num_workers=0)
    a.out.mkdir(parents=True,exist_ok=True)
    meta=dict(vars(a),upstream=str(a.upstream),checkpoint=str(a.checkpoint),predictors=str(a.predictors),
        data=str(root),out=str(a.out),upstream_revision=REVISION,checkpoint_sha256=sha,
        predictors_sha256=hashlib.sha256(a.predictors.read_bytes()).hexdigest(),eval_ids=ids,
        torch_version=str(torch.__version__),split="train",sample_seed=41591)
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    def run(images,method,budget):
        f=Map(model,images,reset_norm)
        policy,init=method.split("_")
        z=initialize(f,"learned2" if init=="learned" else "zero",coef)
        n=f.calls
        if policy=="broyden":
            state,_,_=broyden(f,z,max_iter=budget-n-2,tol=1e-3,stop_mode="abs",ls=False)
        elif policy=="anderson":
            state,_,_=anderson_solver(f,z,max_iter=budget-n-1,tol=1e-3,stop_mode="abs")
        else:
            state=history_solver(f,z,budget-n-1,policy)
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
