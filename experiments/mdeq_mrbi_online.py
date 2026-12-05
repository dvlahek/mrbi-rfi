"""Budgeted online multiscale residual refinement of frozen RFI starts."""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch

from experiments.mdeq_amrbi import sha, update
from experiments.mdeq_headroom import Map, load_reference, metrics, sync, REVISION
from experiments.mdeq_feedback import one_call
from experiments.mdeq_confirm import init, FROZEN_CHECKPOINT, FROZEN_PREDICTOR, FROZEN_FEEDBACK
from experiments.mdeq_target import MATCHED_SHA
from experiments.mdeq_transport import controlled_solver

METHODS=("zero","learned2","matched_local","rfi","rfi_restart",
         "rfi_single_small","rfi_single_large","rfi_multi","rfi_trials",
         "rfi_gated_multi","rfi_gated_trials")
BUDGETS=(14,20,40)
SCALES=(0.5,1.0)
GATE=0.8
SEED=40321
DEV_OFFSET=10368
DEV_LIMIT=128


def directions(r, correction):
    """Two orthogonal directions, each of residual norm; zero if degenerate."""
    n=r.norm(dim=1,keepdim=True)
    u=r/n.clamp_min(1e-12)
    v=correction-(correction*u).sum(dim=1,keepdim=True)*u
    vn=v.norm(dim=1,keepdim=True)
    valid=vn>1e-6*correction.norm(dim=1,keepdim=True).clamp_min(1e-12)
    v=torch.where(valid,v/vn.clamp_min(1e-12),torch.zeros_like(v))
    return torch.stack((r,n*v),dim=1)


def candidate_step(r, u, slopes):
    """Solve regularized residual model F(z)+J(z)U*w, F(z)=-r."""
    gram=slopes@slopes.mT
    rhs=(slopes@r.unsqueeze(-1))
    reg=1e-4*gram.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-12)
    w,info=torch.linalg.solve_ex(gram+reg[:,None,None]*torch.eye(2,device=r.device,dtype=r.dtype),rhs)
    step=(w.transpose(1,2)@u).squeeze(1)
    finite=(info==0)&torch.isfinite(step).all(dim=1)
    radius=2*r.norm(dim=1,keepdim=True)
    step=step*(radius/step.norm(dim=1,keepdim=True).clamp_min(1e-12)).clamp(max=1)
    return torch.where(finite[:,None],step,torch.zeros_like(step))


def refine(f,z,y,correction,scales,trial_only=False):
    """Use one-sided secants sharing F(z); retain all actually evaluated states."""
    r=y-z
    best=z
    bestnorm=r.norm(dim=1)
    u=directions(r,correction)
    slopes=[]
    for j in range(2):
        accum=torch.zeros_like(z)
        for a in scales:
            p=z+a*u[:,j]
            fp=f(p)
            residual=p-fp
            n=residual.norm(dim=1)
            take=torch.isfinite(n)&(n<bestnorm)
            best=torch.where(take[:,None],p,best)
            bestnorm=torch.where(take,n,bestnorm)
            accum=accum+(residual+r)/a
        slopes.append(accum/len(scales))
    if trial_only:
        proposal=best
    else:
        proposal=z+candidate_step(r,u,torch.stack(slopes,dim=1))
    return proposal,best,bestnorm


@torch.no_grad()
def run_policy(f,method,budget,coef,new):
    probes=0
    gate_ratio=-1.0
    activated=0
    if method in ("zero","learned2","matched_local","rfi"):
        z=init(f,"feedback_cross" if method=="rfi" else method,coef,new)
        n=f.calls
        state,_=controlled_solver(f,z,budget-f.calls-1,"fixed05")
        ar,rr=metrics(f,state)
        return state,ar,rr,n,probes,0,gate_ratio,activated
    # All modified policies use exactly the same RFI state and evaluated preflight.
    _,zhat=one_call(f,coef)
    r0=f(zhat)-zhat
    z=zhat+update(f,r0,new["feedback_cross"])
    n=f.calls
    y=f(z)
    r=y-z
    if len(z)!=1:
        raise ValueError("Individual gate requires batch size one")
    gate_ratio=float((r.norm(dim=1)/r0.norm(dim=1).clamp_min(1e-12)).item())
    best,bestnorm=z,r.norm(dim=1)
    do_refine=method!="rfi_restart" and (not method.startswith("rfi_gated") or gate_ratio>=GATE)
    if do_refine:
        scales=(SCALES[0],) if method=="rfi_single_small" else ((SCALES[1],) if method=="rfi_single_large" else SCALES)
        before=f.calls
        proposal,best,bestnorm=refine(f,z,y,update(f,r,new["feedback_cross"]),scales,"trials" in method)
        probes=f.calls-before
        activated=1
    else:
        proposal=y
    # Ordinary Anderson continuation with all remaining evaluations.
    allowance=budget-f.calls-2
    if allowance<1:
        raise RuntimeError("Insufficient solve budget")
    state,_=controlled_solver(f,proposal,allowance,"fixed05")
    # Compare verified downstream state to the best actual preflight/probe.
    state_norm=(f(state)-state).norm(dim=1)
    state=torch.where((torch.isfinite(state_norm)&(state_norm<bestnorm))[:,None],state,best)
    ar,rr=metrics(f,state)
    return state,ar,rr,n,probes,2,gate_ratio,activated


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    p.add_argument("--checkpoint",type=Path,default=Path.home()/"Downloads"/"mdeq_cifar.pth")
    p.add_argument("--data",type=Path,default=None)
    p.add_argument("--out",type=Path,default=Path("outputs/mdeq_mrbi_online_dev"))
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if any((a.out/k).exists() for k in ("config.json","eval.csv")):
        raise FileExistsError("Use a new output directory")
    paths=[a.checkpoint,Path("outputs/mdeq_learned/predictors.pt"),
           Path("outputs/mdeq_feedback/feedback.pt"),Path("outputs/mdeq_confirm_test/matched_local.pt")]
    hashes=[sha(v) for v in paths]
    if hashes!=[FROZEN_CHECKPOINT,FROZEN_PREDICTOR,FROZEN_FEEDBACK,MATCHED_SHA]:
        raise RuntimeError("Frozen CIFAR artifact mismatch")
    old=json.loads(Path("outputs/mdeq_learned/config.json").read_text())
    fit_ids=old["fit_ids"]
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark=False
    device=torch.device(a.device)
    model,reset_norm,_=load_reference(a.upstream.resolve(),a.checkpoint.resolve(),device)
    model.requires_grad_(False)
    coef=torch.load(paths[1],map_location=device,weights_only=True)
    new=torch.load(paths[2],map_location=device,weights_only=True)
    new["matched_local"]=torch.load(paths[3],map_location=device,weights_only=True)
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import Compose,Normalize,ToTensor
    from torch.utils.data import DataLoader,Subset
    root=a.data or a.upstream.resolve()/"deq-zoo"/"mdeq"/"mdeq_cifar"/"data"/"cifar10"
    train=CIFAR10(str(root),train=True,download=True,
        transform=Compose([ToTensor(),Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010))]))
    perm=torch.randperm(len(train),generator=torch.Generator().manual_seed(41591)).tolist()
    ids=perm[DEV_OFFSET:DEV_OFFSET+DEV_LIMIT]
    if fit_ids!=perm[128:384]:
        raise RuntimeError("Fitting cohort mismatch")
    for folder,offset in (("mdeq_amrbi_dev",8320),("mdeq_amrbi_aligned_dev",9344)):
        prev=json.loads((Path("outputs")/folder/"config.json").read_text())
        if prev["eval_ids"]!=perm[offset:offset+256] or set(ids)&set(prev["eval_ids"]):
            raise RuntimeError("Previous development cohort mismatch")
    meta=dict(upstream_revision=REVISION,hashes=hashes,fit_ids=fit_ids,eval_ids=ids,
        eval_split="train_dev",dev_offset=DEV_OFFSET,dev_seed=41591,batch=1,
        methods=METHODS,budgets=BUDGETS,scales=SCALES,gate_ratio_threshold=GATE,
        fit_performed=False,primary_budget=20,primary_candidate="rfi_gated_multi",
        primary_controls=["rfi","matched_local","rfi_single_small","rfi_single_large","rfi_gated_trials"],
        selection="development only; require at least 1 percent lower mean residual than all primary controls before independent test",
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None)
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")

    def run(images,method,budget):
        f=Map(model,images,reset_norm)
        z,ar,rr,n,probes,checks,ratio,active=run_policy(f,method,budget,coef,new)
        logits=model.decode(f.unpack(z))
        solver_calls=f.calls-n-probes-checks-1
        if f.calls!=budget or solver_calls<1 or not torch.isfinite(rr).all() or not torch.isfinite(ar).all() or not torch.isfinite(logits).all():
            raise RuntimeError(f"Budget or finite-output failure: {method}")
        return ar,rr,logits.argmax(dim=1),n,probes,checks,solver_calls,ratio,active

    combos=[(m,b) for m in METHODS for b in BUDGETS]
    with (a.out/"eval.csv").open("w",newline="") as handle:
        writer=None
        for bi,(images,labels) in enumerate(DataLoader(Subset(train,ids),batch_size=1,shuffle=False,num_workers=0)):
            images,labels=images.to(device),labels.to(device)
            if bi==0:
                for m in METHODS:
                    run(images,m,20)
            order=list(combos)
            random.Random(SEED+bi).shuffle(order)
            for m,b in order:
                sync(device)
                start=time.perf_counter()
                ar,rr,pred,n,probes,checks,solver_calls,ratio,active=run(images,m,b)
                sync(device)
                elapsed=time.perf_counter()-start
                row=dict(sample=ids[bi],batch=bi,method=m,budget=b,total_map_calls=b,
                    init_map_calls=n,probe_map_calls=probes,preflight_selection_calls=checks,
                    solver_map_calls=solver_calls,final_check_calls=1,gate_ratio=ratio,activated=active,
                    abs_residual=float(ar[0]),rel_residual=float(rr[0]),success_rel=int(rr[0]<=1e-3),
                    prediction=int(pred[0]),target=int(labels[0]),correct=int(pred[0]==labels[0]),batch_seconds=elapsed)
                if writer is None:
                    writer=csv.DictWriter(handle,fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
            handle.flush()
            print(f"eval {bi+1}/{len(ids)}",flush=True)


if __name__=="__main__":
    main()
