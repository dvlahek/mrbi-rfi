"""Fit cheap channelwise equilibrium predictors and test a geometric correction."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import torch

from experiments.mdeq_headroom import Map, load_reference, sync, choose, projected_step, metrics, reference_state, REVISION

METHODS = ("zero", "picard2", "scalar2", "learned1", "learned2",
           "learned2_picard3", "learned2_search", "learned2_geometry",
           "anderson_zero", "anderson_learned2")


def design(parts, scalar=False):
    if scalar:
        x = torch.stack(parts, dim=-1).reshape(-1, len(parts))
    else:
        x = torch.cat(parts, dim=1).permute(0, 2, 3, 1)
        x = x.reshape(-1, x.shape[-1])
    return torch.cat((x, torch.ones_like(x[:, :1])), dim=-1)


class Ridge:
    def __init__(self, scalar=False):
        self.scalar = scalar
        self.gram = None
        self.cross = None
        self.rows = 0

    def add(self, parts, target):
        x = design([v.cpu().double() for v in parts], self.scalar)
        y = target.cpu().double()
        y = y.reshape(-1, 1) if self.scalar else y.permute(0, 2, 3, 1).reshape(-1, y.shape[1])
        g, c = x.T @ x, x.T @ y
        self.gram = g if self.gram is None else self.gram + g
        self.cross = c if self.cross is None else self.cross + c
        self.rows += x.shape[0]

    def finish(self, device, ridge):
        if self.rows == 0:
            raise RuntimeError("No valid reference states available for fitting")
        scale = self.gram.diag()[:-1].mean().clamp_min(1e-12)
        regularizer = torch.eye(len(self.gram), dtype=self.gram.dtype) * ridge * scale
        regularizer[-1, -1] = 0
        coef = torch.linalg.solve(self.gram + regularizer, self.cross)
        if not torch.isfinite(coef).all():
            raise FloatingPointError("Nonfinite fitted coefficients")
        return coef.to(device=device, dtype=torch.float32)


def predict(parts, coef, scalar=False):
    if scalar:
        return (design(parts, True) @ coef).reshape_as(parts[0])
    b, c, h, w = parts[0].shape
    return (design(parts) @ coef).reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()


def fit(model, loader, reset_norm, solver, device, iterations, ridge):
    banks = {name: [Ridge(name=="scalar2") for _ in range(model.num_branches)]
             for name in ("scalar2", "learned1", "learned2")}
    valid_count = total = reference_calls = 0
    start = time.perf_counter()
    for i, (images, _) in enumerate(loader):
        images = images.to(device)
        z, ar, rr, calls = reference_state(model, images, reset_norm, solver, iterations)
        valid = torch.isfinite(z).all(dim=1) & torch.isfinite(ar) & (rr <= 1e-3)
        f = Map(model, images, reset_norm)
        x1 = f(f.zero)
        x2 = f(x1)
        aa, bb, yy = [f.unpack(v) for v in (x1,x2,z)]
        n = int(valid.sum())
        valid_count += n
        total += len(images)
        reference_calls += (calls+2)*len(images)
        if n:
            for j in range(len(aa)):
                for name, bank in banks.items():
                    features = [aa[j][valid]] if name=="learned1" else [aa[j][valid], bb[j][valid]]
                    bank[j].add(features, yy[j][valid])
        print(f"fit batch={i+1}/{len(loader)} valid={valid_count}/{total}", flush=True)
    coef = {name: [item.finish(device,ridge) for item in bank] for name,bank in banks.items()}
    sync(device)
    return coef, dict(fit_samples=total,fit_valid=valid_count,fit_map_sample_calls=reference_calls,
                      fit_seconds=time.perf_counter()-start)


def initialize(f, method, coef):
    if method in ("zero", "anderson_zero"):
        return f.zero
    x1 = f(f.zero)
    if method=="learned1":
        return f.pack([predict([v],c) for v,c in zip(f.unpack(x1),coef["learned1"])])
    x2 = f(x1)
    if method=="picard2":
        return x2
    key = "scalar2" if method=="scalar2" else "learned2"
    z = f.pack([predict([v,u],c,key=="scalar2") for v,u,c in zip(f.unpack(x1),f.unpack(x2),coef[key])])
    if method in ("scalar2","learned2","anderson_learned2"):
        return z
    if method=="learned2_picard3":
        for _ in range(3):
            z = f(z)
        return z
    r = z-f(z)
    q = -r
    h = 0.25
    probe = z+h*q
    rp = probe-f(probe)
    if method=="learned2_geometry":
        trial = z+projected_step(q.unsqueeze(-1),((rp-r)/h).unsqueeze(-1),r)
    elif method=="learned2_search":
        trial = z+0.75*q
    else:
        raise ValueError(method)
    rt = trial-f(trial)
    best, rb = choose(z,r,probe,rp)
    return choose(best,rb,trial,rt)[0]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    p.add_argument("--checkpoint",type=Path,default=Path.home()/"Downloads"/"mdeq_cifar.pth")
    p.add_argument("--data",type=Path,default=None)
    p.add_argument("--out",type=Path,default=Path("outputs/mdeq_learned"))
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--fit-limit",type=int,default=256)
    p.add_argument("--eval-limit",type=int,default=128)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--budgets",type=int,nargs="+",default=[10,14,20])
    p.add_argument("--reference-iterations",type=int,default=80)
    p.add_argument("--ridge",type=float,default=0.01)
    a=p.parse_args()
    if not 1<=a.fit_limit<=1024 or not 1<=a.eval_limit<=48848 or min(a.budgets)<8 or min(a.batch,a.reference_iterations)<1 or not 0<a.ridge<1:
        p.error("Invalid sizes, budgets or ridge")
    a.upstream=a.upstream.resolve()
    a.checkpoint=a.checkpoint.resolve()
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
    root=a.data or a.upstream/"deq-zoo"/"mdeq"/"mdeq_cifar"/"data"/"cifar10"
    data=CIFAR10(root=str(root),train=True,download=True,
        transform=Compose([ToTensor(),Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010))]))
    perm=torch.randperm(len(data),generator=torch.Generator().manual_seed(41591)).tolist()
    fit_ids=perm[128:128+a.fit_limit]
    eval_ids=perm[1152:1152+a.eval_limit]
    assert not set(fit_ids)&set(eval_ids) and not set(perm[:128])&(set(fit_ids)|set(eval_ids))
    fit_loader=DataLoader(Subset(data,fit_ids),batch_size=a.batch,shuffle=False,num_workers=0)
    eval_loader=DataLoader(Subset(data,eval_ids),batch_size=a.batch,shuffle=False,num_workers=0)
    a.out.mkdir(parents=True,exist_ok=True)
    coef,stats=fit(model,fit_loader,reset_norm,broyden,device,a.reference_iterations,a.ridge)
    torch.save({k:[v.cpu() for v in vs] for k,vs in coef.items()},a.out/"predictors.pt")
    meta=dict(vars(a),upstream=str(a.upstream),checkpoint=str(a.checkpoint),data=str(root),out=str(a.out),
        upstream_revision=REVISION,checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
        fit_ids=fit_ids,eval_ids=eval_ids,split="train",sample_seed=41591,**stats)
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    with (a.out/"eval.csv").open("w",newline="") as handle:
        writer=None
        for bi,(images,labels) in enumerate(eval_loader):
            images,labels=images.to(device),labels.to(device)
            if bi==0:
                for method in METHODS:
                    f=Map(model,images,reset_norm)
                    z=initialize(f,method,coef)
                    if method.startswith("anderson"):
                        anderson_solver(f,z,max_iter=3,tol=1e-3,stop_mode="abs")
                    else:
                        broyden(f,z,max_iter=2,tol=1e-3,stop_mode="abs",ls=False)
                sync(device)
            for budget in a.budgets:
                order=METHODS[bi%len(METHODS):]+METHODS[:bi%len(METHODS)]
                for method in order:
                    sync(device)
                    start=time.perf_counter()
                    f=Map(model,images,reset_norm)
                    z=initialize(f,method,coef)
                    n=f.calls
                    if method.startswith("anderson"):
                        state,_,_=anderson_solver(f,z,max_iter=budget-n-1,tol=1e-3,stop_mode="abs")
                    else:
                        state,_,_=broyden(f,z,max_iter=budget-n-2,tol=1e-3,stop_mode="abs",ls=False)
                    ar,rr=metrics(f,state)
                    pred=model.decode(f.unpack(state)).argmax(dim=1)
                    sync(device)
                    elapsed=time.perf_counter()-start
                    if f.calls>budget or not torch.isfinite(ar).all() or not torch.isfinite(rr).all():
                        raise RuntimeError(f"Invalid result for {method} at budget {budget}")
                    for j,(aa,rel,pp,yy) in enumerate(zip(ar.tolist(),rr.tolist(),pred.tolist(),labels.tolist())):
                        row=dict(batch=bi,sample=eval_ids[bi*a.batch+j],method=method,budget=budget,
                            init_map_calls=n,solver_map_calls=f.calls-n-1,final_check_calls=1,total_map_calls=f.calls,
                            abs_residual=aa,rel_residual=rel,success_abs=int(aa<=1e-3),
                            success_rel=int(rel<=1e-3),prediction=pp,target=yy,correct=int(pp==yy),batch_seconds=elapsed)
                        if writer is None:
                            writer=csv.DictWriter(handle,fieldnames=row.keys())
                            writer.writeheader()
                        writer.writerow(row)
            handle.flush()
            print(f"evaluation batch={bi+1}/{len(eval_loader)}",flush=True)
    print(a.out)


if __name__=="__main__":
    main()
