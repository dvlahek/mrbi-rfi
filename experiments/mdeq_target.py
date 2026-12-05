"""Frozen CIFAR-10 initializers: repeated, capped time-to-relative-tolerance."""
import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import torch

from experiments.mdeq_headroom import Map, load_reference, metrics, sync, REVISION
from experiments.mdeq_confirm import init, FROZEN_CHECKPOINT, FROZEN_PREDICTOR, FROZEN_FEEDBACK
from experiments.mdeq_transport import controlled_solver

MATCHED_SHA = "4e928fb73a832af609d6ed090f085d0dcaf79fe373ed071137fc4ad504e9bbcc"
METHODS = ("zero", "learned2", "matched_local", "feedback_cross")
SOLVERS = ("broyden", "anderson05")
# Dvije tolerancije, isti kriterij za sve inicijalizacije.
TARGETS = (0.01, 0.001)


class ReachedTarget(Exception):
    pass


class TargetMap:
    """Track actually evaluated states, choosing minimum relative residual."""
    def __init__(self, f, target):
        self.f = f
        self.sizes = f.sizes
        self.target = target
        self.best = None
        self.best_relative = None
        self.first_hit = None

    def __call__(self, z):
        y = self.f(z)
        rr = (y-z).norm(dim=1)/y.norm(dim=1).clamp_min(1e-9)
        rr = torch.where(torch.isfinite(rr), rr, torch.full_like(rr, torch.inf))
        if self.best is None:
            self.best = z.clone()
            self.best_relative = torch.full_like(rr, torch.inf)
            self.first_hit = torch.zeros_like(rr, dtype=torch.long)
        improved = rr < self.best_relative
        self.best = torch.where(improved[:,None], z, self.best)
        self.best_relative = torch.minimum(rr, self.best_relative)
        hit = (self.first_hit == 0) & (rr <= self.target)
        self.first_hit = torch.where(hit, self.f.calls, self.first_hit)
        if bool((self.first_hit > 0).all()):
            raise ReachedTarget
        return y


def solve_target(f, z, solver, broyden, budget, target):
    monitor = TargetMap(f, target)
    # Reserve one independent final evaluation. Initializer calls count.
    allowance = budget-f.calls-1
    if allowance < 3:
        raise ValueError("Insufficient map budget")
    try:
        if solver == "broyden":
            broyden(monitor, z, max_iter=allowance-1, tol=0.0, stop_mode="rel", ls=False)
        elif solver == "anderson05":
            controlled_solver(monitor,z,allowance,"fixed05")
        else:
            raise ValueError(solver)
    except ReachedTarget:
        pass
    if monitor.best is None or f.calls >= budget:
        raise RuntimeError("Missing monitored state or exceeded budget before verification")
    return monitor.best, monitor.first_hit


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    p.add_argument("--checkpoint",type=Path,default=Path.home()/"Downloads"/"mdeq_cifar.pth")
    p.add_argument("--predictors",type=Path,default=Path("outputs/mdeq_learned/predictors.pt"))
    p.add_argument("--feedback",type=Path,default=Path("outputs/mdeq_feedback/feedback.pt"))
    p.add_argument("--matched",type=Path,default=Path("outputs/mdeq_confirm_test/matched_local.pt"))
    p.add_argument("--confirm-config",type=Path,default=Path("outputs/mdeq_confirm_test/config.json"))
    p.add_argument("--data",type=Path,default=None)
    p.add_argument("--out",type=Path,default=Path("outputs/mdeq_target"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--limit",type=int,default=256)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--budget",type=int,default=64)
    a=p.parse_args()
    if not 1<=a.limit<=9000 or min(a.batch,a.repeats)<1 or a.budget<8:
        p.error("Invalid sizes")
    a.upstream=a.upstream.resolve()
    paths=[a.checkpoint,a.predictors,a.feedback,a.matched]
    hashes=[hashlib.sha256(v.read_bytes()).hexdigest() for v in paths]
    if hashes!=[FROZEN_CHECKPOINT,FROZEN_PREDICTOR,FROZEN_FEEDBACK,MATCHED_SHA]:
        raise RuntimeError("Frozen weights mismatch")
    conf=json.loads(a.confirm_config.read_text())
    if conf["eval_split"]!="test" or len(set(conf["eval_ids"]))!=1000 or conf["matched_local_sha256"]!=MATCHED_SHA:
        raise RuntimeError("Confirmation cohort mismatch")
    device=torch.device(a.device)
    torch.manual_seed(3241)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark=False
    model,reset_norm,broyden=load_reference(a.upstream,a.checkpoint.resolve(),device)
    coef=torch.load(a.predictors,map_location=device,weights_only=True)
    new=torch.load(a.feedback,map_location=device,weights_only=True)
    new["matched_local"]=torch.load(a.matched,map_location=device,weights_only=True)
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import Compose,Normalize,ToTensor
    from torch.utils.data import DataLoader,Subset
    root=a.data or a.upstream/"deq-zoo"/"mdeq"/"mdeq_cifar"/"data"/"cifar10"
    data=CIFAR10(root=str(root),train=False,download=True,
        transform=Compose([ToTensor(),Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010))]))
    perm=torch.randperm(len(data),generator=torch.Generator().manual_seed(97153)).tolist()
    if set(perm[:1000])!=set(conf["eval_ids"]):
        raise RuntimeError("Expected the original fixed test permutation")
    ids=perm[1000:1000+a.limit]
    loader=DataLoader(Subset(data,ids),batch_size=a.batch,shuffle=False,num_workers=0)
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/"eval.csv").exists():
        raise FileExistsError("Use a new output directory")
    meta={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    meta.update(dict(upstream_revision=REVISION,hashes=hashes,eval_ids=ids,eval_split="test",
        excluded_confirm_ids=conf["eval_ids"],methods=METHODS,solvers=SOLVERS,targets=TARGETS,
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None))
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")

    def run(images,method,solver,target):
        f=Map(model,images,reset_norm)
        z=init(f,method,coef,new)
        n=f.calls
        state,hit=solve_target(f,z,solver,broyden,a.budget,target)
        ar,rr=metrics(f,state)
        pred=model.decode(f.unpack(state)).argmax(dim=1)
        if f.calls>a.budget or not torch.isfinite(rr).all():
            raise RuntimeError("Invalid budget or residual")
        return f.calls,n,ar,rr,pred,hit

    combos=[(m,s,t) for m in METHODS for s in SOLVERS for t in TARGETS]
    with (a.out/"eval.csv").open("w",newline="") as handle:
        writer=None
        for bi,(images,labels) in enumerate(loader):
            images,labels=images.to(device),labels.to(device)
            if bi==0:
                for method,solver,target in combos:
                    run(images,method,solver,target)
                sync(device)
            for repeat in range(a.repeats):
                order=list(combos)
                random.Random(97153+1009*bi+repeat).shuffle(order)
                for method,solver,target in order:
                    sync(device)
                    start=time.perf_counter()
                    calls,n,ar,rr,pred,hit=run(images,method,solver,target)
                    sync(device)
                    elapsed=time.perf_counter()-start
                    batch_success=int(bool((rr<=target).all()))
                    for j,(aa,rel,pp,yy,hh) in enumerate(zip(ar.tolist(),rr.tolist(),pred.tolist(),labels.tolist(),hit.tolist())):
                        row=dict(batch=bi,repeat=repeat,sample=ids[bi*a.batch+j],method=method,solver=solver,
                            target_relative=target,budget=a.budget,total_map_calls=calls,init_map_calls=n,
                            solver_map_calls=calls-n-1,final_check_calls=1,first_hit_call=hh,
                            abs_residual=aa,rel_residual=rel,success=int(rel<=target),batch_success=batch_success,
                            prediction=pp,target=yy,correct=int(pp==yy),batch_seconds=elapsed)
                        if writer is None:
                            writer=csv.DictWriter(handle,fieldnames=row.keys())
                            writer.writeheader()
                        writer.writerow(row)
            handle.flush()
            print(f"batch={bi+1}/{len(loader)}",flush=True)
    print(a.out)


if __name__=="__main__":
    main()
