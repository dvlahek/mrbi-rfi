"""Train a CIFAR-10 MDEQ from random weights with a common warm-up."""

import argparse
import copy
import csv
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.mdeq_headroom import Map, metrics, sync, REVISION
from experiments.mdeq_training import (
    METHODS, calibrate, solve_forward, validate, write_rows,
    REFERENCE_TOL, REFERENCE_LIMIT, RIDGE, PHANTOM_STEPS, TAU,
)

SPLIT_SEED = 70439

def build_model(root, device):
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise RuntimeError(f"Expected pinned upstream revision {REVISION}, got {revision}")
    if subprocess.check_output(["git", "-C", str(root), "diff", "HEAD", "--", "torchdeq", "deq-zoo/mdeq"], text=True).strip():
        raise RuntimeError("Upstream tracked source differs from the pinned revision")
    folder = root / "deq-zoo" / "mdeq" / "mdeq_cifar"
    sys.path[:0] = [str(root), str(folder), str(folder / "mdeq")]
    from config import config
    from models.mdeq import get_cls_net
    from torchdeq.utils import add_deq_args
    from torchdeq.norm import reset_norm
    from torchdeq.solver.broyden import broyden_solver

    parser = argparse.ArgumentParser()
    add_deq_args(parser)
    args = parser.parse_args(["--norm_type", "weight_norm", "--f_solver", "broyden",
                              "--f_max_iter", "18", "--grad", "5", "--tau", "0.7"])
    cfg = config.clone()
    cfg.defrost()
    cfg.merge_from_file(str(folder / "configs" / "large.yaml"))
    cfg.freeze()
    model = get_cls_net(cfg, args).to(device)
    return model, reset_norm, broyden_solver


def training_step(model, images, labels, optimizer, reset_norm, broyden,
                  method, coeff, budget, target):
    optimizer.zero_grad(set_to_none=True)
    # Map mora nastati izvan no_grad zbog gradijenta kodera i normalizacije težina.
    f = Map(model,images,reset_norm)
    z,rr,init_calls = solve_forward(f,method,coeff,broyden,budget,target)
    solve_calls = f.calls
    for _ in range(PHANTOM_STEPS):
        z = z+TAU*(f(z)-z)
    logits = model.decode(f.unpack(z))
    with torch.no_grad():
        _,post = metrics(f,z.detach())
    if not torch.isfinite(post).all() or not torch.isfinite(logits).all():
        raise FloatingPointError("Nonfinite tracked forward state")
    loss = F.cross_entropy(logits,labels)
    loss.backward()
    for module in (model.downsample,model.full_stage,model.classifier):
        if not any(p.grad is not None and bool(p.grad.detach().abs().max()>0)
                   for p in module.parameters() if p.requires_grad):
            raise RuntimeError("Missing or zero gradient in a trainable model component")
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
    optimizer.step()
    if f.calls!=solve_calls+PHANTOM_STEPS+1:
        raise RuntimeError("Incorrect tracked-forward evaluation count")
    return dict(loss=float(loss.detach()), correct=int((logits.argmax(1)==labels).sum()),
                solve_nfe=solve_calls, init_nfe=init_calls, total_nfe=f.calls,
                solve_rr_sum=float(rr.sum()), post_rr_sum=float(post.sum()),
                solve_success=int((rr<=REFERENCE_TOL).sum()),
                post_success=int((post<=REFERENCE_TOL).sum()),
                target_success=int((rr<=(target if target is not None else REFERENCE_TOL)).sum()),
                target_batch_success=int((rr<=(target if target is not None else REFERENCE_TOL)).all()),
                grad_norm=float(grad_norm))



def run_epoch(model, loader, optimizer, reset_norm, broyden, device,
              method, coeff, budget, target, phase, epoch, out):
    rows = []
    sync(device)
    start = time.perf_counter()
    try:
        for bi,(images,labels) in enumerate(loader):
            images,labels = images.to(device),labels.to(device)
            stat = training_step(model,images,labels,optimizer,reset_norm,broyden,
                                 method,coeff,budget,target)
            rows.append(dict(phase=phase,method=method,epoch=epoch,batch=bi,
                             samples=len(labels),**stat))
            if bi%64==0:
                print(f"{phase} {method} epoch={epoch} batch={bi} loss={stat['loss']:.4f}",
                      flush=True)
    finally:
        sync(device)
        seconds = time.perf_counter()-start
        write_rows(out/"steps.csv",rows)
    n = sum(r["samples"] for r in rows)
    if n==0:
        raise RuntimeError("Empty epoch")
    return dict(train_seconds=seconds,
                train_nfe=sum(r["total_nfe"]*r["samples"] for r in rows),
                train_accuracy=sum(r["correct"] for r in rows)/n,
                train_loss=sum(r["loss"]*r["samples"] for r in rows)/n,
                solve_rr=sum(r["solve_rr_sum"] for r in rows)/n,
                post_rr=sum(r["post_rr_sum"] for r in rows)/n,
                solve_success=sum(r["solve_success"] for r in rows)/n,
                post_success=sum(r["post_success"] for r in rows)/n,
                target_success=sum(r["target_success"] for r in rows)/n,
                target_batch_success=sum(r["target_batch_success"] for r in rows)/len(rows),
                mean_solve_nfe=sum(r["solve_nfe"]*r["samples"] for r in rows)/n)


def validation_stats(model,loader,ids,reset_norm,broyden,device,method,coeff,budget,
                     phase,epoch,owner,policy,out):
    model.eval()
    rows,seconds = validate(model,loader,ids,reset_norm,broyden,device,method,coeff,budget)
    write_rows(out/"validation.csv",[dict(phase=phase,method=owner,epoch=epoch,
                                         policy=policy,**r) for r in rows])
    return dict(accuracy=sum(r["correct"] for r in rows)/len(rows),
                residual=sum(r["rel_residual"] for r in rows)/len(rows),
                seconds=seconds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    p.add_argument("--data",type=Path,default=None)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--train-limit",type=int,default=4096)
    p.add_argument("--fit-limit",type=int,default=64)
    p.add_argument("--val-limit",type=int,default=512)
    p.add_argument("--warmup-epochs",type=int,default=2)
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--warmup-budget",type=int,default=40)
    p.add_argument("--solve-budget",type=int,default=32)
    p.add_argument("--common-budget",type=int,default=80)
    p.add_argument("--target",type=float,default=0.01)
    p.add_argument("--fixed-budget",action="store_true")
    p.add_argument("--refit-every",type=int,default=2)
    p.add_argument("--lr",type=float,default=3e-4)
    a = p.parse_args()
    if (min(a.train_limit,a.fit_limit,a.val_limit,a.warmup_epochs,a.epochs,a.refit_every)<1
        or a.batch<2 or a.train_limit%a.batch
        or a.train_limit+a.fit_limit+a.val_limit>50000
        or min(a.warmup_budget,a.solve_budget,a.common_budget)<8
        or a.lr<=0 or a.target<=0 or len(set(a.methods))!=len(a.methods)):
        p.error("Invalid sizes, budgets or training parameters; training size must be divisible by batch")
    device = torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark=False
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import Compose,Normalize,ToTensor
    from torch.utils.data import DataLoader,Subset
    root = a.data or a.upstream.resolve()/"deq-zoo"/"mdeq"/"mdeq_cifar"/"data"/"cifar10"
    data = CIFAR10(str(root),train=True,download=True,transform=Compose([
        ToTensor(),Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010))]))
    perm = torch.randperm(len(data),generator=torch.Generator().manual_seed(SPLIT_SEED)).tolist()
    fit_ids = perm[:a.fit_limit]
    val_ids = perm[a.fit_limit:a.fit_limit+a.val_limit]
    train_ids = perm[a.fit_limit+a.val_limit:a.fit_limit+a.val_limit+a.train_limit]
    assert len(set(fit_ids+val_ids+train_ids))==len(fit_ids+val_ids+train_ids)
    def loader(ids):
        return DataLoader(Subset(data,ids),batch_size=a.batch,shuffle=False,num_workers=0)
    def train_loader(epoch):
        order = torch.randperm(len(train_ids),generator=torch.Generator().manual_seed(
            100003*a.seed+epoch)).tolist()
        return loader([train_ids[i] for i in order])
    fit_loader,val_loader = loader(fit_ids),loader(val_ids)
    order = list(a.methods)
    random.Random(a.seed).shuffle(order)
    target = None if a.fixed_budget else a.target
    a.out.mkdir(parents=True,exist_ok=False)
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    config.update(upstream_revision=REVISION,split_seed=SPLIT_SEED,fit_ids=fit_ids,val_ids=val_ids,
                  train_ids=train_ids,method_order=order,initialization="random, no pretrained weights",
                  train_target=target,reference_limit=REFERENCE_LIMIT,ridge=RIDGE,
                  phantom_steps=PHANTOM_STEPS,tau=TAU,
                  normalization="warm-up: encoder/head train BN; implicit stage eval; continuation: frozen running statistics, all parameters trainable",
                  optimizer="AdamW, weight_decay=0.0001, clip_grad_norm=1; common optimizer state restored",
                  torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                  completed=False)
    (a.out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    model,reset_norm,broyden = build_model(a.upstream.resolve(),device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    warm_seconds,warm_nfe = 0.0,0
    nofit = dict(fit_samples=0,fit_valid=0,fit_nfe=0,fit_seconds=0.0)
    for epoch in range(1,a.warmup_epochs+1):
        try:
            model.train()
            # Fiksiramo ponašanje implicitnog operatora unutar jednog rješavanja.
            model.full_stage.eval()
            stat = run_epoch(model,train_loader(epoch),optimizer,reset_norm,broyden,device,
                             "zero",{},a.warmup_budget,None,"warmup",epoch,a.out)
            warm_seconds += stat["train_seconds"]
            warm_nfe += stat["train_nfe"]
            v = validation_stats(model,val_loader,val_ids,reset_norm,broyden,device,
                                 "zero",{},a.common_budget,"warmup",epoch,"zero","common_zero",a.out)
            row = dict(epoch=epoch,seed=a.seed,**stat,**nofit,
                       total_train_seconds=warm_seconds,total_train_nfe=warm_nfe,
                       common_accuracy=v["accuracy"],common_residual=v["residual"],
                       common_seconds=v["seconds"])
            write_rows(a.out/"warmup.csv",[row])
            print(row,flush=True)
        except Exception as exc:
            write_rows(a.out/"failures.csv",[dict(phase="warmup",method="zero",epoch=epoch,error=repr(exc))])
            raise
    shared = a.out/"warmup.pt"
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),seed=a.seed),shared)
    config.update(warmup_sha256=hashlib.sha256(shared.read_bytes()).hexdigest(),
                  warmup_seconds=warm_seconds,warmup_nfe=warm_nfe)
    (a.out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    del optimizer,model
    if device.type=="cuda":
        torch.cuda.empty_cache()
    initial = torch.load(shared,map_location="cpu",weights_only=True)
    for method in order:
        epoch = 0
        try:
            torch.manual_seed(a.seed)
            model,reset_norm,broyden = build_model(a.upstream.resolve(),device)
            model.load_state_dict(initial["model"],strict=True)
            optimizer = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
            optimizer.load_state_dict(copy.deepcopy(initial["optimizer"]))
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(True)
            coeff = {}
            total_time,total_nfe = warm_seconds,warm_nfe
            refit_epoch = 0
            for epoch in range(1,a.epochs+1):
                if method!="zero" and (epoch-1)%a.refit_every==0:
                    coeff,fit = calibrate(model,fit_loader,reset_norm,broyden,device,method)
                    refit_epoch = epoch
                else:
                    fit = nofit.copy()
                total_time += fit["fit_seconds"]
                total_nfe += fit["fit_nfe"]
                if epoch==1:
                    validation_stats(model,val_loader,val_ids,reset_norm,broyden,device,
                                     method,coeff,a.solve_budget,"continuation",0,method,"deployed",a.out)
                # Nakon zajedničkog warm-upa, i kalibracija i treniranje imaju iste BN statistike.
                model.eval()
                stat = run_epoch(model,train_loader(a.warmup_epochs+epoch),optimizer,reset_norm,broyden,
                                 device,method,coeff,a.solve_budget,target,"continuation",epoch,a.out)
                total_time += stat["train_seconds"]
                total_nfe += stat["train_nfe"]
                deployed = validation_stats(model,val_loader,val_ids,reset_norm,broyden,device,
                                            method,coeff,a.solve_budget,"continuation",epoch,method,"deployed",a.out)
                common = validation_stats(model,val_loader,val_ids,reset_norm,broyden,device,
                                          "zero",{},a.common_budget,"continuation",epoch,method,"common_zero",a.out)
                row = dict(method=method,epoch=epoch,seed=a.seed,refit_epoch=refit_epoch,
                           shared_warmup_seconds=warm_seconds,shared_warmup_nfe=warm_nfe,
                           total_train_seconds=total_time,total_train_nfe=total_nfe,
                           **stat,**fit,
                           **{"deployed_"+k:v for k,v in deployed.items()},
                           **{"common_"+k:v for k,v in common.items()})
                write_rows(a.out/"epochs.csv",[row])
                print(row,flush=True)
                torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                                coeff=coeff,method=method,epoch=epoch,seed=a.seed,
                                refit_epoch=refit_epoch),a.out/f"{method}_latest.pt")
        except Exception as exc:
            write_rows(a.out/"failures.csv",[dict(phase="continuation",method=method,epoch=epoch,error=repr(exc))])
            print(f"{method}: {exc!r}",flush=True)
        finally:
            # Drop GPU references between methods, including fitted coefficients.
            if "optimizer" in locals():
                del optimizer
            if "model" in locals():
                del model
            if "coeff" in locals():
                del coeff
            if device.type=="cuda":
                torch.cuda.empty_cache()
    config["completed"] = True
    config["all_methods_succeeded"] = not (a.out/"failures.csv").exists()
    (a.out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    if not config["all_methods_succeeded"]:
        raise RuntimeError("One or more methods failed; see failures.csv")


if __name__=="__main__":
    main()
