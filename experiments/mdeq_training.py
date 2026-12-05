"""Fine-tune a pretrained CIFAR-10 MDEQ using different initial states."""

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.mdeq_headroom import Map, load_reference, reference_state, metrics, sync, REVISION
from experiments.mdeq_learned import Ridge, predict
from experiments.mdeq_feedback import Correction, context
from experiments.mdeq_confirm import local_context, FROZEN_CHECKPOINT
from experiments.mdeq_transport import controlled_solver
from experiments.mdeq_target import solve_target

METHODS = ("zero", "learned2", "static_cross", "matched_local", "feedback_cross")
SPLIT_SEED = 60271
RIDGE = 0.01
REFERENCE_LIMIT = 80
REFERENCE_TOL = 1e-3
PHANTOM_STEPS = 5
TAU = 0.7


def write_rows(path, rows):
    if not rows:
        return
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def initialize(f, method, coeff):
    if method == "zero":
        return f.zero
    a = f.unpack(f(f.zero))
    if method in ("learned2", "static_cross"):
        b = f.unpack(f(f.pack(a)))
        r = [y-x for x,y in zip(a,b)]
        return f.pack([predict([a[j],b[j],context(r,j)] if method=="static_cross"
                               else [a[j],b[j]], w)
                       for j,w in enumerate(coeff["predictor"])])
    z = f.pack([predict([v],w) for v,w in zip(a,coeff["predictor"])])
    r = f.unpack(f(z)-z)
    return z+f.pack([predict([v,context(r,j) if method=="feedback_cross" else local_context(v)], w)
                     for j,(v,w) in enumerate(zip(r,coeff["correction"]))])


@torch.no_grad()
def calibrate(model, loader, reset_norm, broyden, device, method):
    if method == "zero":
        return {}, dict(fit_samples=0, fit_valid=0, fit_nfe=0, fit_seconds=0.0)
    sync(device)
    start = time.perf_counter()
    banks = [Ridge() for _ in range(model.num_branches)]
    cache = []
    count = valid_count = calls = 0
    is_feedback = method in ("feedback_cross","matched_local")
    for images,_ in loader:
        images = images.to(device)
        ref,ar,rr,n = reference_state(model,images,reset_norm,broyden,REFERENCE_LIMIT)
        good = torch.isfinite(ref).all(dim=1)&torch.isfinite(ar)&(rr<=REFERENCE_TOL)
        f = Map(model,images,reset_norm)
        x1 = f(f.zero)
        a = f.unpack(x1)
        if not is_feedback:
            b = f.unpack(f(x1))
            r = [v-u for u,v in zip(a,b)]
        count += len(images)
        valid_count += int(good.sum())
        calls += (n+f.calls)*len(images)
        if good.any():
            for j,t in enumerate(f.unpack(ref)):
                features = [a[j]] if is_feedback else [a[j],b[j]]
                if method=="static_cross":
                    features += [context(r,j)]
                banks[j].add([v[good] for v in features],t[good])
            if is_feedback:
                cache.append((images.cpu(),ref.cpu(),x1.cpu(),good.cpu()))
    if valid_count < 0.8*count:
        raise RuntimeError(f"Only {valid_count}/{count} valid calibration references")
    coeff = {"predictor":[bank.finish(device,RIDGE) for bank in banks]}
    if is_feedback:
        banks = [Correction() for _ in banks]
        # Referentna stanja i prva evaluacija se ponovno koriste pri fitanju C.
        for images,ref,x1,good in cache:
            images,ref,x1,good = (v.to(device) for v in (images,ref,x1,good))
            f = Map(model,images,reset_norm)
            z = f.pack([predict([v],w) for v,w in zip(f.unpack(x1),coeff["predictor"])])
            r = f.unpack(f(z)-z)
            for j,d in enumerate(f.unpack(ref-z)):
                c = context(r,j) if method=="feedback_cross" else local_context(r[j])
                banks[j].add([r[j][good],c[good]],d[good])
            calls += f.calls*len(images)
        coeff["correction"] = [bank.finish(device,RIDGE) for bank in banks]
    sync(device)
    return coeff, dict(fit_samples=count,fit_valid=valid_count,fit_nfe=calls,
                       fit_seconds=time.perf_counter()-start)


@torch.no_grad()
def solve_forward(f, method, coeff, broyden, budget, target):
    z0 = initialize(f,method,coeff)
    init_calls = f.calls
    assert init_calls == (0 if method=="zero" else 2)
    if target is None:
        z,_ = controlled_solver(f,z0,budget-init_calls-1,"fixed05")
    else:
        z,_ = solve_target(f,z0,"anderson05",broyden,budget,target)
    _,rr = metrics(f,z)
    if not torch.isfinite(z).all() or not torch.isfinite(rr).all():
        raise FloatingPointError("Nonfinite forward solve")
    if f.calls>budget or (target is None and f.calls!=budget):
        raise RuntimeError("Incorrect forward evaluation count")
    return z.detach(),rr,init_calls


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
                post_success=int((post<=REFERENCE_TOL).sum()),grad_norm=float(grad_norm))


@torch.no_grad()
def validate(model, loader, ids, reset_norm, broyden, device, method, coeff, budget):
    rows = []
    offset = 0
    sync(device)
    start = time.perf_counter()
    for images,labels in loader:
        images,labels = images.to(device),labels.to(device)
        f = Map(model,images,reset_norm)
        z,rr,_ = solve_forward(f,method,coeff,broyden,budget,None)
        prediction = model.decode(f.unpack(z)).argmax(1)
        for j,(p,y,r) in enumerate(zip(prediction.tolist(),labels.tolist(),rr.tolist())):
            rows.append(dict(sample=ids[offset+j],prediction=p,target=y,correct=int(p==y),
                             rel_residual=r,nfe=f.calls))
        offset += len(images)
    sync(device)
    return rows,time.perf_counter()-start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    p.add_argument("--checkpoint",type=Path,default=Path.home()/"Downloads"/"mdeq_cifar.pth")
    p.add_argument("--data",type=Path,default=None)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--train-limit",type=int,default=1024)
    p.add_argument("--fit-limit",type=int,default=64)
    p.add_argument("--val-limit",type=int,default=256)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--solve-budget",type=int,default=18)
    p.add_argument("--target",type=float,default=None,
                   help="If specified, stop solving once all samples meet this relative tolerance")
    p.add_argument("--lr",type=float,default=1e-5)
    a = p.parse_args()
    if (min(a.train_limit,a.fit_limit,a.val_limit,a.epochs,a.batch)<1 or
        a.train_limit+a.fit_limit+a.val_limit>50000 or a.solve_budget<8 or
        a.lr<=0 or (a.target is not None and a.target<=0) or
        len(set(a.methods))!=len(a.methods)):
        p.error("Invalid sizes or training parameters")
    sha = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    if sha!=FROZEN_CHECKPOINT:
        raise RuntimeError("The initial pretrained checkpoint does not match the inference study")
    device = torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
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
    fit_loader,val_loader = loader(fit_ids),loader(val_ids)
    order = list(a.methods)
    random.Random(a.seed).shuffle(order)
    a.out.mkdir(parents=True,exist_ok=False)
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    config.update(checkpoint_sha256=sha,upstream_revision=REVISION,split_seed=SPLIT_SEED,
                  fit_ids=fit_ids,val_ids=val_ids,train_ids=train_ids,method_order=order,
                  reference_limit=REFERENCE_LIMIT,ridge=RIDGE,phantom_steps=PHANTOM_STEPS,tau=TAU,
                  normalization="eval mode; all parameter gradients enabled",
                  optimizer="AdamW, weight_decay=0.0001, clip_grad_norm=1",
                  torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                  completed=False)
    (a.out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    for method in order:
        torch.manual_seed(a.seed)
        model,reset_norm,broyden = load_reference(a.upstream.resolve(),a.checkpoint.resolve(),device)
        # Eval mode freezes running BN statistics, not the parameters or their gradients.
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        optimizer = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
        total_time = 0.0
        total_calls = 0
        try:
            for epoch in range(1,a.epochs+1):
                coeff,fit = calibrate(model,fit_loader,reset_norm,broyden,device,method)
                total_time += fit["fit_seconds"]
                total_calls += fit["fit_nfe"]
                if epoch==1:
                    initial,seconds = validate(model,val_loader,val_ids,reset_norm,broyden,device,
                                               method,coeff,a.solve_budget)
                    write_rows(a.out/"validation.csv",[dict(method=method,epoch=0,policy="deployed",**r) for r in initial])
                    print(f"{method} initial val={sum(r['correct'] for r in initial)/len(initial):.4f}",flush=True)
                positions = torch.randperm(len(train_ids),generator=torch.Generator().manual_seed(
                    100003*a.seed+epoch)).tolist()
                steps = []
                sync(device)
                start = time.perf_counter()
                for bi,(images,labels) in enumerate(loader([train_ids[i] for i in positions])):
                    images,labels = images.to(device),labels.to(device)
                    stat = training_step(model,images,labels,optimizer,reset_norm,broyden,
                                         method,coeff,a.solve_budget,a.target)
                    steps.append(dict(method=method,epoch=epoch,batch=bi,samples=len(labels),**stat))
                    if bi%32==0:
                        print(f"{method} epoch={epoch} batch={bi} loss={stat['loss']:.4f}",flush=True)
                sync(device)
                train_seconds = time.perf_counter()-start
                train_nfe = sum(r["total_nfe"]*r["samples"] for r in steps)
                total_time += train_seconds
                total_calls += train_nfe
                write_rows(a.out/"steps.csv",steps)
                val = {}
                for policy,m,c,budget in (("deployed",method,coeff,a.solve_budget),
                                           ("common_zero40","zero",{},40)):
                    rows,seconds = validate(model,val_loader,val_ids,reset_norm,broyden,device,m,c,budget)
                    val[policy+"_accuracy"] = sum(r["correct"] for r in rows)/len(rows)
                    val[policy+"_residual"] = sum(r["rel_residual"] for r in rows)/len(rows)
                    val[policy+"_seconds"] = seconds
                    write_rows(a.out/"validation.csv",[dict(method=method,epoch=epoch,policy=policy,**r) for r in rows])
                summary = dict(method=method,epoch=epoch,seed=a.seed,train_seconds=train_seconds,
                               train_nfe=train_nfe,total_train_seconds=total_time,total_train_nfe=total_calls,
                               train_accuracy=sum(r["correct"] for r in steps)/len(train_ids),
                               solve_success=sum(r["solve_success"] for r in steps)/len(train_ids),
                               post_success=sum(r["post_success"] for r in steps)/len(train_ids),
                               **fit,**val)
                write_rows(a.out/"epochs.csv",[summary])
                print(summary,flush=True)
                torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                                coeff=coeff,method=method,epoch=epoch,seed=a.seed),
                           a.out/f"{method}_latest.pt")
        except Exception as exc:
            write_rows(a.out/"failures.csv",[dict(method=method,epoch=epoch,error=repr(exc))])
            print(f"{method}: {exc!r}",flush=True)
        finally:
            del optimizer,model
            if device.type=="cuda":
                torch.cuda.empty_cache()
    config["completed"] = True
    config["all_methods_succeeded"] = not (a.out/"failures.csv").exists()
    (a.out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    if not config["all_methods_succeeded"]:
        raise RuntimeError("One or more methods failed; see failures.csv")


if __name__=="__main__":
    main()
