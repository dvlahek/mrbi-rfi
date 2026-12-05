"""Stronger paper-inspired hypersolver control; development-only evaluation."""
import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from experiments.mdeq_headroom import Map, load_reference, reference_state, metrics, sync, REVISION
from experiments.mdeq_confirm import init, FROZEN_CHECKPOINT, FROZEN_PREDICTOR, FROZEN_FEEDBACK
from experiments.mdeq_target import MATCHED_SHA
from experiments.mdeq_transport import controlled_solver

METHODS = ("zero","learned2","matched_local","feedback_cross",
           "conv_initializer","hyperdeq_adapted","feedback_hyper",
           "conv_pilot","hyper_pilot")
BUDGETS = (8,10,14,20)
SEED = 32417


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Hyper(nn.Module):
    def __init__(self, channels, hidden=64, memory=6):
        super().__init__()
        self.memory=memory
        self.initializer=nn.ModuleList([nn.Conv2d(channels[0],c,3,padding=1) for c in channels])
        self.project=nn.Linear(channels[-1],hidden)
        self.temporal=nn.Sequential(nn.Conv1d(hidden,hidden,3,padding=1),nn.ReLU(),
                                    nn.Conv1d(hidden,hidden,3,padding=1),nn.ReLU())
        self.alpha=nn.Conv1d(hidden,1,1)
        self.beta=nn.Linear(hidden,1)
        nn.init.zeros_(self.alpha.weight)
        nn.init.zeros_(self.alpha.bias)
        nn.init.zeros_(self.beta.weight)
        nn.init.ones_(self.beta.bias)

    def start(self,f):
        x=f.injection[0]
        return f.pack([F.relu(layer(F.interpolate(x,size=shape[-2:],mode="bilinear",align_corners=False)))
                       for layer,shape in zip(self.initializer,f.shapes)])

    def coefficients(self,f,residuals):
        v=torch.stack([f.unpack(r)[-1].mean(dim=(2,3)) for r in residuals],dim=1)
        t=self.temporal(self.project(v).transpose(1,2))
        a=self.alpha(t).squeeze(1)
        a=a+(1-a.sum(1,keepdim=True))/a.shape[1]
        b=self.beta(t.mean(-1))
        return a,b

    def step(self,f,xs,rs):
        a,b=self.coefficients(f,rs)
        r=(a[...,None]*torch.stack(rs,1)).sum(1)
        z=(a[...,None]*torch.stack(xs,1)).sum(1)+b*r
        return z,r

    def solve(self,f,z,calls):
        xs,rs=[],[]
        best=z.clone()
        bn=torch.full((len(z),),torch.inf,device=z.device,dtype=z.dtype)
        for k in range(calls):
            r=f(z)-z
            n=r.norm(dim=1)
            best=torch.where((n<bn)[:,None],z,best)
            bn=torch.minimum(bn,n)
            xs,rs=(xs+[z])[-self.memory:],(rs+[r])[-self.memory:]
            if k+1<calls:
                z,_=self.step(f,xs,rs)
        return best


def relative_error(z,ref):
    return ((z-ref).norm(dim=1)/ref.norm(dim=1).clamp_min(1e-8)).mean()


def train_step(h,f,ref,optimizer,steps,alpha_weight):
    optimizer.zero_grad(set_to_none=True)
    z0=h.start(f)
    initial=relative_error(z0,ref)
    # Separate initializer objective from the iterative solver objective.
    z=z0.detach().requires_grad_(True)
    xs,rs=[],[]
    conv=initial.new_zeros(())
    aux=initial.new_zeros(())
    normalizer=steps*(steps+1)/2
    for k in range(steps):
        # Frozen DEQ; recomputation during backward is counted by Map.calls.
        r=checkpoint(f,z,use_reentrant=False)-z
        xs,rs=(xs+[z])[-h.memory:],(rs+[r])[-h.memory:]
        z,mixed=h.step(f,xs,rs)
        conv=conv+(k+1)/normalizer*relative_error(z,ref)
        aux=aux+mixed.norm(dim=1).div(ref.norm(dim=1).clamp_min(1e-8)).mean()/steps
    loss=initial+5.0*conv+alpha_weight*aux
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite hypersolver training loss")
    loss.backward()
    norm=nn.utils.clip_grad_norm_(h.parameters(),1.0,error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach()),float(initial.detach()),float(conv.detach()),float(norm)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    p.add_argument("--checkpoint",type=Path,default=Path.home()/"Downloads"/"mdeq_cifar.pth")
    p.add_argument("--data",type=Path,default=None)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--out",type=Path,default=Path("outputs/mdeq_hyper_stronger"))
    p.add_argument("--steps",type=int,default=4000)
    p.add_argument("--train-batch",type=int,default=4)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--limit",type=int,default=256)
    p.add_argument("--pilot",type=Path,default=Path("outputs/mdeq_hyper/hyper.pt"))
    a=p.parse_args()
    if min(a.steps,a.train_batch,a.batch,a.limit)<1 or a.limit>1024:
        p.error("Invalid sizes")
    a.out.mkdir(parents=True,exist_ok=True)
    if any((a.out/k).exists() for k in ("config.json","eval.csv","train.csv","hyper.pt")):
        raise FileExistsError("Use a new output directory")
    paths=[a.checkpoint,Path("outputs/mdeq_learned/predictors.pt"),
           Path("outputs/mdeq_feedback/feedback.pt"),Path("outputs/mdeq_confirm_test/matched_local.pt")]
    hashes=[sha(v) for v in paths]
    if hashes!=[FROZEN_CHECKPOINT,FROZEN_PREDICTOR,FROZEN_FEEDBACK,MATCHED_SHA]:
        raise RuntimeError("Frozen CIFAR artifact mismatch")
    conf=json.loads(Path("outputs/mdeq_confirm_test/config.json").read_text())
    target_conf=json.loads(Path("outputs/mdeq_target/config.json").read_text())
    source=json.loads(Path("outputs/mdeq_learned/config.json").read_text())
    fit_ids=source["fit_ids"]
    if len(set(fit_ids))!=256 or conf["fit_ids"]!=fit_ids:
        raise RuntimeError("Expected the original common fitting cohort")
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark=False
    device=torch.device(a.device)
    model,reset_norm,broyden=load_reference(a.upstream.resolve(),a.checkpoint.resolve(),device)
    model.requires_grad_(False)
    coef=torch.load(paths[1],map_location=device,weights_only=True)
    new=torch.load(paths[2],map_location=device,weights_only=True)
    new["matched_local"]=torch.load(paths[3],map_location=device,weights_only=True)
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import Compose,Normalize,ToTensor
    from torch.utils.data import DataLoader,Subset
    root=a.data or a.upstream.resolve()/"deq-zoo"/"mdeq"/"mdeq_cifar"/"data"/"cifar10"
    transform=Compose([ToTensor(),Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010))])
    train=CIFAR10(str(root),train=True,download=True,transform=transform)
    test=CIFAR10(str(root),train=False,download=True,transform=transform)
    perm=torch.randperm(len(test),generator=torch.Generator().manual_seed(97153)).tolist()
    if set(perm[:1000])!=set(conf["eval_ids"]) or set(perm[1000:1256])!=set(target_conf["eval_ids"]):
        raise RuntimeError("Previous evaluation cohort mismatch")
    # New training-image development block, not the previously exposed test set.
    dev_perm=torch.randperm(len(train),generator=torch.Generator().manual_seed(41591)).tolist()
    ids=dev_perm[7296:7296+a.limit]
    if set(ids)&set(fit_ids):
        raise RuntimeError("Development and fitting overlap")
    if sha(a.pilot)!="1f9bcc5d3dbf83e8e8b081638d828b0c9d7fef3d39d66d71a53abd28db607515":
        raise RuntimeError("Pilot weights mismatch")
    meta=dict(upstream_revision=REVISION,hashes=hashes,fit_ids=fit_ids,eval_ids=ids,eval_split="train_dev",
        methods=METHODS,budgets=BUDGETS,steps=a.steps,train_batch=a.train_batch,batch=a.batch,
        train_seed=SEED,train_unroll=10,reference_iterations=80,hidden=64,memory=6,lr=0.001,
        implementation="longer paper-inspired adaptation; development only",
        convergence_loss_weight=5.0,initializer_loss_weight=1.0,alpha_decay_steps=2000,
        pilot_sha256=sha(a.pilot),
        primary_budget=10,primary_comparison=["feedback_cross","hyperdeq_adapted"],
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda)
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    h=Hyper(model.num_channels).to(device)
    ref_images,ref_states=[],[]
    ref_calls=0
    start=time.perf_counter()
    with torch.no_grad():
        for images,_ in DataLoader(Subset(train,fit_ids),batch_size=8,shuffle=False,num_workers=0):
            x=images.to(device)
            ref,ar,rr,calls=reference_state(model,x,reset_norm,broyden,80)
            good=torch.isfinite(ref).all(dim=1)&torch.isfinite(ar)&(rr<=1e-3)
            ref_images.append(images[good.cpu()])
            ref_states.append(ref[good].cpu())
            ref_calls+=calls*len(images)
    xs,refs=torch.cat(ref_images),torch.cat(ref_states)
    if len(xs)<205:
        raise RuntimeError("Reference coverage below 80%")
    optimizer=torch.optim.Adam(h.parameters(),lr=0.001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=a.steps)
    rng=torch.Generator().manual_seed(SEED)
    training_calls=0
    with (a.out/"train.csv").open("w",newline="") as handle:
        writer=csv.writer(handle)
        writer.writerow(["step","loss","initializer_loss","convergence_loss","gradient_norm","sample_map_calls"])
        for k in range(a.steps):
            indices=torch.randperm(len(xs),generator=rng)[:a.train_batch]
            images,ref=xs[indices].to(device),refs[indices].to(device)
            with torch.no_grad():
                f=Map(model,images,reset_norm)
            weight=max(5e-8,0.1*(1-k/2000))
            loss,li,lc,gn=train_step(h,f,ref,optimizer,10,weight)
            scheduler.step()
            training_calls+=f.calls*len(images)
            writer.writerow([k+1,loss,li,lc,gn,f.calls*len(images)])
            if (k+1)%32==0 or k==0:
                handle.flush()
                print(f"train {k+1}/{a.steps} init={li:.5f} conv={lc:.5f}",flush=True)
    sync(device)
    torch.save(h.state_dict(),a.out/"hyper.pt")
    meta.update(reference_valid=len(xs),reference_sample_map_calls=ref_calls,
                training_sample_map_calls=training_calls,fit_seconds=time.perf_counter()-start,
                hyper_sha256=sha(a.out/"hyper.pt"),hyper_parameters=sum(v.numel() for v in h.parameters()))
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    h.eval()
    pilot=Hyper(model.num_channels).to(device)
    pilot.load_state_dict(torch.load(a.pilot,map_location=device,weights_only=True),strict=True)
    pilot.eval()
    @torch.no_grad()
    def run(images,method,budget):
        f=Map(model,images,reset_norm)
        controller=pilot if method in ("conv_pilot","hyper_pilot") else h
        z=controller.start(f) if method in ("conv_initializer","hyperdeq_adapted","conv_pilot","hyper_pilot") else init(f,"feedback_cross" if method=="feedback_hyper" else method,coef,new)
        n=f.calls
        if method in ("hyperdeq_adapted","feedback_hyper","hyper_pilot"):
            state=controller.solve(f,z,budget-n-1)
        else:
            state,_=controlled_solver(f,z,budget-n-1,"fixed05")
        ar,rr=metrics(f,state)
        logits=model.decode(f.unpack(state))
        if f.calls!=budget or not torch.isfinite(rr).all() or not torch.isfinite(logits).all():
            raise RuntimeError("Budget or finite-output failure")
        return n,ar,rr,logits.argmax(dim=1)
    combos=[(m,b) for m in METHODS for b in BUDGETS]
    with (a.out/"eval.csv").open("w",newline="") as handle:
        writer=None
        for bi,(images,labels) in enumerate(DataLoader(Subset(train,ids),batch_size=a.batch,shuffle=False,num_workers=0)):
            images,labels=images.to(device),labels.to(device)
            if bi==0:
                for m in METHODS:
                    run(images,m,10)
            order=list(combos)
            random.Random(SEED+bi).shuffle(order)
            for m,b in order:
                sync(device)
                t=time.perf_counter()
                n,ar,rr,pred=run(images,m,b)
                sync(device)
                elapsed=time.perf_counter()-t
                for j in range(len(images)):
                    row=dict(sample=ids[bi*a.batch+j],batch=bi,method=m,budget=b,
                        total_map_calls=b,init_map_calls=n,solver_map_calls=b-n-1,final_check_calls=1,
                        abs_residual=float(ar[j]),rel_residual=float(rr[j]),success_rel=int(rr[j]<=1e-3),
                        prediction=int(pred[j]),target=int(labels[j]),correct=int(pred[j]==labels[j]),batch_seconds=elapsed)
                    if writer is None:
                        writer=csv.DictWriter(handle,fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
            handle.flush()
            print(f"eval batch={bi+1}/{(len(ids)+a.batch-1)//a.batch}",flush=True)


if __name__=="__main__":
    main()
