"""Frozen residual-feedback candidate with a capacity-matched local control."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.mdeq_headroom import Map, load_reference, sync, metrics, reference_state, REVISION
from experiments.mdeq_learned import predict
from experiments.mdeq_feedback import Correction, one_call, feedback_initialize
from experiments.mdeq_transport import controlled_solver

METHODS = ("zero","picard2","learned1","learned2","static_cross",
           "feedback_half","feedback_local","matched_local","feedback_cross")
FROZEN_PREDICTOR = "71ec78fbede6ebf9222750d171a1cb4c9357e1d864aef2f366cae45064611c15"
FROZEN_FEEDBACK = "00f00f6740a2a7b20a8ac717ef065f33f97ea5524770f613166f31f5f94597d2"
FROZEN_CHECKPOINT = "cff69de89dc86af6e504fc415d52204c7635e6beec8034fb91bcf155438c3aa1"


# Susjedstvo na istoj rezoluciji služi kao kontrola međurezolucijskih obilježja.
def local_context(p, groups=8):
    b,c,h,w=p.shape
    if c%groups:
        raise ValueError("Group count must divide channels")
    v=p.reshape(b,groups,c//groups,h,w).mean(2)
    return torch.cat([F.avg_pool2d(v,k,stride=1,padding=k//2,count_include_pad=False)
                      for k in (3,5,7)],dim=1)


@torch.no_grad()
def fit_control(model,loader,reset_norm,solver,device,coef,iterations,ridge):
    banks=[Correction() for _ in range(model.num_branches)]
    start=time.perf_counter()
    total=valid_count=map_calls=0
    for i,(images,_) in enumerate(loader):
        images=images.to(device)
        ref,ar,rr,calls=reference_state(model,images,reset_norm,solver,iterations)
        valid=torch.isfinite(ref).all(dim=1)&torch.isfinite(ar)&(rr<=1e-3)
        f=Map(model,images,reset_norm)
        _,z=one_call(f,coef)
        r=f(z)-z
        n=int(valid.sum())
        total+=len(images)
        valid_count+=n
        map_calls+=(calls+f.calls)*len(images)
        if n:
            for j,(v,delta) in enumerate(zip(f.unpack(r),f.unpack(ref-z))):
                banks[j].add([v[valid],local_context(v)[valid]],delta[valid])
        print(f"control fit {i+1}/{len(loader)} valid={valid_count}/{total}",flush=True)
    fitted=[b.finish(device,ridge) for b in banks]
    sync(device)
    return fitted,dict(control_fit_samples=total,control_fit_valid=valid_count,
        control_fit_map_sample_calls=map_calls,control_fit_seconds=time.perf_counter()-start)


def init(f,method,coef,new):
    if method!="matched_local":
        return feedback_initialize(f,method,coef,new)
    _,z=one_call(f,coef)
    r=f(z)-z
    update=f.pack([predict([v,local_context(v)],w)
                   for v,w in zip(f.unpack(r),new["matched_local"])])
    return z+update

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    p.add_argument("--checkpoint",type=Path,default=Path.home()/"Downloads"/"mdeq_cifar.pth")
    p.add_argument("--predictors",type=Path,default=Path("outputs/mdeq_learned/predictors.pt"))
    p.add_argument("--feedback",type=Path,default=Path("outputs/mdeq_feedback/feedback.pt"))
    p.add_argument("--split",choices=("dev","test"),default="dev")
    p.add_argument("--reference-iterations",type=int,default=80)
    p.add_argument("--ridge",type=float,default=0.01)
    p.add_argument("--data",type=Path,default=None)
    p.add_argument("--out",type=Path,default=Path("outputs/mdeq_confirm"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--limit",type=int,default=256)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--budgets",type=int,nargs="+",default=[8,10,14,20,40])
    a=p.parse_args()
    if not 1<=a.limit<=(10000 if a.split=="test" else 43728) or min(a.budgets)<8 or a.batch<1 or a.reference_iterations<1 or not 0<a.ridge<1:
        p.error("Invalid sizes or budgets")
    a.upstream=a.upstream.resolve()
    a.checkpoint=a.checkpoint.resolve()
    source=json.loads(a.predictors.with_name("config.json").read_text())
    previous=json.loads(a.feedback.with_name("config.json").read_text())
    sha=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    pred_sha=hashlib.sha256(a.predictors.read_bytes()).hexdigest()
    feedback_sha=hashlib.sha256(a.feedback.read_bytes()).hexdigest()
    if (sha,pred_sha,feedback_sha)!=(FROZEN_CHECKPOINT,FROZEN_PREDICTOR,FROZEN_FEEDBACK):
        raise RuntimeError("Frozen weights differ from the development candidate")
    if a.reference_iterations!=80 or a.ridge!=0.01:
        raise RuntimeError("Matched-control fitting parameters are fixed")
    if source["checkpoint_sha256"]!=sha or source["upstream_revision"]!=REVISION or source["split"]!="train":
        raise RuntimeError("Predictor provenance mismatch")
    if previous["checkpoint_sha256"]!=sha or previous["predictors_sha256"]!=pred_sha or previous["upstream_revision"]!=REVISION or previous["fit_ids"]!=source["fit_ids"]:
        raise RuntimeError("Feedback provenance mismatch")
    device=torch.device(a.device)
    torch.manual_seed(3241)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark=False
    model,reset_norm,broyden=load_reference(a.upstream,a.checkpoint,device)
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import Compose,Normalize,ToTensor
    from torch.utils.data import DataLoader,Subset
    coef=torch.load(a.predictors,map_location=device,weights_only=True)
    root=a.data or a.upstream/"deq-zoo"/"mdeq"/"mdeq_cifar"/"data"/"cifar10"
    train_data=CIFAR10(root=str(root),train=True,download=True,
        transform=Compose([ToTensor(),Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010))]))
    if a.split=="test":
        data=CIFAR10(root=str(root),train=False,download=True,transform=train_data.transform)
        ids=torch.randperm(len(data),generator=torch.Generator().manual_seed(97153))[:a.limit].tolist()
    else:
        data=train_data
        perm=torch.randperm(len(data),generator=torch.Generator().manual_seed(41591)).tolist()
        ids=perm[6272:6272+a.limit]
        if set(ids)&(set(source["fit_ids"])|set(source["eval_ids"])|set(previous["eval_ids"])|set(perm[:128])):
            raise RuntimeError("Development cohort overlap")
    loader=DataLoader(Subset(data,ids),batch_size=a.batch,shuffle=False,num_workers=0)
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/"eval.csv").exists():
        raise FileExistsError("Use a new output directory to preserve previous results")
    fit_loader=DataLoader(Subset(train_data,source["fit_ids"]),batch_size=a.batch,shuffle=False,num_workers=0)
    new=torch.load(a.feedback,map_location=device,weights_only=True)
    new["matched_local"],fit_stats=fit_control(model,fit_loader,reset_norm,broyden,device,coef,80,0.01)
    assert [v.shape for v in new["matched_local"]]==[v.shape for v in new["feedback_cross"]]
    torch.save([v.cpu() for v in new["matched_local"]],a.out/"matched_local.pt")
    meta=dict(vars(a),upstream=str(a.upstream),checkpoint=str(a.checkpoint),predictors=str(a.predictors),
        feedback=str(a.feedback),data=str(root),out=str(a.out),upstream_revision=REVISION,
        checkpoint_sha256=sha,predictors_sha256=pred_sha,feedback_sha256=feedback_sha,
        matched_local_sha256=hashlib.sha256((a.out/"matched_local.pt").read_bytes()).hexdigest(),eval_ids=ids,
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
        sample_seed=97153 if a.split=="test" else 41591,methods=METHODS,fit_ids=source["fit_ids"],
        fit_split="train",eval_split="test" if a.split=="test" else "train",
        primary_budget=10,primary_candidate="feedback_cross",primary_controls=["learned2","matched_local"],
        frozen_fit_map_sample_calls=source["fit_map_sample_calls"]+previous["additional_fit_map_sample_calls"],
        **fit_stats)
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    def run(images,method,budget):
        f=Map(model,images,reset_norm)
        z=init(f,method,coef,new)
        n=f.calls
        state,stats=controlled_solver(f,z,budget-n-1,"fixed05")
        ar,rr=metrics(f,state)
        pred=model.decode(f.unpack(state)).argmax(dim=1)
        if f.calls!=budget or not torch.isfinite(ar).all() or not torch.isfinite(rr).all():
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
