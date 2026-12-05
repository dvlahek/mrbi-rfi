"""Frozen hypersolver comparison on a new official CIFAR-10 test cohort."""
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


from experiments.mdeq_hyper_stronger import Hyper

STRONG_SHA = "3402dbb2b4ea9a6bb1c028577d3c009bc4eae2e37b7fe2b266094dce71122e5c"
PILOT_SHA = "1f9bcc5d3dbf83e8e8b081638d828b0c9d7fef3d39d66d71a53abd28db607515"
TEST_SEED = 97153
TEST_OFFSET = 1512
TEST_LIMIT = 1000


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    p.add_argument("--checkpoint",type=Path,default=Path.home()/"Downloads"/"mdeq_cifar.pth")
    p.add_argument("--data",type=Path,default=None)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--out",type=Path,default=Path("outputs/mdeq_hyper_confirm"))
    p.add_argument("--batch",type=int,default=8)
    a=p.parse_args()
    if a.batch<1:
        p.error("Batch must be positive")
    a.out.mkdir(parents=True,exist_ok=True)
    if any((a.out/k).exists() for k in ("config.json","eval.csv")):
        raise FileExistsError("Use a new output directory")
    paths=[a.checkpoint,Path("outputs/mdeq_learned/predictors.pt"),
           Path("outputs/mdeq_feedback/feedback.pt"),Path("outputs/mdeq_confirm_test/matched_local.pt"),
           Path("outputs/mdeq_hyper/hyper.pt"),Path("outputs/mdeq_hyper_stronger/hyper.pt")]
    hashes=[sha(v) for v in paths]
    if hashes!=[FROZEN_CHECKPOINT,FROZEN_PREDICTOR,FROZEN_FEEDBACK,MATCHED_SHA,PILOT_SHA,STRONG_SHA]:
        raise RuntimeError("Frozen CIFAR artifact mismatch")
    folders=("mdeq_confirm_test","mdeq_target","mdeq_hyper","mdeq_hyper_stronger")
    previous=[json.loads((Path("outputs")/v/"config.json").read_text()) for v in folders]
    if [q["eval_split"] for q in previous]!=["test","test","test","train_dev"]:
        raise RuntimeError("Unexpected prior evaluation splits")
    if previous[2]["hyper_sha256"]!=PILOT_SHA or previous[3]["hyper_sha256"]!=STRONG_SHA:
        raise RuntimeError("Hypersolver provenance mismatch")
    fit_ids=previous[3]["fit_ids"]
    if len(set(fit_ids))!=256 or previous[2]["fit_ids"]!=fit_ids or previous[0]["fit_ids"]!=fit_ids:
        raise RuntimeError("Fitting cohort mismatch")
    if set(fit_ids)&set(previous[3]["eval_ids"]):
        raise RuntimeError("Development cohort overlaps fitting")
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
    pilot=Hyper(model.num_channels).to(device)
    h=Hyper(model.num_channels).to(device)
    pilot.load_state_dict(torch.load(paths[4],map_location=device,weights_only=True),strict=True)
    h.load_state_dict(torch.load(paths[5],map_location=device,weights_only=True),strict=True)
    pilot.eval()
    h.eval()
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import Compose,Normalize,ToTensor
    from torch.utils.data import DataLoader,Subset
    root=a.data or a.upstream.resolve()/"deq-zoo"/"mdeq"/"mdeq_cifar"/"data"/"cifar10"
    transform=Compose([ToTensor(),Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010))])
    test=CIFAR10(str(root),train=False,download=True,transform=transform)
    perm=torch.randperm(len(test),generator=torch.Generator().manual_seed(TEST_SEED)).tolist()
    expected=[perm[:1000],perm[1000:1256],perm[1256:1512]]
    if any(set(q["eval_ids"])!=set(ids) or len(q["eval_ids"])!=len(ids) for q,ids in zip(previous[:3],expected)):
        raise RuntimeError("Previous test cohorts do not match the fixed protocol")
    ids=perm[TEST_OFFSET:TEST_OFFSET+TEST_LIMIT]
    if len(set(ids))!=TEST_LIMIT or any(set(ids)&set(q["eval_ids"]) for q in previous[:3]):
        raise RuntimeError("Test cohort overlap")
    meta=dict(upstream_revision=REVISION,hashes=hashes,fit_ids=fit_ids,eval_ids=ids,eval_split="test",
        methods=METHODS,budgets=BUDGETS,batch=a.batch,test_seed=TEST_SEED,test_offset=TEST_OFFSET,
        primary_budget=10,primary_candidate="feedback_cross",
        primary_controls=["hyperdeq_adapted","conv_initializer"],
        fit_performed=False,implementation="frozen paper-inspired adaptations, not official HyperDEQ",
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
        strong_fit_seconds=previous[3]["fit_seconds"],
        strong_fit_sample_map_calls=previous[3]["reference_sample_map_calls"]+previous[3]["training_sample_map_calls"],
        pilot_fit_seconds=previous[2]["fit_seconds"],
        pilot_fit_sample_map_calls=previous[2]["reference_sample_map_calls"]+previous[2]["training_sample_map_calls"])
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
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
        for bi,(images,labels) in enumerate(DataLoader(Subset(test,ids),batch_size=a.batch,shuffle=False,num_workers=0)):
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
