"""One-sided equilibrium-path secants: matched-scale development experiment."""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch

from experiments.mdeq_headroom import Map, load_reference, reference_state, metrics, sync, REVISION
from experiments.mdeq_amrbi import Moments, fit_operator, update, sha
from experiments.mdeq_feedback import context, one_call
from experiments.mdeq_confirm import init, FROZEN_CHECKPOINT, FROZEN_PREDICTOR, FROZEN_FEEDBACK
from experiments.mdeq_target import MATCHED_SHA
from experiments.mdeq_amrbi_robust import corrupt, normalize, CONDITIONS
from experiments.mdeq_transport import controlled_solver

SCALES=(.25,.5,1.)
GAMMAS=(.01,.1,1.,10.)
FAMILIES=("quarter","half","endpoint","multi")
METHODS=("zero","learned2","matched_local","rfi","rfi_refit")+tuple(
    f"path_{family}_g{gamma:g}" for family in FAMILIES for gamma in GAMMAS)
SEED=40324
DEV_OFFSET=11520
DEV_LIMIT=128
BUDGET=10


def path_secant(f,z,r,delta,a):
    """F=z-f(z), r=-F(z). Use actual reference residual even at a=1."""
    p=z+a*delta
    return (p-f(p)+r)/a


@torch.no_grad()
def fit(model,loader,reset_norm,solver,device,coef):
    banks=[Moments() for _ in range(model.num_branches)]
    geo={name:[Moments() for _ in banks] for name in FAMILIES}
    # Each valid input contributes one direction/scale to every bank.
    # The multiscale assignment is fixed before reference validation.
    assignments=torch.randperm(256,generator=torch.Generator().manual_seed(SEED))%3
    scale_counts=[0,0,0]
    count=valid_count=reference_calls=feedback_calls=probe_calls=0
    start=time.perf_counter()
    for bi,(raw,_) in enumerate(loader):
        images=normalize(raw.to(device))
        ref,ar,rr,nc=reference_state(model,images,reset_norm,solver,80)
        valid=torch.isfinite(ref).all(dim=1)&torch.isfinite(ar)&(rr<=1e-3)
        f=Map(model,images,reset_norm)
        _,z=one_call(f,coef)
        r=f(z)-z
        delta=torch.where(valid[:,None],ref-z,torch.zeros_like(z))
        assigned=assignments[count:count+len(raw)].to(device)
        count+=len(raw)
        valid_count+=int(valid.sum())
        reference_calls+=nc*len(raw)
        feedback_calls+=f.calls*len(raw)
        if valid.any():
            dp=f.unpack(delta)
            rp=f.unpack(r)
            for j in range(len(banks)):
                banks[j].add([rp[j][valid],context(rp,j)[valid]],dp[j][valid])
            before=f.calls
            for si,a in enumerate(SCALES):
                yp=f.unpack(path_secant(f,z,r,delta,a))
                chosen=valid&(assigned==si)
                scale_counts[si]+=int(chosen.sum())
                for j in range(len(banks)):
                    feat=[yp[j],context(yp,j)]
                    geo[FAMILIES[si]][j].add([v[valid] for v in feat],dp[j][valid])
                    if chosen.any():
                        geo["multi"][j].add([v[chosen] for v in feat],dp[j][chosen])
            assert f.calls-before==3
            probe_calls+=(f.calls-before)*len(raw)
        print(f"fit {bi+1}/{len(loader)} valid={valid_count}/{count}",flush=True)
    if count!=256 or valid_count<.8*count or min(scale_counts)==0:
        raise RuntimeError("Reference coverage or assignment failure")
    for bank in geo.values():
        for m,b in zip(bank,banks):
            if m.rows!=b.rows or abs(m.energy-b.energy)>1e-8*max(b.energy,1):
                raise RuntimeError("Unmatched path moment count or target energy")
    fitted={"rfi_refit":[fit_operator(b,None,0,device=device) for b in banks]}
    for family,bank in geo.items():
        for gamma in GAMMAS:
            fitted[f"path_{family}_g{gamma:g}"]=[
                fit_operator(b,m,gamma,device=device) for b,m in zip(banks,bank)]
    sync(device)
    return fitted,dict(fit_samples=count,fit_valid=valid_count,scale_counts=scale_counts,
        reference_sample_map_calls=reference_calls,feedback_sample_map_calls=feedback_calls,
        shared_path_sample_map_calls=probe_calls,
        total_fit_sample_map_calls=reference_calls+feedback_calls+probe_calls,
        fit_seconds=time.perf_counter()-start,feedback_rows=[b.rows for b in banks],
        geometry_rows={k:[m.rows for m in bank] for k,bank in geo.items()})


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    p.add_argument("--checkpoint",type=Path,default=Path.home()/"Downloads"/"mdeq_cifar.pth")
    p.add_argument("--data",type=Path,default=None)
    p.add_argument("--out",type=Path,default=Path("outputs/mdeq_amrbi_path_dev"))
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--batch",type=int,default=8)
    a=p.parse_args()
    if a.batch<1:
        p.error("Batch must be positive")
    a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()):
        raise FileExistsError("Use an empty output directory")
    paths=[a.checkpoint,Path("outputs/mdeq_learned/predictors.pt"),
           Path("outputs/mdeq_feedback/feedback.pt"),Path("outputs/mdeq_confirm_test/matched_local.pt")]
    hashes=[sha(v) for v in paths]
    if hashes!=[FROZEN_CHECKPOINT,FROZEN_PREDICTOR,FROZEN_FEEDBACK,MATCHED_SHA]:
        raise RuntimeError("Frozen CIFAR artifact mismatch")
    old=json.loads(paths[1].with_name("config.json").read_text())
    fit_ids=old["fit_ids"]
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark=False
    device=torch.device(a.device)
    model,reset_norm,solver=load_reference(a.upstream.resolve(),a.checkpoint.resolve(),device)
    model.requires_grad_(False)
    coef=torch.load(paths[1],map_location=device,weights_only=True)
    new=torch.load(paths[2],map_location=device,weights_only=True)
    new["matched_local"]=torch.load(paths[3],map_location=device,weights_only=True)
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import ToTensor
    from torch.utils.data import DataLoader,Subset
    root=a.data or a.upstream.resolve()/"deq-zoo"/"mdeq"/"mdeq_cifar"/"data"/"cifar10"
    train=CIFAR10(str(root),train=True,download=True,transform=ToTensor())
    perm=torch.randperm(len(train),generator=torch.Generator().manual_seed(41591)).tolist()
    ids=perm[DEV_OFFSET:DEV_OFFSET+DEV_LIMIT]
    if fit_ids!=perm[128:384]:
        raise RuntimeError("Calibration cohort mismatch")
    for folder in ("mdeq_amrbi_dev","mdeq_amrbi_aligned_dev","mdeq_mrbi_online_dev"):
        prev=json.loads((Path("outputs")/folder/"config.json").read_text())
        if set(ids)&set(prev["eval_ids"]):
            raise RuntimeError("Development overlap: "+folder)
    meta=dict(upstream_revision=REVISION,hashes=hashes,fit_ids=fit_ids,eval_ids=ids,
        fit_split="train",eval_split="train_dev",dev_offset=DEV_OFFSET,dev_seed=41591,
        batch=a.batch,methods=METHODS,budgets=[BUDGET],conditions=CONDITIONS,
        scales=SCALES,gammas=GAMMAS,assignment_seed=SEED,corruption_seed=SEED,
        primary_endpoint="equal-weight mean relative residual over noise, contrast, blur at 10 calls",
        selection="development only: select gamma within family; multi must improve >=1% vs RFI and strongest single-scale with <=1% clean increase before untouched test",
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None)
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    fitted,stats=fit(model,DataLoader(Subset(train,fit_ids),batch_size=a.batch,shuffle=False,num_workers=0),
                     reset_norm,solver,device,coef)
    expected=[v.shape for v in new["feedback_cross"]]
    if any([v.shape for v in ws]!=expected for ws in fitted.values()):
        raise RuntimeError("Capacity mismatch")
    meta.update(stats)
    meta["refit_max_abs_coefficient_diff"]=max(float((v-w).abs().max()) for v,w in zip(
        fitted["rfi_refit"],new["feedback_cross"]))
    torch.save({k:[v.cpu() for v in ws] for k,ws in fitted.items()},a.out/"path.pt")
    meta["path_sha256"]=sha(a.out/"path.pt")
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")

    def run(images,method):
        f=Map(model,images,reset_norm)
        if method in fitted:
            _,z=one_call(f,coef)
            z=z+update(f,f(z)-z,fitted[method])
        else:
            z=init(f,"feedback_cross" if method=="rfi" else method,coef,new)
        n=f.calls
        state,_=controlled_solver(f,z,BUDGET-n-1,"fixed05")
        ar,rr=metrics(f,state)
        logits=model.decode(f.unpack(state))
        if f.calls!=BUDGET or not torch.isfinite(rr).all() or not torch.isfinite(logits).all():
            raise RuntimeError("Budget or finite-output failure")
        return n,ar,rr,logits.argmax(dim=1)
    combos=[(c,m) for c in CONDITIONS for m in METHODS]
    with (a.out/"eval.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=None
        pos=0
        for bi,(raw,labels) in enumerate(DataLoader(Subset(train,ids),batch_size=a.batch,shuffle=False,num_workers=0)):
            raw,labels=raw.to(device),labels.to(device)
            x={c:normalize(corrupt(raw,c,SEED+bi)) for c in CONDITIONS}
            if bi==0:
                for m in METHODS:
                    run(x["clean"],m)
            order=list(combos)
            random.Random(SEED+bi).shuffle(order)
            for c,m in order:
                sync(device)
                t=time.perf_counter()
                n,ar,rr,pred=run(x[c],m)
                sync(device)
                elapsed=time.perf_counter()-t
                for j in range(len(raw)):
                    row=dict(sample=ids[pos+j],batch=bi,condition=c,method=m,budget=BUDGET,
                        total_map_calls=BUDGET,init_map_calls=n,solver_map_calls=BUDGET-n-1,
                        final_check_calls=1,abs_residual=float(ar[j]),rel_residual=float(rr[j]),
                        success_rel=int(rr[j]<=1e-3),prediction=int(pred[j]),target=int(labels[j]),
                        correct=int(pred[j]==labels[j]),batch_seconds=elapsed)
                    if writer is None:
                        writer=csv.DictWriter(handle,fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
            pos+=len(raw)
            handle.flush()
            print(f"eval={pos}/{len(ids)}",flush=True)


if __name__=="__main__":
    main()
