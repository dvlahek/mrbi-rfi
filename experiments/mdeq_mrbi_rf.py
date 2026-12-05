"""MRBI-RF: learn correction actions from actual multiscale residual observations."""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import torch

from experiments.mdeq_headroom import Map, load_reference, reference_state, metrics, sync, REVISION
from experiments.mdeq_learned import Ridge
from experiments.mdeq_feedback import context, one_call
from experiments.mdeq_confirm import init, local_context, FROZEN_CHECKPOINT, FROZEN_PREDICTOR, FROZEN_FEEDBACK
from experiments.mdeq_target import MATCHED_SHA
from experiments.mdeq_amrbi import Moments, fit_operator, update, sha
from experiments.mdeq_amrbi_aligned import probe_direction
from experiments.mdeq_amrbi_robust import corrupt, normalize, CONDITIONS, rows_write
from experiments.mdeq_transport import controlled_solver

# Iste smjerove koristimo pri usporedbi različitih skala.
SEED=40325
DEV_OFFSET=12544
DEV_LIMIT=128
CAL_SIZES=(8,32,256)
SCALES=(.25,.5,1.)
RMS_SCALE=math.sqrt(sum(a*a for a in SCALES)/len(SCALES))
SINGLE_SCALES=SCALES+(RMS_SCALE,)
SCALE_NAMES=("small","middle","large","rms")
FAMILIES=("isotropic","aligned")
POLICIES=tuple(f"{family}_{name}" for family in FAMILIES for name in SCALE_NAMES+("multi",))
METHODS=("zero","learned2","matched_local","rfi")+POLICIES
BUDGET=10


def augmented_pair(f,z,ref,u,a):
    """Actual residual and target at each perturbed state, not secant labels."""
    result=[]
    for sign in (-1.,1.):
        p=z+sign*a*u
        result.append((f(p)-p,ref-p))
    return result


def pooled_operator(base,aug,device):
    """Equal weight per state: one nominal and six augmented states."""
    m=Moments()
    m.merge((base.gram,base.cross,base.energy,base.rows))
    m.merge((aug.gram,aug.cross,aug.energy,aug.rows))
    return fit_operator(m,None,0,device=device)


def add_pair(banks,f,pair,valid):
    for residual,delta in pair:
        rp,dp=f.unpack(residual),f.unpack(delta)
        for j,b in enumerate(banks):
            b.add([rp[j][valid],context(rp,j)[valid]],dp[j][valid])


@torch.no_grad()
def fit(model,loader,reset_norm,solver,device,n):
    start=time.perf_counter()
    cache=[]
    p1=[Ridge() for _ in range(model.num_branches)]
    p2=[Ridge() for _ in p1]
    reference_calls=feature_calls=valid_count=count=0
    for raw,_ in loader:
        images=normalize(raw.to(device))
        ref,ar,rr,nc=reference_state(model,images,reset_norm,solver,80)
        valid=torch.isfinite(ref).all(dim=1)&torch.isfinite(ar)&(rr<=1e-3)
        f=Map(model,images,reset_norm)
        x1=f(f.zero)
        x2=f(x1)
        reference_calls+=nc*len(images)
        feature_calls+=f.calls*len(images)
        count+=len(images)
        valid_count+=int(valid.sum())
        if valid.any():
            for j,(v,w,t) in enumerate(zip(f.unpack(x1),f.unpack(x2),f.unpack(ref))):
                p1[j].add([v[valid]],t[valid])
                p2[j].add([v[valid],w[valid]],t[valid])
            cache.append((images.cpu(),ref.cpu(),valid.cpu()))
    if count!=n:
        raise RuntimeError("Incorrect calibration count")
    stats=dict(calibration_size=n,valid=valid_count,executed=int(valid_count>=.8*n),
               reference_calls=reference_calls,predictor_calls=feature_calls,
               feedback_calls=0,shared_probe_calls=0,total_fit_sample_map_calls=reference_calls+feature_calls)
    if not stats["executed"]:
        stats["fit_seconds"]=time.perf_counter()-start
        return None,None,None,stats
    coef={"learned1":[b.finish(device,.01) for b in p1],
          "learned2":[b.finish(device,.01) for b in p2]}
    base=[Moments() for _ in p1]
    local=[Moments() for _ in p1]
    geo={name:[Moments() for _ in p1] for name in POLICIES}
    rng=torch.Generator(device=device).manual_seed(SEED)
    for bi,(images,ref,valid) in enumerate(cache):
        images,ref,valid=images.to(device),ref.to(device),valid.to(device)
        f=Map(model,images,reset_norm)
        _,z=one_call(f,coef)
        r=f(z)-z
        stats["feedback_calls"]+=f.calls*len(images)
        d=torch.where(valid[:,None],ref-z,torch.zeros_like(z))
        rp,dp=f.unpack(r),f.unpack(d)
        for j in range(len(base)):
            base[j].add([rp[j][valid],context(rp,j)[valid]],dp[j][valid])
            local[j].add([rp[j][valid],local_context(rp[j])[valid]],dp[j][valid])
        before=f.calls
        # Three direction draws per family, each evaluated at both signs.
        # All policies consume six states. Multi takes one +/- pair per scale.
        for family in FAMILIES:
            for k in range(3):
                u=probe_direction(d,f.sizes,rng,family)
                for si,a in enumerate(SINGLE_SCALES):
                    pair=augmented_pair(f,z,ref,u,a)
                    add_pair(geo[f"{family}_{SCALE_NAMES[si]}"],f,pair,valid)
                    if si==k:
                        add_pair(geo[f"{family}_multi"],f,pair,valid)
        if f.calls-before!=2*3*len(SINGLE_SCALES)*len(FAMILIES):
            raise RuntimeError("Probe call mismatch")
        stats["shared_probe_calls"]+=(f.calls-before)*len(images)
        print(f"cal={n} fit {bi+1}/{len(cache)}",flush=True)
    for name,bank in geo.items():
        if any(m.rows!=6*b.rows for m,b in zip(bank,base)):
            raise RuntimeError(f"Unmatched augmentation count {name}")
    weights={"rfi":[fit_operator(b,None,0,device=device) for b in base]}
    for name,bank in geo.items():
        weights[name]=[pooled_operator(b,m,device) for b,m in zip(base,bank)]
    new={"matched_local":[fit_operator(b,None,0,device=device) for b in local]}
    expected=[w.shape for w in weights["rfi"]]
    if any([w.shape for w in ws]!=expected for ws in list(weights.values())+list(new.values())):
        raise RuntimeError("Unmatched correction capacity")
    stats["total_fit_sample_map_calls"]+=stats["feedback_calls"]+stats["shared_probe_calls"]
    sync(device)
    stats["fit_seconds"]=time.perf_counter()-start
    return coef,new,weights,stats


@torch.no_grad()
def evaluate(model,loader,ids,reset_norm,device,coef,new,weights,out,n):
    combos=[(c,m) for c in CONDITIONS for m in METHODS]
    def run(x,method):
        f=Map(model,x,reset_norm)
        if method in weights:
            _,z=one_call(f,coef)
            z=z+update(f,f(z)-z,weights[method])
        else:
            z=init(f,method,coef,new)
        k=f.calls
        state,_=controlled_solver(f,z,BUDGET-k-1,"fixed05")
        ar,rr=metrics(f,state)
        logits=model.decode(f.unpack(state))
        if f.calls!=BUDGET or not torch.isfinite(ar).all() or not torch.isfinite(rr).all() or not torch.isfinite(logits).all():
            raise RuntimeError("Budget or finite-output failure")
        return k,ar,rr,logits.argmax(dim=1)
    with out.open("w",newline="",encoding="utf-8") as handle:
        writer=None
        pos=0
        for bi,(raw,labels) in enumerate(loader):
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
                k,ar,rr,pred=run(x[c],m)
                sync(device)
                elapsed=time.perf_counter()-t
                for j in range(len(raw)):
                    row=dict(calibration_size=n,sample=ids[pos+j],batch=bi,condition=c,method=m,
                        budget=BUDGET,total_map_calls=BUDGET,init_map_calls=k,
                        solver_map_calls=BUDGET-k-1,final_check_calls=1,abs_residual=float(ar[j]),
                        rel_residual=float(rr[j]),success_rel=int(rr[j]<=1e-3),
                        prediction=int(pred[j]),target=int(labels[j]),correct=int(pred[j]==labels[j]),
                        batch_seconds=elapsed)
                    if writer is None:
                        writer=csv.DictWriter(handle,fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
            pos+=len(raw)
            handle.flush()
            print(f"cal={n} eval={pos}/{len(ids)}",flush=True)


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    p.add_argument("--checkpoint",type=Path,default=Path.home()/"Downloads"/"mdeq_cifar.pth")
    p.add_argument("--data",type=Path,default=None)
    p.add_argument("--out",type=Path,default=Path("outputs/mdeq_mrbi_rf_dev"))
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--batch",type=int,default=8)
    a=p.parse_args()
    if a.batch!=8:
        p.error("Use batch 8 to preserve the predetermined calibration and corruption protocol")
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
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import ToTensor
    from torch.utils.data import DataLoader,Subset
    root=a.data or a.upstream.resolve()/"deq-zoo"/"mdeq"/"mdeq_cifar"/"data"/"cifar10"
    train=CIFAR10(str(root),train=True,download=True,transform=ToTensor())
    perm=torch.randperm(len(train),generator=torch.Generator().manual_seed(41591)).tolist()
    ids=perm[DEV_OFFSET:DEV_OFFSET+DEV_LIMIT]
    if fit_ids!=perm[128:384] or set(ids)&set(fit_ids):
        raise RuntimeError("Calibration cohort mismatch")
    for folder in ("mdeq_amrbi_dev","mdeq_amrbi_aligned_dev","mdeq_mrbi_online_dev","mdeq_amrbi_path_dev"):
        prev=json.loads((Path("outputs")/folder/"config.json").read_text())
        if set(ids)&set(prev["eval_ids"]):
            raise RuntimeError("Development overlap: "+folder)
    loader=DataLoader(Subset(train,ids),batch_size=a.batch,shuffle=False,num_workers=0)
    meta=dict(upstream_revision=REVISION,hashes=hashes,fit_ids=fit_ids,eval_ids=ids,
        fit_split="train",eval_split="train_dev",dev_offset=DEV_OFFSET,dev_seed=41591,
        batch=a.batch,calibration_sizes=CAL_SIZES,methods=METHODS,budgets=[BUDGET],conditions=CONDITIONS,
        scales=SCALES,rms_scale=RMS_SCALE,single_scales=SINGLE_SCALES,seed=SEED,
        perturbation_norm="relative to reference correction norm; per-image normalization",
        nominal_states_per_image=1,augmented_states_per_image=6,shared_probe_calls_per_batch_image=48,
        primary_size=8,primary_candidate="aligned_multi",
        primary_endpoint="equal-weight mean relative residual over noise, contrast, blur at 10 calls",
        primary_controls=["rfi","matched_local"]+[f"aligned_{s}" for s in SCALE_NAMES]+["isotropic_multi"],
        selection="development only: primary requires >=1 percent degraded improvement over every primary control and <=1 percent clean worsening versus RFI; all other contrasts exploratory; fresh confirmation required",
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None)
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    fits=[]
    saved={}
    for n in CAL_SIZES:
        coef,new,weights,stats=fit(model,DataLoader(Subset(train,fit_ids[:n]),batch_size=a.batch,
            shuffle=False,num_workers=0),reset_norm,solver,device,n)
        fits.append(stats)
        rows_write(a.out/"fit.csv",fits)
        if coef is None:
            print(f"cal={n} reference coverage failed",flush=True)
            continue
        saved[str(n)]={"predictors":{k:[w.cpu() for w in ws] for k,ws in coef.items()},
                       "corrections":{k:[w.cpu() for w in ws] for k,ws in {**weights,**new}.items()}}
        torch.save(saved,a.out/"mrbi_rf.pt")
        evaluate(model,loader,ids,reset_norm,device,coef,new,weights,a.out/f"eval_{n}.csv",n)
    meta.update(fit_summary=fits,weights_sha256=sha(a.out/"mrbi_rf.pt") if saved else None)
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
