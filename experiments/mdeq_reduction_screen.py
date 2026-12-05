"""Frozen MDEQ curvature screen and fitted scalar-feedback control."""
import argparse
import csv
import json
import random
import time
from pathlib import Path
import torch
from experiments.mdeq_headroom import Map, load_reference, reference_state, metrics, sync, REVISION
from experiments.mdeq_feedback import one_call
from experiments.mdeq_amrbi import update, sha
from experiments.mdeq_confirm import init,FROZEN_CHECKPOINT,FROZEN_PREDICTOR,FROZEN_FEEDBACK
from experiments.mdeq_target import MATCHED_SHA
from experiments.mdeq_amrbi_robust import corrupt,normalize,CONDITIONS
from experiments.mdeq_transport import controlled_solver
from experiments.reduction_screen import direction,paired_screen,T_VALUES,SCALES,RMS

SEED=40326
DEV_OFFSET=13568
DEV_LIMIT=128
SCREEN_LIMIT=32
METHODS=("zero","learned2","matched_local","feedback_cross","beta","picard1")
BUDGETS=(8,10,20)


def write(handle,writer,row):
    if writer is None:
        writer=csv.DictWriter(handle,fieldnames=list(row))
        writer.writeheader()
    writer.writerow(row)
    return writer


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    p.add_argument("--checkpoint",type=Path,default=Path.home()/"Downloads"/"mdeq_cifar.pth")
    p.add_argument("--data",type=Path,default=None)
    p.add_argument("--out",type=Path,default=Path("outputs/mdeq_reduction_screen"))
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()):
        raise FileExistsError("Use empty output directory")
    paths=[a.checkpoint,Path("outputs/mdeq_learned/predictors.pt"),
           Path("outputs/mdeq_feedback/feedback.pt"),Path("outputs/mdeq_confirm_test/matched_local.pt")]
    hashes=[sha(v) for v in paths]
    if hashes!=[FROZEN_CHECKPOINT,FROZEN_PREDICTOR,FROZEN_FEEDBACK,MATCHED_SHA]:
        raise RuntimeError("Frozen artifacts differ")
    fit_ids=json.loads(paths[1].with_name("config.json").read_text())["fit_ids"]
    device=torch.device(a.device)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark=False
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
    assert fit_ids==perm[128:384] and not set(fit_ids)&set(ids)
    def loader(ids):
        return DataLoader(Subset(train,ids),batch_size=8,shuffle=False,num_workers=0)
    meta=dict(upstream_revision=REVISION,hashes=hashes,fit_ids=fit_ids,eval_ids=ids,
        screen_ids=fit_ids[:SCREEN_LIMIT],eval_split="train_dev",seed=SEED,
        scales=SCALES,rms=RMS,t_values=T_VALUES,methods=METHODS,budgets=BUDGETS,
        conditions=CONDITIONS,screen_families=["gaussian","sphere","aligned"],
        screen_directions=2,screen_calls_per_direction=32,
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None)
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    numerator=denominator=0.
    valid_count=calls=0
    start=time.perf_counter()
    for raw,_ in loader(fit_ids):
        images=normalize(raw.to(device))
        ref,ar,rr,n=reference_state(model,images,reset_norm,solver,80)
        valid=torch.isfinite(ref).all(dim=1)&torch.isfinite(ar)&(rr<=1e-3)
        f=Map(model,images,reset_norm)
        _,z=one_call(f,coef)
        r=(f(z)-z)[valid].double()
        delta=(ref-z)[valid].double()
        numerator+=float((r*delta).sum())
        denominator+=float(r.square().sum())
        valid_count+=int(valid.sum())
        calls+=(n+f.calls)*len(raw)
    if valid_count<.8*len(fit_ids) or denominator<=0:
        raise RuntimeError("Scalar calibration failed")
    beta=numerator/denominator
    sync(device)
    meta.update(beta=beta,beta_fit_valid=valid_count,beta_fit_sample_map_calls=calls,
        beta_fit_seconds=time.perf_counter()-start)
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("beta",beta,flush=True)
    # Screen only calibration inputs, with separately solved reference for each corruption.
    rng=torch.Generator(device=device).manual_seed(SEED)
    with (a.out/"screen.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=None
        pos=0
        for bi,(raw,_) in enumerate(loader(fit_ids[:SCREEN_LIMIT])):
            raw=raw.to(device)
            for condition in CONDITIONS:
                images=normalize(corrupt(raw,condition,SEED+bi))
                ref,ar,rr,n=reference_state(model,images,reset_norm,solver,80)
                valid=torch.isfinite(ref).all(dim=1)&torch.isfinite(ar)&(rr<=1e-3)
                f=Map(model,images,reset_norm)
                _,z=one_call(f,coef)
                r=f(z)-z
                d=torch.where(valid[:,None],ref-z,torch.zeros_like(z))
                for family in meta["screen_families"]:
                    for k in range(2):
                        u=direction(d,rng,family,f.sizes)
                        before=f.calls
                        records=paired_screen(lambda p:f(p)-p,z,r,d,u,
                            lambda v:update(f,v,new["feedback_cross"]))
                        assert f.calls-before==32
                        for rec in records:
                            for j in range(len(raw)):
                                ok=bool(valid[j] and u[j].norm()>1e-12)
                                row=dict(sample=fit_ids[pos+j],condition=condition,family=family,
                                    direction=k,t=rec["t"],eligible=int(ok),ref_rel=float(rr[j]),
                                    direction_norm=float(u[j].norm()),reference_calls=n,
                                    nominal_calls=2,probe_calls_per_direction=32)
                                row.update({key:float(v[j]) if ok else "" for key,v in rec.items() if key!="t"})
                                writer=write(handle,writer,row)
            pos+=len(raw)
            handle.flush()
            print(f"screen {pos}/{SCREEN_LIMIT}",flush=True)
    def run(images,method,budget):
        f=Map(model,images,reset_norm)
        if method in ("beta","picard1"):
            _,z=one_call(f,coef)
            z=z+(beta if method=="beta" else 1.)*(f(z)-z)
        else:
            z=init(f,method,coef,new)
        k=f.calls
        state,_=controlled_solver(f,z,budget-k-1,"fixed05")
        ar,rr=metrics(f,state)
        logits=model.decode(f.unpack(state))
        assert f.calls==budget and torch.isfinite(rr).all() and torch.isfinite(logits).all()
        return k,rr,logits.argmax(dim=1)
    with (a.out/"eval.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=None
        pos=0
        for bi,(raw,y) in enumerate(loader(ids)):
            raw,y=raw.to(device),y.to(device)
            xs={c:normalize(corrupt(raw,c,SEED+bi)) for c in CONDITIONS}
            combos=[(c,m,b) for c in CONDITIONS for m in METHODS for b in BUDGETS]
            random.Random(SEED+bi).shuffle(combos)
            if bi==0:
                for m in METHODS: run(xs["clean"],m,10)
            for c,m,b in combos:
                sync(device)
                start=time.perf_counter()
                k,rr,pred=run(xs[c],m,b)
                sync(device)
                elapsed=time.perf_counter()-start
                for j in range(len(raw)):
                    writer=write(handle,writer,dict(sample=ids[pos+j],batch=bi,condition=c,method=m,
                        budget=b,total_map_calls=b,init_map_calls=k,solver_map_calls=b-k-1,
                        final_check_calls=1,rel_residual=float(rr[j]),success_rel=int(rr[j]<=1e-3),
                        correct=int(pred[j]==y[j]),prediction=int(pred[j]),target=int(y[j]),batch_seconds=elapsed))
            pos+=len(raw)
            handle.flush()
            print(f"eval {pos}/{len(ids)}",flush=True)
    meta["completed"]=True
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
