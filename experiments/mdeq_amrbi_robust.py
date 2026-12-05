"""Frozen A-MRBI robustness and calibration-size assessment."""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.mdeq_headroom import Map, load_reference, reference_state, metrics, sync, REVISION
from experiments.mdeq_learned import Ridge
from experiments.mdeq_feedback import context, one_call
from experiments.mdeq_confirm import init, FROZEN_CHECKPOINT, FROZEN_PREDICTOR, FROZEN_FEEDBACK
from experiments.mdeq_target import MATCHED_SHA
from experiments.mdeq_amrbi import Moments, fit_operator, secant, update, sha
from experiments.mdeq_amrbi_aligned import probe_direction
from experiments.mdeq_transport import controlled_solver

ALIGNED_SHA="a578b40d624e3345eff4351b862ffbaa70eb59d3c379711cd19bee7a1ad0460a"
SINGLE="amrbi_aligned_small_g0.01"
MULTI="amrbi_aligned_multi_g0.01"
CONDITIONS=("clean","noise","contrast","blur")
BUDGETS=(8,10,20)
SEED=40322
TEST_OFFSET=4512
TEST_LIMIT=512
CAL_SIZES=(8,16,32,64)
GAMMA=.01
SCALES=(.25,.5,1.)


def corrupt(x,condition,seed):
    if condition=="clean":
        return x
    if condition=="noise":
        g=torch.Generator(device=x.device).manual_seed(seed)
        return (x+.08*torch.randn(x.shape,generator=g,device=x.device,dtype=x.dtype)).clamp(0,1)
    if condition=="contrast":
        return (.35*(x-.5)+.5).clamp(0,1)
    if condition=="blur":
        return F.avg_pool2d(F.pad(x,(1,1,1,1),mode="replicate"),3,stride=1)
    raise ValueError(condition)


def normalize(x):
    return (x-x.new_tensor([.4914,.4822,.4465])[None,:,None,None])/x.new_tensor([.2023,.1994,.2010])[None,:,None,None]


def rows_write(path,rows):
    with path.open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def small_fit(model,loader,reset_norm,solver,device,n):
    start=time.perf_counter()
    cache=[]
    banks=[Ridge() for _ in range(model.num_branches)]
    calls=valid_count=0
    for images,_ in loader:
        images=normalize(images.to(device))
        ref,ar,rr,nc=reference_state(model,images,reset_norm,solver,80)
        valid=torch.isfinite(ref).all(dim=1)&torch.isfinite(ar)&(rr<=1e-3)
        f=Map(model,images,reset_norm)
        x1=f(f.zero)
        calls+=(nc+f.calls)*len(images)
        valid_count+=int(valid.sum())
        if valid.any():
            for j,(v,t) in enumerate(zip(f.unpack(x1),f.unpack(ref))):
                banks[j].add([v[valid]],t[valid])
            cache.append((images.cpu(),ref.cpu(),valid.cpu()))
    if valid_count<.8*n:
        return None,None,dict(calibration_size=n,valid=valid_count,executed=0,
            reference_predictor_calls=calls,feedback_calls=0,probe_calls=0,
            fit_seconds=time.perf_counter()-start)
    coef={"learned1":[b.finish(device,.01) for b in banks]}
    fb=[Moments() for _ in banks]
    single=[Moments() for _ in banks]
    multi=[Moments() for _ in banks]
    rng=torch.Generator(device=device).manual_seed(SEED)
    feature_calls=probe_calls=0
    for images,ref,valid in cache:
        images,ref,valid=images.to(device),ref.to(device),valid.to(device)
        f=Map(model,images,reset_norm)
        _,z=one_call(f,coef)
        r=f(z)-z
        feature_calls+=f.calls*len(images)
        d=torch.where(valid[:,None],ref-z,torch.zeros_like(z))
        rp,dp=f.unpack(r),f.unpack(d)
        for j in range(len(fb)):
            fb[j].add([rp[j][valid],context(rp,j)[valid]],dp[j][valid])
        before=f.calls
        for k in range(6):
            u=probe_direction(d,f.sizes,rng,"aligned")
            up=f.unpack(u)
            y0=f.unpack(secant(f,z,u,SCALES[0]))
            a=SCALES[k%3]
            y1=y0 if a==SCALES[0] else f.unpack(secant(f,z,u,a))
            for j in range(len(fb)):
                s=Moments.compute([y0[j][valid],context(y0,j)[valid]],up[j][valid])
                single[j].merge(s)
                multi[j].merge(s if a==SCALES[0] else Moments.compute(
                    [y1[j][valid],context(y1,j)[valid]],up[j][valid]))
        assert f.calls-before==20
        probe_calls+=(f.calls-before)*len(images)
    assert all(s.rows==m.rows==6*b.rows for s,m,b in zip(single,multi,fb))
    weights={"rfi":[fit_operator(b,None,0,device=device) for b in fb],
             "single":[fit_operator(b,s,GAMMA,device=device) for b,s in zip(fb,single)],
             "multi":[fit_operator(b,m,GAMMA,device=device) for b,m in zip(fb,multi)]}
    sync(device)
    return coef,weights,dict(calibration_size=n,valid=valid_count,executed=1,
        reference_predictor_calls=calls,feedback_calls=feature_calls,probe_calls=probe_calls,
        fit_seconds=time.perf_counter()-start)


@torch.no_grad()
def evaluate(model,loader,ids,reset_norm,device,coef,new,weights,methods,out,cal_size):
    combos=[(c,m,b) for c in CONDITIONS for m in methods for b in BUDGETS]
    def run(x,method,budget):
        f=Map(model,x,reset_norm)
        if method in weights:
            _,z=one_call(f,coef)
            z=z+update(f,f(z)-z,weights[method])
        else:
            z=init(f,method,coef,new)
        n=f.calls
        state,_=controlled_solver(f,z,budget-n-1,"fixed05")
        ar,rr=metrics(f,state)
        logits=model.decode(f.unpack(state))
        if f.calls!=budget or not torch.isfinite(rr).all() or not torch.isfinite(logits).all():
            raise RuntimeError("Budget or finite-output failure")
        return n,ar,rr,logits.argmax(dim=1)
    with out.open("w",newline="",encoding="utf-8") as handle:
        writer=None
        pos=0
        for bi,(raw,labels) in enumerate(loader):
            raw,labels=raw.to(device),labels.to(device)
            x={c:normalize(corrupt(raw,c,SEED+bi)) for c in CONDITIONS}
            if bi==0:
                for m in methods:
                    run(x["clean"],m,10)
            order=list(combos)
            random.Random(SEED+bi).shuffle(order)
            for c,m,b in order:
                sync(device)
                t=time.perf_counter()
                n,ar,rr,pred=run(x[c],m,b)
                sync(device)
                elapsed=time.perf_counter()-t
                for j in range(len(raw)):
                    row=dict(sample=ids[pos+j],batch=bi,condition=c,method=m,budget=b,
                        calibration_size=cal_size,total_map_calls=b,init_map_calls=n,
                        solver_map_calls=b-n-1,final_check_calls=1,abs_residual=float(ar[j]),
                        rel_residual=float(rr[j]),success_rel=int(rr[j]<=1e-3),
                        prediction=int(pred[j]),target=int(labels[j]),correct=int(pred[j]==labels[j]),
                        batch_seconds=elapsed)
                    if writer is None:
                        writer=csv.DictWriter(handle,fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
            pos+=len(raw)
            handle.flush()
            print(f"cal={cal_size} eval={pos}/{len(ids)}",flush=True)


@torch.no_grad()
def geometry_diagnostic(model,loader,ids,reset_norm,solver,device,coef,weights,out):
    rows=[]
    pos=0
    rng=torch.Generator(device=device).manual_seed(SEED+1)
    for bi,(raw,_) in enumerate(loader):
        raw=raw.to(device)
        for condition in CONDITIONS:
            x=normalize(corrupt(raw,condition,SEED+bi))
            ref,ar,rr,nc=reference_state(model,x,reset_norm,solver,80)
            valid=torch.isfinite(ref).all(dim=1)&torch.isfinite(ar)&(rr<=1e-3)
            f=Map(model,x,reset_norm)
            _,z=one_call(f,coef)
            d=torch.where(valid[:,None],ref-z,torch.zeros_like(z))
            for family in ("isotropic","aligned"):
                u=probe_direction(d,f.sizes,rng,family)
                y=secant(f,z,u,.5)
                den=u.norm(dim=1)
                for method,w in weights.items():
                    err=(update(f,y,w)-u).norm(dim=1)/den.clamp_min(1e-12)
                    for j in range(len(raw)):
                        ok=bool(valid[j] and den[j]>1e-12 and torch.isfinite(err[j]))
                        rows.append(dict(sample=ids[pos+j],condition=condition,direction=family,
                            method=method,reference_valid=int(valid[j]),executed=int(ok),
                            inverse_action_error=float(err[j]) if ok else "",
                            reference_rel_residual=float(rr[j]),direction_norm=float(den[j]),
                            shared_reference_calls=nc,shared_diagnostic_calls=5))
            assert f.calls==5
        pos+=len(raw)
    rows_write(out,rows)


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("stress","lowdata"),default="stress")
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    p.add_argument("--checkpoint",type=Path,default=Path.home()/"Downloads"/"mdeq_cifar.pth")
    p.add_argument("--data",type=Path,default=None)
    p.add_argument("--out",type=Path,default=None)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--batch",type=int,default=8)
    a=p.parse_args()
    if a.batch<1:
        p.error("Batch must be positive")
    a.out=a.out or Path("outputs/mdeq_amrbi_"+a.stage)
    a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()):
        raise FileExistsError("Use an empty output directory")
    paths=[a.checkpoint,Path("outputs/mdeq_learned/predictors.pt"),
           Path("outputs/mdeq_feedback/feedback.pt"),Path("outputs/mdeq_confirm_test/matched_local.pt"),
           Path("outputs/mdeq_amrbi_aligned_dev/amrbi.pt")]
    hashes=[sha(v) for v in paths]
    if hashes!=[FROZEN_CHECKPOINT,FROZEN_PREDICTOR,FROZEN_FEEDBACK,MATCHED_SHA,ALIGNED_SHA]:
        raise RuntimeError("Frozen artifact mismatch")
    old=json.loads(paths[1].with_name("config.json").read_text())
    aligned=json.loads(paths[-1].with_name("config.json").read_text())
    fit_ids=old["fit_ids"]
    if aligned["fit_ids"]!=fit_ids or aligned["amrbi_sha256"]!=ALIGNED_SHA:
        raise RuntimeError("Calibration provenance mismatch")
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
    geo=torch.load(paths[4],map_location=device,weights_only=True)
    weights={"rfi":new["feedback_cross"],"single":geo[SINGLE],"multi":geo[MULTI]}
    if any([w.shape for w in ws]!=[w.shape for w in weights["rfi"]] for ws in weights.values()):
        raise RuntimeError("Capacity mismatch")
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import ToTensor
    from torch.utils.data import DataLoader,Subset
    root=a.data or a.upstream.resolve()/"deq-zoo"/"mdeq"/"mdeq_cifar"/"data"/"cifar10"
    train=CIFAR10(str(root),train=True,download=True,transform=ToTensor())
    test=CIFAR10(str(root),train=False,download=True,transform=ToTensor())
    if fit_ids!=torch.randperm(len(train),generator=torch.Generator().manual_seed(41591))[128:384].tolist():
        raise RuntimeError("Fitting cohort mismatch")
    perm=torch.randperm(len(test),generator=torch.Generator().manual_seed(97153)).tolist()
    # Disjoint from all earlier official test cohorts, and between stages.
    offset=TEST_OFFSET if a.stage=="stress" else TEST_OFFSET+TEST_LIMIT
    ids=perm[offset:offset+TEST_LIMIT]
    for folder in ("mdeq_confirm_test","mdeq_target","mdeq_hyper","mdeq_hyper_confirm"):
        previous=json.loads((Path("outputs")/folder/"config.json").read_text())
        if set(ids)&set(previous["eval_ids"]):
            raise RuntimeError("Test overlap: "+folder)
    loader=DataLoader(Subset(test,ids),batch_size=a.batch,shuffle=False,num_workers=0)
    meta=dict(stage=a.stage,upstream_revision=REVISION,hashes=hashes,fit_ids=fit_ids,
        eval_ids=ids,eval_split="test",test_seed=97153,test_offset=offset,batch=a.batch,
        conditions=CONDITIONS,budgets=BUDGETS,noise_sd=.08,contrast_factor=.35,
        blur="replicate-pad 3x3 box mean",corruption_seed=SEED,
        single=SINGLE,multi=MULTI,gamma=GAMMA,calibration_sizes=CAL_SIZES,
        primary_budget=10,primary_endpoint="equal-weight mean relative residual across three degraded conditions",
        clean_noninferiority_margin_relative=.01,
        primary_controls=["rfi","single"],fit_performed=a.stage=="lowdata",
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None)
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    if a.stage=="stress":
        methods=("zero","learned2","matched_local","rfi","single","multi")
        evaluate(model,loader,ids,reset_norm,device,coef,new,weights,methods,a.out/"eval.csv",256)
        diag_ids=ids[:64]
        diag=DataLoader(Subset(test,diag_ids),batch_size=a.batch,shuffle=False,num_workers=0)
        geometry_diagnostic(model,diag,diag_ids,reset_norm,solver,device,coef,weights,a.out/"geometry.csv")
        meta.update(methods=methods,geometry_ids=diag_ids)
    else:
        fits=[]
        saved={}
        for n in CAL_SIZES:
            fit_loader=DataLoader(Subset(train,fit_ids[:n]),batch_size=a.batch,shuffle=False,num_workers=0)
            small_coef,small_weights,stats=small_fit(model,fit_loader,reset_norm,solver,device,n)
            fits.append(stats)
            rows_write(a.out/"fit.csv",fits)
            if small_coef is None:
                print(f"cal={n} coverage failed",flush=True)
                continue
            saved[str(n)]={"predictor":[w.cpu() for w in small_coef["learned1"]],
                "corrections":{k:[w.cpu() for w in ws] for k,ws in small_weights.items()}}
            evaluate(model,loader,ids,reset_norm,device,small_coef,{},small_weights,
                ("rfi","single","multi"),a.out/f"eval_{n}.csv",n)
        # 256-point frozen reference on this stage's own distinct test cohort.
        evaluate(model,loader,ids,reset_norm,device,coef,new,weights,
                 ("rfi","single","multi"),a.out/"eval_256.csv",256)
        torch.save(saved,a.out/"lowdata.pt")
        meta.update(methods=["rfi","single","multi"],fit_summary=fits,lowdata_sha256=sha(a.out/"lowdata.pt"))
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
