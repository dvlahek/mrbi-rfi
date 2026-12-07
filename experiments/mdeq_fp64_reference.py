"""Final FP64 Newton-Krylov sensitivity. See configs/rfi_fp64_reference_protocol.md."""
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path
import torch

from experiments.rfi_directional_core import decompose, exact_jvp, norms
from experiments.rfi_reference_geometry import geometry
from experiments.rfi_newton_krylov import refine


def digest(p):
    with p.open("rb") as h:
        return hashlib.file_digest(h,"sha256").hexdigest()


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("cifar10","imagenet"),default="cifar10")
    p.add_argument("--mode",choices=("preflight","full"),default="preflight")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--predictors",type=Path,required=True)
    p.add_argument("--feedback",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--batch",type=int,default=None)
    a=p.parse_args()
    from experiments.mdeq_headroom import Map,load_reference,reference_state,metrics,REVISION
    from experiments.mdeq_confirm import FROZEN_CHECKPOINT,FROZEN_PREDICTOR,FROZEN_FEEDBACK
    from experiments.mdeq_feedback import context,one_call,feedback_initialize
    from experiments.mdeq_learned import predict
    from experiments.mdeq_transport import controlled_solver
    from torchvision.datasets import CIFAR10,ImageNet
    from torchvision.transforms import Compose,Normalize,ToTensor,Resize,CenterCrop
    from torch.utils.data import DataLoader,Subset
    batch=a.batch or (8 if a.dataset=="cifar10" else 2)
    if batch<1 or (a.mode=="full" and batch!=(8 if a.dataset=="cifar10" else 2)):
        p.error("Full protocol requires CIFAR batch 8 or ImageNet batch 2")
    dev=torch.device(a.device)
    torch.manual_seed(3241);torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark=False
    hashes=[digest(v) for v in (a.checkpoint,a.predictors,a.feedback)]
    cfg=json.loads(a.predictors.with_name("config.json").read_text())
    fb=json.loads(a.feedback.with_name("config.json").read_text())
    if a.dataset=="cifar10":
        if tuple(hashes)!=(FROZEN_CHECKPOINT,FROZEN_PREDICTOR,FROZEN_FEEDBACK):
            raise RuntimeError("Original frozen CIFAR artifacts required")
        if (cfg["checkpoint_sha256"]!=hashes[0] or fb["checkpoint_sha256"]!=hashes[0]
            or fb["predictors_sha256"]!=hashes[1] or cfg["upstream_revision"]!=REVISION
            or fb["upstream_revision"]!=REVISION or cfg["split"]!="train"
            or cfg["fit_ids"]!=fb["fit_ids"]):
            raise RuntimeError("CIFAR calibration provenance mismatch")
        model,reset_norm,broyden=load_reference(a.upstream.resolve(),a.checkpoint.resolve(),dev)
        trans=Compose([ToTensor(),Normalize((.4914,.4822,.4465),(.2023,.1994,.2010))])
        train=CIFAR10(str(a.data),train=True,download=False,transform=trans)
        fit_ids=torch.randperm(len(train),generator=torch.Generator().manual_seed(41591))[128:384].tolist()
        if cfg["fit_ids"]!=fit_ids:raise RuntimeError("Unexpected calibration IDs")
        if a.mode=="full":
            test=CIFAR10(str(a.data),train=False,download=False,transform=trans)
            ids=torch.randperm(len(test),generator=torch.Generator().manual_seed(97153))[:128].tolist()
        iterations=80
    else:
        from experiments.mdeq_imagenet import CHECKPOINT_SHA,cohorts
        from experiments.mdeq_imagenet_preflight import load_imagenet
        if hashes[0]!=CHECKPOINT_SHA or cfg!=fb or cfg["upstream_revision"]!=REVISION or cfg["fit_split"]!="val" or cfg["checkpoint_sha256"]!=hashes[0] or cfg["predictors_sha256"]!=hashes[1] or cfg["feedback_sha256"]!=hashes[2]:
            raise RuntimeError("Original ImageNet evaluation manifest and artifacts required")
        model,reset_norm,_,_,_=load_imagenet(a.upstream.resolve(),a.checkpoint.resolve(),dev)
        from torchdeq.solver.broyden import broyden_solver as broyden
        trans=Compose([Resize(256),CenterCrop(224),ToTensor(),Normalize((.485,.456,.406),(.229,.224,.225))])
        train=ImageNet(str(a.data),split="val",transform=trans)
        _,fit_ids,full_ids=cohorts(len(train))
        if (cfg["fit_ids"]!=fit_ids or cfg["eval_ids"]!=full_ids or
            cfg["wnid_mapping_sha256"]!=hashlib.sha256(json.dumps(train.wnids).encode()).hexdigest()):
            raise RuntimeError("ImageNet cohort or class mapping mismatch")
        test=train;ids=full_ids[:128];iterations=120
    model.eval().requires_grad_(False)
    coef=torch.load(a.predictors,map_location=dev,weights_only=True)
    new=torch.load(a.feedback,map_location=dev,weights_only=True)
    # Separate model instance; original FP32 map and coefficients stay untouched.
    if a.dataset=="cifar10":
        model64,reset64,_=load_reference(a.upstream.resolve(),a.checkpoint.resolve(),dev)
    else:
        model64,reset64,_,_,_=load_imagenet(a.upstream.resolve(),a.checkpoint.resolve(),dev)
    model64=model64.eval().requires_grad_(False).double()
    reset64(model64)
    coef64={key:[w.double() for w in weights] for key,weights in coef.items()}
    correction64={key:[w.double() for w in weights] for key,weights in new.items()}
    if any(bool(w[-1].count_nonzero()) for w in new["feedback_cross"]):
        raise RuntimeError("Correction intercept must be exactly zero")
    cohort="calibration" if a.mode=="preflight" else "evaluation"
    data=train if a.mode=="preflight" else test
    idx=fit_ids[:2] if a.mode=="preflight" else ids[:16]
    a.out.mkdir(parents=True,exist_ok=False)
    meta=dict(dataset=a.dataset,mode=a.mode,batch=batch,checkpoint_sha256=hashes[0],
              predictors_sha256=hashes[1],feedback_sha256=hashes[2],
              upstream_revision=REVISION,reference_iterations=iterations,
              solver="fp64_newton_gmres",max_newton=8,krylov=24,target=1e-7,
              strict_rr=1e-5,cohort=cohort,ids=idx,
              git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              torch=str(torch.__version__),device=str(dev),completed=False)
    def save(): (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    save()
    def relative(x,y):
        return float((x.double()-y.double()).norm()/y.double().norm().clamp_min(1e-12))
    def actual_rr(f,z):
        y=f(z)
        return float((y-z).norm()/y.norm().clamp_min(1e-12))
    def measure(f,h,state,weights):
        def C(v):
            parts=f.unpack(v)
            return f.pack([predict([u,context(parts,j)],w)
                           for j,(u,w) in enumerate(zip(parts,weights["feedback_cross"]))])
        y,dfd,backend,why=exact_jvp(f,h,state-h)
        out=geometry(h,state,y-h,f(state)-state,state-h-dfd,C)
        scalars={k:float(out[k][0]) for k in ("q","b","a","e","bound","gamma","uv","uw","vw",
                    "delta_norm","identity_error","squared_identity_error","squared_identity_scaled")}
        good=bool(out["valid_delta"][0]) and all(torch.isfinite(out[k]).all().item() for k in scalars)
        good=good and scalars["identity_error"]<=5e-4 and scalars["squared_identity_scaled"]<=5e-4
        return scalars,good,backend,why
    loader=DataLoader(Subset(data,idx),batch_size=batch,shuffle=False,num_workers=0)
    strict=0
    with (a.out/"fp64_reference.csv").open("w",newline="") as handle, (a.out/"solver_trace.jsonl").open("w") as trace:
        writer=None
        for i,(images,_) in enumerate(loader):
            images=images.to(dev)
            old,old_abs,old_rr,old_calls=reference_state(model,images,reset_norm,broyden,iterations)
            for k,sid in enumerate(idx[i*batch:i*batch+len(images)]):
                image=images[k:k+1]
                state=old[k:k+1].detach()
                f=Map(model,image,reset_norm)
                fd=Map(model64,image.double(),reset64)
                if fd.zero.dtype!=torch.float64:raise RuntimeError("FP64 map was not constructed")
                old32=f(state)
                old64=fd(state.double())
                if old64.dtype!=torch.float64:raise RuntimeError("FP64 output required")
                map_old=relative(old32,old64)
                repeat_old=max(relative(f(state),old32),relative(fd(state.double()),old64))
                candidate,info=refine(fd,state.double())
                new32=f(candidate.float())
                new64=fd(candidate)
                map_new=relative(new32,new64)
                repeat_new=max(relative(f(candidate.float()),new32),relative(fd(candidate),new64))
                rr32=actual_rr(f,candidate.float())
                rr64=actual_rr(fd,candidate)
                replay=actual_rr(f,state)
                _,h=one_call(f,coef)
                _,hd=one_call(fd,coef64)
                oldgeom,ok_old,old_backend,old_why=measure(f,h,state,new)
                newgeom,ok_new,new_backend,new_why=measure(f,h,candidate.float(),new)
                geom64,ok64,backend64,why64=measure(fd,hd,candidate,correction64)
                # Same original FP32 state and coefficients in the paired comparison.
                eligible=bool(ok_old and ok_new and float(old_rr[k])<=1e-3 and replay<=1e-3)
                gate=bool(eligible and ok64 and rr32<=1e-5 and rr64<=1e-5
                          and max(map_old,map_new)<=1e-5 and max(repeat_old,repeat_new)<=1e-6)
                strict+=gate
                row=dict(dataset=a.dataset,cohort=cohort,sample=sid,paired=int(eligible),strict=int(gate),
                         original_reference_rr=float(old_rr[k]),replay_old_rr=replay,
                         refined_fp32_rr=rr32,refined_fp64_rr=rr64,
                         map_difference_old=map_old,map_difference_new=map_new,
                         repeat_difference_old=repeat_old,repeat_difference_new=repeat_new,
                         predictor_difference=relative(h,hd),
                         movement_over_old_delta=float((candidate-state.double()).norm()/(state-h).double().norm().clamp_min(1e-10)),
                         movement_over_old_ref=relative(candidate,state),
                         original_reference_nfe=old_calls,newton_status=info["status"],
                         newton_steps=info["steps"],newton_jvps=info["jvps"],
                         old_backend=old_backend,new_backend=new_backend,fp64_backend=backend64,
                         old_fallback=old_why,new_fallback=new_why,fp64_fallback=why64)
                for name,values in (("old",oldgeom),("new",newgeom),("fp64",geom64)):
                    row.update({name+"_"+key:value for key,value in values.items()})
                if writer is None:writer=csv.DictWriter(handle,fieldnames=row);writer.writeheader()
                writer.writerow(row);handle.flush()
                trace.write(json.dumps(dict(sample=sid,**info))+"\n");trace.flush()
                print(f"sample={sid} old={float(old_rr[k]):.3e} fp32={rr32:.3e} fp64={rr64:.3e} status={info['status']} strict={strict}",flush=True)
                del f,fd,candidate,old32,old64,new32,new64
    meta.update(completed=True,coverage=dict(total=len(idx),strict=strict,strict_gate=strict/len(idx)>=.8))
    save()
    print("FP64_REFERENCE_COMPLETED",meta["coverage"],flush=True)


if __name__=="__main__":
    main()
