"""Frozen MDEQ directional diagnostics. See configs/rfi_directional_protocol.md."""
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path
import torch

from experiments.rfi_directional_core import decompose, exact_jvp, norms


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
        train=CIFAR10(str(a.data),train=True,download=True,transform=trans)
        fit_ids=torch.randperm(len(train),generator=torch.Generator().manual_seed(41591))[128:384].tolist()
        if cfg["fit_ids"]!=fit_ids:raise RuntimeError("Unexpected calibration IDs")
        if a.mode=="full":
            test=CIFAR10(str(a.data),train=False,download=True,transform=trans)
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
    cohorts_to_run=[("calibration",train,fit_ids[:8] if a.mode=="preflight" else fit_ids)]
    if a.mode=="full":cohorts_to_run.append(("evaluation",test,ids))
    a.out.mkdir(parents=True,exist_ok=False)
    meta=dict(dataset=a.dataset,mode=a.mode,batch=batch,checkpoint_sha256=hashes[0],
              predictors_sha256=hashes[1],feedback_sha256=hashes[2],
              upstream_revision=REVISION,reference_iterations=iterations,
              git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              torch=str(torch.__version__),device=str(dev),completed=False,
              cohorts={name:idx for name,_,idx in cohorts_to_run})
    def save(): (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    save()
    coverage={}
    with (a.out/"directional.csv").open("w",newline="") as handle:
        writer=None
        for cohort,data,idx in cohorts_to_run:
            good=0;strict=0
            loader=DataLoader(Subset(data,idx),batch_size=batch,shuffle=False,num_workers=0)
            for i,(images,_) in enumerate(loader):
                images=images.to(dev)
                ref,ar,rr,calls=reference_state(model,images,reset_norm,broyden,iterations)
                f=Map(model,images,reset_norm);_,h=one_call(f,coef)
                y,dfd,backend,why=exact_jvp(f,h,ref-h)
                r=y-h; r_ref=f(ref)-ref
                def C(v):
                    parts=f.unpack(v)
                    return f.pack([predict([u,context(parts,j)],w)
                                   for j,(u,w) in enumerate(zip(parts,new["feedback_cross"]))])
                out=decompose(h,ref,r,r_ref,ref-h-dfd,C)
                z=h+C(r)
                fs=Map(model,images,reset_norm)
                zs=feedback_initialize(fs,"static_cross",coef,new)
                fr=Map(model,images,reset_norm)
                zr=feedback_initialize(fr,"feedback_cross",coef,new)
                torch.testing.assert_close(z,zr,atol=2e-5,rtol=2e-4)
                final={};initial={}
                for method,mm,state in (("rfi",fr,zr),("static",fs,zs)):
                    if mm.calls!=2:raise RuntimeError("Initializer call count")
                    # Diagnostic initial checks use a separate Map, not the online budget.
                    _,initial[method]=metrics(Map(model,images,reset_norm),state)
                    zz,_=controlled_solver(mm,state,7,"fixed05")
                    _,final[method]=metrics(mm,zz)
                    if mm.calls!=10:raise RuntimeError("Online budget mismatch")
                valid=(rr<=1e-3)&torch.isfinite(rr)&torch.isfinite(ref).all(dim=1)&out["valid_delta"]
                valid &= torch.isfinite(final["static"])&torch.isfinite(final["rfi"])
                static_error=norms(zs-ref,True)/out["delta_norm"].clamp_min(1e-10)
                for k,sid in enumerate(idx[i*batch:i*batch+len(images)]):
                    v=bool(valid[k]);st=v and float(rr[k])<=1e-5
                    good+=v;strict+=st
                    row=dict(dataset=a.dataset,cohort=cohort,sample=sid,eligible=int(v),strict=int(st),
                             reference_rr=float(rr[k]),reference_abs=float(ar[k]),reference_nfe=calls,
                             jvp_backend=backend,jvp_fallback_reason=why,
                             **{key:float(out[key][k]) if v else "" for key in ("delta_norm","q","b","a","e","bound","identity_error")},
                             static_error_ratio=float(static_error[k]) if v else "",
                             initial_rfi_rr=float(initial["rfi"][k]),initial_static_rr=float(initial["static"][k]),
                             final_rfi_rr=float(final["rfi"][k]),final_static_rr=float(final["static"][k]))
                    if writer is None:writer=csv.DictWriter(handle,fieldnames=row);writer.writeheader()
                    writer.writerow(row)
                handle.flush()
                print(f"{cohort} batch {i+1}/{len(loader)} eligible={good} backend={backend}",flush=True)
            coverage[cohort]=dict(total=len(idx),eligible=good,strict=strict,gate=good/len(idx)>=.8)
            meta["coverage"]=coverage;save()
    meta["completed"]=True;save()
    if not all(v["gate"] for v in coverage.values()):
        print("REFERENCE_COVERAGE_GATE_FAILED: retain rows, no primary claim",flush=True)
    else:print("DIRECTIONAL_RUN_COMPLETED",flush=True)


if __name__=="__main__":
    main()
