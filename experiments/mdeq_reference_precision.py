"""Secondary paired precision and direct geometry. See configs/rfi_reference_precision_protocol.md."""
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path
import torch

from experiments.rfi_directional_core import decompose, exact_jvp, norms
from experiments.rfi_reference_geometry import geometry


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
    cohort="calibration" if a.mode=="preflight" else "evaluation"
    data=train if a.mode=="preflight" else test
    idx=fit_ids[:8] if a.mode=="preflight" else ids
    a.out.mkdir(parents=True,exist_ok=False)
    meta=dict(dataset=a.dataset,mode=a.mode,batch=batch,checkpoint_sha256=hashes[0],
              predictors_sha256=hashes[1],feedback_sha256=hashes[2],
              upstream_revision=REVISION,reference_iterations=iterations,
              refine_iterations=240,refine_memory=iterations,refine_tol=1e-6,
              refine_stop_mode="rel",strict_rr=1e-5,cohort=cohort,ids=idx,
              git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              torch=str(torch.__version__),device=str(dev),completed=False)
    def save(): (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    save()
    loader=DataLoader(Subset(data,idx),batch_size=batch,shuffle=False,num_workers=0)
    paired=strict=improved=0
    with (a.out/"reference_precision.csv").open("w",newline="") as handle:
        writer=None
        for i,(images,_) in enumerate(loader):
            images=images.to(dev)
            old,old_abs,old_rr,old_calls=reference_state(model,images,reset_norm,broyden,iterations)
            f=Map(model,images,reset_norm)
            candidate,_,_=broyden(f,old.clone(),max_iter=240,LBFGS_thres=iterations,
                                    tol=1e-6,stop_mode="rel",ls=False)
            cand_abs,cand_rr=metrics(f,candidate)
            refine_calls=f.calls
            choose=torch.isfinite(candidate).all(dim=1)&torch.isfinite(cand_rr)&(
                (~torch.isfinite(old_rr))|(cand_rr<old_rr))
            ref=torch.where(choose[:,None],candidate,old)
            rr=torch.where(choose,cand_rr,old_rr)
            abs_res=torch.where(choose,cand_abs,old_abs)
            del candidate
            f=Map(model,images,reset_norm);_,h=one_call(f,coef)
            def C(v):
                parts=f.unpack(v)
                return f.pack([predict([u,context(parts,j)],w)
                               for j,(u,w) in enumerate(zip(parts,new["feedback_cross"]))])
            if any(bool(w[-1].count_nonzero()) for w in new["feedback_cross"]):
                raise RuntimeError("Correction intercept must be exactly zero")
            outputs={}
            for name,state,residual in (("old",old,old_rr),("new",ref,rr)):
                y,dfd,backend,why=exact_jvp(f,h,state-h)
                r=y-h;r_ref=f(state)-state
                jd=state-h-dfd
                out=geometry(h,state,r,r_ref,jd,C)
                valid=(residual<=1e-3)&torch.isfinite(residual)&torch.isfinite(state).all(dim=1)&out["valid_delta"]
                outputs[name]=(out,valid,backend,why)
                del y,dfd,r,r_ref,jd
            movement=norms(ref-old,True)
            move_delta=movement/norms(old-h,True).clamp_min(1e-10)
            move_ref=movement/norms(old,True).clamp_min(1e-10)
            for k,sid in enumerate(idx[i*batch:i*batch+len(images)]):
                old_valid=bool(outputs["old"][1][k]);new_valid=bool(outputs["new"][1][k])
                pair=old_valid and new_valid
                st=pair and float(rr[k])<=1e-5
                paired+=pair;strict+=st;improved+=bool(choose[k])
                row=dict(dataset=a.dataset,cohort=cohort,sample=sid,paired=int(pair),strict=int(st),
                         refined_selected=int(choose[k]),old_rr=float(old_rr[k]),candidate_rr=float(cand_rr[k]),
                         new_rr=float(rr[k]),old_abs=float(old_abs[k]),new_abs=float(abs_res[k]),
                         old_reference_nfe=old_calls,refinement_nfe=refine_calls,
                         movement_over_old_delta=float(move_delta[k]),movement_over_old_ref=float(move_ref[k]))
                for name,(out,valid,backend,why) in outputs.items():
                    row[name+"_eligible"]=int(valid[k]);row[name+"_jvp_backend"]=backend
                    row[name+"_jvp_fallback_reason"]=why
                    for key in ("delta_norm","q","b","a","e","bound","identity_error","gamma","uv","uw","vw","squared_identity_error","squared_identity_scaled"):
                        value=float(out[key][k])
                        row[name+"_"+key]=value if bool(valid[k]) and torch.isfinite(out[key][k]) else ""
                if writer is None:writer=csv.DictWriter(handle,fieldnames=row);writer.writeheader()
                writer.writerow(row)
            handle.flush()
            print(f"{cohort} batch {i+1}/{len(loader)} paired={paired} strict={strict} improved={improved}",flush=True)
    meta.update(completed=True,coverage=dict(total=len(idx),paired=paired,strict=strict,
                improved=improved,strict_gate=strict/len(idx)>=.8))
    save()
    print("REFERENCE_PRECISION_COMPLETED",meta["coverage"],flush=True)


if __name__=="__main__":
    main()
