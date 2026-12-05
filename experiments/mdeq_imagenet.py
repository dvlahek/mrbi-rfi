"""ImageNet MDEQ baseline and fixed-protocol residual-feedback evaluation."""
import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import torch

from experiments.mdeq_imagenet_preflight import load_imagenet
from experiments.mdeq_headroom import Map, metrics, sync, REVISION
from experiments.mdeq_learned import fit
from experiments.mdeq_feedback import fit_feedback
from experiments.mdeq_confirm import fit_control, init
from experiments.mdeq_transport import controlled_solver

CHECKPOINT_SHA = "5894904aebc1a9fef4123b58432f176475945b84783bb77a98e5bc5464e232b9"
# Fiksna permutacija validacijskog skupa.
SEED = 97154
METHODS = ("zero", "learned2", "static_cross", "feedback_local", "matched_local", "feedback_cross")
SOLVERS = ("fixed_point", "anderson05")
BUDGETS = (10, 20, 27)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cohorts(n):
    if n != 50000:
        raise ValueError(f"Expected complete official ImageNet validation set, got {n}")
    p = torch.randperm(n, generator=torch.Generator().manual_seed(SEED)).tolist()
    return p[:1000], p[1000:1256], p[2000:3000]


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2)+"\n", encoding="utf-8")


def rows_to_csv(handle, writer, rows):
    for row in rows:
        if writer is None:
            writer = csv.DictWriter(handle, fieldnames=row.keys())
            writer.writeheader()
        writer.writerow(row)
    handle.flush()
    return writer


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("baseline","experiment"), default="baseline")
    p.add_argument("--data", type=Path, required=True, help="Official torchvision ImageNet root (archives or extracted data with devkit metadata)")
    p.add_argument("--upstream", type=Path, default=Path("../torchdeq-reference"))
    p.add_argument("--checkpoint", type=Path, default=Path.home()/"Downloads"/"mdeq_imagenet.pth")
    p.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--fit-split", choices=("train","val"), default="val")
    p.add_argument("--baseline-config", type=Path, default=Path("outputs/mdeq_imagenet_baseline/config.json"))
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    if not 1<=a.batch<=8:
        p.error("Batch must be between 1 and 8")
    a.out = a.out or Path("outputs/mdeq_imagenet_"+a.stage)
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out/"eval.csv").exists() or (a.out/"config.json").exists():
        raise FileExistsError("Use a new output directory")
    if digest(a.checkpoint)!=CHECKPOINT_SHA:
        raise RuntimeError("Checkpoint does not match the validated ImageNet artifact")
    device=torch.device(a.device)
    torch.manual_seed(3241)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark=False
    model, reset_norm, fixed_point, args, wrapper = load_imagenet(a.upstream.resolve(), a.checkpoint.resolve(), device)
    from torchdeq.solver.broyden import broyden_solver
    from torchvision.datasets import ImageNet
    from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
    from torch.utils.data import DataLoader, Subset
    transform=Compose([Resize(256),CenterCrop(224),ToTensor(),
        Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])
    val=ImageNet(str(a.data),split="val",transform=transform)
    if len(val.wnids)!=1000 or val.wnids!=sorted(val.wnids) or not all(v.startswith("n") and len(v)==9 and v[1:].isdigit() for v in val.wnids):
        raise RuntimeError("Expected 1,000 sorted ImageNet WordNet identifiers")
    base_ids, calibration_ids, eval_ids=cohorts(len(val))
    mapping=hashlib.sha256(json.dumps(val.wnids).encode()).hexdigest()
    def loader(dataset, ids):
        return DataLoader(Subset(dataset,ids),batch_size=a.batch,shuffle=False,num_workers=0)
    meta=dict(stage=a.stage,upstream_revision=REVISION,checkpoint_sha256=CHECKPOINT_SHA,
        checkpoint_wrapper=wrapper,wnid_mapping_sha256=mapping,wnids=val.wnids,
        data=str(a.data.resolve()),seed=SEED,batch=a.batch,torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda,gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
        preprocessing="torchvision Resize(256), CenterCrop(224), RGB ToTensor, ImageNet normalization",
        baseline_ids=base_ids,eval_ids=eval_ids)
    if a.stage=="baseline":
        total=correct1=correct5=0
        with (a.out/"eval.csv").open("w",newline="",encoding="utf-8") as handle:
            writer=None
            for bi,(images,labels) in enumerate(loader(val,base_ids)):
                images,labels=images.to(device),labels.to(device)
                f=Map(model,images,reset_norm)
                z,_,_=fixed_point(f,f.zero,max_iter=26,tol=args.f_tol,stop_mode=args.f_stop_mode,tau=args.tau)
                logits=model.decode(f.unpack(z))
                if bi==0:
                    official=model(images)
                    torch.testing.assert_close(logits,official,atol=5e-4,rtol=5e-4)
                    meta["real_image_logits_max_abs_difference"]=(logits-official).abs().max().item()
                    meta["latent_dimension"]=f.zero.shape[1]
                ar,rr=metrics(f,z)
                if not torch.isfinite(logits).all() or not torch.isfinite(rr).all():
                    raise FloatingPointError("Nonfinite baseline")
                top=logits.topk(5,dim=1).indices
                hit1=top[:,0]==labels
                hit5=(top==labels[:,None]).any(dim=1)
                correct1+=int(hit1.sum())
                correct5+=int(hit5.sum())
                total+=len(images)
                writer=rows_to_csv(handle,writer,[dict(sample=base_ids[bi*a.batch+j],target=int(labels[j]),
                    prediction=int(top[j,0]),correct=int(hit1[j]),correct5=int(hit5[j]),total_map_calls=f.calls,
                    abs_residual=float(ar[j]),rel_residual=float(rr[j])) for j in range(len(images))])
                if bi%25==0:
                    print(f"baseline {total}/1000 top1={correct1/total:.4f}",flush=True)
        meta.update(baseline_samples=total,top1=correct1/total,top5=correct5/total,
            baseline_sanity_pass=0.65<=correct1/total<=0.85,
            official_reported_top1=0.757)
        save_json(a.out/"config.json",meta)
        print({k:meta[k] for k in ("top1","top5","baseline_sanity_pass","real_image_logits_max_abs_difference")})
        return
    base=json.loads(a.baseline_config.read_text(encoding="utf-8"))
    if not (base.get("stage")=="baseline" and base.get("baseline_sanity_pass") and
            base.get("baseline_samples")==1000 and base.get("checkpoint_sha256")==CHECKPOINT_SHA and
            base.get("upstream_revision")==REVISION and base.get("baseline_ids")==base_ids and
            base.get("wnid_mapping_sha256")==mapping and base.get("data")==str(a.data.resolve())):
        raise RuntimeError("Run and verify the baseline stage first")
    if a.fit_split=="train":
        training=ImageNet(str(a.data),split="train",transform=transform)
        if training.wnids!=val.wnids or len(training)!=1281167:
            raise RuntimeError("Training data or class mapping mismatch")
        fit_ids=torch.randperm(len(training),generator=torch.Generator().manual_seed(SEED+1))[:256].tolist()
    else:
        training=val
        fit_ids=calibration_ids
    fit_loader=loader(training,fit_ids)
    # Exact same feature construction and ridge values as CIFAR; only
    # fitted coefficients and frozen backbone change across datasets.
    iterations=120
    ridge=0.01
    coef,s1=fit(model,fit_loader,reset_norm,broyden_solver,device,iterations,ridge)
    new,s2=fit_feedback(model,fit_loader,reset_norm,broyden_solver,device,coef,iterations,ridge)
    new["matched_local"],s3=fit_control(model,fit_loader,reset_norm,broyden_solver,device,coef,iterations,ridge)
    torch.save({k:[v.cpu() for v in vs] for k,vs in coef.items()},a.out/"predictors.pt")
    torch.save({k:[v.cpu() for v in vs] for k,vs in new.items()},a.out/"feedback.pt")
    meta.update(fit_split=a.fit_split,fit_ids=fit_ids,eval_split="val",reference_iterations=iterations,
        ridge=ridge,methods=METHODS,solvers=SOLVERS,budgets=BUDGETS,primary_budget=10,
        primary_solver="anderson05",primary_controls=["learned2","matched_local"],
        predictor_fit=s1,feedback_fit=s2,matched_fit=s3,
        predictors_sha256=digest(a.out/"predictors.pt"),feedback_sha256=digest(a.out/"feedback.pt"))
    coverage=min(s1["fit_valid"],s2["fit_valid"],s3["control_fit_valid"])/len(fit_ids)
    meta["reference_coverage"]=coverage
    save_json(a.out/"config.json",meta)
    if coverage<0.8:
        raise RuntimeError(f"Reference coverage {coverage:.1%} below fixed 80% gate; no evaluation performed")
    def run(images,method,solver,budget):
        f=Map(model,images,reset_norm)
        z=init(f,method,coef,new)
        n=f.calls
        if solver=="fixed_point":
            # Use the same upstream iteration and returned-state rule for all initializers.
            state,_,_=fixed_point(f,z,max_iter=budget-n-1,tol=0.0,stop_mode="abs",tau=args.tau)
        else:
            state,_=controlled_solver(f,z,budget-n-1,"fixed05")
        ar,rr=metrics(f,state)
        logits=model.decode(f.unpack(state))
        if f.calls!=budget or not torch.isfinite(logits).all() or not torch.isfinite(rr).all():
            raise RuntimeError("Invalid budget or nonfinite result")
        return f.calls,n,ar,rr,logits.topk(5,dim=1).indices
    combos=[(m,s,b) for m in METHODS for s in SOLVERS for b in BUDGETS]
    with (a.out/"eval.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=None
        for bi,(images,labels) in enumerate(loader(val,eval_ids)):
            images,labels=images.to(device),labels.to(device)
            if bi==0:
                for m,s in [(m,s) for m in METHODS for s in SOLVERS]:
                    run(images,m,s,min(BUDGETS))
            order=list(combos)
            random.Random(SEED+bi).shuffle(order)
            for method,solver,budget in order:
                sync(device)
                start=time.perf_counter()
                calls,n,ar,rr,top=run(images,method,solver,budget)
                sync(device)
                elapsed=time.perf_counter()-start
                rows=[dict(sample=eval_ids[bi*a.batch+j],batch=bi,method=method,solver=solver,budget=budget,
                    total_map_calls=calls,init_map_calls=n,solver_map_calls=calls-n-1,final_check_calls=1,
                    abs_residual=float(ar[j]),rel_residual=float(rr[j]),success_rel=int(rr[j]<=1e-3),
                    target=int(labels[j]),prediction=int(top[j,0]),correct=int(top[j,0]==labels[j]),
                    correct5=int((top[j]==labels[j]).any()),batch_seconds=elapsed) for j in range(len(images))]
                writer=rows_to_csv(handle,writer,rows)
            print(f"evaluation batch {bi+1}/{(len(eval_ids)+a.batch-1)//a.batch}",flush=True)
    print(a.out)


if __name__=="__main__":
    main()
