"""Error-aligned multiscale secants versus norm-matched isotropic directions."""
import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import torch

from experiments.mdeq_headroom import Map, load_reference, reference_state, metrics, sync, REVISION
from experiments.mdeq_learned import design, predict
from experiments.mdeq_feedback import context, one_call
from experiments.mdeq_confirm import init, FROZEN_CHECKPOINT, FROZEN_PREDICTOR, FROZEN_FEEDBACK
from experiments.mdeq_target import MATCHED_SHA
from experiments.mdeq_transport import controlled_solver

SCALES = (0.25, 0.50, 1.0)
GAMMAS = (0.01, 0.1, 1.0)
DIRECTIONS = 6
RIDGE = 0.01
SEED = 40320
DEV_OFFSET = 9344
DEV_LIMIT = 256
BUDGETS = (8, 10, 20)
FAMILIES = ("isotropic", "aligned")
SCALE_NAMES = ("small", "middle", "large", "multi")
GEOMETRIES = tuple(f"{family}_{g}" for family in FAMILIES for g in SCALE_NAMES)
CONTROLS = ("zero", "learned2", "matched_local", "feedback_cross", "rfi_refit")
METHODS = CONTROLS + tuple(f"amrbi_{g}_g{v:g}" for g in GEOMETRIES for v in GAMMAS)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


from experiments.mdeq_amrbi import Moments, fit_operator, secant, update


def probe_direction(delta, sizes, generator, family):
    """Match perturbation norm to the observed reference correction."""
    if family == "isotropic":
        u = torch.randn(delta.shape, generator=generator, device=delta.device, dtype=delta.dtype)
    elif family == "aligned":
        coefficients = torch.randn((len(delta), len(sizes)), generator=generator,
                                   device=delta.device, dtype=delta.dtype)
        u = torch.cat([part * coefficients[:, j:j+1]
                       for j,part in enumerate(delta.split(sizes,dim=1))],dim=1)
    else:
        raise ValueError(family)
    return u * (delta.norm(dim=1,keepdim=True) / u.norm(dim=1,keepdim=True).clamp_min(1e-12))


@torch.no_grad()
def fit(model, loader, reset_norm, solver, device, coef):
    banks = [Moments() for _ in range(model.num_branches)]
    geo = {g:[Moments() for _ in banks] for g in GEOMETRIES}
    count = valid_count = reference_calls = feedback_calls = geometry_calls = 0
    start = time.perf_counter()
    rng = torch.Generator(device=device).manual_seed(SEED)
    for bi,(images,_) in enumerate(loader):
        images = images.to(device)
        ref, ar, rr, nc = reference_state(model, images, reset_norm, solver, 80)
        valid = torch.isfinite(ref).all(dim=1) & torch.isfinite(ar) & (rr <= 1e-3)
        f = Map(model, images, reset_norm)
        _,z = one_call(f,coef)
        r = f(z)-z
        count += len(images)
        reference_calls += nc*len(images)
        feedback_calls += f.calls*len(images)
        n = int(valid.sum())
        valid_count += n
        if n:
            rp,dp = f.unpack(r),f.unpack(ref-z)
            for j in range(len(banks)):
                banks[j].add([rp[j][valid],context(rp,j)[valid]],dp[j][valid])
            before = f.calls
            delta = torch.where(valid[:,None],ref-z,torch.zeros_like(z))
            for k in range(DIRECTIONS):
                for family in FAMILIES:
                    u = probe_direction(delta,f.sizes,rng,family)
                    up = f.unpack(u)
                    for si,a in enumerate(SCALES):
                        yp = f.unpack(secant(f,z,u,a))
                        for j in range(len(banks)):
                            stats = Moments.compute([yp[j][valid],context(yp,j)[valid]],up[j][valid])
                            geo[f"{family}_{SCALE_NAMES[si]}"][j].merge(stats)
                            if k % len(SCALES) == si:
                                geo[f"{family}_multi"][j].merge(stats)
            if f.calls-before != 2*DIRECTIONS*len(SCALES)*len(FAMILIES):
                raise RuntimeError("Probe call accounting failure")
            geometry_calls += (f.calls-before)*len(images)
        print(f"fit {bi+1}/{len(loader)} valid={valid_count}/{count}", flush=True)
    if count == 0 or valid_count < .8*count:
        raise RuntimeError("Reference coverage below 80%")
    for g,bank in geo.items():
        if any(m.rows != DIRECTIONS*b.rows for m,b in zip(bank,banks)):
            raise RuntimeError(f"Unmatched probe count in {g}")
    fitted = {"rfi_refit":[fit_operator(b,None,0,device=device) for b in banks]}
    for g,bank in geo.items():
        for gamma in GAMMAS:
            fitted[f"amrbi_{g}_g{gamma:g}"] = [
                fit_operator(b,m,gamma,device=device) for b,m in zip(banks,bank)]
    sync(device)
    return fitted, dict(fit_samples=count,fit_valid=valid_count,
        reference_sample_map_calls=reference_calls,feedback_sample_map_calls=feedback_calls,
        geometry_sample_map_calls=geometry_calls,total_fit_sample_map_calls=reference_calls+feedback_calls+geometry_calls,
        fit_seconds=time.perf_counter()-start,
        feedback_rows=[b.rows for b in banks],geometry_rows={g:[b.rows for b in bank] for g,bank in geo.items()},
        feedback_target_energy=[b.energy for b in banks],geometry_target_energy={g:[b.energy for b in bank] for g,bank in geo.items()})


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    p.add_argument("--checkpoint",type=Path,default=Path.home()/"Downloads"/"mdeq_cifar.pth")
    p.add_argument("--data",type=Path,default=None)
    p.add_argument("--out",type=Path,default=Path("outputs/mdeq_amrbi_aligned_dev"))
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--batch",type=int,default=8)
    a=p.parse_args()
    if a.batch<1:
        p.error("Batch must be positive")
    a.out.mkdir(parents=True,exist_ok=True)
    if any((a.out/k).exists() for k in ("config.json","eval.csv","amrbi.pt")):
        raise FileExistsError("Use a new output directory")
    paths=[a.checkpoint,Path("outputs/mdeq_learned/predictors.pt"),
        Path("outputs/mdeq_feedback/feedback.pt"),Path("outputs/mdeq_confirm_test/matched_local.pt")]
    hashes=[sha(v) for v in paths]
    if hashes!=[FROZEN_CHECKPOINT,FROZEN_PREDICTOR,FROZEN_FEEDBACK,MATCHED_SHA]:
        raise RuntimeError("Frozen CIFAR artifact mismatch")
    source=json.loads(paths[1].with_name("config.json").read_text())
    old=json.loads(paths[2].with_name("config.json").read_text())
    fit_ids=source["fit_ids"]
    if len(set(fit_ids))!=256 or old["fit_ids"]!=fit_ids:
        raise RuntimeError("Fitting cohort mismatch")
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark=False
    device=torch.device(a.device)
    model,reset_norm,broyden=load_reference(a.upstream.resolve(),a.checkpoint.resolve(),device)
    model.requires_grad_(False)
    coef=torch.load(paths[1],map_location=device,weights_only=True)
    new=torch.load(paths[2],map_location=device,weights_only=True)
    new["matched_local"]=torch.load(paths[3],map_location=device,weights_only=True)
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import Compose,Normalize,ToTensor
    from torch.utils.data import DataLoader,Subset
    root=a.data or a.upstream.resolve()/"deq-zoo"/"mdeq"/"mdeq_cifar"/"data"/"cifar10"
    train=CIFAR10(str(root),train=True,download=True,
        transform=Compose([ToTensor(),Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010))]))
    perm=torch.randperm(len(train),generator=torch.Generator().manual_seed(41591)).tolist()
    ids=perm[DEV_OFFSET:DEV_OFFSET+DEV_LIMIT]
    if fit_ids!=perm[128:384] or set(ids)&set(fit_ids):
        raise RuntimeError("Unexpected fitting/development cohort")
    prior=json.loads(Path("outputs/mdeq_amrbi_dev/config.json").read_text())
    if prior["fit_ids"]!=fit_ids or prior["eval_split"]!="train_dev" or set(ids)&set(prior["eval_ids"]):
        raise RuntimeError("Prior A-MRBI cohort mismatch")
    for name in ("mdeq_learned","mdeq_history","mdeq_localized","mdeq_transport","mdeq_feedback","mdeq_confirm","mdeq_hyper_stronger","mdeq_amrbi_dev"):
        path=Path("outputs")/name/"config.json"
        if path.exists():
            previous=json.loads(path.read_text())
            if previous.get("eval_split",previous.get("split","train"))!="test" and set(ids)&set(previous.get("eval_ids",[])):
                raise RuntimeError(f"Development overlap: {name}")
    meta=dict(upstream_revision=REVISION,hashes=hashes,fit_ids=fit_ids,eval_ids=ids,
        fit_split="train",eval_split="train_dev",dev_offset=DEV_OFFSET,dev_seed=41591,
        batch=a.batch,methods=METHODS,budgets=BUDGETS,scales=SCALES,gammas=GAMMAS,
        directions=DIRECTIONS,geometry_seed=SEED,reference_iterations=80,ridge=RIDGE,
        probe_families=FAMILIES,probe_norm="per-sample reference correction L2 norm",
        relative_scales=True,prior_amrbi_sha256=prior["amrbi_sha256"],
        primary_budget=10,selection="aligned multiscale must improve over refit RFI, matched local and strongest matched-probe single scale on development; independent test required",
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None)
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    loader=DataLoader(Subset(train,fit_ids),batch_size=a.batch,shuffle=False,num_workers=0)
    fitted,stats=fit(model,loader,reset_norm,broyden,device,coef)
    expected=[v.shape for v in new["feedback_cross"]]
    if any([v.shape for v in ws]!=expected for ws in fitted.values()):
        raise RuntimeError("Capacity mismatch")
    meta.update(stats)
    meta["parameters_per_correction"]=sum(v.numel() for v in fitted["rfi_refit"])
    meta["refit_max_abs_coefficient_diff"]=max(float((v-w).abs().max()) for v,w in zip(fitted["rfi_refit"],new["feedback_cross"]))
    torch.save({k:[v.cpu() for v in ws] for k,ws in fitted.items()},a.out/"amrbi.pt")
    meta["amrbi_sha256"]=sha(a.out/"amrbi.pt")
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")

    def run(images,method,budget):
        f=Map(model,images,reset_norm)
        if method in fitted:
            _,z=one_call(f,coef)
            z=z+update(f,f(z)-z,fitted[method])
        else:
            z=init(f,method,coef,new)
        n=f.calls
        state,_=controlled_solver(f,z,budget-n-1,"fixed05")
        ar,rr=metrics(f,state)
        logits=model.decode(f.unpack(state))
        if f.calls!=budget or not torch.isfinite(rr).all() or not torch.isfinite(logits).all():
            raise RuntimeError("Budget or finite-output failure")
        return n,ar,rr,logits.argmax(dim=1)

    combos=[(m,b) for m in METHODS for b in BUDGETS]
    with (a.out/"eval.csv").open("w",newline="") as handle:
        writer=None
        for bi,(images,labels) in enumerate(DataLoader(Subset(train,ids),batch_size=a.batch,shuffle=False,num_workers=0)):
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
            print(f"eval {bi+1}/{(len(ids)+a.batch-1)//a.batch}",flush=True)
    print(a.out)


if __name__=="__main__":
    main()
