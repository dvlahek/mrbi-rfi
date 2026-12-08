"""Directional diagnostics on the original contractive graph equilibrium models."""
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path
import torch

from experiments.rfi_directional_core import decompose,norms
from experiments.ignn_rfi import (GraphClassifier,GraphMap,spmm,predict,initialize,fit,solve,
    real_data,make_normalized_graph,induced_edges,CHECKPOINT_BLOBS,REFERENCE_CAP,REFERENCE_TOL,
    synthetic_smoke)


PRODUCT_BLOBS={
    0:("232c3fa5b3f60d01bc442f90ad352d71fffa9bf9","852222d1085508546b946c80070c8141454b80e6"),
    1:("33ef5c8ec131538cb555a14c5448846c38b5b7c2","2b537b9e789a676909cb306a153cd8d986e678bc"),
    2:("1280b4318aff2dc3c14ea41a75da361f1cfb85b2","0ac0ec8c98d3ac40f2c937e031f660d289c570a8")}
METHODS=("static_graph","rfi_graph")


def hashes(p):
    data=p.read_bytes()
    return hashlib.sha256(data).hexdigest(),hashlib.sha1(b"blob "+str(len(data)).encode()+b"\x00"+data).hexdigest()


@torch.no_grad()
def diagnose(model,x,S,rho,coefs,cohort,seed,dataset,provenance):
    f=GraphMap(model,x,S,rho)
    if S.dtype != f.drive.dtype or S.device != f.drive.device:
        raise RuntimeError(f"Graph operator/state mismatch: S={S.dtype}/{S.device}, state={f.drive.dtype}/{f.drive.device}")
    ref,rr,ar=solve(f,f.zero,"picard",REFERENCE_CAP,REFERENCE_TOL)
    if rr>REFERENCE_TOL:
        raise RuntimeError(f"Reference gate failed: {cohort} {rr}")
    nref=f.calls
    a=f(f.zero);h=predict([a],coefs["rfi_graph"]["predictor"],True)
    y=f(h);r=y-h
    d=ref-h
    jd=d-(1-y.square())*rho*spmm(S,d)
    r_ref=f(ref)-ref
    def C(v):
        return predict([v,spmm(S,v)],coefs["rfi_graph"]["correction"],False)
    out=decompose(h,ref,r,r_ref,jd,C,False)
    z=h+C(r)
    del a,y,d,jd,r,r_ref,f
    row=dict(dataset=dataset,cohort=cohort,model_seed=seed,coefficient_provenance=provenance,
             reference_rr=rr,reference_abs=ar,reference_nfe=nref,eligible=int(out["valid_delta"].item()),
             **{k:float(out[k].item()) for k in ("delta_norm","q","b","a","e","bound","identity_error")},
             jvp_backend="analytic_tanh_sparse",nodes=len(x),implicit_dimension=x.shape[0]*h.shape[1])
    del h
    for method in METHODS:
        f=GraphMap(model,x,S,rho)
        zz=initialize(f,method,coefs[method])
        if f.calls!=2 or f.extra_spmm!=1:
            raise RuntimeError("Initializer budget mismatch")
        if method=="rfi_graph":
            torch.testing.assert_close(zz,z,atol=2e-6,rtol=2e-5)
        tag="rfi" if method=="rfi_graph" else "static"
        check=GraphMap(model,x,S,rho);value=check(zz)
        row["initial_"+tag+"_rr"]=float((value-zz).norm()/value.norm().clamp_min(1e-12))
        row[tag+"_error_ratio"]=float((zz-ref).norm()/out["delta_norm"].clamp_min(1e-10))
        del value,check
        final,rr,_=solve(f,zz,"anderson05",8)
        row["final_"+tag+"_rr"]=rr
        if f.calls!=8 or f.extra_spmm!=1:
            raise RuntimeError("Final budget mismatch")
        del f,zz,final
    return row


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("ogbn-arxiv","ogbn-products"),default="ogbn-arxiv")
    p.add_argument("--mode",choices=("smoke","preflight","full"),default="preflight")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--data-root",default=None)
    p.add_argument("--trust-ogb-cache",action="store_true")
    p.add_argument("--seed",type=int,choices=(0,1,2),default=0)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--coefficients",type=Path)
    p.add_argument("--refit-arxiv",action="store_true",help="Secondary analysis only")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    dev=torch.device(a.device)
    torch.manual_seed(a.seed);torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    a.out.mkdir(parents=True,exist_ok=False)
    meta=dict(dataset=a.dataset,mode=a.mode,seed=a.seed,completed=False,
              device=str(dev),torch=str(torch.__version__),
              git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    def save(): (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    save()
    if a.mode=="smoke":
        x,_,edges,idx,classes=synthetic_smoke(a.seed)
        width,rho=8,.95
        train=idx["train"]
        x=((x-x[train].mean(0))/x[train].std(0).clamp_min(1e-6)).clamp(-10,10)
        S=make_normalized_graph(edges,len(x),"csr").to(dtype=torch.float32,device=dev)
        St=make_normalized_graph(induced_edges(edges,len(x),train),len(train),"csr").to(dtype=torch.float32,device=dev)
        xt=x[train].to(dev);x=x.to(dev)
        model=GraphClassifier(x.shape[1],width,classes).to(dev).eval()
        provenance="synthetic"
    else:
        if not a.trust_ogb_cache:p.error("Use --trust-ogb-cache only with the official trusted OGB cache")
        a.checkpoint=a.checkpoint or Path(f"artifacts/{a.dataset}/seed{a.seed}/trained_model.pt")
        c_sha,c_blob=hashes(a.checkpoint)
        expected=CHECKPOINT_BLOBS[a.seed] if a.dataset=="ogbn-arxiv" else PRODUCT_BLOBS[a.seed][0]
        if c_blob!=expected:raise RuntimeError("Original pinned checkpoint required")
        saved=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
        if int(saved["seed"])!=a.seed or int(saved["width"])!=32 or float(saved["rho"])!=.95:
            raise RuntimeError("Checkpoint metadata mismatch")
        width,rho=32,.95
        if a.dataset=="ogbn-products":
            if dev.type!="cuda":raise RuntimeError("Products requires CUDA")
            from experiments.ignn_products import prepare
            a.data_root=a.data_root or "data/ogb-products"
            x,labels,S,xt,St,idx,classes,info=prepare(a,dev)
            meta.update(info);del labels,idx
            a.coefficients=a.coefficients or Path(f"artifacts/{a.dataset}/seed{a.seed}/coefficients.pt")
        else:
            a.data_root=a.data_root or "data/ogb"
            x,_,edges,idx,classes=real_data(a.data_root,True)
            train=idx["train"]
            x=((x-x[train].mean(0,keepdim=True))/x[train].std(0,keepdim=True).clamp_min(1e-6)).clamp(-10,10)
            S=make_normalized_graph(edges,len(x),"csr").to(dtype=torch.float32,device=dev)
            St=make_normalized_graph(induced_edges(edges,len(x),train),len(train),"csr").to(dtype=torch.float32,device=dev)
            xt=x[train].to(dev);x=x.to(dev)
        model=GraphClassifier(x.shape[1],width,classes).to(dev).eval()
        model.load_state_dict(saved["state_dict"],strict=True)
        model.requires_grad_(False)
        meta.update(checkpoint_sha256=c_sha,checkpoint_git_blob=c_blob)
        if a.coefficients is not None:
            sha,blob=hashes(a.coefficients)
            if a.dataset=="ogbn-products" and blob!=PRODUCT_BLOBS[a.seed][1]:
                raise RuntimeError("Original pinned Products coefficients required")
            if a.dataset=="ogbn-arxiv":
                cfg=json.loads(a.coefficients.with_name("config.json").read_text())
                if (cfg["checkpoint_git_blob"]!=c_blob or cfg["model_seed"]!=a.seed
                    or cfg["dataset"]!="ogbn-arxiv" or not cfg["completed"]):
                    raise RuntimeError("Arxiv original run configuration required")
            meta.update(coefficients_sha256=sha,coefficients_git_blob=blob)
            provenance="pinned_original" if a.dataset=="ogbn-products" else "original_local_manifest"
        elif a.dataset=="ogbn-arxiv" and a.refit_arxiv:
            provenance="secondary_refit"
        else:
            p.error("Supply original coefficients, or explicitly request secondary arxiv refit")
    save()
    if provenance in ("synthetic","secondary_refit"):
        coefs={m:fit(model,xt,St,rho,m,dev)[0] for m in METHODS}
        torch.save({m:{k:v.cpu() for k,v in c.items()} for m,c in coefs.items()},a.out/"refitted_coefficients.pt")
    else:
        coefs=torch.load(a.coefficients,map_location=dev,weights_only=True)
    meta["coefficient_provenance"]=provenance
    save()
    cohorts=[("calibration",xt,St)]
    if a.mode in ("full","smoke"):cohorts.append(("evaluation",x,S))
    with (a.out/"directional.csv").open("w",newline="") as handle:
        writer=None
        for cohort,xx,ss in cohorts:
            row=diagnose(model,xx,ss,rho,coefs,cohort,a.seed,a.dataset,provenance)
            if writer is None:writer=csv.DictWriter(handle,fieldnames=row);writer.writeheader()
            writer.writerow(row);handle.flush()
            print(row,flush=True)
    meta["completed"]=True;save()
    print("DIRECTIONAL_GRAPH_COMPLETED",flush=True)


if __name__=="__main__":
    main()
