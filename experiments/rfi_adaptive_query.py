"""RFI adaptive-query factorial: frozen predictor, equal two-call corrections."""
import argparse,csv,hashlib,json,random,subprocess
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from experiments.mdeq_headroom import Map,load_reference,reference_state,REVISION
from experiments.mdeq_confirm import FROZEN_CHECKPOINT,FROZEN_PREDICTOR,FROZEN_FEEDBACK
from experiments.mdeq_feedback import one_call
from experiments.rfi_adaptive_query_core import (METHODS,FACTORIAL,REFIT,PRIMARY,TARGET,CAP,
    RIDGE,HORIZON,fit_all,diagnostics,fixed_run,target_run,cluster_ci)

def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def write_csv(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        if rows:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def load(a,device):
    from torchvision.datasets import CIFAR10,ImageNet
    from torchvision.transforms import Compose,Normalize,ToTensor,Resize,CenterCrop
    hashes=[digest(p) for p in (a.checkpoint,a.predictors,a.feedback)]
    cfg=json.loads(a.predictors.with_name("config.json").read_text())
    fb=json.loads(a.feedback.with_name("config.json").read_text())
    if a.dataset=="cifar10":
        if tuple(hashes)!=(FROZEN_CHECKPOINT,FROZEN_PREDICTOR,FROZEN_FEEDBACK):
            raise RuntimeError("Original frozen CIFAR artifacts required")
        if (cfg["checkpoint_sha256"]!=hashes[0] or fb["checkpoint_sha256"]!=hashes[0] or
            fb["predictors_sha256"]!=hashes[1] or cfg["upstream_revision"]!=REVISION or
            fb["upstream_revision"]!=REVISION or cfg["split"]!="train" or cfg["fit_ids"]!=fb["fit_ids"]):
            raise RuntimeError("CIFAR provenance mismatch")
        model,reset,broyden=load_reference(a.upstream.resolve(),a.checkpoint.resolve(),device)
        trans=Compose([ToTensor(),Normalize((.4914,.4822,.4465),(.2023,.1994,.2010))])
        train=CIFAR10(str(a.data),train=True,download=True,transform=trans)
        test=CIFAR10(str(a.data),train=False,download=True,transform=trans)
        fit_ids=torch.randperm(len(train),generator=torch.Generator().manual_seed(41591))[128:384].tolist()
        perm=torch.randperm(len(test),generator=torch.Generator().manual_seed(97153)).tolist()
        ids=perm[8000:8512]
        excluded=perm[:8000]
        iterations=80
        pc,fc=cfg,fb
    else:
        from experiments.mdeq_imagenet import CHECKPOINT_SHA,cohorts
        from experiments.mdeq_imagenet_preflight import load_imagenet
        if (hashes[0]!=CHECKPOINT_SHA or cfg!=fb or cfg["upstream_revision"]!=REVISION or
            cfg["fit_split"]!="val" or cfg["checkpoint_sha256"]!=hashes[0] or
            cfg["predictors_sha256"]!=hashes[1] or cfg["feedback_sha256"]!=hashes[2]):
            raise RuntimeError("Original ImageNet provenance required")
        model,reset,_,_,_=load_imagenet(a.upstream.resolve(),a.checkpoint.resolve(),device)
        from torchdeq.solver.broyden import broyden_solver as broyden
        trans=Compose([Resize(256),CenterCrop(224),ToTensor(),Normalize((.485,.456,.406),(.229,.224,.225))])
        train=test=ImageNet(str(a.data),split="val",transform=trans)
        _,fit_ids,previous=cohorts(len(train))
        if (cfg["eval_ids"]!=previous or cfg["wnid_mapping_sha256"]!=hashlib.sha256(json.dumps(train.wnids).encode()).hexdigest()):
            raise RuntimeError("ImageNet mapping mismatch")
        perm=torch.randperm(len(test),generator=torch.Generator().manual_seed(97154)).tolist()
        ids=perm[4000:4512];excluded=perm[:4000];iterations=120
        pc,fc=cfg["predictor_fit"],cfg["feedback_fit"]
    if cfg["fit_ids"]!=fit_ids or len(ids)!=512 or len(set(ids))!=512 or set(ids)&set(excluded):
        raise RuntimeError("Unexpected split")
    if a.dataset=="imagenet" and set(ids)&set(fit_ids):raise RuntimeError("Calibration overlap")
    old=dict(predictor_seconds=float(pc["fit_seconds"]),
             predictor_map_sample_calls=int(pc["fit_map_sample_calls"]),
             static_cross_seconds=float(fc["additional_fit_seconds"]),
             static_cross_map_sample_calls=int(fc["additional_fit_map_sample_calls"]),
             predictor_gpu=cfg.get("gpu"),feedback_gpu=fb.get("gpu"),
             predictor_manifest_sha256=digest(a.predictors.with_name("config.json")),
             feedback_manifest_sha256=digest(a.feedback.with_name("config.json")))
    model.eval().requires_grad_(False)
    coef=torch.load(a.predictors,map_location=device,weights_only=True)
    frozen=torch.load(a.feedback,map_location=device,weights_only=True)
    return model,reset,broyden,train,test,fit_ids,ids,iterations,coef,frozen,hashes,old

def calibration_cost(m,fit,old):
    sec=old["predictor_seconds"];calls=old["predictor_map_sample_calls"]
    inc_s=0.;inc_n=0
    if m=="static_cross":
        inc_s=old["static_cross_seconds"];inc_n=old["static_cross_map_sample_calls"]
    elif m in REFIT:
        inc_s=fit["shared_seconds"]+fit["arm_seconds"][m]
        inc_n=fit["shared_map_sample_calls"]+fit["arm_map_sample_calls"][m]
    return sec+inc_s,calls+inc_n,inc_s,inc_n

def summarize(rows,fit,old,batch):
    by={m:sorted([r for r in rows if r["method"]==m],key=lambda x:x["sample"]) for m in METHODS}
    out=[]
    for m in METHODS:
        v=by[m];eligible=[r for r in v if r["eligible"]]
        batches={r["batch"]:r for r in v}
        sec=float(np.mean([r["target_seconds"] for r in batches.values()]))
        fixed_sec=float(np.mean([r["fixed_seconds"] for r in batches.values()]))
        nfe=float(np.mean([r["target_calls"] for r in v]))
        cs,cn,inc_s,inc_n=calibration_cost(m,fit,old)
        before=sum(r["delta_sq"] for r in eligible)
        after=sum(r["error_sq"] for r in eligible)
        out.append(dict(method=m,n=len(v),eligible=len(eligible),
            mean_final_rr=float(np.mean([r["final_rr"] for r in v])),
            median_final_rr=float(np.median([r["final_rr"] for r in v])),
            accuracy=float(np.mean([r["correct"] for r in v])),
            mean_initial_rr=float(np.mean([r["initial_rr"] for r in v])),
            mean_error_ratio=float(np.mean([r["state_error_ratio"] for r in eligible])) if eligible else None,
            mean_correction_norm_ratio=float(np.mean([r["correction_norm_ratio"] for r in eligible])) if eligible else None,
            mean_cosine=float(np.mean([r["cosine"] for r in eligible])) if eligible else None,
            mse_gain_pct=100*(1-after/before) if before else None,
            state_improved=sum(r["error_sq"]<r["delta_sq"] for r in eligible),
            state_hurt=sum(r["error_sq"]>r["delta_sq"] for r in eligible),
            target_success=float(np.mean([r["target_success"] for r in v])),
            mean_target_calls=nfe,mean_target_batch_seconds=sec,
            mean_fixed_batch_seconds=fixed_sec,calibration_seconds=cs,calibration_map_sample_calls=cn,
            incremental_calibration_seconds=inc_s,incremental_calibration_map_sample_calls=inc_n,
            projected_total_seconds=cs+HORIZON/batch*sec,
            projected_total_map_sample_calls=cn+HORIZON*nfe))
    comparisons=[]
    # all controls relative to adaptive-residual, plus the other factorial simple effects
    contrasts=[("adaptive_residual",m) for m in METHODS if m!="adaptive_residual"]
    contrasts.extend([("adaptive_map","static_map"),("static_residual","static_map")])
    for m,other in contrasts:
        a,b=by[m],by[other]
        if [r["sample"] for r in a]!=[r["sample"] for r in b]:raise RuntimeError("Paired IDs mismatch")
        x=np.array([r["final_rr"] for r in a]);y=np.array([r["final_rr"] for r in b])
        batches=sorted({r["batch"] for r in a})
        xa=[np.mean([r["final_rr"] for r in a if r["batch"]==i]) for i in batches]
        ya=[np.mean([r["final_rr"] for r in b if r["batch"]==i]) for i in batches]
        lo,hi=cluster_ci(xa,ya)
        e=[(r,s) for r,s in zip(a,b) if r["eligible"] and s["eligible"]]
        er1=sum(r["error_sq"] for r,s in e);er2=sum(s["error_sq"] for r,s in e)
        comparisons.append(dict(method=m,comparator=other,n=len(a),reduction_pct=100*(1-x.mean()/y.mean()),
            ci_low=lo,ci_high=hi,wins=int((x<y).sum()),losses=int((x>y).sum()),ties=int((x==y).sum()),
            common_eligible=len(e),state_mse_reduction_pct=100*(1-er1/er2) if er2 else None,
            state_wins=sum(r["error_sq"]<s["error_sq"] for r,s in e),
            state_losses=sum(r["error_sq"]>s["error_sq"] for r,s in e)))
    return out,comparisons

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("cifar10","imagenet"),default="cifar10")
    p.add_argument("--mode",choices=("preflight","full"),default="preflight")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    for name in ("checkpoint","predictors","feedback","data","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    batch=8 if a.dataset=="cifar10" else 2
    device=torch.device(a.device)
    torch.manual_seed(3241);torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark=False
    model,reset,broyden,train,test,fit_ids,ids,iters,coef,frozen,hashes,old=load(a,device)
    if a.mode=="preflight":fit_ids=fit_ids[:8];ids=ids[:8]
    a.out.mkdir(parents=True,exist_ok=False)
    meta=dict(completed=False,dataset=a.dataset,mode=a.mode,batch=batch,
        fit_ids=fit_ids,eval_ids=ids,eval_split="test" if a.dataset=="cifar10" else "val",
        checkpoint_sha256=hashes[0],predictors_sha256=hashes[1],feedback_sha256=hashes[2],
        upstream_revision=REVISION,reference_iterations=iters,ridge=RIDGE,methods=METHODS,
        primary_budget=PRIMARY,target=TARGET,target_cap=CAP,horizon=HORIZON,
        original_calibration=old,torch=str(torch.__version__),cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
        git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        tracked_git_status=subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True))
    write_json(a.out/"config.json",meta)
    def loader(data,idx):return DataLoader(Subset(data,idx),batch_size=batch,shuffle=False,num_workers=0)
    new,fit=fit_all(model,loader(train,fit_ids),reset,broyden,device,coef,iters)
    torch.save({m:[w.cpu() for w in ws] for m,ws in new.items()},a.out/"corrections.pt")
    meta["calibration"]=fit;meta["corrections_sha256"]=digest(a.out/"corrections.pt")
    write_json(a.out/"config.json",meta)
    all_rows=[];reference_good=0
    with (a.out/"eval.csv").open("w",newline="",encoding="utf-8") as file:
        writer=None
        for bi,(images,labels) in enumerate(loader(test,ids)):
            images,labels=images.to(device),labels.to(device)
            ref,ar,rr,calls=reference_state(model,images,reset,broyden,iters)
            valid=torch.isfinite(ref).all(dim=1)&torch.isfinite(ar)&torch.isfinite(rr)&(rr<=1e-3)
            reference_good+=int(valid.sum())
            fd=Map(model,images,reset);_,h=one_call(fd,coef)
            order=list(METHODS);random.Random(92813+bi).shuffle(order)
            for m in order:
                z,fa,fr,pred,fs=fixed_run(model,images,reset,device,m,coef,new,frozen)
                g=diagnostics(fd,h,z,ref,valid)
                tr,hit,n,ts=target_run(model,images,reset,broyden,device,m,coef,new,frozen)
                for k,sid in enumerate(ids[bi*batch:bi*batch+len(images)]):
                    v=bool(g["eligible"][k])
                    row=dict(dataset=a.dataset,batch=bi,sample=sid,method=m,label=int(labels[k]),prediction=int(pred[k]),
                        correct=int(pred[k]==labels[k]),init_calls=2,fixed_calls=PRIMARY,final_abs=float(fa[k]),
                        final_rr=float(fr[k]),fixed_seconds=fs,target_calls=n,target_seconds=ts,
                        target_first_hit=int(hit[k]),target_rr=float(tr[k]),target_success=int(tr[k]<=TARGET),
                        reference_rr=float(rr[k]),reference_calls=calls,diagnostic_common_calls=1,diagnostic_arm_calls=1,reference_eligible=int(valid[k]),eligible=int(v),
                        initial_rr=float(g["initial_rr"][k]))
                    for key in ("delta_sq","error_sq","state_error_ratio","correction_norm_ratio","cosine","gain","gain_identity_error"):
                        row[key]=float(g[key][k]) if v else None
                    if writer is None:writer=csv.DictWriter(file,fieldnames=list(row));writer.writeheader()
                    writer.writerow(row);all_rows.append(row)
            file.flush()
            print(f"{a.dataset} eval {(bi+1)*batch}/{len(ids)} reference eligible={reference_good}",flush=True)
    keys={(r["sample"],r["method"]) for r in all_rows}
    if keys!={(i,m) for i in ids for m in METHODS} or len(all_rows)!=len(keys):raise RuntimeError("Duplicate or missing evaluations")
    if any(not (r["fixed_calls"]==10 and r["init_calls"]==2 and r["target_calls"]<=40) for r in all_rows):
        raise RuntimeError("Budget mismatch")
    if any(r["eligible"] and r["gain_identity_error"]>1e-5 for r in all_rows):
        raise RuntimeError("Gain identity check failed")
    summary,comparisons=summarize(all_rows,fit,old,batch)
    write_csv(a.out/"summary.csv",summary);write_csv(a.out/"comparisons.csv",comparisons)
    primary=next(x for x in comparisons if x["method"]=="adaptive_residual" and x["comparator"]=="static_residual")
    meta.update(completed=True,rows=len(all_rows),reference_coverage=reference_good/len(ids),
        mechanism_coverage=primary["common_eligible"]/len(ids),primary=primary,
        primary_gate=bool(a.mode=="full" and primary["reduction_pct"]>=5 and primary["ci_low"] is not None and primary["ci_low"]>0),
        mechanism_gate=bool(a.mode=="full" and primary["common_eligible"]/len(ids)>=.8 and primary["state_mse_reduction_pct"] is not None and primary["state_mse_reduction_pct"]>0),
        original_gpu_matches=bool(meta["gpu"] and meta["gpu"]==old["predictor_gpu"]==old["feedback_gpu"]))
    # Conservative practical criterion: all prespecified learned alternatives,
    # not a favorable comparator selected after observing outcomes.
    by_method={row["method"]:row for row in summary}
    r=by_method["adaptive_residual"]
    learned=[m for m in METHODS if m not in ("adaptive_residual","picard","half")]
    practical=[]
    for m in learned:
        b=by_method[m]
        practical.append(dict(method="adaptive_residual",comparator=m,
            target_success_delta=r["target_success"]-b["target_success"],
            target_online_seconds_delta=r["mean_target_batch_seconds"]-b["mean_target_batch_seconds"],
            total_seconds_delta=r["projected_total_seconds"]-b["projected_total_seconds"],
            total_map_sample_calls_delta=r["projected_total_map_sample_calls"]-b["projected_total_map_sample_calls"],
            matched_or_better_success=bool(r["target_success"]>=b["target_success"]),
            lower_projected_time=bool(r["projected_total_seconds"]<b["projected_total_seconds"])))
    write_csv(a.out/"practical_comparisons.csv",practical)
    meta["practical_screen"]=bool(a.mode=="full" and all(x["matched_or_better_success"] and x["lower_projected_time"] for x in practical))
    meta["practical_gate"]=bool(meta["practical_screen"] and meta["original_gpu_matches"])
    meta["practical_gate_note"]="Projected 50k-image horizon; GPU-name match is necessary, not sufficient for controlled hardware timing."
    write_json(a.out/"config.json",meta)
    print("RFI_ADAPTIVE_QUERY_COMPLETED",len(ids),json.dumps(primary),flush=True)

if __name__=="__main__":
    main()
