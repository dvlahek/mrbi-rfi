"""Real continuation and controlled drive-parameter drift on ogbn-arxiv."""
import argparse, hashlib, json, random, subprocess, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from experiments.ignn_rfi import (GraphClassifier, GraphMap, solve, ridge_fit, predict, make_normalized_graph,
    induced_edges, real_data, CHECKPOINT_BLOBS, device_sync, REFERENCE_CAP, REFERENCE_TOL)
from experiments.rfi_calibration_persistence import append_rows
from experiments.rfi_adaptive_query import digest, write_csv, write_json
from experiments.rfi_persistence_suite_common import snapshot,param_drift,perturb,LEVELS,DIRECTIONS,analyze,dataset_gates

STATIC="static_residual_local"
ADAPT="adaptive_residual_local"
SG="static_residual_graph"
AG="adaptive_residual_graph"
METHODS=("learned2",STATIC,ADAPT,SG,AG)
RHO=.95

@torch.no_grad()
def fit(model,x,S,device):
    device_sync(device);start=time.perf_counter()
    f=GraphMap(model,x,S,RHO)
    ref,rr,_=solve(f,f.zero,"picard",REFERENCE_CAP,REFERENCE_TOL)
    if rr>REFERENCE_TOL:raise RuntimeError("Reference did not converge")
    nref=f.calls
    s=f(f.zero);t=f(s)
    A=ridge_fit([s],ref,True)
    h=predict([s],A,True);r0=t-s;r1=f(h)-h
    new={"learned2":{"predictor":ridge_fit([s,t],ref,True)}}
    for name,r in ((STATIC,r0),(ADAPT,r1),(SG,r0),(AG,r1)):
        parts=[r,f.context(r)] if name.endswith("_graph") else [r]
        new[name]={"predictor":A,"correction":ridge_fit(parts,ref-h,False)}
    counts={m:sum(w.numel() for w in c.values()) for m,c in new.items()}
    for m,n in counts.items():
        if n!=(3104 if m.endswith("_graph") else 2080):raise RuntimeError("Coefficient count mismatch")
    if f.calls!=nref+3 or f.extra_spmm!=2:raise RuntimeError("Joint fit accounting mismatch")
    device_sync(device)
    return new,dict(reference_rr=rr,reference_map_calls=nref,actual_joint_map_calls=f.calls,
        actual_joint_extra_spmm=f.extra_spmm,nominal_per_arm_map_sample_calls=nref+2,
        shared_fit_seconds=time.perf_counter()-start,fit_nodes=len(x))

@torch.no_grad()
def init(f,m,coef):
    if m=="zero":return f.zero
    s=f(f.zero)
    if m=="learned2":return predict([s,f(s)],coef[m]["predictor"],True)
    h=predict([s],coef[m]["predictor"],True)
    q=s if m in (STATIC,SG) else h
    r=f(q)-q
    parts=[r,f.context(r)] if m.endswith("_graph") else [r]
    return h+predict(parts,coef[m]["correction"],False)

@torch.no_grad()
def evaluate(model,x,y,S,ix,device,seed,stage,fresh,stale=None,order_seed=0,stale_only=False):
    arms=[("zero","none",None)]+[(m,"stale" if stale_only else "fresh",fresh) for m in METHODS]
    if stale is not None:arms += [(m,"stale",stale) for m in METHODS]
    random.Random(92813+seed+order_seed).shuffle(arms)
    rows=[]
    for m,age,co in arms:
        device_sync(device);t=time.perf_counter()
        f=GraphMap(model,x,S,RHO);z=init(f,m,co)
        ic=f.calls
        state,rr,_=solve(f,z,"anderson05",8)
        device_sync(device);sec=time.perf_counter()-t
        if ic!=(0 if m=="zero" else 2) or f.calls!=8 or f.extra_spmm!=int(m.endswith("_graph")):
            raise RuntimeError("Fixed-budget accounting mismatch")
        accuracy=float((model.output(state)[ix].argmax(1)==y[ix]).float().mean())
        del state,z,f
        device_sync(device);t=time.perf_counter()
        f=GraphMap(model,x,S,RHO);z=init(f,m,co)
        state,rr2,_=solve(f,z,"anderson05",80,.001)
        device_sync(device);sec2=time.perf_counter()-t
        if f.extra_spmm!=int(m.endswith("_graph")):raise RuntimeError("Target context count")
        rows.append(dict(seed=seed,stage=stage,batch=0,sample=0,method=m,age=age,
            fixed_calls=8,init_calls=ic,final_rr=rr,correct=accuracy,fixed_batch_seconds=sec,
            target_rr=rr2,target_success=int(rr2<=.001),target_calls=f.calls,
            target_extra_spmm=f.extra_spmm,target_batch_seconds=sec2))
        del state,z,f
    return rows

def train_block(model,x,y,S,device,optimizer,steps):
    model.train().requires_grad_(True)
    device_sync(device);start=time.perf_counter();calls=0;losses=[]
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        f=GraphMap(model,x,S,RHO)
        with torch.no_grad():h,rr,_=solve(f,f.zero,"anderson05",40,.01)
        h=h.detach()
        for i in range(5):h=h+.7*(f(h)-h)
        loss=F.cross_entropy(model.output(h),y)
        if not torch.isfinite(loss):raise FloatingPointError("Nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()));calls+=f.calls
    device_sync(device);model.eval().requires_grad_(False)
    return dict(updates=steps,train_graph_map_calls=calls,mean_loss=float(np.mean(losses)),seconds=time.perf_counter()-start)

@torch.no_grad()
def probe(model,x,S,coef):
    f=GraphMap(model,x,S,RHO)
    h=predict([f(f.zero)],coef[ADAPT]["predictor"],True)
    return h,f(h)

@torch.no_grad()
def functional(model,x,S,values):
    h,y=values;f=GraphMap(model,x,S,RHO)
    return float((f(h)-y).norm()/y.norm().clamp_min(1e-12))

@torch.no_grad()
def standalone_fit(model,x,S,device,method):
    device_sync(device);start=time.perf_counter()
    f=GraphMap(model,x,S,RHO)
    ref,rr,_=solve(f,f.zero,"picard",REFERENCE_CAP,REFERENCE_TOL)
    if rr>REFERENCE_TOL:raise RuntimeError("Standalone reference did not converge")
    nref=f.calls;s=f(f.zero)
    if method=="learned2":
        coef={"predictor":ridge_fit([s,f(s)],ref,True)}
    else:
        A=ridge_fit([s],ref,True);h=predict([s],A,True)
        q=s if method in (STATIC,SG) else h
        r=f(q)-q
        parts=[r,f.context(r)] if method.endswith("_graph") else [r]
        coef={"predictor":A,"correction":ridge_fit(parts,ref-h,False)}
    if f.calls!=nref+2 or f.extra_spmm!=int(method.endswith("_graph")):raise RuntimeError("Standalone fit accounting")
    device_sync(device)
    return coef,dict(method=method,fit_seconds=time.perf_counter()-start,fit_map_calls=f.calls,
                     fit_extra_spmm=f.extra_spmm,reference_rr=rr)

def calibration_timing(model,x,S,device,fresh,seed,out):
    for rep in range(3):
        methods=list(METHODS);random.Random(42161+100*seed+rep).shuffle(methods)
        for pos,m in enumerate(methods):
            w,r=standalone_fit(model,x,S,device,m)
            v=fresh[m]
            n=sum(float((w[k]-v[k]).double().square().sum()) for k in v)
            d=sum(float(v[k].double().square().sum()) for k in v)
            append_rows(out/"calibration_timing.csv",[dict(repeat=rep,order=pos,relative_coefficient_difference=(n/max(d,1e-30))**.5,**r)])

def run_seed(a,seed,x,y,S,xt,yt,St,ix,classes,device):
    out=a.out/f"seed{seed}";out.mkdir()
    path=a.checkpoint_root/f"seed{seed}"/"trained_model.pt"
    raw=path.read_bytes()
    blob=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\x00"+raw).hexdigest()
    if blob!=CHECKPOINT_BLOBS[seed]:raise RuntimeError("Pinned graph checkpoint mismatch")
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck["seed"]!=seed or ck["width"]!=32 or ck["rho"]!=RHO:raise RuntimeError("Graph checkpoint metadata")
    model=GraphClassifier(x.shape[1],32,classes).to(device)
    model.load_state_dict(ck["state_dict"],strict=True);model.eval().requires_grad_(False)
    base=snapshot(model);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    meta=dict(seed=seed,checkpoint_sha256=digest(path),checkpoint_blob=blob,
        nodes=len(x),fit_nodes=len(xt),width=32,rho=RHO,completed=False)
    write_json(out/"config.json",meta)
    rows=[];cal=[]
    for ep in range(4):
        stage=f"epoch{ep}"
        if ep:
            r=train_block(model,xt,yt,St,device,optimizer,1 if a.mode=="preflight" else 10)
            append_rows(out/"training.csv",[dict(stage=stage,**r)])
        fresh,stat=fit(model,xt,St,device)
        cal.append(dict(stage=stage,**stat));append_rows(out/"calibration.csv",[cal[-1]])
        if ep==0:anchor=fresh;probes=probe(model,xt,St,anchor)
        append_rows(out/"drift.csv",[dict(stage=stage,relative_all=param_drift(model,base,snapshot(model),""),
            relative_input=param_drift(model,base,snapshot(model),"input."),
            functional_map_drift=functional(model,xt,St,probes),diagnostic_map_calls=1)])
        r=evaluate(model,x,y,S,ix,device,seed,stage,fresh,anchor if ep else None)
        append_rows(out/"eval.csv",r);rows.extend(r)
        print(f"arxiv seed={seed} {stage} completed",flush=True)
        if ep==3:
            td=out/"timing";td.mkdir()
            calibration_timing(model,xt,St,device,fresh,seed,td)
            for rep in range(3):
                r=evaluate(model,x,y,S,ix,device,seed,stage,fresh,anchor,order_seed=100000*(rep+1))
                for v in r:v["repeat"]=rep
                append_rows(td/"eval.csv",r)
    contrasts=analyze(rows,cal,ADAPT,(STATIC,"learned2"),out,graph=True)
    ctx=out/"context";ctx.mkdir()
    analyze(rows,cal,AG,(SG,"static_residual_local"),ctx,graph=True)
    fails=0
    if not a.no_perturbations:
        d=out/"perturbations";d.mkdir()
        levels=(0,.03) if a.mode=="preflight" else LEVELS
        directions=DIRECTIONS[:1] if a.mode=="preflight" else DIRECTIONS
        pr=[];conditions=[]
        for level in levels:
            for direction in (directions[:1] if level==0 else directions):
                stage=f"p{level:.2f}_d{direction}"
                try:
                    drift=perturb(model,base,"input.",level,direction)
                    fd=functional(model,xt,St,probes)
                    if not np.isfinite(fd):raise RuntimeError("Nonfinite drift")
                    r=evaluate(model,x,y,S,ix,device,seed,stage,anchor,order_seed=direction,stale_only=True)
                    append_rows(d/"eval.csv",r);pr.extend(r)
                    conditions.append(dict(stage=stage,level=level,direction=direction,raw_parameter_drift=drift,functional_map_drift=fd,diagnostic_map_calls=1,completed=True))
                    print(f"arxiv seed={seed} perturb {stage} done",flush=True)
                except Exception as e:
                    fails+=1;append_rows(d/"failures.csv",[dict(stage=stage,level=level,direction=direction,error=repr(e))])
                    conditions.append(dict(stage=stage,level=level,direction=direction,raw_parameter_drift=None,functional_map_drift=None,diagnostic_map_calls=None,completed=False))
        write_csv(d/"conditions.csv",conditions)
        if pr:
            analyze(pr,[],ADAPT,(STATIC,"learned2"),d,graph=True)
            ctx=d/"context";ctx.mkdir()
            analyze(pr,[],AG,(SG,),ctx,graph=True)
    meta.update(completed=True,perturbations_complete=None if a.no_perturbations else fails==0)
    write_json(out/"config.json",meta)
    return contrasts,meta

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("preflight","full"),default="preflight")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--data-root",type=Path,default=Path("data/ogb"))
    p.add_argument("--checkpoint-root",type=Path,default=Path("artifacts/ogbn-arxiv"))
    p.add_argument("--trust-ogb-cache",action="store_true")
    p.add_argument("--no-perturbations",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.manual_seed(3241);torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    device=torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_available():p.error("CUDA unavailable")
    a.out.mkdir(parents=True,exist_ok=False)
    x,y,edges,idx,classes=real_data(str(a.data_root),a.trust_ogb_cache)
    tr,va,te=(idx[k] for k in ("train","valid","test"))
    if len(torch.unique(torch.cat((tr,va,te))))!=len(tr)+len(va)+len(te):raise RuntimeError("Overlapping graph splits")
    x=((x-x[tr].mean(0,keepdim=True))/x[tr].std(0,keepdim=True).clamp_min(1e-6)).clamp(-10,10)
    S=make_normalized_graph(edges,len(x),"csr").to(device=device,dtype=torch.float32)
    St=make_normalized_graph(induced_edges(edges,len(x),tr),len(tr),"csr").to(device=device,dtype=torch.float32)
    xt,yt=x[tr].to(device),y[tr].to(device)
    x,y,ix=x.to(device),y.to(device),te.to(device)
    seeds=[0] if a.mode=="preflight" else [0,1,2]
    meta=dict(dataset="ogbn-arxiv",mode=a.mode,seeds=seeds,nodes=len(x),fit_nodes=len(xt),
        test_nodes=len(ix),git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        tracked_git_status=subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True),
        torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,completed=False)
    write_json(a.out/"config.json",meta)
    contrasts=[];done=[];pert=[]
    for seed in seeds:
        try:
            c,m=run_seed(a,seed,x,y,S,xt,yt,St,ix,classes,device)
            contrasts.extend(dict(seed=seed,**v) for v in c);done.append(seed);pert.append(m["perturbations_complete"])
        except Exception as e:
            append_rows(a.out/"failures.csv",[dict(seed=seed,error=repr(e))]);print(f"FAILED graph seed={seed}: {e!r}",flush=True)
        if device.type=="cuda":torch.cuda.empty_cache()
    g=dataset_gates(contrasts,3,STATIC,a.mode=="full" and len(done)==3)
    write_json(a.out/"gates.json",g)
    if contrasts:write_csv(a.out/"comparisons.csv",contrasts)
    meta.update(completed=done==seeds,completed_seeds=done,perturbations_complete=pert)
    write_json(a.out/"config.json",meta)
    print("ogbn-arxiv",json.dumps(g),flush=True)
    if done!=seeds or any(v is False for v in pert):raise RuntimeError("Incomplete graph suite")
if __name__=="__main__":main()
