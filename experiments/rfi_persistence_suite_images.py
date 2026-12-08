"""Real training trajectories and supporting perturbations on image MDEQs."""
import argparse, csv, json, random, subprocess, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import experiments.rfi_calibration_persistence as P
from experiments.rfi_persistence_suite_common import (snapshot, param_drift, perturb, LEVELS, DIRECTIONS, analyze, dataset_gates)
from experiments.rfi_adaptive_query import digest, write_csv, write_json
from experiments.mdeq_headroom import Map, sync, REVISION
from experiments.mdeq_warmup_training import build_model, training_step
from experiments.mdeq_feedback import one_call

def perm(n,seed):
    return torch.randperm(n,generator=torch.Generator().manual_seed(seed)).tolist()

def dl(data,ids):
    return DataLoader(Subset(data,ids),batch_size=P.BATCH,shuffle=False,num_workers=0)

def datasets(a):
    from torchvision.datasets import CIFAR10,CIFAR100,ImageNet
    from torchvision.transforms import Compose,Normalize,ToTensor,Resize,CenterCrop
    if a.dataset=="imagenet":
        trans=Compose([Resize(256),CenterCrop(224),ToTensor(),Normalize((.485,.456,.406),(.229,.224,.225))])
        val=ImageNet(str(a.imagenet_data),split="val",transform=trans)
        if len(val)!=50000:raise RuntimeError("Official complete ImageNet validation required")
        p=perm(len(val),97154)
        root=Path(a.imagenet_data)
        if (root/"train").is_dir() or (root/"ILSVRC2012_img_train.tar").is_file():
            train=ImageNet(str(root),split="train",transform=trans)
            if len(train)!=1281167 or train.wnids!=val.wnids:raise RuntimeError("Official complete ImageNet training split and matching classes required")
        else:train=None
        return train,val,val,p[1000:1064],p[4512:4640]
    cls=CIFAR10 if a.dataset=="cifar10" else CIFAR100
    norm=((.4914,.4822,.4465),(.2023,.1994,.2010)) if a.dataset=="cifar10" else ((.5071,.4867,.4408),(.2675,.2565,.2761))
    trans=Compose([ToTensor(),Normalize(*norm)])
    train=cls(str(a.cifar_data),train=True,download=True,transform=trans)
    test=cls(str(a.cifar_data),train=False,download=True,transform=trans)
    p=perm(len(train),70439);q=perm(len(test),97153)
    return train,train,test,p[:64],q[8512:9024] if a.dataset=="cifar10" else q[:512]

def train_epoch(model,optimizer,data,ids,reset,broyden,device,budget,target,warm,seed,ep,pre):
    model.train(warm);model.full_stage.eval();model.requires_grad_(True)
    order=perm(len(ids),100003*seed+ep)
    ordered=[ids[i] for i in order]
    if pre:ordered=ordered[:P.BATCH]
    totals=dict(samples=0,total_map_sample_calls=0,loss_sum=0.,correct=0)
    sync(device);start=time.perf_counter()
    for bi,(x,y) in enumerate(dl(data,ordered)):
        x,y=x.to(device),y.to(device)
        r=training_step(model,x,y,optimizer,reset,broyden,"zero",{},budget,target)
        totals["samples"]+=len(y);totals["total_map_sample_calls"]+=r["total_nfe"]*len(y)
        totals["loss_sum"]+=r["loss"]*len(y);totals["correct"]+=r["correct"]
        if bi%64==0:print(f"training seed={seed} ep={ep} batch={bi} loss={r['loss']:.4f}",flush=True)
    sync(device)
    model.eval().requires_grad_(False)
    return dict(epoch=ep,warmup=warm,**totals,seconds=time.perf_counter()-start)

def fit(model,fit_data,fit_ids,reset,broyden,device,iters):
    return P.fit(model,dl(fit_data,fit_ids),reset,broyden,device,iterations=iters)

def eval_rows(model,test,ids,reset,broyden,device,seed,stage,fresh,stale,out,order_seed=0):
    return P.evaluate(model,dl(test,ids),ids,reset,broyden,device,seed,stage,fresh,stale,out,order_seed=order_seed)

@torch.no_grad()
def probe(model,fit_data,fit_ids,reset,device,coef):
    x=next(iter(dl(fit_data,fit_ids)))[0].to(device)
    f=Map(model,x,reset);s,h=one_call(f,coef[0])
    y=f(h)
    return x,h,y

@torch.no_grad()
def functional_drift(model,reset,probe_values):
    x,h,y=probe_values;f=Map(model,x,reset)
    return float((f(h)-y).norm()/y.norm().clamp_min(1e-12))

def perturbations(model,base,anchor,fit_data,fit_ids,test,ids,reset,broyden,device,seed,a,out):
    d=out/"perturbations";d.mkdir()
    model.load_state_dict(base,strict=True);model.eval().requires_grad_(False)
    probes=probe(model,fit_data,fit_ids,reset,device,anchor)
    rows=[];conditions=[];fail=[]
    levels=(0,.03) if a.mode=="preflight" else LEVELS
    directions=DIRECTIONS[:1] if a.mode=="preflight" else DIRECTIONS
    ids=ids[:128]
    for level in levels:
        for direction in (directions[:1] if level==0 else directions):
            stage=f"p{level:.2f}_d{direction}"
            try:
                drift=perturb(model,base,"full_stage.",level,direction)
                fd=functional_drift(model,reset,probes)
                if not np.isfinite(fd):raise RuntimeError("Nonfinite functional drift")
                r=eval_rows(model,test,ids,reset,broyden,device,seed,stage,anchor,None,d,order_seed=direction)
                for v in r:
                    if v["age"]=="fresh":v["age"]="stale"
                P.append_rows(d/"eval.csv",r);rows.extend(r)
                conditions.append(dict(stage=stage,level=level,direction=direction,raw_parameter_drift=drift,functional_map_drift=fd,diagnostic_map_calls=1,completed=True))
                print(f"{a.dataset} seed={seed} perturb {stage} done",flush=True)
            except Exception as e:
                fail.append(dict(stage=stage,level=level,direction=direction,error=repr(e)))
                P.append_rows(d/"failures.csv",[fail[-1]])
                conditions.append(dict(stage=stage,level=level,direction=direction,raw_parameter_drift=None,functional_map_drift=None,diagnostic_map_calls=None,completed=False))
    model.load_state_dict(base,strict=True)
    write_csv(d/"conditions.csv",conditions)
    if rows:analyze(rows,[],P.LOCAL[1],(P.LOCAL[0],"learned2"),d)
    return not fail

@torch.no_grad()
def standalone_fit(model,fit_data,fit_ids,reset,broyden,device,iters,method):
    from experiments.mdeq_learned import Ridge,predict
    from experiments.mdeq_feedback import Correction
    from experiments.mdeq_headroom import reference_state
    banks=[Ridge() for _ in range(model.num_branches)]
    cache=[];n=good=calls=0
    sync(device);start=time.perf_counter()
    for x,_ in dl(fit_data,fit_ids):
        x=x.to(device)
        ref,ar,rr,nref=reference_state(model,x,reset,broyden,iters)
        valid=torch.isfinite(ref).all(dim=1)&torch.isfinite(ar)&torch.isfinite(rr)&(rr<=1e-3)
        f=Map(model,x,reset);s=f(f.zero)
        t=f(s) if method in ("learned2",P.LOCAL[0]) else None
        if bool(valid.any()):
            for j,(u,v) in enumerate(zip(f.unpack(s),f.unpack(ref))):
                parts=[u[valid]]
                if method=="learned2":parts.append(f.unpack(t)[j][valid])
                banks[j].add(parts,v[valid])
        if method!="learned2":cache.append((x.cpu(),s.cpu(),None if t is None else t.cpu(),ref.cpu(),valid.cpu()))
        n+=len(x);good+=int(valid.sum());calls+=(nref+f.calls)*len(x)
    if good<.8*n:raise RuntimeError("Standalone calibration reference coverage below 80%")
    coef=[b.finish(device,P.RIDGE) for b in banks]
    correction=[]
    if method!="learned2":
        banks=[Correction() for _ in coef]
        for x,s,t,ref,valid in cache:
            x,s,ref,valid=(v.to(device) for v in (x,s,ref,valid))
            f=Map(model,x,reset)
            h=f.pack([predict([u],w) for u,w in zip(f.unpack(s),coef)])
            r=t.to(device)-s if method==P.LOCAL[0] else f(h)-h
            if bool(valid.any()):
                for j,(u,v) in enumerate(zip(f.unpack(r),f.unpack(ref-h))):
                    banks[j].add([u[valid]],v[valid])
            calls+=f.calls*len(x)
        correction=[b.finish(device,P.RIDGE) for b in banks]
    sync(device)
    return coef+correction,dict(method=method,fit_seconds=time.perf_counter()-start,fit_map_sample_calls=calls,eligible=good,samples=n)

def calibration_timing(model,fit_data,fit_ids,reset,broyden,device,iters,fresh,seed,out):
    reference={"learned2":fresh[0]["learned2"]}
    reference.update({m:fresh[0]["learned1"]+fresh[1][m] for m in P.LOCAL})
    for rep in range(3):
        methods=list(P.METHODS);random.Random(42161+100*seed+rep).shuffle(methods)
        for pos,m in enumerate(methods):
            w,r=standalone_fit(model,fit_data,fit_ids,reset,broyden,device,iters,m)
            v=reference[m]
            if len(w)!=len(v) or any(x.shape!=y.shape for x,y in zip(w,v)):raise RuntimeError("Standalone coefficient shape mismatch")
            n=sum(float((x-y).double().square().sum()) for x,y in zip(w,v))
            d=sum(float(y.double().square().sum()) for y in v)
            P.append_rows(out/"calibration_timing.csv",[dict(repeat=rep,order=pos,relative_coefficient_difference=(n/max(d,1e-30))**.5,**r)])

class ShiftedInput:
    """Fixed normalized-input disturbances, not a standardized corruption benchmark."""
    def __init__(self,data,kind):self.data,self.kind=data,kind
    def __len__(self):return len(self.data)
    def __getitem__(self,i):
        x,y=self.data[i]
        if self.kind.startswith("noise"):
            sigma=.1 if self.kind=="noise01" else .2
            g=torch.Generator().manual_seed(75119+int(i))
            x=x+sigma*torch.randn(x.shape,generator=g,dtype=x.dtype)
        elif self.kind=="contrast05":x=.5*x
        elif self.kind=="blur3":
            x=torch.nn.functional.avg_pool2d(x.unsqueeze(0),3,stride=1,padding=1,count_include_pad=False)[0]
        return x,y

def input_shift(model,test,ids,reset,broyden,device,seed,fresh,anchor,has_training,out,pre):
    d=out/"input_shift";d.mkdir();rows=[]
    kinds=("clean","noise01") if pre else ("clean","noise01","noise02","contrast05","blur3")
    for kind in kinds:
        r=eval_rows(model,ShiftedInput(test,kind),ids[:128],reset,broyden,device,seed,kind,fresh,anchor if has_training else None,d)
        P.append_rows(d/"eval.csv",r);rows.extend(r)
    analyze(rows,[],P.LOCAL[1],(P.LOCAL[0],"learned2"),d)

def run_seed(a,seed,train,fit_data,test,fit_ids,ids,device):
    out=a.out/f"seed{seed}";out.mkdir()
    pre=a.mode=="preflight";torch.manual_seed(seed)
    iters=120 if a.dataset=="imagenet" else 80
    meta=dict(dataset=a.dataset,seed=seed,mode=a.mode,fit_ids=fit_ids,eval_ids=ids,
              fit_split="val" if a.dataset=="imagenet" else "train",
              eval_split="val" if a.dataset=="imagenet" else "test",reference_iterations=iters,completed=False)
    write_json(out/"config.json",meta)
    training=[]
    if a.dataset=="imagenet":
        from experiments.mdeq_imagenet_preflight import load_imagenet
        from experiments.mdeq_imagenet import CHECKPOINT_SHA
        if digest(a.imagenet_checkpoint)!=CHECKPOINT_SHA:raise RuntimeError("ImageNet checkpoint hash mismatch")
        model,reset,_,_,_=load_imagenet(a.upstream.resolve(),a.imagenet_checkpoint.resolve(),device)
        from torchdeq.solver.broyden import broyden_solver as broyden
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=1e-4)
        train_ids=perm(len(train),70439+seed)[:768] if train is not None else []
        meta.update(anchor_sha256=CHECKPOINT_SHA,train_ids=train_ids)
    else:
        model,reset,broyden=build_model(a.upstream.resolve(),device)
        if a.dataset=="cifar10":
            path=a.warmup_root/f"mdeq_warmup_s{seed}"
            c=P.manifest(path)
            if c["seed"]!=seed or c["fit_ids"][:len(fit_ids)]!=fit_ids:raise RuntimeError("Original manifest mismatch")
            ck=torch.load(path/"warmup.pt",map_location="cpu",weights_only=True)
            if ck["seed"]!=seed:raise RuntimeError("Warmup seed mismatch")
            model.load_state_dict(ck["model"],strict=True)
            optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
            optimizer.load_state_dict(ck["optimizer"])
            train_ids=c["train_ids"]
            meta.update(anchor_sha256=digest(path/"warmup.pt"),source_manifest_sha256=digest(path/"config.json"),train_ids=train_ids)
            del ck
        else:
            model.classifier=torch.nn.Linear(model.classifier.in_features,100).to(device)
            model.num_classes=100
            optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
            train_ids=perm(len(train),70439)[64:4160]
            meta["train_ids"]=train_ids
            for ep in (1,2):
                r=train_epoch(model,optimizer,train,train_ids,reset,broyden,device,40,None,True,seed,ep,pre)
                training.append(r);P.append_rows(out/"training.csv",[r])
    meta.update(train_available=train is not None,batch=P.BATCH,upstream_revision=REVISION)
    write_json(out/"config.json",meta)
    model.eval().requires_grad_(False);base=snapshot(model)
    rows=[];cal=[];drifts=[];anchor=None;fresh=None
    for ep in range(4 if train is not None else 1):
        stage=f"epoch{ep}"
        if ep:
            ep_ids=train_ids[(ep-1)*256:ep*256] if a.dataset=="imagenet" else train_ids
            r=train_epoch(model,optimizer,train,ep_ids,reset,broyden,device,32,.01,False,seed,ep+2,pre)
            training.append(r);P.append_rows(out/"training.csv",[r])
        fresh,stat=fit(model,fit_data,fit_ids,reset,broyden,device,iters)
        cal.append(dict(stage=stage,**stat));P.append_rows(out/"calibration.csv",[cal[-1]])
        if ep==0:
            anchor=fresh
            probes=probe(model,fit_data,fit_ids,reset,device,anchor)
        d=dict(stage=stage,relative_all=param_drift(model,base,snapshot(model),""),
               relative_implicit=param_drift(model,base,snapshot(model),"full_stage."),
               functional_map_drift=functional_drift(model,reset,probes),diagnostic_map_calls=1)
        drifts.append(d);P.append_rows(out/"drift.csv",[d])
        r=eval_rows(model,test,ids,reset,broyden,device,seed,stage,fresh,anchor if ep else None,out)
        P.append_rows(out/"eval.csv",r);rows.extend(r)
        if ep==3:
            td=out/"timing";td.mkdir()
            calibration_timing(model,fit_data,fit_ids,reset,broyden,device,iters,fresh,seed,td)
            for rep in range(3):
                rr=eval_rows(model,test,ids[:128],reset,broyden,device,seed,stage,fresh,anchor,td,order_seed=100000*(rep+1))
                for v in rr:v["repeat"]=rep
                P.append_rows(td/"eval.csv",rr)
    contrasts=analyze(rows,cal,P.LOCAL[1],(P.LOCAL[0],"learned2"),out)
    input_shift(model,test,ids,reset,broyden,device,seed,fresh,anchor,train is not None,out,pre)
    if not a.no_perturbations:
        if a.dataset=="imagenet" and seed!=1:
            meta["perturbations_complete"]=True
            meta["perturbation_status"]="shared pinned anchor: evaluated once in seed1"
        else:
            meta["perturbations_complete"]=perturbations(model,base,anchor,fit_data,fit_ids,test,ids,reset,broyden,device,seed,a,out)
            meta["perturbation_status"]="evaluated"
    else:meta["perturbations_complete"]=None
    meta.update(completed=True,actual_trajectory_complete=train is not None)
    write_json(out/"config.json",meta)
    return contrasts,meta

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("cifar10","cifar100","imagenet"),required=True)
    p.add_argument("--mode",choices=("preflight","full"),default="preflight")
    p.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-multistart"))
    p.add_argument("--warmup-root",type=Path,default=Path("../outputs"))
    p.add_argument("--cifar-data",type=Path,default=Path("../torchdeq-reference/deq-zoo/mdeq/mdeq_cifar/data/cifar10"))
    p.add_argument("--imagenet-data",type=Path,default=Path("E:/datasets/imagenet"))
    p.add_argument("--imagenet-checkpoint",type=Path,default=Path.home()/"Downloads"/"mdeq_imagenet.pth")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--no-perturbations",action="store_true",help="Partial suite, not a complete perturbation study")
    p.add_argument("--seeds",type=int,nargs="+",help="Run only specified seeds; dataset-wide gates remain based on the original seed count")
    a=p.parse_args()
    P.BATCH=2 if a.dataset=="imagenet" else 8
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest");torch.backends.cudnn.benchmark=False
    device=torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_available():p.error("CUDA unavailable")
    a.out.mkdir(parents=True,exist_ok=False)
    train,fit_data,test,fit_ids,ids=datasets(a)
    expected=5 if a.dataset=="cifar10" else 3
    seeds=list(range(1,expected+1))
    if a.mode=="preflight":fit_ids=fit_ids[:P.BATCH];ids=ids[:P.BATCH];seeds=seeds[:1]
    if a.dataset=="imagenet" and train is None:seeds=seeds[:1]
    if a.seeds is not None:
        if len(set(a.seeds))!=len(a.seeds) or not set(a.seeds).issubset(seeds):p.error(f"--seeds must be unique members of {seeds}")
        seeds=a.seeds
    metadata=dict(dataset=a.dataset,mode=a.mode,seeds=seeds,train_available=train is not None,
        git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        tracked_git_status=subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True),
        torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
        fit_ids=fit_ids,eval_ids=ids,batch=P.BATCH,completed=False)
    write_json(a.out/"config.json",metadata)
    all_c=[];done=[];perturb_done=[]
    for seed in seeds:
        try:
            contrasts,m=run_seed(a,seed,train,fit_data,test,fit_ids,ids,device)
            all_c.extend(dict(seed=seed,**c) for c in contrasts);done.append(seed)
            perturb_done.append(m["perturbations_complete"])
        except Exception as e:
            P.append_rows(a.out/"failures.csv",[dict(seed=seed,error=repr(e))]);print(f"FAILED {a.dataset} seed={seed}: {e!r}",flush=True)
        if device.type=="cuda":torch.cuda.empty_cache()
    g=dataset_gates(all_c,expected,P.LOCAL[0],a.mode=="full" and len(done)==expected and train is not None)
    write_json(a.out/"gates.json",g)
    if all_c:write_csv(a.out/"comparisons.csv",all_c)
    metadata.update(completed=done==seeds,actual_trajectory_complete=done==seeds and train is not None,
                    completed_seeds=done,perturbations_complete=perturb_done)
    write_json(a.out/"config.json",metadata)
    print(a.dataset,json.dumps(g),flush=True)
    if done!=seeds or any(v is False for v in perturb_done):raise RuntimeError("Incomplete conditions; see failure logs")
if __name__=="__main__":main()
