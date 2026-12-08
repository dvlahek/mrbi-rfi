"""ImageNet MDEQ end-to-end fine-tuning, matched paired trajectories."""
import argparse, csv, hashlib, json, math, random, subprocess, time, zipfile
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from experiments.mdeq_headroom import Map, metrics, sync, REVISION
from experiments.mdeq_imagenet_preflight import load_imagenet
from experiments.mdeq_imagenet import CHECKPOINT_SHA
from experiments.mdeq_target import solve_target
from experiments.mdeq_transport import controlled_solver
from experiments.rfi_pointwise_query import LOCAL, init
from experiments.rfi_persistence_suite_images import standalone_fit
import experiments.rfi_calibration_persistence as P

ARMS=("zero","learned2",LOCAL[1])
DIAGNOSTICS=("zero","learned2",LOCAL[0],LOCAL[1])
TARGET=.01
CAP=32
COMMON_CAP=80
PHANTOM=5
TAU=.7
LR=1e-5
SPLIT_SEED=867309
VAL_SEED=867310

def save(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)

def append(path,rows):
    if not rows:return
    exists=path.exists()
    with path.open("a",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        if not exists:w.writeheader()
        w.writerows(rows)

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda:f.read(1024*1024),b""):h.update(buf)
    return h.hexdigest()

def perm(n,seed):
    return torch.randperm(n,generator=torch.Generator().manual_seed(seed)).tolist()

def loader(ds,ids,batch):
    return DataLoader(Subset(ds,ids),batch_size=batch,shuffle=False,num_workers=0)

class PreparedDataset:
    def __init__(self,root,split,manifest,transform):
        self.root=root;self.transform=transform
        self.records=manifest["splits"][split]["records"]
        self.wnids=manifest["wnids"]
        if len(self.records)!=manifest["splits"][split]["count"]:raise RuntimeError("Manifest count mismatch")
        if len({r["sha256"] for r in self.records})!=len(self.records):raise RuntimeError("Duplicate images in prepared split")
        for r in self.records:
            p=(root/r["path"]).resolve()
            if not p.is_relative_to(root) or not 0<=r["label"]<1000 or digest(p)!=r["sha256"]:
                raise RuntimeError("Prepared image manifest/hash mismatch")
    def __len__(self):return len(self.records)
    def __getitem__(self,i):
        from PIL import Image
        r=self.records[i]
        with Image.open(self.root/r["path"]) as im:
            x=self.transform(im.convert("RGB"))
        return x,r["label"]

def datasets(a):
    from torchvision.datasets import ImageNet, ImageFolder
    from torchvision.transforms import Compose,Resize,CenterCrop,ToTensor,Normalize
    trans=Compose([Resize(256),CenterCrop(224),ToTensor(),Normalize((.485,.456,.406),(.229,.224,.225))])
    if a.prepared_data:
        root=a.prepared_data.resolve()
        manifest=json.loads((root/"manifest.json").read_text())
        if manifest.get("source")!="ILSVRC/imagenet-1k" or not manifest.get("revision"):
            raise RuntimeError("Expected official Hugging Face ImageNet subset manifest")
        if len(manifest["wnids"])!=1000 or manifest["wnids"]!=sorted(set(manifest["wnids"])):
            raise RuntimeError("Invalid ImageNet class mapping")
        train=PreparedDataset(root,"train",manifest,trans)
        val=PreparedDataset(root,"validation",manifest,trans)
        if {r["sha256"] for r in train.records}&{r["sha256"] for r in val.records}:
            raise RuntimeError("Exact duplicate across train/validation")
        return train,val,dict(kind="official HF ImageNet limited subsets",revision=manifest["revision"],
            manifest_sha256=digest(root/"manifest.json"),train_size=len(train),val_size=len(val),
            train_classes=manifest["splits"]["train"]["classes"],val_classes=manifest["splits"]["validation"]["classes"])
    if a.data is None:raise RuntimeError("Supply --data or --prepared-data")
    val=ImageNet(str(a.data),split="val",transform=trans)
    if len(val)!=50000 or len(val.wnids)!=1000:raise RuntimeError("Official complete ImageNet validation split required")
    if a.train_subset:
        root=a.train_subset.resolve()
        manifest=json.loads((root/"manifest.json").read_text())
        if manifest.get("source_split")!="train" or manifest.get("source")!="official ILSVRC2012 training data":
            raise RuntimeError("Training-subset provenance missing")
        train=ImageFolder(str(root/"train"),transform=trans)
        if train.classes!=val.wnids:raise RuntimeError("Training subset must contain all 1000 canonical WNIDs")
        actual={str(Path(p).relative_to(root)).replace("\\","/"):y for p,y in train.samples}
        recorded={r["path"]:r["class_index"] for r in manifest["files"]}
        if actual!=recorded or len(recorded)!=len(manifest["files"]):raise RuntimeError("Training-subset manifest mismatch")
        for r in manifest["files"]:
            if digest(root/r["path"])!=r["sha256"]:raise RuntimeError("Training-subset image hash mismatch")
        provenance={"kind":"verified exported official train subset","manifest_sha256":digest(root/"manifest.json"),"size":len(train)}
    else:
        if not ((a.data/"train").is_dir() or (a.data/"ILSVRC2012_img_train.tar").is_file()):
            raise FileNotFoundError("Official ImageNet train split missing. Validation may NEVER be used for training.")
        train=ImageNet(str(a.data),split="train",transform=trans)
        if len(train)!=1281167 or train.wnids!=val.wnids:raise RuntimeError("Official train split or class mapping mismatch")
        provenance={"kind":"full official train split","size":len(train)}
    return train,val,provenance

def pack_weights(method,weights,n):
    if method=="zero":return None
    if method=="learned2":
        assert len(weights)==n
        return {"learned2":weights},{}
    assert len(weights)==2*n
    return {"learned1":weights[:n]},{method:weights[n:]}

def initialize(f,method,weights):
    if method=="zero":return f.zero
    z=init(f,method,*weights)
    if f.calls!=2:raise RuntimeError("Initializer must use exactly two calls")
    return z

def fit(model,train,ids,reset,broyden,device,method,out,stage):
    if method=="zero":return None,{"fit_map_sample_calls":0,"fit_seconds":0.0}
    model.eval()
    weights,stat=standalone_fit(model,train,ids,reset,broyden,device,120,method)
    packed=pack_weights(method,weights,model.num_branches)
    n=sum(w.numel()-(w.shape[1] if method in LOCAL and i>=model.num_branches else 0)
          for i,w in enumerate(weights))
    expected=sum((2*c+1)*c for c in model.num_channels)
    if n!=expected:raise RuntimeError(f"Unmatched parameter count: {n} vs {expected}")
    append(out/"calibration.csv",[dict(stage=stage,parameters=n,**stat)])
    return packed,stat

@torch.no_grad()
def forward(f,method,weights,broyden,cap,target):
    z=initialize(f,method,weights)
    init_calls=f.calls
    if target is None:
        z,_=controlled_solver(f,z,cap-init_calls-1,"fixed05")
    else:
        z,_=solve_target(f,z,"anderson05",broyden,cap,target)
    _,rr=metrics(f,z)
    if f.calls>cap or (target is None and f.calls!=cap) or not torch.isfinite(rr).all() or not torch.isfinite(z).all():
        raise RuntimeError("Invalid forward solver output")
    return z.detach(),rr,init_calls

def train_step(model,x,y,optimizer,reset,broyden,method,weights):
    optimizer.zero_grad(set_to_none=True)
    f=Map(model,x,reset)
    z,rr,ic=forward(f,method,weights,broyden,CAP,TARGET)
    solver_calls=f.calls
    for _ in range(PHANTOM):z=z+TAU*(f(z)-z)
    logits=model.decode(f.unpack(z))
    with torch.no_grad():_,post=metrics(f,z.detach())
    if not torch.isfinite(logits).all() or not torch.isfinite(post).all():raise FloatingPointError("Nonfinite training output")
    loss=F.cross_entropy(logits,y)
    loss.backward()
    for name in ("downsample","full_stage","classifier"):
        module=getattr(model,name)
        if not any(p.grad is not None and bool(p.grad.detach().abs().max()>0) for p in module.parameters() if p.requires_grad):
            raise RuntimeError("Missing gradient in "+name)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    if f.calls!=solver_calls+PHANTOM+1:raise RuntimeError("Incorrect map accounting")
    return dict(loss=float(loss.detach()),correct=int((logits.argmax(1)==y).sum()),
                solve_calls=solver_calls,init_calls=ic,total_forward_map_calls=f.calls,
                solve_rr_sum=float(rr.sum()),post_rr_sum=float(post.sum()),
                target_success=int((rr<=TARGET).sum()),grad_norm=float(norm))

@torch.no_grad()
def validation(model,val,ids,batch,reset,broyden,device,method,weights,cap,target,path,stage,owner):
    model.eval()
    sync(device);start=time.perf_counter()
    rows=[]
    for bi,(x,y) in enumerate(loader(val,ids,batch)):
        x,y=x.to(device),y.to(device)
        f=Map(model,x,reset)
        z,rr,ic=forward(f,method,weights,broyden,cap,target)
        logits=model.decode(f.unpack(z))
        if not torch.isfinite(logits).all():raise FloatingPointError("Nonfinite validation logits")
        top=logits.topk(5,dim=1).indices
        ce=F.cross_entropy(logits,y,reduction="none")
        rows.extend(dict(stage=stage,owner=owner,initializer=method,cap=cap,
            target=target if target is not None else "",sample=ids[bi*batch+j],batch=bi,
            correct=int(top[j,0]==y[j]),correct5=int((top[j]==y[j]).any()),
            loss=float(ce[j]),rr=float(rr[j]),calls=f.calls,init_calls=ic,
            target_success=int(rr[j]<=TARGET)) for j in range(len(y)))
    sync(device);seconds=time.perf_counter()-start
    append(path,rows)
    n=len(rows)
    return dict(samples=n,top1=sum(r["correct"] for r in rows)/n,top5=sum(r["correct5"] for r in rows)/n,
        loss=sum(r["loss"] for r in rows)/n,rr=sum(r["rr"] for r in rows)/n,
        mean_calls=sum(r["calls"] for r in rows)/n,target_success=sum(r["target_success"] for r in rows)/n,seconds=seconds)

def cpu_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

def drift(base,model):
    names={k for k,_ in model.named_parameters() if k.startswith("full_stage.")}
    d=n=0.
    for k,v in model.state_dict().items():
        if k in names:
            u=base[k].double();w=v.detach().cpu().double()
            d+=float((w-u).square().sum());n+=float(u.square().sum())
    if n==0:raise RuntimeError("Missing implicit parameter drift")
    return math.sqrt(d/n)

def archive(out):
    path=out.with_suffix(".zip")
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.suffix in (".csv",".json",".log",".txt",".md"):
                z.write(p,p.relative_to(out.parent))
    print("RESULT ZIP",path,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("smoke","pilot","full"),default="smoke")
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--data",type=Path)
    p.add_argument("--prepared-data",type=Path)
    p.add_argument("--train-subset",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--steps",type=int,help="Full mode only; locked before full results")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    a=p.parse_args()
    if a.batch not in (1,2,4,8):p.error("batch must be 1, 2, 4 or 8")
    if a.steps is not None and (a.mode!="full" or a.steps<100 or a.steps%2):p.error("full steps must be even and >=100")
    steps={"smoke":2,"pilot":50,"full":1000}[a.mode] if a.steps is None else a.steps
    fit_n={"smoke":8,"pilot":16,"full":64}[a.mode]
    val_n={"smoke":8,"pilot":32,"full":512}[a.mode]
    seeds=[1,2] if a.mode=="full" else [1]
    if fit_n%a.batch or val_n%a.batch:p.error("batch must divide calibration/validation size")
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    device=torch.device(a.device)
    meta=dict(mode=a.mode,steps=steps,batch=a.batch,seeds=seeds,arms=ARMS,
        target=TARGET,cap=CAP,common_cap=COMMON_CAP,phantom_steps=PHANTOM,tau=TAU,lr=LR,
        anchor_fit_only=True,full_mode=a.mode=="full",completed=False,
        arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        torch=str(torch.__version__),cuda=torch.version.cuda,
        git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        tracked_git_status=subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True))
    save(a.out/"config.json",meta)
    try:
        if device.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
        meta["gpu"]=torch.cuda.get_device_name(device) if device.type=="cuda" else None
        if digest(a.checkpoint)!=CHECKPOINT_SHA:raise RuntimeError("Pinned checkpoint SHA mismatch")
        torch.set_num_threads(1);torch.set_float32_matmul_precision("highest");torch.backends.cudnn.benchmark=False
        P.BATCH=a.batch
        train,val,provenance=datasets(a)
        if val_n>len(val):raise RuntimeError("Validation cohort exceeds available split")
        if fit_n+steps*a.batch>len(train):raise RuntimeError("Not enough distinct official training samples")
        pool=perm(len(train),SPLIT_SEED)
        fit_ids=pool[:fit_n]
        available=pool[fit_n:]
        val_ids=perm(len(val),VAL_SEED)[:val_n]
        meta.update(provenance=provenance,fit_ids=fit_ids,val_ids=val_ids,
                    checkpoint_sha256=CHECKPOINT_SHA,upstream_revision=REVISION)
        save(a.out/"config.json",meta)
        model,reset,_,_,wrapper=load_imagenet(a.upstream.resolve(),a.checkpoint.resolve(),device)
        from torchdeq.solver.broyden import broyden_solver as broyden
        base=cpu_state(model)
        x=next(iter(loader(val,val_ids,a.batch)))[0].to(device)
        with torch.no_grad():
            f=Map(model,x,reset)
            meta["latent_dimension"]=f.zero.shape[1]
            if f.zero.shape[1]!=188160:raise RuntimeError("Unexpected ImageNet equilibrium dimension")
        del f,x
        meta["checkpoint_wrapper"]=wrapper
        save(a.out/"config.json",meta)
        for seed in seeds:
            so=a.out/f"seed{seed}";so.mkdir()
            ids=[available[i] for i in perm(len(available),100003*seed)[:steps*a.batch]]
            order=list(ARMS);random.Random(seed+877).shuffle(order)
            save(so/"config.json",dict(seed=seed,train_ids=ids,method_order=order,completed=False))
            model.load_state_dict(base,strict=True);model.eval()
            baseline=validation(model,val,val_ids,a.batch,reset,broyden,device,"zero",None,COMMON_CAP,None,so/"validation.csv","anchor","shared")
            append(so/"summary.csv",[dict(method="shared",stage="anchor",steps=0,train_samples=0,
                train_seconds=0.,calibration_seconds=0.,total_seconds=0.,training_map_sample_calls=0,
                calibration_map_sample_calls=0,total_map_sample_calls=0,mean_solve_calls=0.,
                train_loss=0.,train_accuracy=0.,train_target_success=0.,implicit_drift=0.,
                peak_allocated_bytes=0,peak_reserved_bytes=0,**baseline)])
            for method in order:
                mo=so/method;mo.mkdir()
                model.load_state_dict(base,strict=True);model.eval().requires_grad_(True)
                torch.manual_seed(seed)
                optimizer=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)
                weights,fs=fit(model,train,fit_ids,reset,broyden,device,method,mo,"anchor")
                if device.type=="cuda":
                    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(device)
                totals=dict(samples=0,loss=0.,correct=0,success=0,solve=0,calls=0,seconds=0.)
                it=iter(loader(train,ids,a.batch))
                for step in range(1,steps+1):
                    sync(device);t=time.perf_counter()
                    x,y=next(it);x,y=x.to(device),y.to(device)
                    stat=train_step(model,x,y,optimizer,reset,broyden,method,weights)
                    sync(device);elapsed=time.perf_counter()-t
                    n=len(y);totals["samples"]+=n;totals["loss"]+=stat["loss"]*n
                    totals["correct"]+=stat["correct"];totals["success"]+=stat["target_success"]
                    totals["solve"]+=stat["solve_calls"]*n;totals["calls"]+=stat["total_forward_map_calls"]*n
                    totals["seconds"]+=elapsed
                    append(mo/"steps.csv",[dict(step=step,samples=n,seconds=elapsed,**stat)])
                    if step%10==0 or step in (1,steps):print(f"seed={seed} {method} step={step}/{steps} loss={stat['loss']:.4f} solve={stat['solve_calls']} sec={elapsed:.3f}",flush=True)
                    if step in (steps//2,steps):
                        stage="middle" if step==steps//2 else "final"
                        peak=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else 0
                        reserved=torch.cuda.max_memory_reserved(device) if device.type=="cuda" else 0
                        v=validation(model,val,val_ids,a.batch,reset,broyden,device,"zero",None,COMMON_CAP,None,so/"validation.csv",stage,method)
                        count=totals["samples"]
                        append(so/"summary.csv",[dict(method=method,stage=stage,steps=step,train_samples=count,
                            train_seconds=totals["seconds"],calibration_seconds=fs["fit_seconds"],
                            total_seconds=totals["seconds"]+fs["fit_seconds"],training_map_sample_calls=totals["calls"],
                            calibration_map_sample_calls=fs["fit_map_sample_calls"],
                            total_map_sample_calls=totals["calls"]+fs["fit_map_sample_calls"],
                            mean_solve_calls=totals["solve"]/count,train_loss=totals["loss"]/count,
                            train_accuracy=totals["correct"]/count,train_target_success=totals["success"]/count,
                            implicit_drift=drift(base,model),peak_allocated_bytes=peak,peak_reserved_bytes=reserved,**v)])
                        torch.save({"model":cpu_state(model),"method":method,"seed":seed,"step":step},mo/f"{stage}.pt")
                del optimizer,weights
                model.zero_grad(set_to_none=True)
                if device.type=="cuda":torch.cuda.empty_cache()
            # Common zero trajectory isolates calibration aging from optimizer path effects.
            # All three learned arms fitted independently, on the same fit data at both endpoints.
            if a.mode!="smoke":
                do=so/"persistence";do.mkdir()
                stale={}
                model.load_state_dict(base,strict=True);model.eval()
                for method in DIAGNOSTICS[1:]:
                    stale[method],_=fit(model,train,fit_ids,reset,broyden,device,method,do,"anchor")
                final=torch.load(so/"zero"/"final.pt",map_location="cpu",weights_only=True)
                model.load_state_dict(final["model"],strict=True);del final
                for method in DIAGNOSTICS[1:]:
                    fresh,_=fit(model,train,fit_ids,reset,broyden,device,method,do,"final")
                    for age,w in (("stale",stale[method]),("fresh",fresh)):
                        for cap,target in ((10,None),(40,TARGET)):
                            v=validation(model,val,val_ids,a.batch,reset,broyden,device,method,w,cap,target,
                                         do/"eval.csv",age,"common_zero_trajectory")
                            append(do/"summary.csv",[dict(method=method,age=age,cap=cap,target=target if target is not None else "",**v)])
                del stale
            save(so/"config.json",dict(seed=seed,train_ids=ids,method_order=order,completed=True))
        meta["completed"]=True
    except Exception as e:
        meta["error"]=repr(e)
        raise
    finally:
        save(a.out/"config.json",meta);archive(a.out)

if __name__=="__main__":main()
