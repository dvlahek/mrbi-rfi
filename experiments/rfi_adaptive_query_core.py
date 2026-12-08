"""Matched two-query correction experiment: identical A, target and capacity."""
import math
import time
import numpy as np
import torch
from experiments.mdeq_feedback import Correction,context,one_call,feedback_initialize
from experiments.mdeq_confirm import local_context
from experiments.mdeq_learned import predict,initialize
from experiments.mdeq_headroom import Map,sync,metrics
from experiments.mdeq_transport import controlled_solver
from experiments.mdeq_target import solve_target

FACTORIAL=("static_map","static_residual","adaptive_map","adaptive_residual")
REFIT=FACTORIAL+("matched_local_refit","diagonal","scalar")
METHODS=REFIT+("learned2","static_cross","picard","half")
PRIMARY=10
TARGET=.01
CAP=40
RIDGE=.01
HORIZON=50000

class Restricted:
    """No-intercept diagonal or branch-scalar regression, using same targets."""
    def __init__(self,scalar):
        self.scalar=scalar
        self.g=self.c=None
    def add(self,parts,target):
        x=parts[0].detach().cpu().double()
        y=target.detach().cpu().double()
        dims=(0,1,2,3) if self.scalar else (0,2,3)
        g=(x*x).sum(dims);c=(x*y).sum(dims)
        self.g=g if self.g is None else self.g+g
        self.c=c if self.c is None else self.c+c
    def finish(self,device,ridge):
        if self.g is None:raise RuntimeError("Empty restricted bank")
        return (self.c/(self.g+ridge*self.g.mean().clamp_min(1e-12))).to(device=device,dtype=torch.float32)

def banks(n):
    return {m:[Restricted(m=="scalar") if m in ("scalar","diagonal") else Correction()
               for _ in range(n)] for m in REFIT}

def features(f,phi,method,j):
    parts=f.unpack(phi)
    p=parts[j]
    if method=="matched_local_refit":return [p,local_context(p)]
    if method in ("scalar","diagonal"):return [p]
    return [p,context(parts,j)]

def is_static(m):
    return m in ("static_map","static_residual")

def query_features(f,s,h,m):
    q=s if is_static(m) else h
    y=f(q)
    return y if m.endswith("_map") else y-q

def apply(f,phi,method,coef):
    result=[]
    for j,w in enumerate(coef):
        xs=features(f,phi,method,j)
        if method=="scalar":v=xs[0]*w
        elif method=="diagonal":v=xs[0]*w[None,:,None,None]
        else:v=predict(xs,w)
        result.append(v)
    return f.pack(result)

def init(f,m,coef,new,frozen):
    if m=="learned2":return initialize(f,"learned2",coef)
    if m=="static_cross":return feedback_initialize(f,m,coef,frozen)
    s,h=one_call(f,coef)
    phi=query_features(f,s,h,m)
    if m=="picard":return h+phi
    if m=="half":return h+.5*phi
    return h+apply(f,phi,m,new[m])

@torch.no_grad()
def fit_all(model,loader,reset_norm,broyden,device,coef,iterations):
    from experiments.mdeq_headroom import reference_state
    bank=banks(model.num_branches)
    shared_s=0.;shared_calls=0
    seconds={m:0. for m in REFIT}
    calls={m:0 for m in REFIT}
    count=good=0
    for i,(images,_) in enumerate(loader):
        images=images.to(device)
        sync(device);t=time.perf_counter()
        ref,ar,rr,n=reference_state(model,images,reset_norm,broyden,iterations)
        valid=torch.isfinite(ref).all(dim=1)&torch.isfinite(ar)&torch.isfinite(rr)&(rr<=1e-3)
        f=Map(model,images,reset_norm)
        s,h=one_call(f,coef)
        if f.calls!=1:raise RuntimeError("Shared query count")
        delta=f.unpack(ref-h)
        sync(device);shared_s+=time.perf_counter()-t
        shared_calls+=(n+1)*len(images)
        count+=len(images);good+=int(valid.sum())
        for m in REFIT:
            sync(device);t=time.perf_counter()
            phi=query_features(f,s,h,m)
            calls[m]+=len(images)
            if bool(valid.any()):
                for j,b in enumerate(bank[m]):
                    b.add([p[valid] for p in features(f,phi,m,j)],delta[j][valid])
            sync(device);seconds[m]+=time.perf_counter()-t
        if f.calls!=1+len(REFIT):raise RuntimeError("Fit query accounting")
        print(f"calibration {count}/{len(loader.dataset)} eligible={good}",flush=True)
    if good/count<.8:raise RuntimeError(f"Calibration coverage {good/count:.3f} below .8")
    new={}
    for m in REFIT:
        sync(device);t=time.perf_counter()
        new[m]=[b.finish(device,RIDGE) for b in bank[m]]
        sync(device);seconds[m]+=time.perf_counter()-t
    shapes=lambda m:[tuple(w.shape) for w in new[m]]
    if any(shapes(m)!=shapes("adaptive_residual") for m in FACTORIAL+("matched_local_refit",)):
        raise RuntimeError("Capacity mismatch")
    params={m:sum(w.numel()-(w.shape[1] if m in FACTORIAL+("matched_local_refit",) else 0)
                   for w in new[m]) for m in REFIT}
    return new,dict(samples=count,valid=good,coverage=good/count,shared_seconds=shared_s,
        shared_map_sample_calls=shared_calls,arm_seconds=seconds,arm_map_sample_calls=calls,
        correction_parameters=params)

def norm(x):return x.double().norm(dim=1)

@torch.no_grad()
def diagnostics(f,h,z,ref,valid):
    d=ref-h;c=z-h
    dd=norm(d);cc=norm(c)
    eligible=valid & torch.isfinite(dd)&(dd>1e-10)&torch.isfinite(cc)&torch.isfinite(z).all(dim=1)
    dot=(d.double()*c.double()).sum(1)
    before=dd.square();after=norm(ref-z).square()
    gain=2*dot-cc.square()
    identity=(before-after-gain).abs()/before.clamp_min(1e-20)
    _,initial_rr=metrics(f,z)
    return dict(eligible=eligible,delta_sq=before,error_sq=after,
                state_error_ratio=after.sqrt()/dd.clamp_min(1e-10),
                correction_norm_ratio=cc/dd.clamp_min(1e-10),
                cosine=dot/(dd*cc).clamp_min(1e-20),gain=gain,
                gain_identity_error=identity,initial_rr=initial_rr)

@torch.no_grad()
def fixed_run(model,images,reset_norm,device,m,coef,new,frozen):
    sync(device);t=time.perf_counter()
    f=Map(model,images,reset_norm)
    z=init(f,m,coef,new,frozen)
    if f.calls!=2:raise RuntimeError(f"Initializer {m} has {f.calls} calls")
    state,_=controlled_solver(f,z,PRIMARY-3,"fixed05")
    ar,rr=metrics(f,state)
    sync(device);seconds=time.perf_counter()-t
    if f.calls!=PRIMARY or not torch.isfinite(rr).all():raise RuntimeError("Fixed-budget invalid")
    logits=model.decode(f.unpack(state))
    return z,ar,rr,logits.argmax(1),seconds

@torch.no_grad()
def target_run(model,images,reset_norm,broyden,device,m,coef,new,frozen):
    sync(device);t=time.perf_counter()
    f=Map(model,images,reset_norm)
    z=init(f,m,coef,new,frozen)
    if f.calls!=2:raise RuntimeError("Target initializer count")
    state,hit=solve_target(f,z,"anderson05",broyden,CAP,TARGET)
    _,rr=metrics(f,state)
    sync(device);seconds=time.perf_counter()-t
    if f.calls>CAP or not torch.isfinite(rr).all():raise RuntimeError("Target invalid")
    return rr,hit,f.calls,seconds

def cluster_ci(a,b,seed=92813,draws=10000):
    """a,b are paired batch means, equal-size batches by protocol."""
    a,b=np.asarray(a,float),np.asarray(b,float)
    if len(a)!=len(b) or len(a)<2:return (None,None)
    rng=np.random.default_rng(seed)
    vals=[]
    for _ in range(0,draws,256):
        idx=rng.integers(len(a),size=(min(256,draws-len(vals)),len(a)))
        vals.extend((100*(1-a[idx].mean(1)/b[idx].mean(1))).tolist())
    return tuple(float(x) for x in np.quantile(vals,[.025,.975]))
