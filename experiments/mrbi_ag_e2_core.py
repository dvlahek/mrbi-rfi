"""E2 hard-budget kernel: all online F/J calls counted."""
import time
from dataclasses import replace
import numpy as np
from scipy.optimize import minimize,root
from mrbi import v1_1 as mrbi
from mrbi.analytic_optimizer import AnalyticMRBIOptimizer
from experiments.historical_cost import config

TOL=1e-8
CAPS=(512,2048)
VARIANTS={"residual":((.20,.05),0,(8,8)),
          "single":((.05,),16,(16,)),
          "two":((.20,.05),8,(8,8)),
          "four":((.50,.20,.10,.05),4,(4,4,4,4))}
METHODS=("zero_stage","zero_full","residual","single","two","four","multistart")
class Stop(Exception):pass
class Ledger:
    def __init__(self,w,b,cap_f,cap_j):
        self.w,self.b=w,b
        self.eye=np.eye(len(b))
        self.f=self.j=0
        self.cap_f,self.cap_j=cap_f,cap_j
        self.limits(cap_f,cap_j)
    def limits(self,f,j):
        assert self.f<=f<=self.cap_f and self.j<=j<=self.cap_j
        self.lf,self.lj=f,j
    def F(self,z,x=None):
        if self.f>=self.lf:raise Stop()
        self.f+=1
        return z-np.tanh(self.w@z+self.b)
    def J(self,z,x=None):
        if self.j>=self.lj:raise Stop()
        self.j+=1
        return self.eye-(1-np.tanh(self.w@z+self.b)**2)[:,None]*self.w

def attempt(l,z,cap_f,cap_j):
    """Return best actually evaluated solver state, with local ceilings."""
    old=(l.lf,l.lj)
    l.limits(min(old[0],l.f+cap_f),min(old[1],l.j+cap_j))
    best=np.array(z,copy=True)
    rr=np.inf
    def fun(x):
        nonlocal best,rr
        f=l.F(x)
        n=float(np.linalg.norm(f))
        if np.isfinite(n) and n<rr:
            best,rr=x.copy(),n
        if rr<=TOL:raise Stop()
        return f
    try:
        if l.f<l.lf and l.j<l.lj:
            root(fun,z,jac=l.J,method="hybr",tol=1e-10,
                 options={"maxfev":max(1,l.lf-l.f)})
    except Stop:
        pass
    finally:
        l.limits(*old)
    return best,rr

def make_candidate(l,method,seed):
    sigmas,k,iters=VARIANTS[method]
    cfg=replace(config(mrbi,k>0),sigmas=sigmas,mc_samples=k,
                use_antithetic_sampling=True)
    old=(l.lf,l.lj)
    # Reserve final solve within global cap and final verification (already reserved).
    endf,endj=old[0]-64,old[1]-16
    if endf-l.f<1+2*(k+1) or endj<l.j:
        raise RuntimeError("Insufficient candidate allocation")
    l.limits(endf,endj)
    opt=AnalyticMRBIOptimizer(l.F,l.J,l.b,len(l.b),cfg,np.random.default_rng(seed))
    # Shared random start, nested antithetic probe prefixes at each common scale.
    for sigma in sigmas:
        if k:
            rng=np.random.default_rng(np.random.SeedSequence([seed,round(sigma*10000),19]))
            half=rng.normal(size=(k//2,len(l.b)))
            opt._probe_cache[float(sigma)]=np.stack((half,-half),axis=1).reshape(k,len(l.b))
    rng=np.random.default_rng(np.random.SeedSequence([seed,31]))
    starts=(np.zeros(len(l.b)),np.clip(rng.normal(scale=.12,size=len(l.b)),-1.2,1.2))
    basef,basej=l.f,l.j
    stage_list=list(zip(sigmas,iters))+[(sigmas[-1],4)]
    best=None
    bestval=np.inf
    trace=[]
    for i,z in enumerate(starts):
        ef=basef+(endf-basef)*(i+1)//2
        ej=basej+(endj-basej)*(i+1)//2
        sf,sj=l.f,l.j
        # Reserve one terminal objective evaluation, no J needed for scoring.
        af,aj=ef-sf-(1+k),ej-sj
        if af<0 or aj<0:raise RuntimeError("Candidate scoring reservation failed")
        completed=0
        for stage,(sigma,niter) in enumerate(stage_list):
            completed+=niter
            l.limits(sf+af*completed//20,sj+aj*completed//20)
            f0,j0=l.f,l.j
            last=z.copy()
            stopped=False
            callbacks=0
            def objective(x):
                # Atomic gradient evaluation: no partially evaluated gradient.
                if l.f+1+k>l.lf or l.j+1+k>l.lj:raise Stop()
                return opt.objective_gradient(x,sigma,detector_override=True)
            def callback(x):
                nonlocal last,callbacks
                last=x.copy()
                callbacks+=1
            try:
                result=minimize(objective,z,method="L-BFGS-B",jac=True,
                    bounds=[(-cfg.search_radius,cfg.search_radius)]*len(z),
                    callback=callback,options={"maxiter":niter,"ftol":cfg.optimizer_ftol})
                z=np.clip(result.x,-cfg.search_radius,cfg.search_radius)
            except Stop:
                z=last
                stopped=True
            trace.append(dict(start=i,stage=stage,sigma=sigma,F=l.f-f0,J=l.j-j0,
                              accepted_iterations=callbacks,cap_interrupted=stopped))
        l.limits(ef,ej)
        score=opt.objective(z,sigmas[-1],detector_override=True)
        if not np.isfinite(score):raise FloatingPointError("Nonfinite terminal score")
        if score<bestval:best,bestval=z.copy(),score
    l.limits(*old)
    if best is None:raise RuntimeError("Missing candidate")
    return best,bestval,opt.objective_calls,trace

def diagnostic(w,b,z):
    # Independent secondary measurement; no effect on initialization or solve.
    l=Ledger(w,b,9,5)
    f=l.F(z)
    j=l.J(z)
    smin=float(np.linalg.svd(j,compute_uv=False)[-1])
    try:
        newton=float(np.linalg.norm(np.linalg.solve(j,f)))
    except np.linalg.LinAlgError:
        newton=np.nan
    l.limits(8,5)  # 7 F/4 J left for short solve
    zz,_=attempt(l,z,7,4)
    l.limits(9,5)
    rr=float(np.linalg.norm(l.F(zz)))
    return dict(initial_residual=float(np.linalg.norm(f)),sigma_min=smin,
                newton_norm=newton if np.isfinite(newton) else None,
                short_residual=rr,short_success=int(np.isfinite(rr) and rr<=TOL),
                diagnostic_F=l.f,diagnostic_J=l.j)

def evaluate(w,b,seed,method,cap):
    l=Ledger(w,b,cap,cap)
    l.limits(cap-1,cap)
    zero=np.zeros(len(b))
    random_rng=np.random.default_rng(np.random.SeedSequence([seed,73]))
    random_first=random_rng.uniform(-1,1,len(b))
    t=time.perf_counter()
    first,first_rr=attempt(l,zero,cap-1 if method=="zero_full" else 64,
                          cap if method=="zero_full" else 16)
    best,rr=first,first_rr
    first_f,first_j=l.f,l.j
    attempts=1
    trace=[]
    obj_calls=0
    cand=None
    cand_val=None
    init_f=init_j=0
    if rr>TOL and method in VARIANTS:
        f0,j0=l.f,l.j
        cand,cand_val,obj_calls,trace=make_candidate(l,method,seed)
        init_f,init_j=l.f-f0,l.j-j0
        z,r=attempt(l,cand,64,16)
        attempts+=1
        if r<rr:best,rr=z,r
    elif rr>TOL and method=="multistart":
        z0=random_first
        while l.f<l.lf and l.j<l.lj and rr>TOL:
            f0,j0=l.f,l.j
            z,r=attempt(l,z0,64,16)
            attempts+=1
            if r<rr:best,rr=z,r
            if (l.f,l.j)==(f0,j0):break
            z0=random_rng.uniform(-1,1,len(b))
    l.limits(cap,cap)
    rr=float(np.linalg.norm(l.F(best)))
    elapsed=time.perf_counter()-t
    assert l.f<=cap and l.j<=cap
    out=dict(method=method,cap_F=cap,cap_J=cap,success=int(np.isfinite(rr) and rr<=TOL),
             residual=rr,total_F=l.f,total_J=l.j,seconds=elapsed,attempts=attempts,
             first_residual=first_rr,first_success=int(first_rr<=TOL),first_F=first_f,first_J=first_j,
             init_F=init_f,init_J=init_j,objective_calls=obj_calls,candidate_score=cand_val,
             stages=len(trace),interrupted_stages=sum(x["cap_interrupted"] for x in trace),
             accepted_iterations=sum(x["accepted_iterations"] for x in trace))
    geometry={}
    if cand is not None:
        for name,z in (("candidate",cand),("random_first",random_first),("zero_endpoint",first)):
            geometry[name]=diagnostic(w,b,z)
    return out,geometry,trace
