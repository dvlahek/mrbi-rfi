"""E3 guided restart kernel. Every online F/J call is metered."""
import time
from dataclasses import replace
import numpy as np
from experiments.mrbi_ag_e2_core import Ledger,attempt,TOL
from experiments.historical_cost import config
from mrbi import v1_1 as mrbi
from mrbi.analytic_objective import value_gradient

CAPS=(96,128,192,256,512)
METHODS=("multistart","residual_gr","single_gr","multi_gr","selective_gr")
PRIMARY=192
STEP=.5
GATE=.08
CFG={False:config(mrbi,False),True:config(mrbi,True)}

def raw_restart(seed,index,d):
    return np.random.default_rng(np.random.SeedSequence([seed,73,index])).uniform(-1,1,d)

def probes_for(seed,index,d):
    u=np.random.default_rng(np.random.SeedSequence([seed,19,index])).normal(size=d)
    return np.stack((u,-u))

def correct(l,z,seed,index,method):
    """Two projected normalized gradient steps; skip atomically if low budget."""
    f0,j0=l.f,l.j
    d=len(z)
    gate=None
    svds=0
    steps=0
    used=False
    status="baseline"
    out=z.copy()
    if method!="multistart":
        detector=method!="residual_gr"
        cost_f,cost_j=(7,6) if detector else (3,2)
        gate_j=int(method=="selective_gr")
        if l.lf-l.f<cost_f+16 or l.lj-l.j<cost_j+gate_j+4:
            status="insufficient_budget"
        else:
            if gate_j:
                gate=float(np.linalg.svd(l.J(z),compute_uv=False)[-1])
                svds=1
            if gate_j and gate>=GATE:
                status="gate_skip"
            else:
                status="corrected"
                used=True
                norm0=float(np.linalg.norm(l.F(np.zeros(d))))
                probes=probes_for(seed,index,d) if detector else np.empty((0,d))
                sigmas=(.05,.05) if method in ("single_gr","residual_gr") else (.20,.05)
                for sigma in sigmas:
                    _,grad=value_gradient(out,sigma,probes,l.F,l.J,CFG[detector],norm0)
                    n=float(np.linalg.norm(grad))
                    if n>0:
                        out=np.clip(out-STEP*grad/n,-1.2,1.2)
                    steps+=1
                assert l.f-f0==cost_f and l.j-j0==cost_j+gate_j
    return out,dict(correction_F=l.f-f0,correction_J=l.j-j0,svd_calls=svds,
                    corrected=int(used),steps=steps,gate_sigma_min=gate,correction_status=status,
                    displacement=float(np.linalg.norm(out-z)))

def evaluate(w,b,seed,method,cap):
    if method not in METHODS or cap not in CAPS:raise ValueError("Invalid arm or cap")
    l=Ledger(w,b,cap,cap)
    l.limits(cap-1,cap)
    t=time.perf_counter()
    first,first_rr=attempt(l,np.zeros(len(b)),64,16)
    best,rr=first,first_rr
    first_f,first_j=l.f,l.j
    traces=[]
    index=0
    while rr>TOL and l.f<l.lf and l.j<l.lj:
        index+=1
        z=raw_restart(seed,index,len(b))
        f0,j0=l.f,l.j
        ts=time.perf_counter()
        start,info=correct(l,z,seed,index,method)
        fs,js=l.f,l.j
        candidate,res=attempt(l,start,64,16)
        if res<rr:best,rr=candidate,res
        traces.append(dict(restart=index,**info,solver_F=l.f-fs,solver_J=l.j-js,
                          total_F=l.f,total_J=l.j,restart_residual=res,
                          best_residual=rr,restart_success=int(res<=TOL),
                          seconds=time.perf_counter()-ts))
        if (l.f,l.j)==(f0,j0):break
    l.limits(cap,cap)
    rr=float(np.linalg.norm(l.F(best)))
    assert l.f<=cap and l.j<=cap
    assert first_f+sum(x["correction_F"]+x["solver_F"] for x in traces)+1==l.f
    assert first_j+sum(x["correction_J"]+x["solver_J"] for x in traces)==l.j
    success=int(np.isfinite(rr) and rr<=TOL)
    return dict(method=method,cap_F=cap,cap_J=cap,success=success,
                residual=rr,total_F=l.f,total_J=l.j,seconds=time.perf_counter()-t,
                restricted_F=l.f if success else cap,
                first_residual=first_rr,first_success=int(first_rr<=TOL),
                first_F=first_f,first_J=first_j,
                attempts=1+len(traces),restarts=len(traces),
                first_restart_success=traces[0]["restart_success"] if traces else None,
                corrected_restarts=sum(x["corrected"] for x in traces),
                skipped_budget=sum(x["correction_status"]=="insufficient_budget" for x in traces),
                skipped_gate=sum(x["correction_status"]=="gate_skip" for x in traces),
                init_F=sum(x["correction_F"] for x in traces),
                init_J=sum(x["correction_J"] for x in traces),
                svd_calls=sum(x["svd_calls"] for x in traces)),traces
