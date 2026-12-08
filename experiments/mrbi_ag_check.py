"""Check analytic objective against the released v1.1 and central differences."""
import json
from dataclasses import replace
import numpy as np
from mrbi import v1_1 as mrbi
from mrbi.analytic_optimizer import AnalyticMRBIOptimizer
from experiments.historical_cost import config

def check_gradients():
    rng=np.random.default_rng(41372)
    errors=[]
    for d in (4,24):
        w=rng.normal(size=(d,d))*.7/np.sqrt(d)
        b=rng.normal(size=d)*.3
        def F(z,x):return z-np.tanh(w@z+x)
        def J(z,x):return np.eye(d)-(1-np.tanh(w@z+x)**2)[:,None]*w
        for k,gamma in ((1,.5),(4,.5),(16,.5),(16,0.)):
            cfg=replace(config(mrbi),mc_samples=k,gamma=gamma,use_detector=gamma!=0)
            opt=AnalyticMRBIOptimizer(F,J,b,d,cfg,np.random.default_rng(7201))
            for sigma in (.2,.05):
                for i in range(5):
                    z=rng.normal(size=d)*.3
                    v,g=opt.objective_gradient(z,sigma,detector_override=True)
                    ref=opt.objective(z,sigma,detector_override=True)
                    if not np.isclose(v,ref,rtol=1e-12,atol=1e-12):
                        raise AssertionError(f"Value mismatch {v} vs {ref}")
                    eps=1e-6
                    fd=np.array([(opt.objective(z+eps*u,sigma,detector_override=True)-
                                  opt.objective(z-eps*u,sigma,detector_override=True))/(2*eps)
                                 for u in np.eye(d)])
                    err=float(np.linalg.norm(g-fd)/max(np.linalg.norm(fd),1e-12))
                    if err>1e-5:raise AssertionError(f"Gradient check failed {d=} {k=} {sigma=} {err=}")
                    errors.append(err)
                v,g=opt.objective_gradient(np.zeros(d),sigma,detector_override=True)
                if not np.isfinite(g).all() or not np.isclose(v,opt.objective(np.zeros(d),sigma,detector_override=True),rtol=1e-12,atol=1e-12):
                    raise AssertionError("Zero-point subgradient/value check failed")
    out=dict(passed=True,smooth_checks=len(errors),max_relative_gradient_error=max(errors),zero_point_checks=16)
    print(json.dumps(out),flush=True)
    return out

if __name__=="__main__":
    check_gradients()
