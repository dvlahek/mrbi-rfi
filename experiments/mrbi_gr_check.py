"""Synthetic technical checks, independent of all E3 holdout cases."""
import json
import numpy as np
from experiments.mrbi_ag_e2_core import Ledger
from experiments.mrbi_ag_check import check_gradients
from experiments.mrbi_gr_core import correct,evaluate,raw_restart,probes_for,CAPS,METHODS
from experiments.mrbi_gr_e3 import validate,summarize

def main():
    gradients=check_gradients()
    rng=np.random.default_rng(41372)
    d=24
    w=rng.normal(size=(d,d))
    w*=2.8/np.max(np.abs(np.linalg.eigvals(w)))
    b=rng.normal(size=d)*.25
    z=raw_restart(51,1,d)
    assert np.array_equal(z,raw_restart(51,1,d))
    p=probes_for(51,1,d)
    assert np.array_equal(p[0],-p[1])
    for m in METHODS:
        l=Ledger(w,b,128,128)
        y,x=correct(l,z,51,1,m)
        assert np.isfinite(y).all() and np.max(np.abs(y))<=1.2
        assert np.linalg.norm(y-z)<=1.000000000001
        assert (l.f,l.j)==(x["correction_F"],x["correction_J"])
        if m in ("residual_gr","single_gr","multi_gr"):
            assert x["corrected"]==1 and x["steps"]==2
            assert (l.f,l.j)==((3,2) if m=="residual_gr" else (7,6))
    l=Ledger(w,b,22,128)
    y,x=correct(l,z,51,1,"multi_gr")
    assert x["correction_status"]=="insufficient_budget" and l.f==l.j==0
    assert np.array_equal(y,z)
    l=Ledger(np.zeros((d,d)),b,128,128)
    y,x=correct(l,z,51,1,"selective_gr")
    assert x["correction_status"]=="gate_skip" and (l.f,l.j)==(0,1)
    l=Ledger(np.eye(d),np.zeros(d),128,128)
    y,x=correct(l,np.zeros(d),51,1,"selective_gr")
    assert x["corrected"]==1 and (l.f,l.j)==(7,7)
    rows,traces=[],[]
    for i in range(3):
        b=rng.normal(size=d)*.25
        for cap in CAPS:
            case=dict(dataset="synthetic",seed=91,sample=i,target=0,budget=cap,spectral_radius=2.8)
            for m in METHODS:
                r,t=evaluate(w,b,91+i,m,cap)
                rows.append(dict(**case,**r))
                traces.extend(dict(**case,method=m,**a) for a in t)
    checks=validate(rows,traces,3)
    summary=summarize(rows)
    assert len(summary)>0
    print(json.dumps(dict(passed=True,gradient_checks=gradients,
                          correction_checks=len(METHODS),gate_checks=2,budget_skip=True,**checks)),flush=True)

if __name__=="__main__":
    main()
