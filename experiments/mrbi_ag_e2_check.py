"""Technical smoke tests; no holdout measurements or tuning."""
import json
import numpy as np
from experiments.mrbi_ag_check import check_gradients
from experiments.mrbi_ag_e2_core import Ledger,Stop,attempt,make_candidate,diagnostic,evaluate,CAPS,METHODS,VARIANTS,TOL

def main():
    gradients=check_gradients()
    rng=np.random.default_rng(41372)
    d=24
    w=rng.normal(size=(d,d))
    w*=2.8/np.max(np.abs(np.linalg.eigvals(w)))
    b=rng.normal(size=d)*.25
    checked=0
    for cap in CAPS:
        for method in VARIANTS:
            l=Ledger(w,b,cap,cap)
            l.limits(cap-1,cap)
            # Exercise candidate construction directly, even if a zero solve succeeds.
            for _ in range(64):l.F(np.zeros(d))
            for _ in range(16):l.J(np.zeros(d))
            z,val,calls,trace=make_candidate(l,method,51)
            assert np.isfinite(z).all() and np.isfinite(val) and calls>=2
            assert np.max(np.abs(z))<=1.2
            assert len(trace)==2*(len(VARIANTS[method][0])+1)
            assert l.f<=cap-1-64 and l.j<=cap-16
            assert l.f==64+1+2*(VARIANTS[method][1]+1)+sum(x["F"] for x in trace)
            assert l.j==16+sum(x["J"] for x in trace)
            r,_=attempt(l,z,64,16)
            l.limits(cap,cap)
            assert np.isfinite(l.F(r)).all()
            assert l.f<=cap and l.j<=cap
            g=diagnostic(w,b,z)
            assert g["diagnostic_F"]<=9 and g["diagnostic_J"]<=5
            checked+=1
        rows=[evaluate(w,b,91,m,cap)[0] for m in METHODS]
        base=rows[0]
        for r in rows:
            assert r["total_F"]<=cap and r["total_J"]<=cap
            assert r["success"]==int(r["residual"]<=TOL and np.isfinite(r["residual"]))
            if r["method"]!="zero_full":
                assert r["first_success"]==base["first_success"]
                assert r["first_residual"]==base["first_residual"]
                assert r["success"]>=base["success"]
    l=Ledger(w,b,1,1)
    l.F(np.zeros(d));l.J(np.zeros(d))
    for fn in (l.F,l.J):
        try:fn(np.zeros(d))
        except Stop:pass
        else:raise AssertionError("Hard cap not enforced")
    print(json.dumps(dict(passed=True,candidate_checks=checked,gradient_checks=gradients,
                          hard_caps=True)),flush=True)

if __name__=="__main__":
    main()
