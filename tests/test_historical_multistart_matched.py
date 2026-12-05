import numpy as np
from experiments.historical_multistart_matched import multistart,audited_historical,TOL


def test_caps_and_verification():
    w=np.zeros((3,3))
    b=np.array([.1,.2,.3])
    for cf,cj in [(2,None),(20,1),(20,0),(20,None)]:
        s=multistart(w,b,3,cf,cj)
        assert s["total_F"]<=cf
        assert cj is None or s["total_J"]<=cj
        assert s["success"]==int(s["residual"]<=TOL)
        assert s["svd_calls"]==0


def test_historical_accounting():
    s=audited_historical("v1_hybrid",np.zeros((2,2)),np.array([.1,.2]),3)
    assert s["total_F"]>=2 and s["total_J"]>=1
    assert s["svd_calls"]>=1 and s["solver_attempts"]>=1
    assert s["success"]==int(s["residual"]<=TOL)
    m=multistart(np.zeros((2,2)),np.array([.1,.2]),5,s["total_F"],s["total_J"])
    assert m["total_F"]<=s["total_F"] and m["total_J"]<=s["total_J"]
