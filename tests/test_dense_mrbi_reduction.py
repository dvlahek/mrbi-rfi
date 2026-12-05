import numpy as np
from experiments.dense_mrbi_reduction import (paired_banks,compare_moments,capped_solve,
    evaluate,DIRECTIONS,TOL)


def test_paired_affine_moment_and_operator_reduction():
    rng=np.random.default_rng(42)
    z=rng.normal(size=(11,4))
    delta=rng.normal(size=z.shape)
    r=rng.normal(size=z.shape)
    j=rng.normal(size=(4,4))
    us=rng.normal(size=(DIRECTIONS,*z.shape))
    bank=paired_banks(lambda p:r-(p-z)@j.T,z,r,delta,us,np.tile(np.arange(3),2),1.)
    a,b=bank["paired_multi"],bank["paired_rms"]
    for x,y in zip(a,b):
        np.testing.assert_allclose(x,y,rtol=1e-12,atol=1e-12)
    result=compare_moments(a,b)
    assert result["operator_gap"]<1e-12


def test_nonlinear_bound_and_matched_count():
    rng=np.random.default_rng(43)
    z=rng.normal(size=(12,3))
    delta=rng.normal(size=z.shape)
    us=rng.normal(size=(DIRECTIONS,*z.shape))
    calls=0
    def residual(p):
        nonlocal calls
        calls+=1
        return np.tanh(p)-p
    r=residual(z)
    calls=0
    bank=paired_banks(residual,z,r,delta,us,np.tile(np.arange(3),2),.5)
    assert calls==DIRECTIONS*8
    for k in ("paired_multi","matched_multi"):
        out=compare_moments(bank[k],bank["paired_rms"])
        assert out["operator_abs_gap"]<=out["operator_bound"]+1e-10


def test_capped_solver_and_early_convergence():
    w=np.zeros((3,3))
    b=np.array([.1,.2,.3])
    z,n=capped_solve(w,b,np.tanh(b),5)
    assert n==1 and np.linalg.norm(z-np.tanh(b))<=TOL
    z,n=capped_solve(w,b,np.zeros(3),2)
    assert 1<=n<=2
    state,s=evaluate(w,b,"zero",{},20)
    assert s["total_F"]<=20 and s["total_F"]==s["solver_F"]+1
    assert s["success"]==int(np.linalg.norm(state-np.tanh(b))<=TOL)


def test_cohort_metadata_json_serialization():
    import json
    from experiments.dense_mrbi_reduction import sorted_ids
    remaining = np.array([4, 2, 1, 3], dtype=np.int64)
    dev_ids = np.array([2], dtype=np.int64)
    excluded = set(np.array([4], dtype=np.int64))
    meta = dict(excluded_previous_ids=sorted_ids(excluded),
                reserve_ids=sorted_ids(set(remaining)-set(dev_ids)-excluded))
    assert json.loads(json.dumps(meta)) == dict(excluded_previous_ids=[4], reserve_ids=[1, 3])
    assert all(type(v) is int for values in meta.values() for v in values)
