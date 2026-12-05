import torch
from experiments.mdeq_target import TargetMap, ReachedTarget, solve_target


class Fake:
    sizes=[3,5]
    def __init__(self):
        self.calls=0
    def __call__(self,z):
        self.calls+=1
        return .4*z+1


def test_hit_is_measured_at_evaluated_state():
    f=Fake()
    m=TargetMap(f,1e-5)
    z=torch.zeros(2,8)
    m(z)
    try:
        m(torch.full_like(z,1/.6))
    except ReachedTarget:
        pass
    else:
        raise AssertionError("Expected target hit")
    assert f.calls==2
    assert (m.first_hit==2).all()
    torch.testing.assert_close(m.best,torch.full_like(z,1/.6))


def test_target_budget():
    for target in (.01,.001):
        f=Fake()
        state,hit=solve_target(f,torch.zeros(2,8),"anderson05",None,20,target)
        assert f.calls<=19
        r=(f(state)-state).norm(dim=1)
        assert f.calls<=20
        assert torch.isfinite(r).all()
        assert (hit<=f.calls-1).all()
