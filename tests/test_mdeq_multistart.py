import pytest
import torch
from experiments.mdeq_multistart import allocate, perturbation, run_multistart, synthetic_smoke, BUDGETS

class Toy:
    def __init__(self,n=3):
        self.zero=torch.zeros(n,8);self.sizes=[3,5];self.calls=0
    def __call__(self,z):
        self.calls+=1;return z*.4+1

def solver(f,z,n,policy):
    assert policy=='fixed05'
    for _ in range(n):
        old=z;z=f(z)
    return old,None

def metric(f,z):
    y=f(z);a=(y-z).norm(dim=1);return a,a/y.norm(dim=1).clamp_min(1e-9)

@pytest.mark.parametrize('budget',BUDGETS)
@pytest.mark.parametrize('k',[2,4])
def test_exact_budget(budget,k):
    f=Toy();z,a,r,w=run_multistart(f,[2,3,7],budget,k,[1.,2.],.5,3241,solver,metric)
    assert f.calls==budget and torch.isfinite(r).all() and ((w>=0)&(w<k)).all()
    assert sum(allocate(budget,k))==budget and min(allocate(budget,k))>=2

def test_order_invariant():
    a=perturbation(Toy(),[2,3,7],[1.,2.],.5,3241,1)
    b=perturbation(Toy(2),[7,2],[1.,2.],.5,3241,1)
    assert torch.equal(a[[2,0]],b)
    assert not torch.equal(a,perturbation(Toy(),[2,3,7],[1.,2.],.5,3241,2))

def test_selection():
    f=Toy();z,a,r,w=run_multistart(f,[2,3,7],10,2,[1.,2.],.5,3241,solver,metric)
    expected=[]
    for k in range(2):
        g=Toy();s=g.zero if k==0 else perturbation(g,[2,3,7],[1.,2.],.5,3241,k)
        s,_=solver(g,s,4,'fixed05');expected.append(metric(g,s)[1])
    assert torch.equal(r,torch.stack(expected).min(0).values)

def test_invalid_budget():
    with pytest.raises(ValueError):allocate(7,4)

def test_smoke():synthetic_smoke()
