import torch
from experiments.mdeq_hyper import Hyper,train_step


class Fake:
    def __init__(self):
        self.injection=[torch.ones(2,2,4,4),torch.zeros(2,4,2,2)]
        self.shapes=[p.shape for p in self.injection]
        self.sizes=[32,16]
        self.calls=0
    def pack(self,parts):
        return torch.cat([v.flatten(1) for v in parts],1)
    def unpack(self,z):
        return [v.reshape(s) for v,s in zip(z.split(self.sizes,dim=1),self.shapes)]
    def __call__(self,z):
        self.calls+=1
        return .4*z+1


def test_hyper_coefficients_and_counts():
    f=Fake()
    h=Hyper([2,4],hidden=8)
    z=h.start(f)
    a,b=h.coefficients(f,[z,z])
    torch.testing.assert_close(a.sum(1),torch.ones(2))
    assert b.shape==(2,1)
    state=h.solve(f,z,8)
    assert f.calls==8 and torch.isfinite(state).all()


def test_hyper_training_gradient():
    torch.manual_seed(7)
    f=Fake()
    h=Hyper([2,4],hidden=8)
    opt=torch.optim.Adam(h.parameters(),lr=.001)
    before=h.initializer[0].weight.detach().clone()
    loss,li,lc,gn=train_step(h,f,torch.full((2,48),1/.6),opt,4,.1)
    assert loss>0 and gn>0
    assert not torch.equal(before,h.initializer[0].weight)
    assert f.calls>=4
