import torch
from experiments.mdeq_confirm import local_context,init
from experiments.mdeq_feedback import Correction


def test_capacity_and_zero_preservation():
    for c,h in ((32,32),(64,16),(128,8),(256,4)):
        x=torch.randn(2,c,h,h)
        assert local_context(x).shape==(2,24,h,h)
        assert not local_context(torch.zeros_like(x)).any()


def test_matched_local_calls():
    class Fake:
        def __init__(self):
            self.zero=torch.zeros(2,32*4*4)
            self.calls=0
        def __call__(self,z):
            self.calls+=1
            return .4*z+1
        def unpack(self,z):
            return [z.reshape(2,32,4,4)]
        def pack(self,parts):
            return parts[0].flatten(1)
    f=Fake()
    coef={"learned1":[torch.zeros(33,32)]}
    new={"matched_local":[torch.zeros(57,32)]}
    z=init(f,"matched_local",coef,new)
    assert z.shape==f.zero.shape and f.calls==2
    assert torch.isfinite(z).all()
