import torch
from experiments.mdeq_feedback import Correction,context,feedback_initialize
from experiments.mdeq_learned import predict


def test_correction_fixed_point_consistency():
    torch.manual_seed(4)
    r=torch.randn(5,3,4,4,dtype=torch.float32)
    target=2*r
    fit=Correction()
    fit.add([r],target)
    w=fit.finish(torch.device("cpu"),1e-8)
    torch.testing.assert_close(predict([r],w),target,rtol=1e-5,atol=1e-5)
    assert torch.count_nonzero(predict([torch.zeros_like(r)],w))==0


def test_context_and_feedback_counts():
    class Fake:
        def __init__(self):
            self.zero=torch.zeros(2,160)
            self.calls=0
        def __call__(self,z):
            self.calls+=1
            return .4*z+1
        def unpack(self,z):
            return [z[:,:128].reshape(2,8,4,4),z[:,128:].reshape(2,8,2,2)]
        def pack(self,parts):
            return torch.cat([p.flatten(1) for p in parts],1)
    f=Fake()
    assert context(f.unpack(f.zero),0).shape==(2,8,4,4)
    coef={"learned1":[torch.zeros(9,8)]*2,"learned2":[torch.zeros(17,8)]*2}
    new={"feedback_local":[torch.zeros(9,8)]*2,
         "feedback_cross":[torch.zeros(17,8)]*2,"static_cross":[torch.zeros(25,8)]*2}
    for method in ("feedback_half","feedback_picard","feedback_local","feedback_cross","static_cross"):
        f=Fake()
        z=feedback_initialize(f,method,coef,new)
        assert f.calls==2 and z.shape==f.zero.shape and torch.isfinite(z).all()
