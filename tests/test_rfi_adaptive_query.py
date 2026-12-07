"""Synthetic tests; no data downloads or checkpoints required."""
import torch
import numpy as np
from experiments.rfi_adaptive_query_core import (
    FACTORIAL,REFIT,METHODS,banks,features,apply,init,query_features,
    diagnostics,cluster_ci,RIDGE)
from experiments.mdeq_feedback import one_call
from experiments.mdeq_learned import Ridge
from experiments.rfi_adaptive_query import summarize

class ToyMap:
    def __init__(self):
        # Four resolutions; each has channel count divisible by eight.
        self.shapes=[(2,8,h,h) for h in (8,4,2,1)]
        self.sizes=[8*h*h for h in (8,4,2,1)]
        self.zero=torch.zeros(2,sum(self.sizes))
        self.calls=0
        self.inputs=[]
        self.drive=torch.linspace(-.9,.8,self.zero.numel()).reshape_as(self.zero)
    def pack(self,parts):
        return torch.cat([x.flatten(1) for x in parts],1)
    def unpack(self,z):
        return [v.reshape(s) for v,s in zip(z.split(self.sizes,1),self.shapes)]
    def __call__(self,z):
        self.calls+=1
        self.inputs.append(z.clone())
        return .25*z+self.drive

def main():
    torch.set_num_threads(1)
    torch.manual_seed(92813)
    # A branch-wise 0.8*I affine predictor (zero intercept).
    w=torch.cat((.8*torch.eye(8),torch.zeros(1,8)),0)
    coef={"learned1":[w.clone() for _ in range(4)],
          "learned2":[torch.cat((w[:-1],torch.zeros(8,8),w[-1:]),0) for _ in range(4)]}
    f=ToyMap()
    s,h=one_call(f,coef)
    ref=f.drive/.75
    delta=f.unpack(ref-h)
    b=banks(4)
    for m in REFIT:
        before=f.calls
        phi=query_features(f,s,h,m)
        assert f.calls==before+1
        q=s if m.startswith("static_") else h
        torch.testing.assert_close(f.inputs[-1],q)
        expected=.25*q+f.drive
        if not m.endswith("_map"):expected=expected-q
        torch.testing.assert_close(phi,expected)
        for j,bank in enumerate(b[m]):
            bank.add(features(f,phi,m,j),delta[j])
    new={m:[v.finish(torch.device("cpu"),RIDGE) for v in b[m]] for m in REFIT}
    shapes=lambda m:[tuple(w.shape) for w in new[m]]
    assert all(shapes(m)==shapes("adaptive_residual") for m in FACTORIAL+("matched_local_refit",))
    assert all(w.shape==(33,8) for w in new["adaptive_residual"])
    assert all(torch.count_nonzero(w[-1])==0 for m in FACTORIAL for w in new[m])
    # Original static control expects [s,x2,context(x2-s)] plus affine intercept.
    frozen={"static_cross":[torch.zeros(41,8) for _ in range(4)]}
    for m in METHODS:
        fm=ToyMap()
        z=init(fm,m,coef,new,frozen)
        assert fm.calls==2
        assert torch.isfinite(z).all() and z.shape==fm.zero.shape
        fd=ToyMap()
        g=diagnostics(fd,h,z,ref,torch.ones(2,dtype=torch.bool))
        assert g["eligible"].all()
        assert g["gain_identity_error"].max()<1e-5
        assert fd.calls==1
    lo,hi=cluster_ci([.8,1.6],[1.,2.])
    assert abs(lo-20)<1e-10 and abs(hi-20)<1e-10
    print("RFI_ADAPTIVE_QUERY_SYNTHETIC_PASS",len(METHODS),flush=True)

if __name__=="__main__":
    main()
