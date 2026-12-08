"""Checkpoint-free synthetic tests for pointwise query-location extension."""
import torch
from experiments.rfi_adaptive_query_check import ToyMap
from experiments.mdeq_feedback import Correction,one_call
from experiments.rfi_pointwise_query import LOCAL,METHODS,residual,init,correction,count_parameters,fixed_run
from experiments.rfi_adaptive_query_core import diagnostics,RIDGE,cluster_ci

def main():
    torch.set_num_threads(1)
    w=torch.cat((.8*torch.eye(8),torch.zeros(1,8)),0)
    coef={"learned1":[w.clone() for _ in range(4)],
          "learned2":[torch.cat((w[:-1],torch.zeros(8,8),w[-1:]),0) for _ in range(4)]}
    f=ToyMap();s,h=one_call(f,coef);ref=f.drive/.75
    delta=f.unpack(ref-h)
    new={}
    for m in LOCAL:
        calls=f.calls
        r=residual(f,s,h,m)
        q=s if m==LOCAL[0] else h
        assert f.calls==calls+1
        torch.testing.assert_close(f.inputs[-1],q)
        torch.testing.assert_close(r,f.drive-.75*q)
        bs=[Correction() for _ in range(4)]
        for b,v,y in zip(bs,f.unpack(r),delta):b.add([v],y)
        new[m]=[b.finish(torch.device("cpu"),RIDGE) for b in bs]
    channels,counts=count_parameters(coef,new)
    assert channels==[8]*4
    assert all(counts[m]==544 for m in METHODS)
    # Check exact real-model capacity independently of a checkpoint.
    real=[32,64,128,256]
    a={"learned1":[torch.zeros(c+1,c) for c in real],
       "learned2":[torch.zeros(2*c+1,c) for c in real]}
    n={m:[torch.zeros(c+1,c) for c in real] for m in LOCAL}
    assert all(count_parameters(a,n)[1][m]==174560 for m in METHODS)
    for m in METHODS:
        fm=ToyMap()
        z=init(fm,m,coef,new)
        assert fm.calls==2
        if m in LOCAL:
            rr=f.drive-.75*(s if m==LOCAL[0] else h)
            torch.testing.assert_close(z,h+correction(fm,rr,new[m]))
        fm=ToyMap();z,state,ar,rr=fixed_run(fm,m,coef,new)
        assert fm.calls==10 and torch.isfinite(rr).all()
        fd=ToyMap()
        g=diagnostics(fd,h,z,ref,torch.ones(2,dtype=torch.bool))
        assert fd.calls==1 and g["eligible"].all()
        assert g["gain_identity_error"].max()<1e-5
    lo,hi=cluster_ci([.8,1.6],[1.,2.])
    assert abs(lo-20)<1e-10 and abs(hi-20)<1e-10
    print("RFI_POINTWISE_QUERY_SYNTHETIC_PASS 3",flush=True)

if __name__=="__main__":
    main()
