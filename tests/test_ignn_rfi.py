import pytest
import torch

from experiments.ignn_rfi import (
    GraphClassifier,GraphMap,make_normalized_graph,induced_edges,
    fit,initialize,solve,METHODS,
)


def test_induced_graph():
    edges=torch.tensor([[0,1,1,2,3],[1,0,2,3,0]])
    actual=induced_edges(edges,4,torch.tensor([3,0,1]))
    assert torch.equal(actual,torch.tensor([[1,2,0],[2,1,1]]))


@pytest.mark.parametrize("method",METHODS)
def test_graph_initialization_accounting(method):
    torch.manual_seed(5)
    device=torch.device("cpu")
    model=GraphClassifier(3,4,2).eval()
    edges=torch.tensor([[0,1,2,3,4],[1,2,3,4,0]])
    S=make_normalized_graph(edges,5,"coo").float()
    x=torch.randn(5,3)
    coef,stats=fit(model,x,S,.7,method,device)
    if method not in ("zero","picard2"):
        assert stats["fit_nfe"]==stats["reference_nfe"]+2
        expected=3*4*4+4 if method in ("static_graph","rfi_graph") else 2*4*4+4
        assert stats["fitted_coefficients"]==expected
    for solver in ("picard","anderson05"):
        f=GraphMap(model,x,S,.7)
        z=initialize(f,method,coef)
        assert f.calls==(0 if method=="zero" else 2)
        assert f.extra_spmm==int(method in ("static_graph","rfi_graph"))
        h,rr,_=solve(f,z,solver,8)
        assert f.calls==8 and torch.isfinite(h).all() and rr>=0
        f=GraphMap(model,x,S,.7)
        z=initialize(f,method,coef)
        h,rr,_=solve(f,z,solver,30,.01)
        assert f.calls<=30 and rr>=0
