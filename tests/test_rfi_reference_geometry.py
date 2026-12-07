import torch
from experiments.rfi_reference_geometry import geometry


def test_inexact_reference_geometry():
    h=torch.zeros(1,2,dtype=torch.float64)
    ref=torch.tensor([[1.,0.]],dtype=torch.float64)
    jd=torch.tensor([[.3,.4]],dtype=torch.float64)
    r_ref=torch.tensor([[.01,-.02]],dtype=torch.float64)
    rem=torch.tensor([[.4,-.1]],dtype=torch.float64)
    r=jd+rem+r_ref
    out=geometry(h,ref,r,r_ref,jd,lambda x:x)
    u=ref-h-jd
    expected=(u*rem).sum()/(u.norm()*rem.norm())
    torch.testing.assert_close(out["gamma"][0],expected)
    assert out["squared_identity_error"].max()<1e-12
    assert out["identity_error"].max()<1e-12


def test_zero_angle_is_undefined():
    h=torch.zeros(1,2,dtype=torch.float64)
    ref=torch.ones_like(h)
    out=geometry(h,ref,ref,h,ref,lambda x:x)
    assert torch.isnan(out["gamma"]).all()
    assert out["squared_identity_error"].max()<1e-12
