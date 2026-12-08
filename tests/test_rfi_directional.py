from experiments.rfi_directional_core import synthetic, decompose, exact_jvp
import torch


def test_directional_identities():
    synthetic()


def test_zero_direction_is_not_eligible():
    h=torch.zeros(2,3,dtype=torch.float64)
    r=torch.ones_like(h)
    out=decompose(h,h,r,r,torch.zeros_like(h),lambda x:x)
    assert not out["valid_delta"].any()


def test_forward_mode_under_no_grad():
    h=torch.tensor([[.2,.3]],dtype=torch.float64)
    d=torch.tensor([[.5,-.4]],dtype=torch.float64)
    with torch.no_grad():
        y,jvp,_,_=exact_jvp(torch.tanh,h,d)
    torch.testing.assert_close(jvp,(1-y.square())*d)
