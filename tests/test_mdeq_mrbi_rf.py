import torch
from experiments.mdeq_mrbi_rf import augmented_pair, pooled_operator, RMS_SCALE, SCALES
from experiments.mdeq_amrbi import Moments, fit_operator


def test_true_residual_targets_and_sign():
    z=torch.tensor([[.3,.7]],dtype=torch.float64)
    ref=torch.ones_like(z)
    u=torch.tensor([[.4,-.2]],dtype=z.dtype)
    f=lambda p:.5*p+.5
    for sign,(r,d) in zip((-1,1),augmented_pair(f,z,ref,u,.5)):
        p=z+sign*.5*u
        torch.testing.assert_close(d,ref-p)
        torch.testing.assert_close(r,.5*d)


def test_pooled_matches_direct_fit():
    g=torch.Generator().manual_seed(3)
    x=torch.randn(7,3,2,2,generator=g)
    y=torch.randn(7,2,2,2,generator=g)
    b,a,all_=Moments(),Moments(),Moments()
    b.add([x[:1]],y[:1])
    a.add([x[1:]],y[1:])
    all_.add([x],y)
    torch.testing.assert_close(pooled_operator(b,a,"cpu"),fit_operator(all_,None,0))
    assert b.rows*6==a.rows


def test_equal_mean_squared_amplitude():
    assert abs(RMS_SCALE**2-sum(s*s for s in SCALES)/3)<1e-12


def test_affine_augmentation_identity():
    torch.manual_seed(4)
    d=4
    j=torch.randn(d,d,dtype=torch.float64)
    c=torch.randn(d,d,dtype=torch.float64)
    e=torch.randn(d,dtype=torch.float64)
    # Symmetric signed basis scaled to covariance I.
    u=torch.cat((torch.eye(d,dtype=e.dtype),-torch.eye(d,dtype=e.dtype)))*d**.5
    a=.3
    k=torch.eye(d,dtype=e.dtype)-c@j
    actual=(e+a*u@k.T).square().sum(1).mean()
    expected=e.square().sum()+a*a*k.square().sum()
    torch.testing.assert_close(actual,expected)
