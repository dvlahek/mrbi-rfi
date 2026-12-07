"""Directional error decomposition; F=z-f(z), J=I-Df."""
import torch


def norms(x, per_image):
    return torch.linalg.vector_norm(x, dim=1 if per_image else None).reshape(-1)


@torch.no_grad()
def decompose(h, ref, r, r_ref, jd, correction, per_image=True):
    d = ref-h
    den = norms(d, per_image)
    valid = den > 1e-10
    safe = torch.where(valid, den, torch.ones_like(den))
    linear = d-correction(jd)
    remainder = r-jd-r_ref
    nonlin = correction(remainder)
    approximate = correction(r_ref)
    actual = h+correction(r)-ref
    def ratio(x):
        return norms(x, per_image)/safe
    q,b,a,e = map(ratio,(linear,nonlin,approximate,actual))
    discrepancy = ratio(actual-(-linear+nonlin+approximate))
    bound = q+b+a
    finite = torch.stack([den,q,b,a,e,discrepancy,bound]).isfinite().all(0)
    return dict(delta_norm=den,q=q,b=b,a=a,e=e,bound=bound,
                identity_error=discrepancy,valid_delta=valid&finite)


def exact_jvp(f, h, d):
    # Forward AD first. Some upstream operations lack forward AD.
    # An explicit exact reverse-over-reverse fallback is logged in each row.
    try:
        y,v=torch.func.jvp(f,(h,),(d,))
        return y.detach(),v.detach(),"forward_ad",""
    except (RuntimeError,NotImplementedError) as exc:
        if isinstance(exc,torch.cuda.OutOfMemoryError):
            raise
        why=str(exc)[:300]
        with torch.enable_grad():
            y,v=torch.autograd.functional.jvp(f,h.detach(),d.detach(),
                                              create_graph=False,strict=False)
        return y.detach(),v.detach(),"reverse_over_reverse",why


def synthetic():
    dtype=torch.float64
    h=torch.tensor([[.2,.3],[-.4,.1]],dtype=dtype)
    ref=torch.tensor([[.7,-.5],[.6,.8]],dtype=dtype)
    M=torch.tensor([[.25,.1],[-.12,.4]],dtype=dtype)
    drive=ref-ref@M.T
    f=lambda z: z@M.T+drive
    y,v,backend,_=exact_jvp(f,h,ref-h)
    J=torch.eye(2,dtype=dtype)-M
    C=torch.linalg.inv(J)
    out=decompose(h,ref,y-h,f(ref)-ref,ref-h-v,lambda r:r@C.T)
    assert out["q"].max()<1e-12 and out["e"].max()<1e-12
    assert out["b"].max()<1e-12 and out["identity_error"].max()<1e-12
    # Nonlinear map and intentionally inexact reference.
    f=lambda z: torch.tanh(z@M.T+drive)
    y,v,_,_=exact_jvp(f,h,ref-h)
    out=decompose(h,ref,y-h,f(ref)-ref,ref-h-v,lambda r:r@C.T)
    assert out["a"].min()>0 and out["b"].min()>0
    assert out["identity_error"].max()<1e-12
    assert (out["e"]<=out["bound"]+1e-12).all()
    # Analytic graph JVP versus exact AD, no node pseudoreplication.
    S=torch.tensor([[.8,.2],[.2,.8]],dtype=dtype)
    rho=.95
    f=lambda z: torch.tanh(drive+rho*(S@z))
    y,v,_,_=exact_jvp(f,h,ref-h)
    torch.testing.assert_close(v,(1-y.square())*rho*(S@(ref-h)))
    out=decompose(h,ref,y-h,f(ref)-ref,ref-h-v,lambda r:r@C.T,False)
    assert out["q"].numel()==1 and out["identity_error"].max()<1e-12
    print("SYNTHETIC_DIRECTIONAL_PASS",backend)


if __name__=="__main__":
    synthetic()
