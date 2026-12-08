"""Direct angle and complete squared identity for approximate reference states."""
import torch
from experiments.rfi_directional_core import decompose,norms


@torch.no_grad()
def geometry(h,ref,r,r_ref,jd,C):
    out=decompose(h,ref,r,r_ref,jd,C)
    d=ref-h
    u=(d-C(jd)).double()
    v=C(r-jd-r_ref).double()
    w=C(r_ref).double()
    den2=d.double().square().sum(dim=1).clamp_min(1e-20)
    def dot(x,y):
        return (x*y).sum(dim=1)/den2
    uv,uw,vw=dot(u,v),dot(u,w),dot(v,w)
    un=u.norm(dim=1);vn=v.norm(dim=1)
    gamma=torch.where((un>1e-12)&(vn>1e-12),(u*v).sum(dim=1)/(un*vn),
                      torch.full_like(un,float("nan")))
    q,b,a,e=(out[k].double() for k in ("q","b","a","e"))
    err=(e.square()-(q.square()+b.square()+a.square()-2*uv-2*uw+2*vw)).abs()
    scale=torch.maximum(torch.ones_like(e),torch.maximum(e.square(),q.square()+b.square()+a.square()))
    return dict(out,gamma=gamma,uv=uv,uw=uw,vw=vw,squared_identity_error=err,squared_identity_scaled=err/scale)
