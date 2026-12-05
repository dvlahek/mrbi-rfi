"""Matched-moment diagnostics, using paired observations and shared directions."""
import math
import torch

SCALES=(.25,.5,1.)
RMS=math.sqrt(sum(a*a for a in SCALES)/3)
T_VALUES=(.125,.25,.5,1.)


def beta_fit(r,delta):
    den=r.double().square().sum()
    if not torch.isfinite(den) or den<=0:
        raise ValueError("Degenerate scalar fit")
    return float((r.double()*delta.double()).sum()/den)


def direction(delta,generator,family,sizes=None):
    if family=="gaussian":
        # Actual conditional Gaussian with E||u||^2=||delta||^2.
        return torch.randn(delta.shape,device=delta.device,dtype=delta.dtype,
            generator=generator)*delta.norm(dim=1,keepdim=True)/math.sqrt(delta.shape[1])
    if family=="sphere":
        u=torch.randn(delta.shape,device=delta.device,dtype=delta.dtype,generator=generator)
    elif family=="aligned":
        if sizes is None:
            raise ValueError("Branch sizes required")
        g=torch.randn((len(delta),len(sizes)),device=delta.device,dtype=delta.dtype,generator=generator)
        u=torch.cat([v*g[:,j:j+1] for j,v in enumerate(delta.split(sizes,1))],1)
    else:
        raise ValueError(family)
    return u*delta.norm(dim=1,keepdim=True)/u.norm(dim=1,keepdim=True).clamp_min(1e-12)


def norm(x):
    return x.double().norm(dim=1)


def paired_screen(residual,z,r,delta,u,correct):
    """Fixed correction, shared u at every scale. No fitting or test selection."""
    records=[]
    e0=correct(r)-delta
    for t in T_VALUES:
        bank={}
        for a in (*SCALES,RMS):
            p=t*a*u
            rp,rm=residual(z+p),residual(z-p)
            ep,em=correct(rp)-(delta-p),correct(rm)-(delta+p)
            bank[a]=(rp,rm,(norm(ep)**2+norm(em)**2)/2)
        rp,rm,_=bank[1.]
        even=norm(rp+rm-2*r)/norm(rp-rm).clamp_min(1e-12)
        s1=(rp-rm)/(2*t)
        p,m,_=bank[.25]
        s0=(p-m)/(.5*t)
        odd=norm(s1-s0)/torch.maximum(norm(s0),norm(s1)).clamp_min(1e-12)
        mix=sum(bank[a][2] for a in SCALES)/3
        single=bank[RMS][2]
        gap=mix-single
        # Nominal state is shared; 6/7 weight on augmented states.
        base=norm(e0)**2
        pooled=(base+6*single)/7
        records.append(dict(t=t,even=even,odd=odd,base_loss=base,
            mix_loss=(base+6*mix)/7,rms_loss=pooled,
            signed_gap=6*gap/7,relative_gap=6*gap/7/pooled.clamp_min(1e-12),
            odd_denominator=torch.maximum(norm(s0),norm(s1)),even_denominator=norm(rp-rm)))
    return records
