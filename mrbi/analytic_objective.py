"""Value and analytic (sub)gradient of the compact MRBI objective."""
import numpy as np

def unit(v):
    n=float(np.linalg.norm(v))
    return v/n if n>0 else np.zeros_like(v)

def value_gradient(z, sigma, probes, F, J, cfg, zero_norm):
    """Same sampled objective as v1.1 when the Newton term is inactive."""
    if cfg.use_newton_term and cfg.beta!=0:
        raise ValueError("Active Newton term is not supported")
    z=np.asarray(z,dtype=np.float64)
    f=F(z)
    n=float(np.linalg.norm(f))
    gn=J(z).T@unit(f)
    val=cfg.alpha*n+cfg.lambda_zero*np.linalg.norm(z)+cfg.lambda_relative*max(0.,n-zero_norm)
    grad=cfg.alpha*gn+cfg.lambda_zero*unit(z)
    if n>zero_norm:
        grad+=cfg.lambda_relative*gn
    if cfg.gamma!=0 and len(probes):
        s=max(float(sigma),1e-16)
        pts=z+float(sigma)*probes
        fs=np.stack([F(p) for p in pts])
        js=np.stack([J(p) for p in pts])
        P=fs.mean(axis=0)
        W=(fs*probes).mean(axis=0)
        A=float(np.linalg.norm(P))
        B=float(np.linalg.norm(W))/s+cfg.epsilon
        gA=js.mean(axis=0).T@unit(P)
        gB=np.einsum("kij,ki,i->j",js,probes,unit(W))/(len(probes)*s)
        val+=cfg.gamma*A/B
        grad+=cfg.gamma*(gA/B-(A/B)*(gB/B))
    if not np.isfinite(val) or not np.isfinite(grad).all():
        raise FloatingPointError("Nonfinite analytic objective or gradient")
    return float(val),grad
