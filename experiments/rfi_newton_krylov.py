"""Small, matrix-free FP64 Newton-GMRES reference solver. No dense Jacobian."""
import math
import torch
from experiments.rfi_directional_core import exact_jvp


@torch.no_grad()
def gmres(A,b,m=24,rtol=.1):
    beta=b.norm()
    if not bool(torch.isfinite(beta)) or float(beta)==0:
        return torch.zeros_like(b),0,float("nan")
    V=[b/beta]
    H=torch.zeros((m+1,m),dtype=torch.float64,device="cpu")
    rhs=torch.zeros(m+1,dtype=torch.float64)
    rhs[0]=float(beta)
    coeff=None
    for j in range(m):
        w=A(V[j])
        if not bool(torch.isfinite(w).all()):
            return torch.zeros_like(b),j+1,float("inf")
        # Twice modified Gram-Schmidt. Only the tiny Hessenberg matrix is on CPU.
        for _ in range(2):
            for i,v in enumerate(V):
                hij=torch.sum(w*v)
                H[i,j]+=float(hij)
                w=w-hij*v
        hn=float(w.norm())
        H[j+1,j]=hn
        mat=H[:j+2,:j+1]
        coeff=torch.linalg.lstsq(mat,rhs[:j+2,None],driver="gelsd").solution[:,0]
        rel=float((mat@coeff-rhs[:j+2]).norm()/beta.item())
        if rel<=rtol or hn<=1e-14 or j+1==m:
            step=torch.zeros_like(b)
            for i,c in enumerate(coeff):
                step.add_(V[i],alpha=float(c))
            return step,j+1,rel
        V.append(w/hn)
    raise RuntimeError("GMRES loop exhausted unexpectedly")


@torch.no_grad()
def refine(f,initial,steps=8,m=24,target=1e-7):
    if initial.dtype!=torch.float64 or len(initial)!=1:
        raise ValueError("FP64 single-image refinement required")
    z=initial.clone()
    y=f(z)
    def rr(y,z):
        return float((y-z).norm()/y.norm().clamp_min(1e-12))
    start=rr(y,z)
    current=start
    calls=0
    history=[]
    backends=set()
    status="newton_cap"
    if not math.isfinite(current):
        return z,dict(status="nonfinite_initial",start_rr=start,end_rr=current,jvps=0,steps=0,history=[])
    for outer in range(steps):
        if current<=target:
            status="target";break
        residual=y-z
        def A(v):
            nonlocal calls
            _,dfv,backend,_=exact_jvp(f,z,v)
            calls+=1
            backends.add(backend)
            return v-dfv
        step,k,linear_rr=gmres(A,residual,m,.1)
        if not math.isfinite(linear_rr) or not bool(torch.isfinite(step).all()):
            status="nonfinite_krylov";break
        accepted=False
        for j in range(8):
            candidate=z+(0.5**j)*step
            value=f(candidate)
            score=rr(value,candidate)
            if math.isfinite(score) and score<current:
                history.append(dict(newton_step=outer+1,krylov=k,linear_rr=linear_rr,
                                    alpha=0.5**j,before=current,after=score))
                z,y,current=candidate,value,score
                accepted=True
                break
        if not accepted:
            status="no_descent";break
    if current<=target:status="target"
    return z,dict(status=status,start_rr=start,end_rr=current,jvps=calls,
                  steps=len(history),history=history,backends=sorted(backends))


if __name__=="__main__":
    A=torch.tensor([[.3,.1],[-.2,.4]],dtype=torch.float64)
    root=torch.tensor([[.4,-.7]],dtype=torch.float64)
    drive=root-torch.tanh(root@A.T)
    f=lambda z: torch.tanh(z@A.T)+drive
    z,info=refine(f,torch.zeros_like(root))
    torch.testing.assert_close(z,root,atol=1e-7,rtol=1e-7)
    assert info["end_rr"]<=1e-7
    print("FP64_NEWTON_KRYLOV_SMOKE_PASS",info)
