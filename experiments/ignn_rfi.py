"""Residual-feedback initialization on a frozen, contractive graph implicit layer.

Data preparation follows the original training protocol supplied in reproduction/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch import nn

METHODS = ("zero","picard2","learned2","static_graph","rfi_local","rfi_graph")
SOLVERS = ("picard","anderson05")
RIDGE = 0.01
REFERENCE_TOL = 1e-6
REFERENCE_CAP = 700
CAT_REVISION = "daf5f9b833e876953a5addb0b2179ed816714a75"
CHECKPOINT_BLOBS = {
    0: "3333089d84d902be54cd826397c9b84a4648bf66",
    1: "56ef4dd5b1b5605236277a3c21e0fef85f8273e5",
    2: "971f0afbbd27fc913e48ee2d014f2fc422ce1c63",
}

def device_sync(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def spmm(sparse: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.sparse.mm(sparse, x)


def make_normalized_graph(edge_index: torch.Tensor, n: int, fmt: str) -> torch.Tensor:
    """Symmetrize, eliminate parallel edges, add self-loops and D^-1/2 A D^-1/2."""
    edges = torch.as_tensor(edge_index, dtype=torch.int64, device='cpu')
    if edges.shape[0] != 2:
        raise ValueError('edge_index must have shape [2, num_edges]')
    loops = torch.arange(n, dtype=torch.int64)
    row = torch.cat((edges[0], edges[1], loops))
    col = torch.cat((edges[1], edges[0], loops))
    adj = torch.sparse_coo_tensor(torch.stack((row, col)),
                                  torch.ones(row.numel(), dtype=torch.float32),
                                  (n,n)).coalesce()
    ij = adj.indices()
    # Each unique undirected edge has weight 1, even if cited in both directions.
    deg = torch.bincount(ij[0], minlength=n).to(torch.float64)
    vals = (deg[ij[0]] * deg[ij[1]]).rsqrt()  # float64 normalization
    S = torch.sparse_coo_tensor(ij, vals, (n,n)).coalesce()
    if fmt == 'csr':
        S = S.to_sparse_csr()
    return S


def synthetic_smoke(seed: int):
    g = np.random.default_rng(seed)
    n, f, c = 350, 24, 4
    x = torch.from_numpy(g.normal(size=(n,f)).astype(np.float32))
    src = np.arange(n, dtype=np.int64)
    edges = np.stack((np.tile(src, 3),
                      np.concatenate(((src+1)%n, (src+2)%n, g.integers(0,n,n)))))
    teacher = torch.from_numpy(g.normal(size=(f,c)).astype(np.float32))
    y = (x @ teacher).argmax(dim=1)
    order = g.permutation(n)
    splits = {'train':torch.as_tensor(order[:210],dtype=torch.int64),
              'valid':torch.as_tensor(order[210:280],dtype=torch.int64),
              'test':torch.as_tensor(order[280:],dtype=torch.int64)}
    return x, y, torch.from_numpy(edges), splits, c


@contextmanager
def trusted_ogb_legacy_load(enabled: bool):
    """Compatibility with OGB caches written in the legacy pickle format.

    Only permit unsafe pickle loading while OGB is reading its own cached files.
    Do not enable for untrusted or user-supplied OGB datasets/cache files.
    """
    if not enabled:
        yield
        return
    variable = 'TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'
    original = os.environ.get(variable)
    os.environ[variable] = '1'
    try:
        yield
    finally:
        if original is None:
            os.environ.pop(variable, None)
        else:
            os.environ[variable] = original


def real_data(root: str, trust_ogb_cache: bool=False):
    from ogb.nodeproppred import NodePropPredDataset
    # PyTorch >= 2.6 defaults to weights_only=True. The OGB NodePropPredDataset
    # code reads its processed cache with torch.load(path), without an explicit
    # weights_only flag. This opt-in is limited to OGB dataset/split loading.
    with trusted_ogb_legacy_load(trust_ogb_cache):
        dataset = NodePropPredDataset(name='ogbn-arxiv', root=root)
        graph, y = dataset[0]
        split = dataset.get_idx_split()
    x = torch.as_tensor(graph['node_feat'], dtype=torch.float32)
    labels = torch.as_tensor(y.reshape(-1), dtype=torch.long)
    edges = torch.as_tensor(graph['edge_index'], dtype=torch.long)
    indices = {key: torch.as_tensor(split[key], dtype=torch.long).reshape(-1)
               for key in ('train','valid','test')}
    return x, labels, edges, indices, int(dataset.num_classes)



class GraphClassifier(nn.Module):
    def __init__(self, features, width, classes):
        super().__init__()
        self.input = nn.Linear(features,width)
        self.output = nn.Linear(width,classes)


class GraphMap:
    def __init__(self, model, x, S, rho):
        self.drive = model.input(x)
        self.S,self.rho = S,rho
        self.zero = torch.zeros_like(self.drive)
        self.calls = 0
        self.extra_spmm = 0

    def __call__(self,h):
        self.calls += 1
        return torch.tanh(self.drive+self.rho*spmm(self.S,h))

    def context(self,r):
        self.extra_spmm += 1
        return spmm(self.S,r)


def induced_edges(edges,n,ids):
    # Novi lokalni indeksi, bez bridova prema validacijskim i testnim čvorovima.
    mapping = torch.full((n,),-1,dtype=torch.long)
    mapping[ids] = torch.arange(len(ids))
    a,b = mapping[edges[0]],mapping[edges[1]]
    keep = (a>=0)&(b>=0)
    return torch.stack((a[keep],b[keep]))


def residual_ratio(h,y):
    return (y-h).norm()/y.norm().clamp_min(1e-12)


@torch.no_grad()
def solve(f,z,solver,budget,target=None,memory=6):
    """Use only actually evaluated states; reserve a final residual check."""
    if solver not in SOLVERS or budget-f.calls<2:
        raise ValueError("Invalid solver or insufficient remaining budget")
    best,best_rr = None,math.inf
    xs,rs = [],[]
    while f.calls<budget-1:
        y = f(z)
        rr = float(residual_ratio(z,y))
        if not math.isfinite(rr):
            raise FloatingPointError("Nonfinite graph residual")
        if rr<best_rr:
            best,best_rr = z.clone(),rr
        if target is not None and best_rr<=target:
            break
        if solver=="picard":
            z = y
            continue
        r = y-z
        xs,rs = (xs+[z])[-memory:],(rs+[r])[-memory:]
        if len(xs)==1:
            z = y
            continue
        R = torch.stack([v.reshape(-1) for v in rs])
        gram = R@R.T
        ridge = 1e-4*gram.diag().mean().clamp_min(1e-12)
        w,info = torch.linalg.solve_ex(gram+ridge*torch.eye(len(xs),device=z.device,dtype=z.dtype),
                                      torch.ones(len(xs),device=z.device,dtype=z.dtype))
        denom = w.sum()
        if int(info)!=0 or not bool(torch.isfinite(w).all()) or float(denom)<=1e-12:
            proposal = y
        else:
            w = w/denom
            proposal = sum(wj*(xj+0.5*rj) for wj,xj,rj in zip(w,xs,rs))
            if not bool(torch.isfinite(proposal).all()):
                proposal = y
        step = proposal-z
        radius = 4*r.norm().clamp_min(1e-8)
        z = z+step*(radius/step.norm().clamp_min(1e-12)).clamp(max=1)
    if best is None:
        raise RuntimeError("No evaluated state")
    value = f(best)
    rr = float(residual_ratio(best,value))
    if not math.isfinite(rr) or f.calls>budget or (target is None and f.calls!=budget):
        raise RuntimeError("Invalid returned residual or map accounting")
    return best,rr,float((value-best).norm())


def ridge_fit(parts,target,intercept):
    x = torch.cat(parts,dim=1).cpu().double()
    y = target.cpu().double()
    if intercept:
        x = torch.cat((x,torch.ones_like(x[:,:1])),dim=1)
    g = x.T@x
    diag = g.diag()[:-1] if intercept else g.diag()
    reg = RIDGE*diag.mean().clamp_min(1e-12)*torch.eye(len(g),dtype=g.dtype)
    if intercept:
        reg[-1,-1]=0
    coef = torch.linalg.solve(g+reg,x.T@y)
    if not torch.isfinite(coef).all():
        raise FloatingPointError("Nonfinite regression coefficients")
    return coef.to(device=target.device,dtype=target.dtype)


def predict(parts,coef,intercept):
    x = torch.cat(parts,dim=1)
    if intercept:
        return x@coef[:-1]+coef[-1]
    return x@coef


@torch.no_grad()
def initialize(f,method,coef):
    if method=="zero":
        return f.zero
    a = f(f.zero)
    if method=="picard2":
        return f(a)
    if method in ("learned2","static_graph"):
        b = f(a)
        parts = [a,b]
        if method=="static_graph":
            parts.append(f.context(b-a))
        return predict(parts,coef["predictor"],True)
    h = predict([a],coef["predictor"],True)
    r = f(h)-h
    parts = [r,f.context(r)] if method=="rfi_graph" else [r]
    return h+predict(parts,coef["correction"],False)


@torch.no_grad()
def fit(model,x,S,rho,method,device):
    if method in ("zero","picard2"):
        return {},dict(fit_nodes=0,fit_edges=0,reference_nfe=0,reference_rr=0.0,
                       fit_nfe=0,fit_extra_spmm=0,fit_seconds=0.0,fitted_coefficients=0)
    device_sync(device)
    start = time.perf_counter()
    f = GraphMap(model,x,S,rho)
    ref,rr,_ = solve(f,f.zero,"picard",REFERENCE_CAP,REFERENCE_TOL)
    if rr>REFERENCE_TOL:
        raise RuntimeError(f"Calibration reference did not reach {REFERENCE_TOL}: {rr}")
    nref = f.calls
    a = f(f.zero)
    if method in ("learned2","static_graph"):
        b = f(a)
        parts = [a,b]
        if method=="static_graph":
            parts.append(f.context(b-a))
        coef = {"predictor":ridge_fit(parts,ref,True)}
    else:
        p = ridge_fit([a],ref,True)
        h = predict([a],p,True)
        r = f(h)-h
        parts = [r,f.context(r)] if method=="rfi_graph" else [r]
        coef = {"predictor":p,"correction":ridge_fit(parts,ref-h,False)}
    n = sum(v.numel() for v in coef.values())
    d = model.output.in_features
    assert n == ((3*d*d+d) if method in ("static_graph","rfi_graph") else (2*d*d+d))
    assert f.calls==nref+2
    device_sync(device)
    return coef,dict(fit_nodes=len(x),fit_edges=int(S.values().numel()),
                     reference_nfe=nref,reference_rr=rr,fit_nfe=f.calls,
                     fit_extra_spmm=f.extra_spmm,fit_seconds=time.perf_counter()-start,
                     fitted_coefficients=n)


def write_rows(path,rows):
    if not rows:
        return
    exists = path.exists()
    with path.open("a",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,default=None)
    p.add_argument("--data-root",default="data/ogb")
    p.add_argument("--trust-ogb-cache",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--seed",type=int,default=0,help="Synthetic seed and order seed")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--sparse-format",choices=("csr","coo"),default="csr")
    p.add_argument("--budgets",type=int,nargs="+",default=[4,8,16,32,64])
    p.add_argument("--targets",type=float,nargs="+",default=[0.01,0.001])
    p.add_argument("--target-cap",type=int,default=80)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--evaluate-test",action="store_true",
                   help="Use test labels only in a locked final evaluation")
    a=p.parse_args()
    if (min(a.budgets)<4 or a.target_cap<4 or a.repeats<1 or min(a.targets)<=0
        or len(set(a.budgets))!=len(a.budgets) or len(set(a.targets))!=len(a.targets)):
        p.error("Invalid evaluation configuration")
    if a.smoke and a.checkpoint is not None:
        p.error("Synthetic smoke uses randomly initialized weights")
    if not a.smoke and a.checkpoint is None:
        p.error("A trained graph model checkpoint is required")
    dev=torch.device(a.device)
    if dev.type=="cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if a.smoke:
        x,y,edges,idx,nclasses=synthetic_smoke(a.seed)
        width,rho,model_seed=8,0.95,a.seed
        saved=None
        sha=None
        checkpoint_blob=None
    else:
        saved=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
        width,rho,model_seed=int(saved["width"]),float(saved["rho"]),int(saved["seed"])
        if not 0<rho<1:
            p.error("This controlled graph benchmark requires 0 < rho < 1")
        raw=a.checkpoint.read_bytes()
        sha=hashlib.sha256(raw).hexdigest()
        checkpoint_blob=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\x00"+raw).hexdigest()
        if checkpoint_blob!=CHECKPOINT_BLOBS.get(model_seed) or width!=32 or rho!=0.95:
            raise RuntimeError("Checkpoint is not one of the three pinned ogbn-arxiv models")
        x,y,edges,idx,nclasses=real_data(a.data_root,a.trust_ogb_cache)
        if saved["num_features"]!=x.shape[1] or saved["num_classes"]!=nclasses:
            p.error("Checkpoint and dataset dimensions differ")
    train=idx["train"]
    valid=idx["valid"]
    test=idx["test"]
    assert len(torch.unique(torch.cat((train,valid,test))))==len(train)+len(valid)+len(test)
    x=((x-x[train].mean(0,keepdim=True))/x[train].std(0,keepdim=True).clamp_min(1e-6)).clamp(-10,10)
    model=GraphClassifier(x.shape[1],width,nclasses).to(dev).eval()
    if saved is not None:
        model.load_state_dict(saved["state_dict"],strict=True)
    a.out.mkdir(parents=True,exist_ok=False)
    device_sync(dev)
    t0=time.perf_counter()
    S=make_normalized_graph(edges,len(x),a.sparse_format).to(dtype=torch.float32,device=dev)
    xd=x.to(dev)
    yd=y.to(dev)
    device_sync(dev)
    graph_seconds=time.perf_counter()-t0
    t0=time.perf_counter()
    e_train=induced_edges(edges,len(x),train)
    St=make_normalized_graph(e_train,len(train),a.sparse_format).to(dtype=torch.float32,device=dev)
    xt=x[train].to(dev)
    device_sync(dev)
    induced_seconds=time.perf_counter()-t0
    ix=(test if a.evaluate_test else valid).to(dev)
    split="test" if a.evaluate_test else "valid"
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    config.update(cat_revision=CAT_REVISION,checkpoint_sha256=sha,checkpoint_git_blob=checkpoint_blob,model_seed=model_seed,
                  dataset="synthetic" if a.smoke else "ogbn-arxiv",evaluation_split=split,
                  nodes=len(x),edges_with_loops=int(S.values().numel()),
                  calibration_nodes=len(train),calibration_edges_with_loops=int(St.values().numel()),
                  width=width,rho=rho,implicit_dimension=len(x)*width,
                  reference_tol=REFERENCE_TOL,reference_cap=REFERENCE_CAP,ridge=RIDGE,
                  calibration="unlabeled training-induced graph; independently normalized",
                  normalization="feature mean/std fitted on training nodes",
                  shared_graph_setup_seconds=graph_seconds,induced_graph_setup_seconds=induced_seconds,
                  torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
                  completed=False)
    (a.out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    # Full-graph reference is for evaluation only and is never passed to fit().
    device_sync(dev)
    t0=time.perf_counter()
    reference_map=GraphMap(model,xd,S,rho)
    ref,ref_rr,ref_abs=solve(reference_map,reference_map.zero,"picard",REFERENCE_CAP,REFERENCE_TOL)
    if ref_rr>REFERENCE_TOL:
        raise RuntimeError(f"Full reference did not converge: {ref_rr}")
    ref_prediction=model.output(ref).argmax(1)
    device_sync(dev)
    config.update(full_reference_nfe=reference_map.calls,full_reference_rr=ref_rr,
                  full_reference_absolute_residual=ref_abs,
                  full_reference_seconds=time.perf_counter()-t0,
                  full_reference_accuracy=float((ref_prediction[ix]==yd[ix]).float().mean()))
    del reference_map
    (a.out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    coefs={}
    rng=random.Random(a.seed)
    fit_order=list(METHODS)
    rng.shuffle(fit_order)
    config["fit_order"]=fit_order
    (a.out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    for method in fit_order:
        try:
            coef,stat=fit(model,xt,St,rho,method,dev)
            coefs[method]=coef
            row=dict(method=method,model_seed=model_seed,**stat,
                     induced_setup_seconds=induced_seconds if coef else 0.0,
                     total_calibration_seconds=stat["fit_seconds"]+(induced_seconds if coef else 0.0))
            write_rows(a.out/"calibration.csv",[row])
            print(row,flush=True)
        except Exception as exc:
            write_rows(a.out/"failures.csv",[dict(phase="fit",method=method,solver="",budget=0,target="",repeat=-1,error=repr(exc))])
            print(f"{method}: {exc!r}",flush=True)
    torch.save({m:{k:v.cpu() for k,v in c.items()} for m,c in coefs.items()},a.out/"coefficients.pt")
    if len(coefs)!=len(METHODS):
        raise RuntimeError("Failed calibration; see failures.csv")
    del St,xt,e_train
    if dev.type=="cuda":
        torch.cuda.empty_cache()
    cells=[(solver,budget,None) for solver in SOLVERS for budget in a.budgets]
    cells += [(solver,a.target_cap,target) for solver in SOLVERS for target in a.targets]
    # One untimed warm-up per solver and initializer, independent of validation labels.
    for solver in SOLVERS:
        warm=list(METHODS)
        rng.shuffle(warm)
        for method in warm:
            f=GraphMap(model,xd,S,rho)
            z=initialize(f,method,coefs[method])
            solve(f,z,solver,10,None)
    device_sync(dev)
    for repeat in range(a.repeats):
        order=cells.copy()
        rng.shuffle(order)
        for solver,budget,target in order:
            methods=list(METHODS)
            rng.shuffle(methods)
            for method in methods:
                try:
                    device_sync(dev)
                    if dev.type=="cuda":
                        torch.cuda.reset_peak_memory_stats(dev)
                    t0=time.perf_counter()
                    f=GraphMap(model,xd,S,rho)
                    z=initialize(f,method,coefs[method])
                    initial=f.calls
                    expected=0 if method=="zero" else 2
                    assert initial==expected
                    h,rr,ar=solve(f,z,solver,budget,target)
                    pred=model.output(h).argmax(1)
                    device_sync(dev)
                    seconds=time.perf_counter()-t0
                    memory=torch.cuda.max_memory_allocated(dev)/2**20 if dev.type=="cuda" else 0.0
                    assert f.extra_spmm==int(method in ("static_graph","rfi_graph"))
                    row=dict(model_seed=model_seed,repeat=repeat,split=split,solver=solver,
                             method=method,budget=budget,target="" if target is None else target,
                             init_nfe=initial,solver_nfe=f.calls-initial-1,final_check_nfe=1,
                             total_nfe=f.calls,extra_spmm=f.extra_spmm,total_spmm=f.calls+f.extra_spmm,
                             relative_residual=rr,absolute_residual=ar,
                             state_error_to_reference=float((h-ref).norm()/ref.norm().clamp_min(1e-12)),
                             contraction_absolute_error_bound=ar/(1-rho),
                             accuracy=float((pred[ix]==yd[ix]).float().mean()),
                             reference_agreement=float((pred[ix]==ref_prediction[ix]).float().mean()),
                             success_1e3=int(rr<=0.001),
                             target_success="" if target is None else int(rr<=target),
                             seconds=seconds,peak_cuda_allocated_mib=memory)
                    write_rows(a.out/"eval.csv",[row])
                    print(f"{solver} {method} cap={budget} target={target} nfe={f.calls} rr={rr:.4g}",flush=True)
                    del f,z,h,pred
                except Exception as exc:
                    write_rows(a.out/"failures.csv",[dict(phase="eval",method=method,solver=solver,budget=budget,
                                                       target="" if target is None else target,repeat=repeat,error=repr(exc))])
                    print(f"{method}: {exc!r}",flush=True)
    config["completed"]=True
    config["all_methods_succeeded"]=not (a.out/"failures.csv").exists()
    (a.out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    if not config["all_methods_succeeded"]:
        raise RuntimeError("One or more comparisons failed; see failures.csv")


if __name__=="__main__":
    main()
