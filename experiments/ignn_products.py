"""Independent graph replication of the frozen RFI initialization protocol.

The implicit layer and training adjoint below follow the original graph training
source supplied in reproduction/ (revision daf5f9b833e876953a5addb0b2179ed816714a75).
The initializer and numerical solver are the unchanged ignn_rfi functions.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy.sparse as sparse
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.ignn_rfi import (
    METHODS, SOLVERS, RIDGE, REFERENCE_TOL, REFERENCE_CAP,
    GraphMap, initialize, fit, solve, write_rows, synthetic_smoke,
    trusted_ogb_legacy_load, device_sync, spmm,
)

DATASET = "ogbn-products"
FULL_NODES = 2449029
FULL_CLASSES = 47
FULL_FEATURES = 100
WIDTH = 32
RHO = 0.95
TRAIN_EPOCHS = 20
SEEDS = (0, 1, 2)
OFFICIAL_URL = "https://snap.stanford.edu/ogb/data/nodeproppred/products.zip"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binary_graph(edges, n):
    # Boolean COO->CSR removes duplicate edges without integer overflow.
    if edges.shape[0] != 2:
        raise ValueError("Expected 2 x E edge array")
    A = sparse.csr_matrix((np.ones(edges.shape[1], dtype=np.bool_),
                           (edges[0], edges[1])), shape=(n, n))
    A = A.maximum(A.T).tocsr()
    A.setdiag(True)
    A.eliminate_zeros()
    A.sort_indices()
    return A


def normalize_csr(A, device):
    # Independent degree normalization, chunked to avoid full row-index arrays.
    A = A.tocsr()
    A.sort_indices()
    deg = np.diff(A.indptr).astype(np.float64)
    if np.any(deg <= 0):
        raise ValueError("Missing diagonal or empty row")
    inv = deg ** (-0.5)
    vals = np.empty(A.nnz, dtype=np.float32)
    for lo in range(0, A.shape[0], 50000):
        hi = min(lo + 50000, A.shape[0])
        b, e = int(A.indptr[lo]), int(A.indptr[hi])
        vals[b:e] = np.repeat(inv[lo:hi], np.diff(A.indptr[lo:hi+1])) * inv[A.indices[b:e]]
    S = torch.sparse_csr_tensor(torch.from_numpy(A.indptr.copy()),
                                torch.from_numpy(A.indices.copy()),
                                torch.from_numpy(vals), size=A.shape,
                                check_invariants=True)
    return S.to(device)


def real_products(root, trust):
    # OGB 1.3.6 reads its official processed cache using legacy torch.load.
    # This opt-in must only be used with the official dataset in a trusted cache.
    if not trust:
        raise ValueError("Full data requires --trust-ogb-cache for official OGB cache only")
    os.environ.setdefault("OGB_DISABLE_VERSION_CHECK", "1")
    from ogb.nodeproppred import NodePropPredDataset
    import ogb.nodeproppred.dataset as ogb_dataset
    from ogb.utils.url import download_url
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    cache = root / "ogbn_products"
    # Never auto-delete or upgrade an unknown existing cache.
    if cache.exists() and not (cache / "RELEASE_v1.txt").exists():
        raise RuntimeError("Unrecognized dataset cache version. Use a new --data-root.")
    def allow(url):
        if url.replace("http://", "https://", 1) != OFFICIAL_URL:
            raise RuntimeError("Unexpected dataset URL")
        return True
    def secure_download(url, folder, *args, **kwargs):
        allow(url)
        return download_url(OFFICIAL_URL, folder, *args, **kwargs)
    with trusted_ogb_legacy_load(True), patch.object(ogb_dataset, "decide_download", allow), patch.object(ogb_dataset, "download_url", secure_download):
        ds = NodePropPredDataset(name=DATASET, root=str(root))
        g, y = ds[0]
        idx = ds.get_idx_split()
        x = torch.as_tensor(g["node_feat"], dtype=torch.float32)
        y = torch.as_tensor(y.reshape(-1), dtype=torch.long)
        edges = np.asarray(g["edge_index"])
        idx = {k: torch.as_tensor(idx[k], dtype=torch.long).reshape(-1) for k in ("train", "valid", "test")}
        classes = int(ds.num_classes)
    if x.shape != (FULL_NODES, FULL_FEATURES) or classes != FULL_CLASSES:
        raise RuntimeError("Unexpected official products dimensions")
    return x, y, edges, idx, classes


def prepare(a, device):
    start = time.perf_counter()
    if a.mode == "smoke":
        x, y, edges, idx, classes = synthetic_smoke(a.seed)
        edges = edges.numpy()
    else:
        x, y, edges, idx, classes = real_products(a.data_root, a.trust_ogb_cache)
    n = len(x)
    all_idx = torch.cat(list(idx.values()))
    if len(all_idx) != n or len(torch.unique(all_idx)) != n or int(all_idx.min()) < 0 or int(all_idx.max()) >= n:
        raise RuntimeError("Invalid disjoint partition")
    del all_idx
    train = idx["train"]
    train_x = x[train]
    mean = train_x.mean(0)
    std = train_x.std(0).clamp_min(1e-6)
    del train_x
    x.sub_(mean).div_(std).clamp_(-10, 10)
    A = binary_graph(edges, n)
    del edges
    gc.collect()
    # Do not slice the full normalized operator: normalize the induced graph separately.
    t = time.perf_counter()
    ti = train.numpy()
    At = A[ti][:, ti].tocsr()
    St = normalize_csr(At, device)
    xt = x[train].to(device)
    device_sync(device)
    induced_seconds = time.perf_counter() - t
    del At
    S = normalize_csr(A, device)
    del A
    gc.collect()
    xd, yd = x.to(device), y.to(device)
    device_sync(device)
    split_hashes = {k: hashlib.sha256(v.numpy().astype("<i8", copy=False).tobytes()).hexdigest() for k,v in idx.items()}
    meta = dict(dataset="synthetic" if a.mode == "smoke" else DATASET,
                nodes=n, edges_with_loops=int(S.values().numel()),
                calibration_nodes=len(train), calibration_edges_with_loops=int(St.values().numel()),
                classes=classes, features=x.shape[1], split_sizes={k:len(v) for k,v in idx.items()},
                split_hashes=split_hashes, implicit_dimension=n*WIDTH,
                induced_setup_seconds=induced_seconds,
                total_data_setup_seconds=time.perf_counter()-start)
    return xd, yd, S, xt, St, {k:v.to(device) for k,v in idx.items()}, classes, meta


@torch.no_grad()
def equilibrium(drive, S, rho, tol, max_steps):
    h = torch.zeros_like(drive)
    for it in range(1,max_steps+1):
        new = torch.tanh(drive + rho*spmm(S,h))
        change = torch.linalg.vector_norm(new-h)/(torch.linalg.vector_norm(new)+1e-30)
        h = new
        if float(change) <= tol:
            return h,it,float(change)
    raise RuntimeError(f'Forward equilibrium did not converge in {max_steps} steps; '
                       'increase --max-forward or lower --rho.')


def stationary_coeff(rho, method):
    mu,L = 1-rho,1+rho
    if method == 'AR':
        return 2/(mu+L),0.0
    q = (math.sqrt(L)-math.sqrt(mu))/(math.sqrt(L)+math.sqrt(mu))
    return 4/(math.sqrt(L)+math.sqrt(mu))**2,q*q


@torch.no_grad()
def train_backward_cat(rhs, h, S, rho, tol, max_steps):
    d = 1 - h*h
    alpha,beta = stationary_coeff(rho,'CAT')
    x = torch.zeros_like(rhs)
    previous = torch.zeros_like(rhs)
    scale = torch.linalg.vector_norm(rhs) + 1e-30
    for k in range(1,max_steps+1):
        residual = rhs - (x - rho*spmm(S,d*x))
        res = torch.linalg.vector_norm(residual)/scale
        if float(res) <= tol:
            return d*x,k,float(res)
        nxt = x + alpha*residual + beta*(x-previous)
        previous,x = x,nxt
    raise RuntimeError(f'CAT backward residual did not reach {tol} in {max_steps} actions.')


class ImplicitState(torch.autograd.Function):
    last_backward = {}
    @staticmethod
    def forward(ctx, drive, S, rho, forward_tol, max_forward, backward_tol, max_backward):
        h, it, delta = equilibrium(drive,S,rho,forward_tol,max_forward)
        ctx.save_for_backward(h)
        ctx.S,ctx.rho,ctx.backward_tol,ctx.max_backward = S,rho,backward_tol,max_backward
        ctx.forward_it = it
        return h

    @staticmethod
    def backward(ctx, grad_h):
        (h,) = ctx.saved_tensors
        grad_drive, actions, residual = train_backward_cat(
            grad_h,h,ctx.S,ctx.rho,ctx.backward_tol,ctx.max_backward)
        ImplicitState.last_backward = {
            'forward_iterations':ctx.forward_it,
            'backward_actions':actions,
            'backward_relative_residual':residual,
        }
        return grad_drive,None,None,None,None,None,None


class GraphImplicitClassifier(nn.Module):
    def __init__(self, fin, width, nclasses, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.input = nn.Linear(fin,width)
        self.output = nn.Linear(width,nclasses)
        nn.init.normal_(self.input.weight, std=0.35/math.sqrt(fin))
        nn.init.zeros_(self.input.bias)
        nn.init.normal_(self.output.weight, std=0.02)
        nn.init.zeros_(self.output.bias)

    def drive(self,x):
        return self.input(x)

    def forward(self,x,S,args):
        h = ImplicitState.apply(self.drive(x),S,args.rho,args.forward_tol,
                                 args.max_forward,args.backward_tol,args.max_backward)
        return self.output(h)



@torch.no_grad()
def score(model, h, y, ix):
    return float((model.output(h[ix]).argmax(1) == y[ix]).float().mean())


def train_model(a, x, y, S, idx, classes, device):
    model = GraphImplicitClassifier(x.shape[1], WIDTH, classes, a.seed).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    best_valid = -1.0
    best_state = None
    epochs = {"smoke":2, "preflight":1, "full":TRAIN_EPOCHS}[a.mode]
    for ep in range(1, epochs+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        device_sync(device)
        t = time.perf_counter()
        h = ImplicitState.apply(model.drive(x), S, RHO, 2e-5, 700, 1e-5, 500)
        logits = model.output(h[idx["train"]])
        loss = F.cross_entropy(logits, y[idx["train"]])
        loss.backward()
        if not bool(torch.isfinite(loss)) or not all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
            raise FloatingPointError("Invalid loss or gradient")
        optimizer.step()
        device_sync(device)
        train_seconds = time.perf_counter()-t
        loss_value = float(loss.detach())
        del h, logits, loss
        model.eval()
        with torch.no_grad():
            h, nit, rr = equilibrium(model.drive(x), S, RHO, 2e-5, 700)
            va = score(model, h, y, idx["valid"])
            tr = score(model, h, y, idx["train"])
        del h
        row = dict(seed=a.seed, epoch=ep, train_loss=loss_value, train_accuracy=tr,
                   valid_accuracy=va, train_seconds=train_seconds, eval_forward_iterations=nit,
                   eval_forward_relative_change=rr, **ImplicitState.last_backward)
        write_rows(a.out/"training.csv",[row])
        print(row, flush=True)
        if va > best_valid:
            best_valid = va
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            tmp = a.out/"best.tmp"
            torch.save(dict(state_dict=best_state, seed=a.seed, width=WIDTH, rho=RHO,
                            num_classes=classes, num_features=x.shape[1], best_epoch=ep,
                            best_valid=va), tmp)
            tmp.replace(a.out/"trained_model.pt")
    model.load_state_dict(best_state, strict=True)
    model.requires_grad_(False)
    model.eval()
    del optimizer
    return model


@torch.no_grad()
def evaluate(a, model, x, y, S, xt, St, idx, meta, device):
    methods = METHODS if a.mode != "preflight" else ("static_graph","rfi_graph")
    budgets = [4,8] if a.mode == "smoke" else ([8] if a.mode == "preflight" else [4,8,16,32])
    solvers = SOLVERS if a.mode != "preflight" else ("anderson05",)
    targets = [0.01,0.001] if a.mode != "preflight" else [0.001]
    repeats = 3 if a.mode == "full" else 1
    split = "test" if a.mode == "full" else "valid"
    ix = idx[split]
    # Full graph reference is for diagnostics, never fitted on.
    f = GraphMap(model,x,S,RHO)
    ref, rr, _ = solve(f,f.zero,"picard",REFERENCE_CAP,REFERENCE_TOL)
    if rr > REFERENCE_TOL:
        raise RuntimeError("Full reference failed")
    ref_pred = model.output(ref).argmax(1)
    meta.update(full_reference_rr=rr, full_reference_nfe=f.calls,
                full_reference_accuracy=float((ref_pred[ix]==y[ix]).float().mean()),
                evaluation_split=split, methods=list(methods), budgets=budgets,
                targets=targets, solvers=list(solvers), repeats=repeats)
    del f
    rng = random.Random(a.seed)
    order = list(methods)
    rng.shuffle(order)
    coefs = {}
    for method in order:
        coef, stat = fit(model,xt,St,RHO,method,device)
        coefs[method] = coef
        setup = meta["induced_setup_seconds"] if coef else 0.0
        row = dict(method=method, model_seed=a.seed, **stat, induced_setup_seconds=setup,
                   total_calibration_seconds=stat["fit_seconds"]+setup)
        write_rows(a.out/"calibration.csv",[row])
        print(row,flush=True)
    torch.save({m:{k:v.cpu() for k,v in c.items()} for m,c in coefs.items()}, a.out/"coefficients.pt")
    for solver in solvers:
        for method in order:
            f=GraphMap(model,x,S,RHO)
            z=initialize(f,method,coefs[method])
            solve(f,z,solver,10,None)
            del f,z
    cells=[(s,b,None) for s in solvers for b in budgets]+[(s,80,t) for s in solvers for t in targets]
    for repeat in range(repeats):
        order_cells=cells.copy()
        rng.shuffle(order_cells)
        for solver,budget,target in order_cells:
            order=list(methods)
            rng.shuffle(order)
            for method in order:
                device_sync(device)
                if device.type=="cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                t0=time.perf_counter()
                f=GraphMap(model,x,S,RHO)
                z=initialize(f,method,coefs[method])
                initial=f.calls
                if initial != (0 if method=="zero" else 2):
                    raise RuntimeError("Wrong initializer call count")
                h,rr,ar=solve(f,z,solver,budget,target)
                pred=model.output(h).argmax(1)
                device_sync(device)
                seconds=time.perf_counter()-t0
                extra=f.extra_spmm
                if extra != int(method in ("static_graph","rfi_graph")):
                    raise RuntimeError("Wrong context call count")
                row=dict(model_seed=a.seed,repeat=repeat,split=split,solver=solver,method=method,
                         budget=budget,target="" if target is None else target,init_nfe=initial,
                         solver_nfe=f.calls-initial-1,final_check_nfe=1,total_nfe=f.calls,
                         extra_spmm=extra,total_spmm=f.calls+extra,relative_residual=rr,
                         absolute_residual=ar,state_error_to_reference=float((h-ref).norm()/ref.norm().clamp_min(1e-12)),
                         accuracy=float((pred[ix]==y[ix]).float().mean()),
                         reference_agreement=float((pred[ix]==ref_pred[ix]).float().mean()),
                         target_success="" if target is None else int(rr<=target),seconds=seconds,
                         peak_cuda_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else 0.0)
                write_rows(a.out/"eval.csv",[row])
                print(f"{solver} {method} cap={budget} target={target} nfe={f.calls} rr={rr:.6g} sec={seconds:.3f}",flush=True)
                del f,z,h,pred
    meta["expected_eval_rows"]=len(cells)*len(methods)*repeats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("smoke","preflight","full"),default="smoke")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--data-root",default="data/ogb-products")
    p.add_argument("--trust-ogb-cache",action="store_true")
    p.add_argument("--seed",type=int,choices=SEEDS,default=0)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.mode!="smoke" and a.device!="cuda":
        p.error("Full graph runs require a CUDA device")
    if a.device=="cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable; install a GPU-enabled PyTorch build")
    if a.mode!="smoke" and not a.trust_ogb_cache:
        p.error("Use --trust-ogb-cache only for the official dataset in a trusted cache")
    device=torch.device(a.device)
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    a.out.mkdir(parents=True,exist_ok=False)
    meta=dict(mode=a.mode,seed=a.seed,width=WIDTH,rho=RHO,epochs={"smoke":2,"preflight":1,"full":TRAIN_EPOCHS}[a.mode],
              device=a.device,torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
              gpu=torch.cuda.get_device_name(device) if a.device=="cuda" else None,
              training_lr=0.01,training_weight_decay=1e-4,forward_tol=2e-5,backward_tol=1e-5,
              reference_tol=REFERENCE_TOL,reference_cap=REFERENCE_CAP,ridge=RIDGE,
              calibration="unlabeled training-induced graph; independently normalized",
              completed=False)
    def save():
        (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    save()
    started=time.perf_counter()
    phase="data"
    try:
        x,y,S,xt,St,idx,classes,data=prepare(a,device)
        meta.update(data)
        save()
        phase="training"
        model=train_model(a,x,y,S,idx,classes,device)
        meta["checkpoint_sha256"]=sha(a.out/"trained_model.pt")
        save()
        phase="evaluation"
        evaluate(a,model,x,y,S,xt,St,idx,meta,device)
        meta.update(completed=True,all_methods_succeeded=True,elapsed_seconds=time.perf_counter()-started)
        save()
    except Exception as exc:
        meta.update(failed_phase=phase,error=repr(exc),elapsed_seconds=time.perf_counter()-started)
        save()
        raise


if __name__=="__main__":
    main()
