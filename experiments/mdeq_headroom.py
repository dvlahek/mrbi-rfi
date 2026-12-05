"""Frozen MDEQ development benchmark: oracle headroom and structured initializers."""
import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REVISION = "4f6bd5fa66dd991cad74fcc847c88061764cf8db"
METHODS = ("zero", "picard3", "picard6", "secant", "branch_search",
           "branch_geometry", "spectral_geometry", "oracle50", "oracle90")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_reference(root, checkpoint, device):
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise RuntimeError(f"Expected pinned upstream revision {REVISION}, got {revision}")
    if subprocess.check_output(["git", "-C", str(root), "diff", "HEAD", "--", "torchdeq", "deq-zoo/mdeq"], text=True).strip():
        raise RuntimeError("Upstream tracked source differs from the pinned revision")
    folder = root / "deq-zoo" / "mdeq" / "mdeq_cifar"
    sys.path[:0] = [str(root), str(folder), str(folder / "mdeq")]
    from config import config
    from models.mdeq import get_cls_net
    from torchdeq.utils import add_deq_args
    from torchdeq.norm import reset_norm
    from torchdeq.solver.broyden import broyden_solver

    parser = argparse.ArgumentParser()
    add_deq_args(parser)
    args = parser.parse_args(["--norm_type", "weight_norm", "--f_solver", "broyden",
                              "--f_max_iter", "18", "--grad", "5", "--tau", "0.7"])
    cfg = config.clone()
    cfg.defrost()
    cfg.merge_from_file(str(folder / "configs" / "large.yaml"))
    cfg.freeze()
    model = get_cls_net(cfg, args).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)
    return model.eval(), reset_norm, broyden_solver


class Map:
    def __init__(self, model, image, reset_norm):
        x = model.downsample(image)
        injection = [model.stage0(x) if model.stage0 else x]
        for i in range(1, model.num_branches):
            b, _, h, w = injection[-1].shape
            injection.append(torch.zeros(b, model.num_channels[i], h//2, w//2, device=x.device, dtype=x.dtype))
        reset_norm(model.full_stage)
        self.model, self.injection = model, injection
        self.shapes = [v.shape for v in injection]
        self.sizes = [v[0].numel() for v in injection]
        self.zero = self.pack([torch.zeros_like(v) for v in injection])
        self.calls = 0

    @staticmethod
    def pack(parts):
        return torch.cat([v.flatten(1) for v in parts], dim=1)

    def unpack(self, z):
        return [v.reshape(shape) for v, shape in zip(z.split(self.sizes, dim=1), self.shapes)]

    def __call__(self, z):
        self.calls += 1
        return self.pack(self.model.full_stage(self.unpack(z), self.injection))


def choose(state, residual, trial, trial_residual):
    accept = trial_residual.norm(dim=1) < residual.norm(dim=1)
    return torch.where(accept[:, None], trial, state), torch.where(accept[:, None], trial_residual, residual)


def projected_step(q, d, residual):
    # q and d have shape [batch, latent dimension, number of directions].
    gram = d.mT @ d
    ridge = 1e-3 * gram.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    eye = torch.eye(gram.shape[-1], device=q.device, dtype=q.dtype)
    w, info = torch.linalg.solve_ex(gram + ridge[:, None, None] * eye, -d.mT @ residual.unsqueeze(-1))
    good = (info == 0) & torch.isfinite(w).all(dim=(-2, -1))
    w = torch.where(good[:, None, None], w, torch.zeros_like(w))
    # Bound coefficients to keep the correction near the probed neighborhood.
    w = w.clamp(-2, 2)
    return (q @ w).squeeze(-1)


def initial_state(f, method, oracle):
    z = f.zero
    if method == "zero":
        return z
    if method.startswith("oracle"):
        return (0.5 if method == "oracle50" else 0.9) * oracle
    if method.startswith("picard"):
        for _ in range(int(method[-1])):
            z = f(z)
        return z
    r = z - f(z)
    if method == "secant":
        q = -r
        h = 0.25
        probe = h * q
        rp = probe - f(probe)
        step = projected_step(q.unsqueeze(-1), ((rp-r)/h).unsqueeze(-1), r)
        trial = step
        rt = trial - f(trial)
        best, rb = choose(z, r, probe, rp)
        return choose(best, rb, trial, rt)[0]
    parts = f.unpack(-r)
    directions = []
    for i, part in enumerate(parts):
        if method == "spectral_geometry":
            # A coarse spatial representation of the branch residual.
            low = F.avg_pool2d(part, kernel_size=2, stride=2)
            low = F.interpolate(low, size=part.shape[-2:], mode="bilinear", align_corners=False)
            pn = part.flatten(1).norm(dim=1)
            ln = low.flatten(1).norm(dim=1)
            low = low * (pn / ln.clamp_min(1e-12))[:, None, None, None]
            part = torch.where((ln > 1e-12)[:, None, None, None], low, part)
        directions.append(f.pack([part if j == i else torch.zeros_like(v) for j, v in enumerate(parts)]))
    h = 0.25
    best, rb = z, r
    differences = []
    for q in directions:
        probe = h*q
        rp = probe - f(probe)
        differences.append((rp-r)/h)
        best, rb = choose(best, rb, probe, rp)
    q = torch.stack(directions, dim=-1)
    d = torch.stack(differences, dim=-1)
    # Search and geometry use the same local probes and one additional trial.
    trial = -0.5*r if method == "branch_search" else projected_step(q, d, r)
    rt = trial - f(trial)
    return choose(best, rb, trial, rt)[0]


def metrics(f, state):
    value = f(state)
    absolute = (state-value).norm(dim=1)
    relative = absolute / value.norm(dim=1).clamp_min(1e-9)
    return absolute, relative


def reference_state(model, images, reset_norm, solver, iterations):
    f = Map(model, images, reset_norm)
    state, _, _ = solver(f, f.zero, max_iter=iterations, tol=1e-3, stop_mode="abs", ls=False)
    absolute, relative = metrics(f, state)
    return state, absolute, relative, f.calls


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, default=Path("../torchdeq-reference"))
    p.add_argument("--checkpoint", type=Path, default=Path.home()/"Downloads"/"mdeq_cifar.pth")
    p.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--out", type=Path, default=Path("outputs/mdeq_headroom"))
    p.add_argument("--limit", type=int, default=128)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--budgets", type=int, nargs="+", default=[10,14,20])
    p.add_argument("--reference-iterations", type=int, default=60)
    p.add_argument("--split", choices=("train","test"), default="train")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    a = p.parse_args()
    if min(a.budgets) < 9 or min(a.limit,a.batch,a.reference_iterations) < 1:
        p.error("Budgets must be at least nine and sizes positive")
    a.upstream = a.upstream.resolve()
    a.checkpoint = a.checkpoint.resolve()
    if not a.checkpoint.is_file():
        p.error(f"Checkpoint missing: {a.checkpoint}")
    device = torch.device(a.device)
    torch.manual_seed(3241)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    model, reset_norm, solver = load_reference(a.upstream, a.checkpoint, device)
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import Compose, Normalize, ToTensor
    from torch.utils.data import DataLoader, Subset
    root = a.data or a.upstream/"deq-zoo"/"mdeq"/"mdeq_cifar"/"data"/"cifar10"
    dataset = CIFAR10(root=str(root),train=a.split=="train",download=True,
                      transform=Compose([ToTensor(),Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010))]))
    indices = torch.randperm(len(dataset),generator=torch.Generator().manual_seed(41591))[:a.limit].tolist()
    loader = DataLoader(Subset(dataset,indices),batch_size=a.batch,shuffle=False,num_workers=0)
    a.out.mkdir(parents=True,exist_ok=True)
    metadata = dict(vars(a),upstream=str(a.upstream),checkpoint=str(a.checkpoint),data=str(root),out=str(a.out),
                    upstream_revision=REVISION,checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                    torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                    sample_seed=41591,latent_dimension=None,baseline_logits_max_abs=None)
    with (a.out/"eval.csv").open("w",newline="") as handle:
        writer = None
        for bi,(images,labels) in enumerate(loader):
            images,labels = images.to(device),labels.to(device)
            if bi == 0:
                official = model(images)
                f = Map(model,images,reset_norm)
                z,_,_ = solver(f,f.zero,max_iter=18,tol=1e-3,stop_mode="abs",ls=False)
                reproduced = model.decode(f.unpack(z))
                torch.testing.assert_close(reproduced,official,atol=2e-4,rtol=2e-4)
                metadata["baseline_logits_max_abs"] = (reproduced-official).abs().max().item()
                metadata["latent_dimension"] = f.zero.shape[1]
                metadata["branch_shapes"] = [list(s[1:]) for s in f.shapes]
                metadata["official_map_calls"] = f.calls
                (a.out/"config.json").write_text(json.dumps(metadata,indent=2)+"\n")
                # Warm up each selected policy outside timed measurements.
                for method in a.methods:
                    g = Map(model,images,reset_norm)
                    initial_state(g,method,z)
                sync(device)
            oracle,oa,orr,oc = reference_state(model,images,reset_norm,solver,a.reference_iterations)
            oracle_good = (orr <= 1e-3) & torch.isfinite(oa)
            for budget in a.budgets:
                order = a.methods[bi%len(a.methods):]+a.methods[:bi%len(a.methods)]
                for method in order:
                    sync(device)
                    start = time.perf_counter()
                    f = Map(model,images,reset_norm)
                    z0 = initial_state(f,method,oracle)
                    init_calls = f.calls
                    # Broyden without line search uses one initial call plus one per iteration.
                    # Reserve one further call to measure the actual returned-state residual.
                    iterations = budget-init_calls-2
                    if iterations < 1:
                        raise ValueError(f"Insufficient budget for {method}")
                    state,_,_ = solver(f,z0,max_iter=iterations,tol=1e-3,stop_mode="abs",ls=False)
                    abs_r,rel_r = metrics(f,state)
                    logits = model.decode(f.unpack(state))
                    sync(device)
                    elapsed = time.perf_counter()-start
                    if f.calls > budget:
                        raise RuntimeError(f"Actual map calls {f.calls} exceed budget {budget}")
                    distance = (state-oracle).norm(dim=1)/oracle.norm(dim=1).clamp_min(1e-9)
                    pred = logits.argmax(dim=1)
                    for j,(ar,rr,dist,pp,yy,ar0,rr0,ok) in enumerate(zip(abs_r.tolist(),rel_r.tolist(),distance.tolist(),pred.tolist(),labels.tolist(),oa.tolist(),orr.tolist(),oracle_good.tolist())):
                        row = dict(batch=bi,sample=indices[bi*a.batch+j],method=method,budget=budget,
                                   total_map_calls=f.calls,init_map_calls=init_calls,solver_map_calls=f.calls-init_calls-1,
                                   final_check_calls=1,abs_residual=ar,rel_residual=rr,
                                   success_abs=int(ar<=1e-3),success_rel=int(rr<=1e-3),
                                   prediction=pp,target=yy,correct=int(pp==yy),batch_seconds=elapsed,
                                   oracle_reference_abs=ar0,oracle_reference_rel=rr0,oracle_reference_valid=int(ok),
                                   oracle_reference_calls=oc,relative_distance_to_reference=dist,
                                   deployable=int(not method.startswith("oracle")))
                        if writer is None:
                            writer=csv.DictWriter(handle,fieldnames=row.keys())
                            writer.writeheader()
                        writer.writerow(row)
            handle.flush()
            print(f"batch={bi+1}/{len(loader)} valid_reference={int(oracle_good.sum())}/{len(labels)}",flush=True)
    print(a.out)


if __name__ == "__main__":
    main()
