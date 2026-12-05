"""Train a dense implicit MNIST classifier and evaluate initialization policies."""

import argparse
import csv
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

METHODS = ('zero', 'picard', 'search', 'gradient', 'geometry_single', 'geometry_multi')


class Residual:
    def __init__(self, w, b, tol):
        self.w, self.b, self.tol = w, b, tol
        self.count = 0
        self.best = torch.full((len(b),), torch.inf, device=b.device, dtype=b.dtype)
        self.state = torch.zeros_like(b)
        self.hit = torch.zeros(len(b), device=b.device, dtype=torch.long)

    def __call__(self, x):
        r = x - torch.tanh(x @ self.w.T + self.b[:, None])
        norms = r.norm(dim=-1) / math.sqrt(x.shape[-1])
        value, ix = norms.min(dim=1)
        rows = torch.arange(len(x), device=x.device)
        self.state = torch.where((value < self.best)[:, None], x[rows, ix], self.state)
        self.best = torch.minimum(self.best, value)
        crossed = norms <= self.tol
        first = crossed.to(torch.long).argmax(dim=1) + self.count + 1
        self.hit = torch.where((self.hit == 0) & crossed.any(dim=1), first, self.hit)
        self.count += x.shape[1]
        return r


def anderson(xs, rs):
    x, r = torch.stack(xs, 1), torch.stack(rs, 1)
    gram = r @ r.mT
    ridge = 1e-4 * gram.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-20)
    eye = torch.eye(gram.shape[-1], dtype=x.dtype, device=x.device)
    w, info = torch.linalg.solve_ex(gram + ridge[:, None, None] * eye, torch.ones_like(gram[..., :1]))
    denom = w.sum(1, keepdim=True)
    proposal = (w / denom.clamp_min(1e-20) * (x - 0.7*r)).sum(1)
    good = (info == 0) & (denom.flatten() > 0) & torch.isfinite(proposal).all(-1)
    good = good & (proposal.norm(dim=-1) <= 10 * math.sqrt(x.shape[-1]))
    return torch.where(good[:, None], proposal, xs[-1] - 0.7*rs[-1])


@torch.no_grad()
def solve(w, b, budget, tol, method='zero', directions=None, early_stop=False):
    if method not in METHODS or budget < 1 or tol <= 0:
        raise ValueError('Invalid solver configuration')
    f = Residual(w, b, tol)
    z = torch.zeros_like(b)
    r = f(z[:, None])[:, 0]
    if method != 'zero':
        k = directions.shape[-1]
        if budget < 1 + 2*(2*k+1) or not 1 <= k <= b.shape[-1]:
            raise ValueError('Insufficient budget or invalid probe count')
        for stage, scale in enumerate((0.05, 0.05) if method == 'geometry_single' else (0.20, 0.05)):
            if method == 'picard':
                for _ in range(2*k+1):
                    z = z - 0.7*r
                    r = f(z[:, None])[:, 0]
                continue
            u = directions[stage].clone()
            u[..., 0] = torch.where(r.norm(dim=-1, keepdim=True) > 0, -r, u[..., 0])
            q = torch.linalg.qr(u, mode='reduced').Q
            h = scale * math.sqrt(z.shape[-1])
            candidates = z[:, None] + h * torch.cat((q.mT, -q.mT), 1)
            plus, minus = f(candidates).split(k, dim=1)
            if method == 'search':
                step = 0.5*h*q[..., -1]
            elif method == 'gradient':
                g = (plus.square().sum(-1) - minus.square().sum(-1))/(4*h)
                step = -(q @ g.unsqueeze(-1)).squeeze(-1)
                step = h * step / step.norm(dim=-1, keepdim=True).clamp_min(1e-20)
            else:
                d = (plus-minus).mT/(2*h)
                eye = torch.eye(k, device=z.device, dtype=z.dtype)
                v, info = torch.linalg.solve_ex(d.mT @ d + 0.01*eye, -d.mT @ r.unsqueeze(-1))
                v = torch.where((info == 0)[:, None, None] & torch.isfinite(v).all(dim=(-2,-1))[:, None, None], v, torch.zeros_like(v))
                step = (q @ v).squeeze(-1)
            step *= (1.0 / step.norm(dim=-1, keepdim=True).clamp_min(1e-20)).clamp(max=1)
            trial = z + step
            rt = f(trial[:, None])[:, 0]
            values = torch.cat((plus, minus, rt[:, None], r[:, None]), 1)
            points = torch.cat((candidates, trial[:, None], z[:, None]), 1)
            ix = values.norm(dim=-1).argmin(1)
            rows = torch.arange(len(z), device=z.device)
            z, r = points[rows, ix], values[rows, ix]
    init_count = f.count
    xs, rs = [z], [r]
    while f.count < budget:
        if early_stop and bool((f.hit > 0).all()):
            break
        z = anderson(xs, rs)
        r = f(z[:, None])[:, 0]
        xs, rs = (xs+[z])[-5:], (rs+[r])[-5:]
    return f, init_count


class Equilibrium(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, w, b):
        ctx.save_for_backward(z, w, b)
        return z.clone()

    @staticmethod
    def backward(ctx, grad):
        z, w, b = ctx.saved_tensors
        derivative = 1 - torch.tanh(z @ w.T + b).square()
        eye = torch.eye(w.shape[0], dtype=w.dtype, device=w.device)
        v = torch.linalg.solve(eye - w.T * derivative[:, None, :], grad.unsqueeze(-1)).squeeze(-1)
        gb = derivative * v
        return None, gb.T @ z, gb


class Model(nn.Module):
    def __init__(self, dim, gain):
        super().__init__()
        self.gain = gain
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.Tanh(), nn.Linear(128, dim))
        self.weight = nn.Parameter(torch.empty(dim, dim))
        nn.init.orthogonal_(self.weight, gain=gain*0.9)
        self.head = nn.Linear(dim, 10)

    def weight_matrix(self):
        # The exact spectral norm is evaluated once per batch, not per residual call.
        norm = torch.linalg.matrix_norm(self.weight, ord=2)
        return self.weight * (self.gain / norm.clamp_min(self.gain))

    def forward(self, x, budget, tol):
        b, w = self.encoder(x), self.weight_matrix()
        root, _ = solve(w, b, budget, tol, early_stop=True)
        z = Equilibrium.apply(root.state, w, b)
        return self.head(z), root.best, root.hit


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def train_epoch(model, loader, opt, device, budget, tol):
    model.train()
    count = correct = solved = 0
    loss_sum = max_res = 0.
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        logits, residual, hit = model(x, budget, tol)
        if not bool((hit > 0).all()):
            raise RuntimeError(f'Training equilibrium not converged; max RMS residual={residual.max().item():.6g}. Increase --train-budget.')
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()
        count += len(y)
        correct += int((logits.argmax(-1) == y).sum())
        solved += int((hit > 0).sum())
        loss_sum += float(loss.detach())*len(y)
        max_res = max(max_res, float(residual.max()))
    return dict(loss=loss_sum/count, accuracy=correct/count, success=solved/count, max_rms=max_res)


@torch.no_grad()
def benchmark(model, loader, device, budgets, tol, probes, seed, path):
    model.eval()
    w = model.weight_matrix()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = None
        for i, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            b = model.encoder(x)
            rng = torch.Generator().manual_seed(seed*100003+i)
            directions = torch.randn(2, len(b), b.shape[-1], probes, generator=rng).to(device)
            order = METHODS[i % len(METHODS):]+METHODS[:i % len(METHODS)]
            for budget in budgets:
                for method in order:
                    sync(device)
                    start = time.perf_counter()
                    result, init_count = solve(w, b, budget, tol, method, directions)
                    prediction = model.head(result.state).argmax(-1)
                    sync(device)
                    elapsed = time.perf_counter()-start
                    assert result.count == budget
                    for j, (res, hit, pred, target) in enumerate(zip(result.best.tolist(), result.hit.tolist(), prediction.tolist(), y.tolist())):
                        row = dict(seed=seed, batch=i, sample=j, method=method, budget=budget, init_evals=init_count, total_evals=result.count, rms=res, first_hit=hit, success=int(hit>0), prediction=pred, target=target, correct=int(pred==target), batch_seconds=elapsed, tol=tol)
                        if writer is None:
                            writer = csv.DictWriter(handle, fieldnames=row.keys())
                            writer.writeheader()
                        writer.writerow(row)
            handle.flush()
            if i % 10 == 0:
                print(f'evaluation batch {i}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('outputs/mnist_deq'))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--dim', type=int, default=64)
    p.add_argument('--gain', type=float, default=0.95)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--train-budget', type=int, default=100)
    p.add_argument('--train-tol', type=float, default=1e-5)
    p.add_argument('--tol', type=float, default=1e-4)
    p.add_argument('--budgets', type=int, nargs='+', default=[16,32,64])
    p.add_argument('--probes', type=int, default=2)
    p.add_argument('--eval-limit', type=int, default=1000)
    p.add_argument('--eval-only', action='store_true')
    args = p.parse_args()
    if not 0 < args.gain < 1 or not 1 <= args.probes <= args.dim or min(args.budgets) < 1+2*(2*args.probes+1) or min(args.epochs,args.batch,args.train_budget,args.eval_limit) < 1 or min(args.tol,args.train_tol) <= 0:
        p.error('Invalid contractive model or evaluation configuration')
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    device = torch.device(args.device)
    from torchvision.datasets import MNIST
    from torchvision.transforms import ToTensor
    from torch.utils.data import DataLoader, Subset
    args.out.mkdir(parents=True, exist_ok=True)
    model = Model(args.dim,args.gain).to(device)
    checkpoint = args.out / f'model_seed{args.seed}.pt'
    if args.eval_only:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        if (saved['dim'], saved['gain']) != (args.dim,args.gain):
            raise ValueError('Checkpoint architecture mismatch')
        model.load_state_dict(saved['model'])
    else:
        train = MNIST(args.data, train=True, download=True, transform=ToTensor())
        loader = DataLoader(train, batch_size=args.batch, shuffle=True, generator=torch.Generator().manual_seed(args.seed))
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        with (args.out / f'train_seed{args.seed}.csv').open('w', newline='') as handle:
            writer = None
            for epoch in range(args.epochs):
                stats = train_epoch(model,loader,opt,device,args.train_budget,args.train_tol)
                row = dict(seed=args.seed, epoch=epoch+1, **stats)
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                handle.flush()
                print(f'epoch={epoch+1} {stats}',flush=True)
                torch.save(dict(model=model.state_dict(),dim=args.dim,gain=args.gain,seed=args.seed,epoch=epoch+1), checkpoint)
    test = MNIST(args.data, train=False, download=True, transform=ToTensor())
    ix = torch.randperm(len(test),generator=torch.Generator().manual_seed(9871))[:args.eval_limit].tolist()
    loader = DataLoader(Subset(test,ix),batch_size=args.batch,shuffle=False)
    benchmark(model,loader,device,args.budgets,args.tol,args.probes,args.seed,args.out/f'eval_seed{args.seed}.csv')


if __name__ == '__main__':
    main()
