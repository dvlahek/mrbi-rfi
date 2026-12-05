"""Train a DEQ with a prescribed recurrent-gain schedule on a development split."""

import argparse
import csv
import json
from pathlib import Path

import torch

from experiments.mnist_deq import Model, benchmark, solve, train_epoch


def split_indices(n, validation_size):
    if not 0 < validation_size < n:
        raise ValueError('Invalid validation size')
    ix = torch.randperm(n, generator=torch.Generator().manual_seed(41591)).tolist()
    return ix[validation_size:], ix[:validation_size]


@torch.no_grad()
def diagnostics(model, loader, device, budget, tol):
    model.eval()
    w = model.weight_matrix()
    data = []
    for i, (x, y) in enumerate(loader):
        b = model.encoder(x.to(device))
        result, _ = solve(w, b, budget, tol, early_stop=True)
        z = result.state
        j = (1 - torch.tanh(z @ w.T + b).square())[:, :, None] * w
        j = j.double()
        eye = torch.eye(w.shape[0], dtype=j.dtype, device=device)
        # Compute diagnostics on CPU for portability and consistent precision.
        j = j.cpu()
        eye = eye.cpu()
        norm = torch.linalg.svdvals(j)[:, 0]
        sigma = torch.linalg.svdvals(eye - j)[:, -1]
        radius = torch.linalg.eigvals(j).abs().amax(dim=-1)
        for n, (r, hit, a, s, rho) in enumerate(zip(result.best.tolist(), result.hit.tolist(), norm.tolist(), sigma.tolist(), radius.tolist())):
            data.append(dict(batch=i, sample=n, rms=r, converged=int(hit > 0), local_norm=a,
                             sigma_min_residual=s, local_radius=rho))
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('outputs/mnist_gain_study'))
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--dim', type=int, default=64)
    p.add_argument('--schedule', nargs='+', type=float, default=[0.95, 1.10, 1.25, 1.25, 1.25])
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--train-budget', type=int, default=200)
    p.add_argument('--train-tol', type=float, default=1e-5)
    p.add_argument('--tol', type=float, default=1e-4)
    p.add_argument('--budgets', nargs='+', type=int, default=[12, 16, 24, 32, 64])
    p.add_argument('--probes', type=int, default=2)
    p.add_argument('--eval-limit', type=int, default=1000)
    p.add_argument('--diagnostic-limit', type=int, default=256)
    a = p.parse_args()
    if not 0 < a.schedule[0] < 1 or any(not 0 < g <= 2 for g in a.schedule) or min(a.budgets) < 1+2*(2*a.probes+1) or not 1 <= a.probes <= a.dim or min(a.batch,a.train_budget,a.eval_limit,a.diagnostic_limit) < 1 or min(a.tol,a.train_tol) <= 0:
        p.error('Invalid schedule or budget')
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    device = torch.device(a.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable')
    from torchvision.datasets import MNIST
    from torchvision.transforms import ToTensor
    from torch.utils.data import DataLoader, Subset
    data = MNIST(a.data, train=True, download=True, transform=ToTensor())
    train, val = split_indices(len(data), 5000)
    train_loader = DataLoader(Subset(data,train),batch_size=a.batch,shuffle=True,generator=torch.Generator().manual_seed(a.seed))
    val_loader = DataLoader(Subset(data,val[:a.eval_limit]),batch_size=a.batch,shuffle=False)
    diag_loader = DataLoader(Subset(data,val[:a.diagnostic_limit]),batch_size=a.batch,shuffle=False)
    a.out.mkdir(parents=True, exist_ok=True)
    config = vars(a).copy()
    config.update(data=str(a.data),out=str(a.out),torch_version=str(torch.__version__),split_seed=41591,train_size=len(train),validation_size=len(val))
    (a.out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    model = Model(a.dim,a.schedule[0]).to(device)
    opt = torch.optim.Adam(model.parameters(),lr=1e-3)
    with (a.out/'train.csv').open('w',newline='') as handle:
        writer = None
        for epoch,gain in enumerate(a.schedule,1):
            model.gain = gain
            try:
                stats = train_epoch(model,train_loader,opt,device,a.train_budget,a.train_tol)
            except RuntimeError as exc:
                (a.out/'failure.json').write_text(json.dumps(dict(epoch=epoch,gain=gain,error=str(exc)),indent=2)+'\n')
                raise
            row = dict(seed=a.seed,epoch=epoch,gain=gain,**stats)
            if writer is None:
                writer = csv.DictWriter(handle,fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
            print(row,flush=True)
            torch.save(dict(model=model.state_dict(),dim=a.dim,gain=gain,seed=a.seed,epoch=epoch),a.out/f'model_epoch{epoch}.pt')
    with (a.out/'diagnostics.csv').open('w',newline='') as handle:
        rows = diagnostics(model,diag_loader,device,a.train_budget,a.train_tol)
        writer = csv.DictWriter(handle,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    benchmark(model,val_loader,device,a.budgets,a.tol,a.probes,a.seed,a.out/'eval_validation.csv')


if __name__ == '__main__':
    main()
