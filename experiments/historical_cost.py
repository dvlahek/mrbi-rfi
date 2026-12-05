"""Measure complete historical MRBI costs on a frozen dense DEQ."""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from experiments.mnist_deq import Model
from experiments.mnist_gain_study import split_indices
from original.code02 import mrbi as v1
from mrbi import v1_1

METHODS = ('zero', 'v1_base', 'v1_1_base', 'v1_1_residual', 'v1_hybrid', 'v1_1_hybrid')


def config(module, detector=True):
    return module.MRBIConfig(
        sigmas=(0.20, 0.05), alpha=1.5, beta=0., gamma=0.5 if detector else 0.,
        lambda_zero=0.05, lambda_relative=1., epsilon=1e-12, search_radius=1.2,
        mc_samples=1, maxiter_per_scale=8, refinement_iters=4,
        use_continuation=True, use_refinement=True, use_detector=detector,
        use_newton_term=False, n_starts=2, random_start_scale=0.12,
        newton_damping=1e-6, optimizer_ftol=1e-8,
        use_fixed_probes_per_scale=True, use_antithetic_sampling=True)


def run(method, w, b, seed, solver='hybr'):
    module = v1_1 if method.startswith('v1_1') else v1
    # Brojimo i evaluacije prije završnog rješavanja sustava.
    n_f = n_j = 0
    eye = np.eye(len(b))

    def residual(z, x):
        nonlocal n_f
        n_f += 1
        return z - np.tanh(w @ z + x)

    def jacobian(z, x):
        nonlocal n_j
        n_j += 1
        return eye - (1 - np.tanh(w @ z + x)**2)[:, None] * w

    cfg = module.RootSolveConfig(method=solver, tol=1e-10, success_residual_tol=1e-8)
    t0 = time.perf_counter()
    objective_calls = init_calls = 0
    trigger = 'not_applicable'
    used = False
    if method.endswith('hybrid'):
        h = module.hybrid_mrbi_solve(residual, jacobian, b, dim=len(b),
            mrbi_cfg=config(module), root_cfg=cfg,
            hybrid_cfg=module.HybridConfig(tau_r=1e-6, tau_sigma=0.08,
                residual_trigger_scale=0.05), rng=np.random.default_rng(seed))
        result = h.final_result
        trigger, used = h.trigger_reason, h.used_mrbi
        if h.mrbi_candidate is not None:
            objective_calls = h.mrbi_candidate.n_objective_calls
        init_calls = -1  # Interleaved hybrid costs are included in total.
    else:
        z = np.zeros(len(b))
        if method != 'zero':
            opt = module.MRBIOptimizer(residual, jacobian, b, len(b),
                config(module, method != 'v1_1_residual'), np.random.default_rng(seed))
            candidate = opt.optimize()
            z, objective_calls = candidate.z_init, candidate.n_objective_calls
            used = True
        init_calls = n_f
        result = module.solve_root(residual, jacobian, b, z, cfg)
    elapsed = time.perf_counter() - t0
    return result.z_star, dict(success=int(result.success), residual=result.residual,
        init_residual_calls=init_calls, total_residual_calls=n_f, jacobian_calls=n_j,
        objective_calls=objective_calls, reported_final_nfev=result.nfev,
        seconds=elapsed, trigger=trigger, used_mrbi=int(used))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path('outputs/mnist_gain_study/model_epoch5.pt'))
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--limit', type=int, default=64)
    p.add_argument('--solver', choices=('hybr','broyden1'), default='hybr')
    p.add_argument('--out', type=Path, default=Path('outputs/historical_cost.csv'))
    a = p.parse_args()
    if not 1 <= a.limit <= 5000:
        p.error('Limit must be between 1 and 5000')
    torch.set_num_threads(1)
    from torchvision.datasets import MNIST
    from torchvision.transforms import ToTensor
    from torch.utils.data import DataLoader, Subset
    saved = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    model = Model(saved['dim'], saved['gain'])
    model.load_state_dict(saved['model'])
    model.eval()
    data = MNIST(a.data, train=True, download=True, transform=ToTensor())
    _, val = split_indices(len(data), 5000)
    loader = DataLoader(Subset(data, val[:a.limit]), batch_size=64)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad(), a.out.open('w', newline='') as handle:
        w = model.weight_matrix().double().numpy()
        writer = None
        index = 0
        for images, labels in loader:
            offsets = model.encoder(images).double().numpy()
            for b, label in zip(offsets, labels.tolist()):
                order = METHODS[index % len(METHODS):] + METHODS[:index % len(METHODS)]
                for method in order:
                    z, stats = run(method, w, b, 8000+index, a.solver)
                    pred = int(model.head(torch.from_numpy(z).float()).argmax())
                    row = dict(sample=index, dataset_index=val[index], target=label, prediction=pred,
                               correct=int(pred==label), method=method, solver=a.solver, **stats)
                    if writer is None:
                        writer = csv.DictWriter(handle, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                index += 1
                handle.flush()
                if index % 8 == 0:
                    print(f'{index}/{a.limit}', flush=True)
    print(a.out)


if __name__ == '__main__':
    main()
