"""Frozen MDEQ, equal-total-NFE comparison with calibrated multistart."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path
import torch

BUDGETS = (8, 10, 14, 20, 40)
METHODS = ('zero', 'feedback_cross', 'static_cross', 'multistart2', 'multistart4')
SCALES = (0.125, 0.25, 0.5, 1., 2.)
DRAW_SEEDS = (3241, 3242, 3243)
TEST_SEED = 97153
TRAIN_SEED = 41591
CAL_POS = (14000, 14128)


def allocate(budget, starts):
    if starts < 1 or budget < 2*starts:
        raise ValueError('Each start requires at least one solver call and one final check')
    q, r = divmod(budget, starts)
    return [q + int(i < r) for i in range(starts)]


def perturbation(f, ids, rms, amplitude, seed, restart):
    """Independent sample-ID keyed CPU RNG; each branch has calibrated RMS."""
    if len(rms) != len(f.sizes) or len(ids) != len(f.zero):
        raise ValueError('Shape mismatch')
    rows = []
    for idx in ids:
        gen = torch.Generator(device='cpu').manual_seed(seed*10000019 + int(idx)*101 + restart)
        blocks = [torch.randn(n, generator=gen, dtype=torch.float32)*float(s)*amplitude
                  for n,s in zip(f.sizes,rms)]
        rows.append(torch.cat(blocks))
    return torch.stack(rows).to(f.zero)


def run_multistart(f, ids, budget, starts, rms, amplitude, seed, solver, metric):
    """One shared map, fresh Anderson history per start; selection uses residual only."""
    begin = f.calls
    best = None
    for k,b in enumerate(allocate(budget, starts)):
        z = f.zero if k == 0 else perturbation(f, ids, rms, amplitude, seed, k)
        before = f.calls
        state,_ = solver(f,z,b-1,'fixed05')
        ar,rr = metric(f,state)
        if f.calls-before != b:
            raise RuntimeError('Per-restart NFE mismatch')
        if not (torch.isfinite(ar).all() and torch.isfinite(rr).all() and torch.isfinite(state).all()):
            raise FloatingPointError('Nonfinite multistart outcome')
        if best is None:
            best = (state,ar,rr,torch.zeros_like(rr,dtype=torch.long))
        else:
            s,a,r,i = best
            take = rr < r  # tie goes to earlier start
            best = (torch.where(take[:,None],state,s),torch.where(take,ar,a),
                    torch.where(take,rr,r),torch.where(take,k,i))
    if f.calls-begin != budget:
        raise RuntimeError('Total multistart NFE mismatch')
    return best


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()


def synthetic_smoke():
    class Toy:
        def __init__(self):
            self.zero=torch.zeros(3,8);self.sizes=[3,5];self.calls=0
        def __call__(self,z):
            self.calls+=1;return 0.4*z+1
    def solver(f,z,n,policy):
        for _ in range(n):
            previous=z;z=f(z)
        return previous,None
    def metric(f,z):
        y=f(z);ar=(z-y).norm(dim=1);return ar,ar/y.norm(dim=1).clamp_min(1e-9)
    for b in BUDGETS:
        for k in (2,4):
            f=Toy();s,a,r,w=run_multistart(f,[9,8,7],b,k,[1.,1.],0.5,3241,solver,metric)
            assert f.calls==b and torch.isfinite(r).all()
    print('SYNTHETIC_SMOKE_PASS')


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('synthetic','preflight','full'),default='synthetic')
    p.add_argument('--upstream',type=Path,default=Path('../torchdeq-reference'))
    p.add_argument('--checkpoint',type=Path,default=Path.home()/'Downloads/mdeq_cifar.pth')
    p.add_argument('--predictors',type=Path,default=Path('outputs/mdeq_learned/predictors.pt'))
    p.add_argument('--feedback',type=Path,default=Path('outputs/mdeq_feedback/feedback.pt'))
    p.add_argument('--data',type=Path)
    p.add_argument('--out',type=Path,default=Path('outputs/mdeq_multistart'))
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--batch',type=int,default=8)
    a=p.parse_args()
    if a.mode=='synthetic': synthetic_smoke();return
    if a.batch<1 or (a.mode=='full' and a.batch!=8):p.error('Full protocol requires batch 8')
    from experiments.mdeq_headroom import Map,load_reference,sync,metrics,REVISION
    from experiments.mdeq_confirm import FROZEN_CHECKPOINT,FROZEN_PREDICTOR,FROZEN_FEEDBACK
    from experiments.mdeq_feedback import feedback_initialize,one_call
    from experiments.mdeq_transport import controlled_solver
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import Compose,Normalize,ToTensor
    from torch.utils.data import DataLoader,Subset
    paths=(a.checkpoint,a.predictors,a.feedback)
    hashes=tuple(sha(v) for v in paths)
    if hashes!=(FROZEN_CHECKPOINT,FROZEN_PREDICTOR,FROZEN_FEEDBACK):
        raise RuntimeError('Original frozen checkpoint/predictors/feedback required; no silent refitting')
    source=json.loads(a.predictors.with_name('config.json').read_text())
    previous=json.loads(a.feedback.with_name('config.json').read_text())
    if (source['checkpoint_sha256']!=hashes[0] or source['upstream_revision']!=REVISION or source['split']!='train'
        or previous['checkpoint_sha256']!=hashes[0] or previous['predictors_sha256']!=hashes[1]
        or previous['upstream_revision']!=REVISION or previous['fit_ids']!=source['fit_ids']):
        raise RuntimeError('Frozen calibration provenance mismatch')
    device=torch.device(a.device)
    torch.manual_seed(3241);torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest');torch.backends.cudnn.benchmark=False
    model,reset_norm,_=load_reference(a.upstream.resolve(),a.checkpoint.resolve(),device)
    coef=torch.load(a.predictors,map_location=device,weights_only=True)
    new=torch.load(a.feedback,map_location=device,weights_only=True)
    root=a.data or a.upstream/'deq-zoo/mdeq/mdeq_cifar/data/cifar10'
    transform=Compose([ToTensor(),Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010))])
    train=CIFAR10(root=str(root),train=True,download=True,transform=transform)
    perm=torch.randperm(len(train),generator=torch.Generator().manual_seed(TRAIN_SEED)).tolist()
    if source['fit_ids']!=perm[128:384]:raise RuntimeError('Unexpected original fit cohort')
    cal_ids=perm[CAL_POS[0]:CAL_POS[1]]
    if set(cal_ids)&(set(source['fit_ids'])|set(source['eval_ids'])|set(previous['eval_ids'])):raise RuntimeError('Calibration overlap')
    if a.mode=='preflight': cal_ids=cal_ids[:8]
    def loader(data,ids): return DataLoader(Subset(data,ids),batch_size=a.batch,shuffle=False,num_workers=0)
    a.out.mkdir(parents=True,exist_ok=False)
    meta={'completed':False,'mode':a.mode,'budgets':list(BUDGETS),'methods':list(METHODS),
          'draw_seeds':list(DRAW_SEEDS),'checkpoint_sha256':hashes[0],'predictors_sha256':hashes[1],
          'feedback_sha256':hashes[2],'upstream_revision':REVISION,'batch':a.batch,'device':str(device),
          'torch':str(torch.__version__),'cuda':torch.version.cuda,'calibration_ids':cal_ids,
          'scale_grid':list(SCALES),'primary_budget':10,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()}
    def save(): (a.out/'config.json').write_text(json.dumps(meta,indent=2)+'\n')
    save()
    # Scale is global per branch, based only on predicted states of train calibration images.
    start=time.perf_counter();sync(device);ss=None;count=0
    for images,_ in loader(train,cal_ids):
        f=Map(model,images.to(device),reset_norm);_,z=one_call(f,coef)
        assert f.calls==1
        v=[float(x.double().square().sum())/x[0].numel() for x in f.unpack(z)]
        ss=v if ss is None else [x+y for x,y in zip(ss,v)];count+=len(images)
    rms=[max((x/count)**0.5,1e-8) for x in ss];sync(device)
    rms_seconds=time.perf_counter()-start
    # Grid selection by mean per-image relative residual, no labels. Separate fit for each restart count.
    cal_rows=[];chosen={};cal_cost=0
    for k in (2,4):
        for scale in SCALES:
            vals=[];sync(device);t=time.perf_counter()
            for i,(images,_) in enumerate(loader(train,cal_ids)):
                ids=cal_ids[i*a.batch:i*a.batch+len(images)]
                for seed in DRAW_SEEDS:
                    f=Map(model,images.to(device),reset_norm)
                    _,_,r,_=run_multistart(f,ids,10,k,rms,scale,seed,controlled_solver,metrics)
                    vals.extend(r.tolist());cal_cost+=len(ids)*f.calls
            sync(device)
            cal_rows.append(dict(starts=k,scale=scale,mean_relative_residual=sum(vals)/len(vals),
                                 sample_map_calls=len(vals)*10,seconds=time.perf_counter()-t))
        chosen[k]=min((x for x in cal_rows if x['starts']==k),key=lambda x:(x['mean_relative_residual'],x['scale']))['scale']
    with (a.out/'calibration.csv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=cal_rows[0]);w.writeheader();w.writerows(cal_rows)
    meta.update(branch_rms=rms,selected_amplitude=chosen,scale_fit_map_sample_calls=count,
                scale_fit_seconds=rms_seconds,grid_map_sample_calls=cal_cost,calibration_frozen=True)
    save() # choices recorded BEFORE constructing test dataset
    if a.mode=='full':
        data=CIFAR10(root=str(root),train=False,download=True,transform=transform)
        ids=torch.randperm(len(data),generator=torch.Generator().manual_seed(TEST_SEED))[:1000].tolist()
        budgets=BUDGETS
    else:
        data=train;ids=perm[14128:14136];budgets=(8,10)
    meta.update(eval_ids=ids,eval_split='test' if a.mode=='full' else 'train-preflight',eval_budgets=list(budgets));save()
    def run(images,idx,method,budget,seed):
        f=Map(model,images,reset_norm)
        if method.startswith('multistart'):
            k=int(method[-1]);state,ar,rr,winner=run_multistart(f,idx,budget,k,rms,chosen[k],seed,controlled_solver,metrics)
            ni=0;checks=k
        else:
            z=feedback_initialize(f,method,coef,new);ni=f.calls;checks=1
            state,_=controlled_solver(f,z,budget-ni-1,'fixed05');ar,rr=metrics(f,state)
            winner=torch.full_like(rr,-1,dtype=torch.long)
        pred=model.decode(f.unpack(state)).argmax(dim=1)
        if f.calls!=budget or not (torch.isfinite(ar).all() and torch.isfinite(rr).all()):raise RuntimeError('Invalid fixed-budget result')
        return f.calls,ni,checks,ar,rr,pred,winner
    variants=[(m,s) for m in METHODS for s in (DRAW_SEEDS if m.startswith('multistart') else (DRAW_SEEDS[0],))]
    with (a.out/'eval.csv').open('w',newline='') as h:
        w=None
        for i,(images,labels) in enumerate(loader(data,ids)):
            images=images.to(device);idx=ids[i*a.batch:i*a.batch+len(images)]
            if i==0:
                for m,s in variants:run(images,idx,m,min(budgets),s)
                sync(device)
            order=variants[i%len(variants):]+variants[:i%len(variants)]
            for b in budgets:
                for m,s in order:
                    sync(device);t=time.perf_counter();n,ni,nc,ar,rr,pred,win=run(images,idx,m,b,s);sync(device);elapsed=time.perf_counter()-t
                    for j in range(len(idx)):
                        row=dict(batch=i,sample=idx[j],method=m,draw_seed=s,budget=b,init_map_calls=ni,
                                 solver_map_calls=n-ni-nc,final_check_calls=nc,total_map_calls=n,
                                 abs_residual=float(ar[j]),rel_residual=float(rr[j]),prediction=int(pred[j]),target=int(labels[j]),
                                 correct=int(pred[j])==int(labels[j]),success_rel=int(float(rr[j])<=1e-3),
                                 winning_start=int(win[j]),batch_seconds=elapsed)
                        if w is None:w=csv.DictWriter(h,fieldnames=row);w.writeheader()
                        w.writerow(row)
            h.flush();print(f'batch={i+1}/{(len(ids)+a.batch-1)//a.batch}',flush=True)
    meta['completed']=True;save();print('EXPERIMENT_COMPLETED',flush=True)

if __name__=='__main__':main()
