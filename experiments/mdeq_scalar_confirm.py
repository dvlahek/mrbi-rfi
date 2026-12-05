"""Independent frozen scalar-feedback comparison on fresh CIFAR test images."""
import argparse
import csv
import json
import random
import time
from pathlib import Path
import torch
from experiments.mdeq_headroom import Map, load_reference, reference_state, metrics, sync, REVISION
from experiments.mdeq_feedback import one_call
from experiments.mdeq_amrbi import update, sha
from experiments.mdeq_confirm import init,FROZEN_CHECKPOINT,FROZEN_PREDICTOR,FROZEN_FEEDBACK
from experiments.mdeq_target import MATCHED_SHA
from experiments.mdeq_amrbi_robust import corrupt,normalize,CONDITIONS
from experiments.mdeq_transport import controlled_solver


SEED=40326
TEST_OFFSET=5536
TEST_LIMIT=512
BETA=0.554561533825047
METHODS=("zero","learned2","matched_local","feedback_cross","beta","picard1")
BUDGETS=(8,10,20)


def write(handle,writer,row):
    if writer is None:
        writer=csv.DictWriter(handle,fieldnames=list(row))
        writer.writeheader()
    writer.writerow(row)
    return writer


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    p.add_argument("--checkpoint",type=Path,default=Path.home()/"Downloads"/"mdeq_cifar.pth")
    p.add_argument("--data",type=Path,default=None)
    p.add_argument("--out",type=Path,default=Path("outputs/mdeq_scalar_confirm"))
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()):
        raise FileExistsError("Use empty output directory")
    paths=[a.checkpoint,Path("outputs/mdeq_learned/predictors.pt"),
           Path("outputs/mdeq_feedback/feedback.pt"),Path("outputs/mdeq_confirm_test/matched_local.pt")]
    hashes=[sha(v) for v in paths]
    if hashes!=[FROZEN_CHECKPOINT,FROZEN_PREDICTOR,FROZEN_FEEDBACK,MATCHED_SHA]:
        raise RuntimeError("Frozen artifacts differ")
    fit_ids=json.loads(paths[1].with_name("config.json").read_text())["fit_ids"]
    device=torch.device(a.device)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark=False
    model,reset_norm,solver=load_reference(a.upstream.resolve(),a.checkpoint.resolve(),device)
    model.requires_grad_(False)
    coef=torch.load(paths[1],map_location=device,weights_only=True)
    new=torch.load(paths[2],map_location=device,weights_only=True)
    new["matched_local"]=torch.load(paths[3],map_location=device,weights_only=True)
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import ToTensor
    from torch.utils.data import DataLoader,Subset
    root=a.data or a.upstream.resolve()/"deq-zoo"/"mdeq"/"mdeq_cifar"/"data"/"cifar10"
    train=CIFAR10(str(root),train=True,download=True,transform=ToTensor())
    perm=torch.randperm(len(train),generator=torch.Generator().manual_seed(41591)).tolist()
    if fit_ids!=perm[128:384]:
        raise RuntimeError("Calibration provenance mismatch")
    test=CIFAR10(str(root),train=False,download=True,transform=ToTensor())
    test_perm=torch.randperm(len(test),generator=torch.Generator().manual_seed(97153)).tolist()
    ids=test_perm[TEST_OFFSET:TEST_OFFSET+TEST_LIMIT]
    if len(ids)!=TEST_LIMIT or set(ids)&set(test_perm[:TEST_OFFSET]):
        raise RuntimeError("Test cohort mismatch")
    beta=BETA
    def loader(ids):
        return DataLoader(Subset(test,ids),batch_size=8,shuffle=False,num_workers=0)
    meta=dict(upstream_revision=REVISION,hashes=hashes,fit_ids=fit_ids,eval_ids=ids,
        eval_split="test",test_permutation_seed=97153,test_offset=TEST_OFFSET,
        seed=SEED,methods=METHODS,budgets=BUDGETS,conditions=CONDITIONS,
        beta=beta,beta_fit_valid=253,beta_fit_sample_map_calls=21504,
        beta_fit_seconds=25.3706223,refit=False,completed=False,
        primary_budget=10,primary_condition="clean",
        primary_contrasts=["feedback_cross vs beta","matched_local vs beta"],
        primary_metric="mean relative residual; paired image bootstrap and Holm-adjusted signed rank",
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None)
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    def run(images,method,budget):
        f=Map(model,images,reset_norm)
        if method in ("beta","picard1"):
            _,z=one_call(f,coef)
            z=z+(beta if method=="beta" else 1.)*(f(z)-z)
        else:
            z=init(f,method,coef,new)
        k=f.calls
        state,_=controlled_solver(f,z,budget-k-1,"fixed05")
        ar,rr=metrics(f,state)
        logits=model.decode(f.unpack(state))
        assert f.calls==budget and torch.isfinite(rr).all() and torch.isfinite(logits).all()
        return k,rr,logits.argmax(dim=1)
    with (a.out/"eval.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=None
        pos=0
        for bi,(raw,y) in enumerate(loader(ids)):
            raw,y=raw.to(device),y.to(device)
            xs={c:normalize(corrupt(raw,c,SEED+bi)) for c in CONDITIONS}
            combos=[(c,m,b) for c in CONDITIONS for m in METHODS for b in BUDGETS]
            random.Random(SEED+bi).shuffle(combos)
            if bi==0:
                for m in METHODS: run(xs["clean"],m,10)
            for c,m,b in combos:
                sync(device)
                start=time.perf_counter()
                k,rr,pred=run(xs[c],m,b)
                sync(device)
                elapsed=time.perf_counter()-start
                for j in range(len(raw)):
                    writer=write(handle,writer,dict(sample=ids[pos+j],batch=bi,condition=c,method=m,
                        budget=b,total_map_calls=b,init_map_calls=k,solver_map_calls=b-k-1,
                        final_check_calls=1,rel_residual=float(rr[j]),success_rel=int(rr[j]<=1e-3),
                        correct=int(pred[j]==y[j]),prediction=int(pred[j]),target=int(y[j]),batch_seconds=elapsed))
            pos+=len(raw)
            handle.flush()
            print(f"eval {pos}/{len(ids)}",flush=True)
    meta["completed"]=True
    (a.out/"config.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
