"""Single-device ImageNet MDEQ checkpoint and forward-path preflight."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch

from experiments.mdeq_headroom import Map, REVISION, metrics


def align_post_fuse_norm(model, state, args, apply_norm):
    """Match the known post-fusion normalization layout of the checkpoint."""
    expected = set(model.state_dict())
    actual = set(state)
    missing, extra = expected-actual, actual-expected
    if not missing and not extra:
        return []
    paths = [f"full_stage.post_fuse_layers.{i}.conv" for i in range(4)]
    if missing != {p+".weight" for p in paths} or extra != {p+".weight_"+s for p in paths for s in ("g","v")}:
        raise RuntimeError(f"Unrecognized checkpoint layout: missing={sorted(missing)}, unexpected={sorted(extra)}")
    for path in paths:
        layer = model.get_submodule(path)
        if not isinstance(layer, torch.nn.Conv2d) or hasattr(layer, "_deq_norm"):
            raise RuntimeError(f"Unexpected layer type or normalization at {path}")
        apply_norm(layer, args=args)
    if set(model.state_dict()) != actual:
        raise RuntimeError("Checkpoint layout still differs after normalization alignment")
    return paths


def load_imagenet(upstream, checkpoint, device):
    rev=subprocess.check_output(["git","-C",str(upstream),"rev-parse","HEAD"],text=True).strip()
    if rev!=REVISION:
        raise RuntimeError(f"Unexpected upstream revision: {rev}")
    if subprocess.check_output(["git","-C",str(upstream),"diff","HEAD","--","torchdeq","deq-zoo/mdeq"],text=True).strip():
        raise RuntimeError("Upstream tracked source differs from the pinned revision")
    folder=upstream/"deq-zoo"/"mdeq"/"mdeq_imagenet"
    sys.path[:0]=[str(upstream),str(folder)]
    from models.mdeq import MDEQClsNet
    from torchdeq.utils import add_deq_args
    from torchdeq.norm import reset_norm, apply_norm
    from torchdeq.solver.fp_iter import fixed_point_iter
    parser=argparse.ArgumentParser()
    add_deq_args(parser)
    args=parser.parse_args(["--f_max_iter","26","--f_solver","fixed_point_iter","--grad","5","--norm_type","weight_norm"])
    model=MDEQClsNet(args)
    raw=torch.load(checkpoint,map_location="cpu",weights_only=True)
    state=raw
    wrapper="direct"
    if isinstance(raw,dict) and "state_dict" in raw:
        state=raw["state_dict"]
        wrapper="state_dict"
    if not isinstance(state,dict) or not state or not all(isinstance(v,torch.Tensor) for v in state.values()):
        raise RuntimeError("Checkpoint is not a tensor state dictionary")
    if all(k.startswith("module.") for k in state):
        state={k[7:]:v for k,v in state.items()}
        wrapper+="+module_prefix"
    aligned = align_post_fuse_norm(model, state, args, apply_norm)
    if aligned:
        wrapper += "+post_fuse_weight_norm"
    model.load_state_dict(state,strict=True)
    model._checkpoint_aligned_layers = aligned
    return model.to(device).eval(),reset_norm,fixed_point_iter,args,wrapper


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-reference"))
    p.add_argument("--checkpoint",type=Path,default=Path.home()/"Downloads"/"mdeq_imagenet.pth")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--out",type=Path,default=Path("outputs/mdeq_imagenet_preflight"))
    p.add_argument("--batch",type=int,default=1)
    a=p.parse_args()
    if not 1<=a.batch<=4:
        p.error("Preflight batch must be between 1 and 4")
    a.upstream=a.upstream.resolve()
    a.checkpoint=a.checkpoint.resolve()
    device=torch.device(a.device)
    torch.manual_seed(3241)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark=False
    model,reset_norm,solver,args,wrapper=load_imagenet(a.upstream,a.checkpoint,device)
    x=torch.randn(a.batch,3,224,224,device=device)
    official=model(x)
    f=Map(model,x,reset_norm)
    z,_,_=solver(f,f.zero,max_iter=26,tol=args.f_tol,stop_mode=args.f_stop_mode,tau=args.tau)
    replay=model.decode(f.unpack(z))
    torch.testing.assert_close(replay,official,atol=5e-4,rtol=5e-4)
    solver_calls=f.calls
    ar,rr=metrics(f,z)
    if not torch.isfinite(official).all() or not torch.isfinite(rr).all():
        raise RuntimeError("Nonfinite preflight output")
    result=dict(upstream_revision=REVISION,checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        checkpoint_wrapper=wrapper,aligned_normalization_layers=model._checkpoint_aligned_layers,strict_load=True,synthetic_input=True,accuracy_evaluated=False,
        latent_dimension=f.zero.shape[1],branch_shapes=[list(s[1:]) for s in f.shapes],
        logits_shape=list(official.shape),logits_max_abs_difference=(replay-official).abs().max().item(),
        solver_map_calls=solver_calls,total_map_calls=f.calls,abs_residual=ar.tolist(),relative_residual=rr.tolist(),
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
        f_solver=args.f_solver,f_max_iter=args.f_max_iter,tau=args.tau)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"config.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
