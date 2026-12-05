import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

import experiments.mdeq_training as base
import experiments.mdeq_warmup_training as experiment


class Stage(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.full((4,),0.2))

    def forward(self, parts, injections):
        return [self.alpha[j]*z + F.adaptive_avg_pool2d(injections[0],z.shape[-2:])
                for j,z in enumerate(parts)]


class SmallMDEQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_branches = 4
        self.num_channels = [8]*4
        self.downsample = nn.Conv2d(3,8,1)
        self.stage0 = None
        self.full_stage = Stage()
        self.classifier = nn.Linear(32,10)

    def decode(self, parts):
        return self.classifier(torch.cat([v.mean((-2,-1)) for v in parts],1))


def reset_norm(_):
    pass


@torch.no_grad()
def reference(model,images,reset,broyden,iterations):
    f = experiment.Map(model,images,reset)
    z = f.zero
    for _ in range(20):
        z = f(z)
    ar,rr = experiment.metrics(f,z)
    return z,ar,rr,f.calls


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(base,"reference_state",reference)
    torch.manual_seed(71)
    model = SmallMDEQ().eval()
    x = torch.randn(4,3,8,8)
    y = torch.tensor([1,2,3,4])
    loader = DataLoader(TensorDataset(x,y),batch_size=2,shuffle=False)
    return model,x,y,loader


@pytest.mark.parametrize("method",experiment.METHODS)
def test_accounting_and_gradients(setup,method):
    model,x,y,loader = setup
    device = torch.device("cpu")
    coeff,info = experiment.calibrate(model,loader,reset_norm,None,device,method)
    expected_init = 0 if method=="zero" else 2
    assert info["fit_nfe"] == (0 if method=="zero" else 23*len(x))
    if method in ("static_cross","matched_local","feedback_cross"):
        fitted = sum(v.numel() for v in coeff["predictor"])
        if "correction" in coeff:
            for v in coeff["correction"]:
                assert torch.count_nonzero(v[-1])==0
                fitted += v[:-1].numel()
        assert fitted == 4*41*8
    for values in coeff.values():
        assert all(not v.requires_grad for v in values)
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-3)
    before = model.full_stage.alpha.detach().clone()
    stats = experiment.training_step(model,x,y,optimizer,reset_norm,None,method,coeff,8,None)
    assert stats["init_nfe"]==expected_init
    assert stats["solve_nfe"]==8
    assert stats["target_success"]==stats["solve_success"]
    assert stats["target_batch_success"]==int(stats["target_success"]==len(x))
    assert stats["total_nfe"]==8+experiment.PHANTOM_STEPS+1
    assert not torch.equal(before,model.full_stage.alpha.detach())
    f = experiment.Map(model,x,reset_norm)
    z,rr,_ = experiment.solve_forward(f,method,coeff,None,18,0.01)
    assert f.calls<=18 and torch.isfinite(rr).all()
    assert not z.requires_grad
