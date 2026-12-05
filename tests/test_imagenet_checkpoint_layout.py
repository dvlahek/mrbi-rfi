import pytest
import torch
from torch import nn
from experiments.mdeq_imagenet_preflight import align_post_fuse_norm


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.full_stage=nn.Module()
        self.full_stage.post_fuse_layers=nn.ModuleList([nn.Module() for _ in range(4)])
        for item in self.full_stage.post_fuse_layers:
            item.conv=nn.Conv2d(2,3,1,bias=False)


def apply(layer,args=None):
    # Test the state-dict layout using PyTorch's legacy weight normalization.
    nn.utils.weight_norm(layer)


def test_checkpoint_layout_alignment():
    source=Toy()
    for item in source.full_stage.post_fuse_layers:
        apply(item.conv)
    target=Toy()
    paths=align_post_fuse_norm(target,source.state_dict(),None,apply)
    assert len(paths)==4
    target.load_state_dict(source.state_dict(),strict=True)
    x=torch.randn(1,2,4,4)
    for a,b in zip(source.full_stage.post_fuse_layers,target.full_stage.post_fuse_layers):
        torch.testing.assert_close(a.conv(x),b.conv(x))
    assert align_post_fuse_norm(target,source.state_dict(),None,apply)==[]


def test_reject_unrecognized_layout():
    model=Toy()
    state=dict(model.state_dict())
    state.pop(next(iter(state)))
    with pytest.raises(RuntimeError,match="Unrecognized checkpoint layout"):
        align_post_fuse_norm(model,state,None,apply)
