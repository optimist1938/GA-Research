"""--backbone_lr_mult: the image backbone in its own optimiser group at lr * mult (TrainConfig.backbone_lr_mult; default 1.0 = off)."""
import pytest
import torch

from pose3d.config import parse_args
from pose3d.train import build_optimizer, build_scheduler

ARGS = ["--path_to_datasets=/tmp", "--no-ema", "--warmup_epochs", "0", "--no-ddp", "--n_epochs", "4",
        "--lr", "1e-3", "--lr_scaling", "none"]


class Net(torch.nn.Module):
    def __init__(self, with_backbone=True):
        super().__init__()
        if with_backbone:
            self.adapter = torch.nn.Module()
            self.adapter.backbone = torch.nn.Linear(3, 3)
        self.head = torch.nn.Linear(3, 3)


def test_default_is_one_group_at_the_base_lr():
    cfg = parse_args(ARGS)
    assert cfg.train.backbone_lr_mult == 1.0
    opt = build_optimizer(Net(), cfg)
    assert len(opt.param_groups) == 1 and opt.param_groups[0]["lr"] == pytest.approx(1e-3)


def test_backbone_group_gets_the_multiplied_lr_and_follows_the_schedule():
    cfg = parse_args(ARGS + ["--backbone_lr_mult", "0.1"])
    net = Net()
    opt = build_optimizer(net, cfg)
    head, backbone = opt.param_groups
    assert {id(p) for p in backbone["params"]} == {id(p) for p in net.adapter.backbone.parameters()}
    assert {id(p) for p in head["params"]} == {id(p) for p in net.head.parameters()}
    assert head["lr"] == pytest.approx(1e-3) and backbone["lr"] == pytest.approx(1e-4)
    sched = build_scheduler(opt, cfg)
    opt.step(); sched.step()
    # one cosine schedule for both groups; its floor (5 % of the base lr) is shared, so the ratio drifts above 0.1
    assert head["lr"] < 1e-3 and 0.1 * head["lr"] <= backbone["lr"] < 1e-4


def test_a_model_without_a_backbone_is_an_error():
    with pytest.raises(ValueError, match="backbone"):
        build_optimizer(Net(with_backbone=False), parse_args(ARGS + ["--backbone_lr_mult", "0.1"]))
