"""Trainer: --eval_every; the optimiser and the loss scaling stay as they were."""
import numpy as np
import pytest
import torch

from pose3d.config import parse_args
from pose3d.engine import trainer
from pose3d.engine.trainer import should_evaluate
from pose3d.train import build_optimizer, build_scheduler


def _cfg(*flags):
    cfg = parse_args(["--path_to_datasets=/tmp", *flags])
    cfg.device = torch.device("cpu")
    return cfg


def test_should_evaluate():
    cfg = _cfg("--eval_every", "5")
    assert [e for e in range(12) if should_evaluate(e, 12, cfg)] == [0, 4, 9, 11]
    assert all(should_evaluate(e, 12, _cfg()) for e in range(12))        # the default: every epoch, as before


def test_optimizer_and_loss_scaling_are_the_repositorys(monkeypatch):
    """Two micro-optimisations of the plan were never measured on their own, so by the spec's acceptance rule they
    are not in: AdamW stays the default (not fused), and the GradScaler stays on in fp32 as before (it also skips a
    step whose gradients are not finite)."""
    made = {}

    class Recorder(torch.optim.AdamW):
        def __init__(self, params, **kwargs):
            made["adamw"] = kwargs
            super().__init__(params, **{k: v for k, v in kwargs.items() if k != "fused"})

    monkeypatch.setattr(torch.optim, "AdamW", Recorder)
    cfg = _cfg()
    cfg.device = torch.device("cuda")
    build_optimizer(torch.nn.Linear(2, 2), cfg)
    assert not made["adamw"].get("fused")

    class Scaler:
        def __init__(self, device, enabled=True):
            made["scaler"] = (device, enabled)

    monkeypatch.setattr(torch.amp, "GradScaler", Scaler)
    monkeypatch.delenv("POSE3D_AMP", raising=False)
    trainer.train_epoch(torch.nn.Linear(2, 2), [], None, None, cfg, step=torch.nn.Identity())
    assert made["scaler"] == ("cuda", True)
    monkeypatch.setenv("POSE3D_AMP", "bf16")
    trainer.train_epoch(torch.nn.Linear(2, 2), [], None, None, cfg, step=torch.nn.Identity())
    assert made["scaler"] == ("cuda", False)


def test_skipped_epochs_run_no_validation(monkeypatch):
    cfg = _cfg("--eval_every", "3", "--n_epochs", "7", "--no-ema", "--warmup_epochs", "0", "--no-ddp")
    calls = {"val": [], "mre": []}
    epoch = {"i": -1}

    def fake_train_epoch(*args, **kwargs):
        epoch["i"] += 1
        return 0.0

    monkeypatch.setattr(trainer, "build_step", lambda model, criterion, cfg: None)
    monkeypatch.setattr(trainer, "train_epoch", fake_train_epoch)
    monkeypatch.setattr(trainer, "validate_epoch", lambda *a, **k: calls["val"].append(epoch["i"]) or 0.0)
    monkeypatch.setattr(trainer, "calculate_evaluation_metrics",
                        lambda *a, **k: (calls["mre"].append(epoch["i"]) or np.array([1.0, 2.0]), None))
    monkeypatch.setattr(trainer, "final_evaluation", lambda *a, **k: None)
    logged = []

    class Run:
        def log(self, metrics):
            logged.append(metrics)

    monkeypatch.setattr(trainer, "log_offline_sync", lambda *a, **k: None)
    model = torch.nn.Linear(2, 2)
    optimizer = build_optimizer(model, cfg)
    trainer.train(model, None, None, optimizer, build_scheduler(optimizer, cfg), None, Run(), cfg)
    assert calls["val"] == [0, 2, 5, 6] and calls["mre"] == [0, 2, 5, 6]
    assert ["val_loss" in m for m in logged] == [True, False, True, False, False, True, True]
    assert [m["mre_evaluated"] for m in logged] == [True, False, True, False, False, True, True]


def test_sync_buffers_takes_non_contiguous_buffers(monkeypatch):
    """Image2Sphere registers a transposed matrix as a buffer (net.output_wigners); torch.distributed.broadcast
    refuses a tensor that is not contiguous."""
    from pose3d.engine import distributed

    module = torch.nn.Module()
    module.register_buffer("plain", torch.zeros(3))
    module.register_buffer("turned", torch.zeros(2, 3).transpose(0, 1))
    assert not module.turned.is_contiguous()
    sent = []

    def broadcast(tensor, src):
        if not tensor.is_contiguous():
            raise ValueError("Tensors must be contiguous")
        sent.append(tuple(tensor.shape))
        tensor.fill_(7.0)                                   # what rank 0 holds

    monkeypatch.setattr(distributed, "is_distributed", lambda: True)
    monkeypatch.setattr(distributed.dist, "get_backend", lambda: "gloo")
    monkeypatch.setattr(distributed.dist, "broadcast", broadcast)
    distributed.sync_buffers(module)
    assert sent == [(3,), (3, 2)]
    assert torch.all(module.plain == 7) and torch.all(module.turned == 7) and module.turned.shape == (3, 2)


@pytest.mark.parametrize("mode, expected", [("all", (2, 2, 1)), ("monitor", (2, 2, 0)), ("none", (0, 0, 0))])
def test_bench_eval_limits_the_evaluations(monkeypatch, mode, expected):
    cfg = _cfg("--bench_eval", mode, "--n_epochs", "2", "--no-ema", "--warmup_epochs", "0", "--no-ddp")
    calls = {"val": 0, "mre": 0, "final": 0}

    def count(name, value):
        def fake(*args, **kwargs):
            calls[name] += 1
            return value
        return fake

    monkeypatch.setattr(trainer, "build_step", lambda model, criterion, cfg: None)
    monkeypatch.setattr(trainer, "train_epoch", lambda *a, **k: 0.0)
    monkeypatch.setattr(trainer, "validate_epoch", count("val", 0.0))
    monkeypatch.setattr(trainer, "calculate_evaluation_metrics", count("mre", (np.array([1.0, 2.0]), None)))
    monkeypatch.setattr(trainer, "final_evaluation", count("final", None))
    monkeypatch.setattr(trainer, "log_viz", lambda *a, **k: None)
    monkeypatch.setattr(trainer, "log_offline_sync", lambda *a, **k: None)
    model = torch.nn.Linear(2, 2)
    optimizer = build_optimizer(model, cfg)
    returned = trainer.train(model, None, None, optimizer, build_scheduler(optimizer, cfg), None, None, cfg)
    assert (calls["val"], calls["mre"], calls["final"]) == expected
    assert returned is model
