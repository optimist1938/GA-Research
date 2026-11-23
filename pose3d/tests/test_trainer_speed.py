"""Trainer speed options: --eval_every, fused AdamW on CUDA, loss scaling only where fp16 runs."""
import numpy as np
import pytest
import torch

from pose3d.config import parse_args
from pose3d.engine import trainer
from pose3d.engine.trainer import needs_grad_scaling, should_evaluate
from pose3d.train import build_optimizer, build_scheduler


def _cfg(*flags):
    cfg = parse_args(["--path_to_datasets=/tmp", *flags])
    cfg.device = torch.device("cpu")
    return cfg


def test_should_evaluate():
    cfg = _cfg("--eval_every", "5")
    assert [e for e in range(12) if should_evaluate(e, 12, cfg)] == [0, 4, 9, 11]
    assert all(should_evaluate(e, 12, _cfg()) for e in range(12))        # the default: every epoch, as before


def test_adamw_is_fused_only_on_cuda():
    assert not build_optimizer(torch.nn.Linear(2, 2), _cfg()).defaults.get("fused")


def test_loss_scaling_only_where_fp16_runs(monkeypatch):
    from pose3d.models import clifford_flow

    monkeypatch.delenv("POSE3D_AMP", raising=False)
    assert not needs_grad_scaling(_cfg())
    assert not needs_grad_scaling(_cfg("--backbone_fp16_fallback"))      # CPU: no fp16
    monkeypatch.setenv("POSE3D_AMP", "fp16")
    assert needs_grad_scaling(_cfg())
    monkeypatch.setenv("POSE3D_AMP", "bf16")
    assert not needs_grad_scaling(_cfg())
    monkeypatch.delenv("POSE3D_AMP")
    # A GPU that only emulates bf16 (T4): the fallback runs the backbone in fp16.
    monkeypatch.setattr(clifford_flow, "_native_bf16", lambda device: False)
    t4 = _cfg("--backbone_fp16_fallback")
    t4.device = torch.device("cuda")
    assert needs_grad_scaling(t4)
    plain = _cfg()
    plain.device = torch.device("cuda")
    assert not needs_grad_scaling(plain)
    dit = _cfg("--model", "dit_flow", "--backbone_fp16_fallback")        # read only together with --torch_compile
    dit.device = torch.device("cuda")
    assert not needs_grad_scaling(dit)
    dit = _cfg("--model", "dit_flow", "--backbone_fp16_fallback", "--torch_compile")
    dit.device = torch.device("cuda")
    assert needs_grad_scaling(dit)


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
