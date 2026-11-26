"""Time one training step and one prediction of the four study recipes, with the speed options off and on.

    python scripts/time_models.py --models gatr_cos dit i2s wignerd --steps 30 --warmup 5

Synthetic batches (no data), one GPU, no DDP. The recipe's GLOBAL batch is 64 and under --ddp each of the n visible
GPUs gets 64 / n images, so a step is timed at that per-GPU batch, and prediction time per image is divided by n (the
validation set is sharded over the GPUs). The training step is the trainer's own (engine.trainer.train_epoch).

One line per model and mode:

    TIMING model=dit mode=fast gpus=2 batch=32 train_step_ms=.. predict_ms_per_img=.. compile_s=.. max_abs_diff=.. median_deg=.. mem_gb=..

modes
  base      every speed option off (sym_recipes.flags(..., fast=False))
  compile   dense / torch.compile on, the backbone in fp32
  fast      the recipe: compile + bf16 backbone (only printed where bf16 is native, otherwise equal to `compile`)
  fast_fp16 compile + fp16 backbone (only on a CUDA GPU without native bf16)

max_abs_diff / median_deg compare the mode's prediction with `base` on the same weights, images and noise (one sample
per image, so no medoid choice is involved): largest entry difference of the rotation matrices and the median angle
between them.
"""
import argparse
import inspect
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sym_recipes import MODELS, model_flags  # noqa: E402

from pose3d.config import parse_args  # noqa: E402
from pose3d.engine import trainer  # noqa: E402
from pose3d.engine.losses import build_criterion  # noqa: E402
from pose3d.models import build_model  # noqa: E402
from pose3d.models.clifford_flow import _native_bf16  # noqa: E402
from pose3d.train import build_optimizer, make_algebra  # noqa: E402


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _rotations(n, generator):
    q, r = torch.linalg.qr(torch.randn(n, 3, 3, generator=generator))
    q = q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1)).unsqueeze(-2)
    return q * torch.linalg.det(q).view(-1, 1, 1)


def _batches(n, batch, device, seed):
    g = torch.Generator().manual_seed(seed)
    return [dict(img=torch.rand(batch, 3, 224, 224, generator=g).to(device), rot=_rotations(batch, g).to(device),
                 cls=torch.randint(0, 12, (batch, 1), generator=g).to(device)) for _ in range(n)]


def _predict(model, img, n_samples):
    with torch.no_grad():
        # The signature, not __code__.co_varnames: predict is wrapped by torch.no_grad(), whose wrapper's names are
        # (args, kwargs); reading those made this script time ONE sample and report it as the 32-sample medoid.
        if "n_samples" in inspect.signature(model.predict).parameters:
            return model.predict(img, n_samples=n_samples)
        return model.predict(img)


def _wake_zero_layers(model):
    """Zero-initialised read-outs (DiT, GATr) would make the prediction independent of the network."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in model.parameters():
            if p.abs().sum() == 0:
                p.copy_((0.02 * torch.randn(p.shape, generator=g)).to(p))


def measure(model_name, mode_flags, a, device, n_gpus, state=None):
    cfg = parse_args(["--path_to_datasets=/tmp", *mode_flags, "--no-pretrained_backbone", "--no-ddp",
                      "--i2s_eval_rec_level", str(a.rec_level)])
    cfg.device = device
    cfg.run.platform = "kaggle"                      # no progress bars
    torch.manual_seed(0)
    model = build_model(cfg, make_algebra(cfg.model.algebra_dim)).to(device)
    if state is None:
        _wake_zero_layers(model)
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        model.load_state_dict(state)
    batch = max(1, a.batch // n_gpus)

    # ---- prediction first, on the untouched weights (the comparison with `base` needs them)
    model.eval()
    probe = _batches(1, min(batch, 8), device, seed=7)[0]["img"]
    torch.manual_seed(11)
    t0 = time.perf_counter()
    reference = _predict(model, probe, 1).float().cpu()          # first call: compiles
    _sync(device)
    first_predict = time.perf_counter() - t0
    img = _batches(1, batch, device, seed=8)[0]["img"]
    _predict(model, img, a.eval_samples)                          # the full shape once
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(a.predict_calls):
        _predict(model, img, a.eval_samples)
    _sync(device)
    predict_s = (time.perf_counter() - t0) / a.predict_calls
    predict_ms_per_img = 1e3 * predict_s / batch / n_gpus

    # ---- training: the trainer's own epoch over synthetic batches
    optimizer = build_optimizer(model, cfg)
    criterion = build_criterion(cfg)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    trainer.train_epoch(model, _batches(a.warmup, batch, device, seed=1), optimizer, criterion, cfg)
    _sync(device)
    warm = time.perf_counter() - t0
    data = _batches(a.steps, batch, device, seed=2)
    t0 = time.perf_counter()
    loss = trainer.train_epoch(model, data, optimizer, criterion, cfg)
    _sync(device)
    step = (time.perf_counter() - t0) / a.steps
    assert np.isfinite(loss), f"non-finite training loss for {model_name}: {loss}"
    compile_s = max(0.0, warm - a.warmup * step) + max(0.0, first_predict - predict_s * probe.shape[0] / batch / a.eval_samples)
    mem = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return dict(train_step_ms=1e3 * step, predict_ms_per_img=predict_ms_per_img, compile_s=compile_s, mem_gb=mem,
                batch=batch), reference, state


def _angle_deg(a, b):
    cos = ((a.transpose(-1, -2) @ b).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(torch.acos(cos.clamp(-1, 1)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64, help="the recipe's GLOBAL batch")
    ap.add_argument("--eval_samples", type=int, default=32, help="samples per image of the flows' medoid")
    ap.add_argument("--predict_calls", type=int, default=3)
    ap.add_argument("--rec_level", type=int, default=5, help="evaluation grid of i2s / wignerd (5: 2.36M rotations)")
    a = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpus = max(1, torch.cuda.device_count())
    native = _native_bf16(device)
    torch.backends.cudnn.benchmark = True
    print(f"device {device} x {n_gpus} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}), "
          f"native bf16 {native}, torch {torch.__version__}", flush=True)
    for name in a.models:
        fast = model_flags(name, fast=True)
        modes = [("base", model_flags(name, fast=False)), ("compile", [*fast, "--no-backbone_bf16"])]
        if native:
            modes.append(("fast", fast))
        elif device.type == "cuda":
            modes.append(("fast_fp16", [*fast, "--backbone_fp16_fallback"]))
        state = base_prediction = None
        for mode, mode_flags in modes:
            try:
                row, prediction, state = measure(name, mode_flags, a, device, n_gpus, state)
            except Exception as e:                                # one broken mode must not hide the others
                import traceback
                traceback.print_exc()
                print(f"TIMING_FAILED model={name} mode={mode} error={type(e).__name__}: {e}", flush=True)
                continue
            if base_prediction is None:
                base_prediction = prediction
            diff = (prediction - base_prediction).abs().max().item()
            deg = _angle_deg(prediction, base_prediction).median().item()
            print(f"TIMING model={name} mode={mode} gpus={n_gpus} batch={row['batch']} "
                  f"train_step_ms={row['train_step_ms']:.1f} predict_ms_per_img={row['predict_ms_per_img']:.2f} "
                  f"compile_s={row['compile_s']:.0f} max_abs_diff={diff:.2e} median_deg={deg:.3f} "
                  f"mem_gb={row['mem_gb']:.1f}", flush=True)


if __name__ == "__main__":
    main()
