"""Training / validation loop."""

import inspect
import time

import numpy as np
import os
from pathlib import Path

import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from tqdm import tqdm

from pose3d.engine.distributed import (
    all_reduce_sum, is_distributed, is_main, sync_buffers, wrap_ddp,
)
from pose3d.datasets.modelnet_points import CLASSES as MODELNET10_CLASSES
from pose3d.datasets.symsol import SHAPE_SETS, shape_names
from pose3d.engine.likelihood import LOG_UNIFORM, symsol_log_likelihood
from pose3d.engine.metrics import acc_at, calculate_evaluation_metrics, macro_metrics
from pose3d.engine.highsym_eval import final_highsym_evaluation
from pose3d.engine.highsym_eval import run_name as highsym_run_name
from pose3d.engine.sym_eval import final_sym_evaluation, out_dir, run_name
from pose3d.engine.timing import (TIMER, clock, compiled_line, emit, epoch_line, mark, metrics_line, peak_mem_mb,
                                  scale_line, section, startup_line)
from pose3d.engine.tracking import log_offline_sync


def grad_norm(model):
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is None:
            continue
        param_norm = p.grad.data.norm(2)
        total_norm += param_norm.item() ** 2
    return total_norm ** 0.5


def _supports_class_argument(method) -> bool:
    params = list(inspect.signature(method).parameters.values())
    return any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params) or len(params) >= 2


def _compute_loss(model, data, criterion, cfg):
    with section("to_gpu"):
        img = data["img"].to(cfg.device)
        targets = data["rot"].to(cfg.device)

        clas = None
        if "cls" in data:
            clas = data["cls"].to(cfg.device)

    if hasattr(model, "compute_loss") and callable(getattr(model, "compute_loss")):
        # Important: avoid a duplicate forward pass before model.compute_loss(),
        # which can skew BatchNorm running statistics during training.
        params = inspect.signature(model.compute_loss).parameters
        extra = {}
        if getattr(cfg.data, "symsol_nearest_coupling", False) and "rots_eq" in data and "rots_eq" in params:
            extra = dict(rots_eq=data["rots_eq"].to(cfg.device), n_eq=data["n_eq"].to(cfg.device))
        if clas is not None and "cls" in params:
            return model.compute_loss(img, targets, criterion, cls=clas, **extra)
        return model.compute_loss(img, targets, criterion, **extra)

    if clas is not None and _supports_class_argument(model.forward):
        outputs = model(img, clas)
    else:
        outputs = model(img)

    if cfg.train.loss == "prob":
        idx = model.get_nearest_idx(targets).long().view(-1)
        return criterion(outputs, idx)
    return criterion(outputs, targets)


class TrainStep(torch.nn.Module):
    """Model + criterion as one module whose forward is the loss.

    The trainer calls `model.compute_loss`, not `model.forward`, and DDP only synchronises
    gradients for what goes through its own forward, so DDP wraps this instead of the model.
    """

    def __init__(self, model, criterion, cfg):
        super().__init__()
        self.model = model
        self.criterion = criterion
        self.cfg = cfg

    def forward(self, data):
        return _compute_loss(self.model, data, self.criterion, self.cfg)


def build_step(model, criterion, cfg):
    return wrap_ddp(TrainStep(model, criterion, cfg), cfg)


def should_evaluate(epoch: int, n_epochs: int, cfg) -> bool:
    """TrainConfig.eval_every: the first epoch, the last one and every eval_every-th (epoch is 0-based)."""
    every = max(1, int(cfg.train.eval_every))
    return epoch == 0 or epoch + 1 == n_epochs or (epoch + 1) % every == 0


def _moved_if_measured(data, cfg):
    """On a measured step (--step_timing), the batch's tensors moved to the device here, under to_gpu, in a new dict.
    Under DDP the step module would move them inside its own forward, before _compute_loss's moves (which then do
    nothing), and the copy would be counted in head. Any other step gets `data` itself."""
    if not TIMER.measuring:
        return data
    with section("to_gpu"):
        return {key: value.to(cfg.device) if torch.is_tensor(value) else value for key, value in data.items()}


def train_epoch(model, loader, optimizer, criterion, cfg, step=None, ema=None, first_epoch=False):
    """One epoch (the first --bench_steps steps of it); with --step_timing the steps are timed (engine/timing.py),
    and the first step of the session's first epoch is marked for STARTUP and followed by a COMPILED line."""
    total_loss = 0.0
    n_objects = 0
    device_type = "cuda" if cfg.device.type == "cuda" else "cpu"

    # POSE3D_AMP=bf16|fp16: autocast the training forward (evaluation stays FP32). Unset: FP32 as before
    # (the scaler alone does nothing without autocast, except that it skips a step with non-finite gradients;
    # it also covers the backbone's fp16 fallback, Features.backbone_fp16_fallback).
    amp = os.environ.get("POSE3D_AMP", "")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp)
    scaler = torch.amp.GradScaler(device_type, enabled=amp_dtype is not torch.bfloat16) if device_type == "cuda" else None

    if step is None:
        step = build_step(model, criterion, cfg)
    step.train()
    for batch_i, data in enumerate(TIMER.batches(tqdm(loader, disable=not is_main() or cfg.run.platform == "kaggle"))):
        optimizer.zero_grad(set_to_none=True)

        with section("forward"):
            data = _moved_if_measured(data, cfg)
            with torch.autocast(device_type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
                loss = step(data)

        with section("backward"):
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
        with section("optim"):
            if scaler is not None:
                scaler.unscale_(optimizer)
                if cfg.train.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.train.grad_clip)

                scaler.step(optimizer)
                scaler.update()
            else:
                if cfg.train.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.train.grad_clip)
                optimizer.step()
            if ema is not None:
                ema.update_parameters(model)

        if cfg.flow.gatr_native_stf and is_main() and batch_i in (0, 9, 99):
            print(f'NATIVE_STF_UPDATE batch={batch_i+1} loss={float(loss.detach()):.6f}',flush=True)
        bs = data["img"].shape[0]
        total_loss += float(loss.detach().item()) * bs
        n_objects += bs
        TIMER.end_step()
        if TIMER.enabled and first_epoch and batch_i == 0:
            mark("first_step")
            if is_main():
                emit(compiled_line(model, "train"))
        if cfg.run.bench_steps and batch_i + 1 >= cfg.run.bench_steps:
            break

    if TIMER.enabled and scaler is not None and is_main():
        emit(scale_line(scaler))
    total_loss, n_objects = all_reduce_sum([total_loss, n_objects], cfg)
    return total_loss / max(n_objects, 1)


@torch.no_grad()
def validate_epoch(model, loader, criterion, cfg):
    total_loss = 0.0
    n_objects = 0

    model.eval()
    for data in tqdm(loader, disable=not is_main() or cfg.run.platform == "kaggle"):
        loss = _compute_loss(model, data, criterion, cfg)

        bs = data["img"].shape[0]
        total_loss += float(loss.detach().item()) * bs
        n_objects += bs

    total_loss, n_objects = all_reduce_sum([total_loss, n_objects], cfg)
    return total_loss / max(n_objects, 1)


def log_viz(model, val_loader, run, cfg, final=False, commit=False):
    """Flow-trajectory visualizations to W&B (see engine/flow_viz.py). A failure here is reported and never stops the run."""
    if run is None or not cfg.run.log_viz or not is_main() or not hasattr(model, "velocity"):
        return
    try:
        from pose3d.engine.flow_viz import wandb_media
        run.log(wandb_media(model, val_loader.dataset, n=cfg.run.viz_images, final=final), commit=commit)
    except Exception as e:
        print(f"Visualization logging skipped: {type(e).__name__}: {e}")


def save_epoch_checkpoint(model, optimizer, scheduler, ema, cfg, next_epoch: int, directory: Path) -> Path:
    """Write <directory>/<run_name>.latest.pth through a .partial file, so a crash never leaves a torn checkpoint."""
    checkpoint = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                      scheduler=scheduler.state_dict(), config=cfg.to_dict(), next_epoch=next_epoch,
                      torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
    if ema is not None:
        checkpoint["ema"] = ema.state_dict()
    target = Path(directory) / (cfg.run.run_name + ".latest.pth")
    temporary = target.with_suffix(".partial")
    torch.save(checkpoint, temporary)
    os.replace(temporary, target)
    return target


def _restore_rng(state, device) -> None:
    """The generators of a per-epoch checkpoint: the CPU one, and on a GPU the CUDA ones. Those are one per GPU the
    saving session saw; a session with fewer GPUs restores the first ones (torch raises IndexError past its last)."""
    torch.set_rng_state(state["torch_rng"].cpu())
    if device.type == "cuda" and state.get("cuda_rng"):
        cuda = state["cuda_rng"][:torch.cuda.device_count()]
        torch.cuda.set_rng_state_all([s.cpu() for s in cuda])


def train(model, train_loader, val_loader, optimizer, scheduler, criterion, run, cfg):
    """Train, then score; returns the model that was evaluated (the EMA copy with --ema)."""
    n_epochs = cfg.train.n_epochs
    step = build_step(model, criterion, cfg)
    if TIMER.enabled and is_main():
        emit(compiled_line(model, "build"))
    # BatchNorm running statistics are averaged too (use_buffers), so the EMA copy is
    # evaluated with statistics that match its weights.
    ema = (AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg.train.ema_decay), use_buffers=True)
           if cfg.features.ema else None)
    eval_model = ema.module if ema is not None else model
    start = 0
    if cfg.run.resume_from:
        state = torch.load(cfg.run.resume_from, map_location=cfg.device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if ema is not None:
            if "ema" not in state:
                raise RuntimeError(f"{cfg.run.resume_from} has no EMA state; it cannot resume an --ema run")
            ema.load_state_dict(state["ema"])
        start = int(state["next_epoch"])
        if cfg.run.epoch_checkpoint and is_main():
            # Rank 0 goes on with the draws it would have made; without the flag the generators are as before.
            _restore_rng(state, cfg.device)
        print(f"RESUMED from {cfg.run.resume_from} at epoch {start + 1} / {n_epochs}", flush=True)
    end = min(n_epochs, cfg.run.stop_after_epoch) if cfg.run.stop_after_epoch else n_epochs
    session_start, longest_epoch = time.time(), 0.0
    first_evaluation = True
    for i in range(start, end):
        t0 = time.time()
        epoch_start = clock()                       # EPOCH_TIMING's stopwatch: 0, and no clock read, without the flag
        sampler = getattr(train_loader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(i)
        train_loss = train_epoch(model, train_loader, optimizer, criterion, cfg, step=step, ema=ema,
                                 first_epoch=i == start)
        train_s = clock() - epoch_start
        if TIMER.enabled:
            line = TIMER.report("STEP_TIMING", epoch=i + 1, mem_mb=peak_mem_mb(cfg.device))     # on every rank: data_max_ms is reduced over them
            if is_main():
                emit(line)
        sync_buffers(model)   # rank 0's BatchNorm statistics, so every shard is scored alike
        if ema is not None:
            sync_buffers(ema)
        evaluate = should_evaluate(i, n_epochs, cfg) and cfg.run.bench_eval != "none"   # eval_every: every epoch by default
        val_loss, val_loss_s, eval_s = None, 0.0, 0.0
        if evaluate:
            started = clock()
            val_loss = validate_epoch(eval_model, val_loader, criterion, cfg)
            val_loss_s = clock() - started
        # MRE sampling is expensive; its fixed-noise RNG scope restores both RNGs,
        # so changing its logging frequency does not change optimization draws.
        measure_mre = evaluate and (
            not (cfg.flow.gatr_native_stf or cfg.flow.gatr_harmonic_attn_lmax) or i == 0 or i+1 == n_epochs
            or (i+1) % cfg.flow.gatr_native_stf_eval_every == 0)
        if measure_mre:
            started = clock()
            err, cls = calculate_evaluation_metrics(eval_model, val_loader, cfg, return_classes=True)
            eval_s = clock() - started
            mre = np.median(err).__float__()
            macro = macro_metrics(err, cls) if cls is not None else None
            if TIMER.enabled and first_evaluation and is_main():
                emit(compiled_line(eval_model, "eval"))
            first_evaluation = False
        else:
            mre, macro = None, None

        metrics = {
            "train_loss": train_loss,
            "mre_evaluated": measure_mre,
            "learning_rate": scheduler.get_last_lr()[0],
            "gradient_norm": grad_norm(model),
            "epoch_time": time.time() - t0,
        }
        if val_loss is not None:
            metrics["val_loss"] = val_loss
        if mre is not None:
            metrics["median_rotation_error"] = mre
            metrics["acc@15"] = acc_at(err, 15)   # the share of validation images within 15 deg (primary metric on SYMSOL)
            metrics["acc@30"] = acc_at(err, 30)
        if macro is not None:
            metrics["class_mean_median_error"] = macro["class_mean_median_error"]
            for c, value in macro["class_medians"].items():
                metrics[f"median_error_class{c}"] = value
        if cfg.run.viz_every > 0 and (i + 1) % cfg.run.viz_every == 0:
            log_viz(model, val_loader, run, cfg, commit=False)   # joins this epoch's step instead of opening one
        if run is not None:
            run.log(metrics)
        scheduler.step()
        if is_main() and cfg.flow.gatr_native_stf:
            target = save_epoch_checkpoint(model, optimizer, scheduler, ema, cfg, i + 1,
                                           Path(os.environ.get("NATIVE_STF_CHECKPOINT_DIR", "/kaggle/working")))
            print(f"NATIVE_STF_CHECKPOINT epoch={i + 1} path={target}", flush=True)
        if is_main() and cfg.run.epoch_checkpoint:
            target = save_epoch_checkpoint(model, optimizer, scheduler, ema, cfg, i + 1, out_dir(cfg))
            print(f"EPOCH_CHECKPOINT epoch={i + 1} path={target} bytes={target.stat().st_size}", flush=True)
        if is_main():
            print(
                f"Training on {cfg.device} epoch {i + 1} / {n_epochs}. \n"
                f"Train loss {train_loss}, val loss {val_loss if evaluate else 'not evaluated (--eval_every)'}\n"
                + (f"Median rotation error {mre}, acc@15 {metrics['acc@15']:.4f}, acc@30 {metrics['acc@30']:.4f} "
                   f"({time.time() - t0:.0f}s)" if mre is not None
                   else f"MRE scheduled every "
                        f"{cfg.flow.gatr_native_stf_eval_every if evaluate else cfg.train.eval_every} epochs "
                        f"({time.time()-t0:.0f}s)")
            )
            if macro is not None:
                print(f"Class-mean median rotation error {macro['class_mean_median_error']}")
            log_offline_sync(run, cfg, step=i, metrics=metrics)
        longest_epoch = max(longest_epoch, time.time() - t0)
        if TIMER.enabled and is_main():
            emit(epoch_line(i + 1, train_s, val_loss_s, eval_s, clock() - epoch_start))
            emit(metrics_line(i + 1, train_loss, val_loss, mre))
        if TIMER.enabled and i == start:
            mark("epoch1")
            if is_main():
                emit(startup_line())
        if cfg.run.segment_hours and i + 1 < end:
            # Rank 0 decides and every rank follows, so all processes leave the loop at the same epoch.
            stop = torch.tensor([float(time.time() - session_start + longest_epoch > cfg.run.segment_hours * 3600)],
                                device=cfg.device)
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.broadcast(stop, src=0)
            if stop.item():
                end = i + 1
                break

    if end < n_epochs and not cfg.run.stop_final_eval:
        if is_main():
            print(f"SEGMENT_DONE: epochs {start + 1}..{end} of {n_epochs}; continue with --resume_from", flush=True)
        return None
    if cfg.run.bench_eval != "all":
        return eval_model                           # a timing run: no final evaluation, nothing that follows it
    if cfg.run.dataset == "pascal_highsym":
        # high-symmetry-PASCAL3D+: the whole validation set scored once, with the error of every image kept by
        # variant (engine/highsym_eval.py). The weights are saved first, so a session that dies in the evaluation
        # loses the evaluation only (--hs_eval_only repeats it).
        if is_main():
            target = out_dir(cfg) / f"{highsym_run_name(cfg)}.final.pth"
            torch.save({"model": eval_model.state_dict(), "config": cfg.to_dict()}, target)
            print(f"HS_CHECKPOINT {target}", flush=True)
        final_highsym_evaluation(eval_model, val_loader, cfg, run)
        return eval_model
    if cfg.data.pascal_sym and cfg.run.dataset == "pascal":
        # The symmetrised PASCAL3D+ study scores the whole held-out set, upright and rolled: far longer than an epoch
        # for the flows. The weights are saved first, so a session that dies here loses the evaluation only
        # (--sym_eval_only repeats it).
        if is_main():
            target = out_dir(cfg) / f"{run_name(cfg)}.pre_eval.pth"
            torch.save({"model": eval_model.state_dict(), "config": cfg.to_dict()}, target)
            print(f"SYM_CHECKPOINT {target}", flush=True)
        final_sym_evaluation(eval_model, cfg, run)
        return eval_model
    if cfg.data.symsol_shapes and cfg.data.ngon_eval_samples > 0:
        # N-gon benchmarks: the weights first (a session that dies in an evaluation keeps them), then the symmetry of
        # the predicted distribution per test shape (engine/ngon_eval.py), then the usual final evaluation.
        if is_main():
            from pose3d.engine.ngon_eval import ngon_evaluation
            target = out_dir(cfg) / f"{cfg.run.run_name or 'ngon'}.final.pth"
            torch.save({"model": eval_model.state_dict(), "config": cfg.to_dict()}, target)
            print(f"NGON_CHECKPOINT {target}", flush=True)
            ngon_evaluation(eval_model, cfg, run)
    final_evaluation(eval_model, val_loader, run, cfg, raw_model=model if ema is not None else None)
    log_viz(eval_model, val_loader, run, cfg, final=True, commit=True)
    # (not on the n-gon renders of --symsol_shapes: symsol_final_log_likelihood reads the SYMSOL files of symsol_set)
    if (cfg.run.dataset == "symsol" and hasattr(eval_model, "grid_logits") and is_main()
            and not cfg.data.symsol_shapes):
        from pose3d.engine.symsol_ll import symsol_final_log_likelihood
        symsol_final_log_likelihood(eval_model, cfg, run)
    return eval_model


PASCAL3D_CLASSES = ('aeroplane', 'bicycle', 'boat', 'bottle', 'bus', 'car', 'chair',
                    'diningtable', 'motorbike', 'sofa', 'train', 'tvmonitor')


def final_evaluation(model, val_loader, run, cfg, raw_model=None):
    '''Re-score the trained model with multi-sample prediction.

    Per-epoch metrics use a single draw so they stay cheap; a generative model
    deserves a proper mode estimate once, at the end.
    '''
    n_samples = cfg.eval_samples
    if n_samples <= 1:
        return None

    grid_only = cfg.data.symsol_grid_ll_only
    if grid_only:
        err, cls, metrics, macro, raw_model = None, None, {}, None, None
    else:
        err, cls = calculate_evaluation_metrics(model, val_loader, cfg, n_samples=n_samples,
                                                return_classes=True)
    metrics = metrics if grid_only else {
        "final_median_rotation_error": float(np.median(err)),
        "final_acc@15": acc_at(err, 15),
        "final_acc@30": acc_at(err, 30),
        "final_eval_samples": n_samples,
    }
    macro = macro_metrics(err, cls) if cls is not None else None
    dataset = getattr(val_loader, "dataset", None)
    world = 1
    if is_distributed() and isinstance(dataset, torch.utils.data.Subset):
        # DDP: the loader holds this rank's strided shard of the test set (datasets/pascal.create_dataloaders) and the
        # joined errors come rank by rank; the roll hold-out report below needs the whole set in the dataset's order.
        dataset, world = dataset.dataset, cfg.world_size
    if err is not None and getattr(dataset, "d_min", None) is not None:
        # Roll hold-out (datasets/symsol_roll.py): error per d_min bin, one EQB_RESULT JSON line in the log, and the
        # per-view errors saved next to the checkpoint. Every rank walks through this block (the roll curve's
        # evaluations join the ranks); rank 0 prints and saves.
        import json
        from pose3d.datasets.symsol_roll import binned_report, format_report, unshard
        if len(err) != len(dataset.d_min):
            raise RuntimeError(f"{len(err)} errors for {len(dataset.d_min)} test views: the per-view order is lost")
        err, cls = unshard(err, world), unshard(cls, world)
        rep = binned_report(err, cls, dataset.d_min, list(dataset.shapes))
        if is_main():
            print("Roll hold-out: error by d_min bin (deg; ood = d_min > 20)\n" + format_report(rep), flush=True)
            print("EQB_RESULT " + json.dumps(dict(run_name=cfg.run.run_name, seed=cfg.run.seed,
                                                   roll_max=cfg.data.symsol_roll_max, report=rep)), flush=True)
            out_dir = Path(os.environ.get("EQB_OUT_DIR", "."))
            np.savez_compressed(out_dir / f"eqb_{cfg.run.run_name}.npz", err=np.asarray(err), cls=np.asarray(cls),
                                d_min=dataset.d_min, roll=dataset.roll)
        for key in ("all/ood", "all/0-5", "all/all"):
            if key in rep:
                metrics[f"eqb_{key.replace('/', '_')}_median"] = rep[key]["median"]
                metrics[f"eqb_{key.replace('/', '_')}_acc15"] = rep[key]["acc15"]
        if os.environ.get("EQB_ROLL_CURVE", "1") != "0":
            # Synthetic roll curve (datasets/symsol_roll.py): in-distribution views rolled by 0..345 deg.
            from pose3d.datasets.symsol_roll import ROLL_CURVE_ANGLES, RolledViews, roll_curve_indices
            idx = roll_curve_indices(dataset, per_shape=int(os.environ.get("EQB_ROLL_CURVE_VIEWS", "100")))
            cls_idx = np.asarray(cls)[idx]
            curve = {}
            mine = idx[cfg.rank::world] if world > 1 else idx    # DDP: this rank's strided shard of the curve views
            for alpha in ROLL_CURVE_ANGLES:
                loader = torch.utils.data.DataLoader(RolledViews(dataset, mine, alpha), batch_size=val_loader.batch_size,
                                                     shuffle=False, num_workers=0)
                e = unshard(calculate_evaluation_metrics(model, loader, cfg, n_samples=n_samples), world)
                curve[alpha] = {name: float(np.median(e[cls_idx == c])) for c, name in enumerate(dataset.shapes)}
                curve[alpha]["all"] = float(np.median(e))
                if is_main():
                    print(f"roll curve alpha {alpha:3d}: " + " ".join(f"{k} {v:.2f}" for k, v in curve[alpha].items()),
                          flush=True)
            if is_main():
                print("EQB_ROLL_CURVE " + json.dumps(dict(run_name=cfg.run.run_name, seed=cfg.run.seed,
                                                           roll_max=cfg.data.symsol_roll_max, n_views=len(idx),
                                                           curve=curve)), flush=True)
    if macro is not None:
        # Macro (class-averaged) counterparts of the pooled numbers above; the median is the
        # published Pascal3D+ metric (mean of per-class medians), see per_class_median.
        metrics["final_class_mean_median_error"] = macro["class_mean_median_error"]
        metrics["final_class_mean_acc@15"] = macro["class_mean_acc@15"]
        metrics["final_class_mean_acc@30"] = macro["class_mean_acc@30"]
        for c, m in macro["class_medians"].items():
            metrics[f"final_median_error_class{c}"] = m
            metrics[f"final_acc@15_class{c}"] = macro["class_acc@15"][c]
            metrics[f"final_acc@30_class{c}"] = macro["class_acc@30"][c]
    # With --ema, the last iterate too, so one run shows what the averaging bought.
    if raw_model is not None:
        err_raw, cls_raw = calculate_evaluation_metrics(raw_model, val_loader, cfg, n_samples=n_samples,
                                                        return_classes=True)
        metrics["final_median_rotation_error_raw"] = float(np.median(err_raw))
        macro_raw = macro_metrics(err_raw, cls_raw) if cls_raw is not None else None
        if macro_raw is not None:
            metrics["final_class_mean_median_error_raw"] = macro_raw["class_mean_median_error"]

    if cfg.run.dataset in ("symsol", "symsol_points") and cfg.data.symsol_likelihood and not grid_only:
        # The SYMSOL metric (IPDF / Image2Sphere / Howell et al.): mean log-likelihood over each image's
        # equivalent poses, averaged per shape and then over shapes.
        d = cfg.data
        if hasattr(model, "grid_logits"):
            # A distribution over Image2Sphere's grid (I2SReal): read off the histogram, as upstream does.
            from pose3d.engine.grid_model_likelihood import grid_model_log_likelihood
            ll, ll_cls = grid_model_log_likelihood(model, val_loader, cfg.device, n_equivalents=d.symsol_ll_equivalents)
        else:
            try:
                ll, ll_cls = symsol_log_likelihood(model, val_loader, cfg.device, n_equivalents=d.symsol_ll_equivalents,
                                                   steps=d.symsol_ll_steps)
            except Exception:   # the rotation errors above and the checkpoint must survive a likelihood failure
                import traceback
                traceback.print_exc()
                print("SYMSOL log-likelihood failed (see the traceback above); final_log_likelihood is NaN")
                ll, ll_cls = np.full(1, np.nan), np.zeros(1, dtype=int)
        per_shape = {int(c): float(ll[ll_cls == c].mean()) for c in np.unique(ll_cls)}
        metrics["final_log_likelihood"] = float(np.mean(list(per_shape.values())))
        for c, v in per_shape.items():
            metrics[f"final_log_likelihood_class{c}"] = v
        if is_main():
            names = shape_names(cfg)
            print(f"SYMSOL log-likelihood (mean over shapes, uniform = {LOG_UNIFORM:.2f}): "
                  f"{metrics['final_log_likelihood']:.3f}  "
                  + "  ".join(f"{names[c]} {v:.3f}" for c, v in per_shape.items()))

    if (cfg.run.dataset == "symsol" and cfg.data.symsol_grid_ll_views > 0 and not hasattr(model, "grid_logits")
            and is_main()):
        # Image2Sphere's grid log-likelihood (the IPDF / I2S table metric) next to the exact ODE one above.
        from pose3d.engine.grid_likelihood import symsol_grid_log_likelihood
        d = cfg.data
        dataset = val_loader.dataset
        try:
            gll, gll_cls, n_rare = symsol_grid_log_likelihood(
                model, dataset, cfg.device,
                {int(c): d.symsol_grid_ll_samples for c in torch.unique(dataset.cls).tolist()},
                rec_level=d.symsol_grid_ll_rec_level, n_equivalents=d.symsol_ll_equivalents,
                ll_steps=d.symsol_ll_steps, max_per_class=d.symsol_grid_ll_views,
                chunk_samples=d.symsol_grid_ll_chunk)
            per_shape = {int(c): float(gll[gll_cls == c].mean()) for c in np.unique(gll_cls)}
            metrics["final_grid_log_likelihood"] = float(np.mean(list(per_shape.values())))
            metrics["final_grid_ll_rare_labels"] = int(n_rare)
            for c, v in per_shape.items():
                metrics[f"final_grid_log_likelihood_class{c}"] = v
            names = shape_names(cfg)
            print(f"SYMSOL grid log-likelihood (I2S grid, level {d.symsol_grid_ll_rec_level}, "
                  f"{d.symsol_grid_ll_views} views per shape): {metrics['final_grid_log_likelihood']:.3f}  "
                  + "  ".join(f"{names[c]} {v:.3f}" for c, v in per_shape.items()), flush=True)
        except Exception:
            import traceback
            traceback.print_exc()
            print("SYMSOL grid log-likelihood failed (see the traceback above)")

    if is_main() and not grid_only:
        print(
            f"Final evaluation with {n_samples} samples per image: "
            f"median rotation error {metrics['final_median_rotation_error']}, "
            f"acc@15 {metrics['final_acc@15']}, acc@30 {metrics['final_acc@30']}"
        )
        if macro is not None:
            print(
                f"Class-averaged (macro): mean of per-class medians "
                f"{macro['class_mean_median_error']}, acc@15 {macro['class_mean_acc@15']}, "
                f"acc@30 {macro['class_mean_acc@30']}"
            )
            if "final_median_rotation_error_raw" in metrics:
                print(f"Last iterate (no EMA): median {metrics['final_median_rotation_error_raw']}, "
                      f"class mean {metrics.get('final_class_mean_median_error_raw')}")
            print(f"{'class':>12} {'median':>8} {'acc@15':>8} {'acc@30':>8}")
            for c, m in macro["class_medians"].items():
                name = (PASCAL3D_CLASSES[c] if cfg.run.dataset in ("pascal", "pascal_highsym") and c < len(PASCAL3D_CLASSES)
                        else shape_names(cfg)[c] if cfg.run.dataset in ("symsol", "symsol_points")
                        else MODELNET10_CLASSES[c] if cfg.run.dataset.startswith("modelnet10") else str(c))
                print(f"{name:>12} {m:>8.2f} {macro['class_acc@15'][c]:>8.3f} {macro['class_acc@30'][c]:>8.3f}")
        log_offline_sync(run, cfg, step=cfg.train.n_epochs, metrics=metrics, final=True)
    if run is not None:
        run.summary.update(metrics)
    return metrics
