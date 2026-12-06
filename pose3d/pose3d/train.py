"""Training entry point: `python -m pose3d --path_to_datasets=... [flags]`."""
import os
import time

from pathlib import Path

import torch
from clifford.algebra.cliffordalgebra import CliffordAlgebra

from pose3d.config import Config, parse_args
from pose3d.datasets import create_dataloaders
from pose3d.engine import distributed, timing
from pose3d.engine.checkpoint import form_checkpoint, get_available_device, load_checkpoint
from pose3d.engine.losses import build_criterion
from pose3d.engine.metrics import calculate_evaluation_metrics
from pose3d.engine.tracking import (
    wandb_create_run,
    wandb_finish_run,
    wandb_log_artifact,
    wandb_log_code,
)
from pose3d.engine.trainer import train
from pose3d.models import build_model


def make_algebra(algebra_dim: int = 3) -> CliffordAlgebra:
    algebra_dim = int(algebra_dim)
    if algebra_dim > 6:
        print(
            f"Warning: algebra_dim={algebra_dim} gives mv_dim={2 ** algebra_dim}. "
            "This can significantly increase memory usage and runtime."
        )
    return CliffordAlgebra(tuple([1] * algebra_dim))


def build_optimizer(model, cfg: Config):
    """One optimiser; optional parameter groups with their own learning rate (both off by default):
    FlowConfig.gatr_cos_lr_mult (the attention log-temperatures) and TrainConfig.backbone_lr_mult (the image backbone)."""
    params = model.parameters()
    mult, backbone_mult = cfg.flow.gatr_cos_lr_mult, cfg.train.backbone_lr_mult
    if mult != 1.0 or backbone_mult != 1.0:
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        temps = [p for n, p in named if n.endswith("log_scale")] if mult != 1.0 else []
        backbone = ([p for n, p in named if "backbone." in n and not n.endswith("log_scale")]
                    if backbone_mult != 1.0 else [])
        ids = {id(p) for p in temps + backbone}
        params = [{"params": [p for p in model.parameters() if id(p) not in ids]}]
        if temps:
            params.append({"params": temps, "lr": cfg.effective_lr * mult})
            print(f"gatr_cos_lr_mult {mult}: {len(temps)} log-temperature tensors at lr {cfg.effective_lr * mult:.3g}")
        if backbone:
            params.append({"params": backbone, "lr": cfg.effective_lr * backbone_mult})
            print(f"backbone_lr_mult {backbone_mult}: {len(backbone)} backbone tensors at lr "
                  f"{cfg.effective_lr * backbone_mult:.3g}")
        elif backbone_mult != 1.0:
            raise ValueError("--backbone_lr_mult: the model has no trainable parameters under a module named 'backbone'")
    if cfg.train.optimizer == "sgd":
        return torch.optim.SGD(params, lr=cfg.effective_lr, momentum=cfg.train.momentum,
                               nesterov=cfg.train.nesterov)
    return torch.optim.AdamW(params, lr=cfg.effective_lr)


def build_scheduler(optimizer, cfg: Config):
    """Linear warmup for `warmup_epochs`, then cosine decay to 5% of the base lr, or (lr_schedule=step)
    a factor lr_step_gamma every lr_step_epochs epochs."""
    warmup_epochs = cfg.train.warmup_epochs
    cosine_epochs = cfg.train.n_epochs - warmup_epochs

    if cfg.train.lr_schedule == "step":
        cosine = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.train.lr_step_epochs,
                                                 gamma=cfg.train.lr_step_gamma)
    else:
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=cosine_epochs,
            eta_min=cfg.effective_lr * 0.05,
        )
    if warmup_epochs <= 0:
        return cosine

    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_epochs],
    )


def log_model_size(model, run, model_cfg):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {trainable:,}")
    for name in ("condition_head", "vector_field", "stf_tower"):
        if getattr(model, name, None) is not None:
            print(f"  {name}: {sum(p.numel() for p in getattr(model, name).parameters()):,}")
    if getattr(model, "stf_tower", None) is not None:
        from pose3d.models.stf_track import log_stf_summary
        print(log_stf_summary(model.stf_tower.lmax, model.stf_tower.channels))

    if run is not None:
        sizes = {"trainable_params": trainable, "world_size": model_cfg.world_size,
                 "per_gpu_batch_size": model_cfg.per_gpu_batch_size,
                 "effective_lr": model_cfg.effective_lr}
        if getattr(model, "adapter", None) is not None:
            sizes["params_excluding_backbone"] = sum(
                p.numel() for name, p in model.named_parameters()
                if not name.startswith("adapter.backbone.")
            )
        run.config.update(sizes, allow_val_change=True)


def instantiate(cfg: Config):
    train_loader, val_loader = create_dataloaders(cfg)
    print("Created Tralaloaders")
    if cfg.run.step_timing:
        timing.mark("data")

    algebra = make_algebra(cfg.model.algebra_dim)
    model = build_model(cfg, algebra)

    if cfg.device is None:
        cfg.device = get_available_device()
    model.to(cfg.device)
    model = distributed.convert_sync_bn(model, cfg)
    if cfg.run.step_timing:
        timing.mark("model")

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    criterion = build_criterion(cfg)

    run = None
    if distributed.is_main():
        print(cfg)
        run = wandb_create_run(cfg)
        print("W&B logging set up completed")
        log_model_size(model, run, cfg)

    return train_loader, val_loader, model, optimizer, scheduler, criterion, run


def highsym_eval_only(model, val_loader, cfg, run):
    """--hs_eval_only: the final evaluation of a run on high-symmetry-PASCAL3D+ from the weights it saved before its
    own (<run_name>.final.pth), without training."""
    from pose3d.engine.highsym_eval import final_highsym_evaluation

    if cfg.run.dataset != "pascal_highsym" or not cfg.run.path_to_checkpoint:
        raise ValueError("--hs_eval_only needs --dataset pascal_highsym and --path_to_checkpoint")
    state = torch.load(cfg.run.path_to_checkpoint, map_location=cfg.device, weights_only=False)
    model.load_state_dict(state["model"])
    print(f"HS_EVAL_ONLY: weights from {cfg.run.path_to_checkpoint}", flush=True)
    return final_highsym_evaluation(model, val_loader, cfg, run)


def main(argv=None):
    # --step_timing's start-up clock: set by the first process, so the --ddp ranks (re-executed through torchrun with
    # this environment) count from it too.
    os.environ.setdefault("POSE3D_T0", str(time.time()))
    cfg = parse_args(argv)
    distributed.maybe_relaunch(cfg, argv)   # with --ddp on several GPUs this becomes torchrun
    if cfg.run.step_timing:
        timing.mark("rank_main")
    # POSE3D_STACKDUMP=<s>: every rank prints all thread stacks every <s> seconds until the model is built (to locate a
    # start-up hang from the Kaggle log), then once more 20 min later in case the first batches hang.
    dump = int(os.environ.get('POSE3D_STACKDUMP', '0'))
    if dump:
        import faulthandler
        faulthandler.dump_traceback_later(dump, repeat=True)

    torch.backends.cudnn.benchmark = True
    distributed.setup(cfg)
    distributed.seed_everything(cfg)
    if cfg.run.step_timing:
        timing.configure(cfg.run.step_timing, cfg.device)

    train_loader, val_loader, model, optimizer, scheduler, criterion, run = instantiate(cfg)
    if cfg.run.step_timing:
        timing.instrument(model)
    if dump:
        faulthandler.cancel_dump_traceback_later()
        faulthandler.dump_traceback_later(1200, repeat=False)
        print(f"[rank {cfg.rank}] model built, loaders ready", flush=True)

    if cfg.run.hs_modes_only:
        from pose3d.engine.highsym_modes import modes_evaluation
        if cfg.run.dataset != "pascal_highsym" or not cfg.run.path_to_checkpoint:
            raise ValueError("--hs_modes_only needs --dataset pascal_highsym and --path_to_checkpoint")
        state = torch.load(cfg.run.path_to_checkpoint, map_location=cfg.device, weights_only=False)
        model.load_state_dict(state["model"])
        print(f"HS_MODES_ONLY: weights from {cfg.run.path_to_checkpoint}", flush=True)
        modes_evaluation(model, cfg, run)
        wandb_finish_run(run)
        distributed.cleanup()
        return

    if cfg.run.hs_eval_only:
        highsym_eval_only(model, val_loader, cfg, run)
        wandb_finish_run(run)
        distributed.cleanup()
        return

    if cfg.run.sym_eval_only:
        # Only the final evaluation of a --pascal_sym run, from the weights it saved before its own.
        from pose3d.engine.sym_eval import final_sym_evaluation
        if not cfg.data.pascal_sym or not cfg.run.path_to_checkpoint:
            raise ValueError("--sym_eval_only needs --pascal_sym and --path_to_checkpoint")
        state = torch.load(cfg.run.path_to_checkpoint, map_location=cfg.device, weights_only=False)
        model.load_state_dict(state["model"])
        print(f"SYM_EVAL_ONLY: weights from {cfg.run.path_to_checkpoint}", flush=True)
        final_sym_evaluation(model, cfg, run)
        wandb_finish_run(run)
        distributed.cleanup()
        return

    path = cfg.run.path_to_checkpoint
    if path is not None:
        try:
            load_checkpoint(model, optimizer, scheduler, path, cfg.device)
            print("Checkpoint successfully loaded. Starting evaluation")
            errors = calculate_evaluation_metrics(model, val_loader, cfg)
            if distributed.is_main():
                torch.save(torch.tensor(errors), "res.pth")
        except Exception as e:
            print(f"Failed to load checkpoint. Starting from scratch. Error: {e}")

    wandb_log_code(run, Path("."))
    torch.cuda.empty_cache()
    # With --ema the averaged copy is the model that was scored, so it is what gets saved.
    model = train(model, train_loader, val_loader, optimizer, scheduler, criterion, run, cfg)

    if model is not None and cfg.run.save_checkpoint and not cfg.run.sanity_check and distributed.is_main():
        checkpoint_path = form_checkpoint(model, optimizer, scheduler, cfg)
        wandb_log_artifact(run, checkpoint_path, artifact_type="checkpoint")
    wandb_finish_run(run)
    distributed.cleanup()


if __name__ == "__main__":
    main()
