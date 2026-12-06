"""Experiment configuration: the single place that decides what a default run is.

The defaults reproduce the best run, `clifford_flow_gatr_warp_synth_ema_b64` (Kaggle kernel
`syfry5suvzovvakmuj/clifford-gatr-ema-b64-rtx`, one RTX Pro 6000): 8.95 deg mean of per-class
median rotation errors on Pascal3D+ (the published metric), 7.85 deg median over all test images.
`--model=clifford_flow`, pretrained ResNet-101, no ConvAdapter (the pooled backbone vector is
reshaped straight into 256 multivectors), a Clifford MLP condition head 88 wide
(`flow_hidden_dim=88`) feeding a GATr vector field (`vector_field=gatr`), `n_cond_mv=64`,
`n_time_samples=8`, trained on Image2Sphere's data (real images with `use_warp` augmentation +
RenderForCNN renders, `use_synth`), global batch 64 with lr 1e-4 scaled by sqrt(64/32), 100
epochs, EMA weights (`ema`), seeded validation noise (`fixed_val_noise`), 32-sample medoid
evaluation with 20 Euler steps. The training data is read from the Kaggle dataset
`syfry5suvzovvakmuj/pascal3d-synth-pack`, picked up automatically when mounted (SYNTH_PACK_DIRS);
without it, use_warp / use_synth fall back to the image files and need the RenderForCNN download.
DDP over every visible GPU and the pre-built Pascal3D tensors are on by default too; they speed
a run up and leave the recipe's hyperparameters alone. So are three speed options of the model:
`gatr_dense_linear` and `gatr_compile` compute the same function, `backbone_bf16` runs the ResNet
under bf16. With all three the recipe trains in 3.2 h instead of 6.1 h on one RTX Pro 6000 and
scored 7.88 deg median / 9.28 deg class-mean with `--seed 1` (kernel
`avgurpetrovich/gatr-fast-full-b`); without bf16 the same seed gave 7.83 / 9.20, so the gap to
the unseeded 8.95 is the seed, not bf16 (USAGE.md).

The previous reference recipe, W&B `mnpsfhmd` (9.63 deg median over all test images), is the same
model with the Clifford MLP vector field on real images only:
`--vector_field clifford --no-use_warp --no-use_synth --no-ema --no-fixed_val_noise
--batch_size 32 --lr_scaling none`. (Before it: `6te3pvqa`, 9.46 deg with the ConvAdapter,
`--conv_adapter --flow_hidden_dim 32`; and `k5sblpo8`, 10.25 deg with ResNet-50.)

Experiment workflow (see the root README and the idea board in pose3d/README.md):

* A change that is proven better on Pascal3D+ is adopted with its flag set to True in
  `Features` below (or, for numeric options, its value becomes the default).
* A change that is not proven yet lands with its flag False, so `main` stays the
  reference recipe and the experiment stays one `--flag` away.
* A change that turned out worse is not added; it is written up in a report.

Every field below is also a command-line flag of the same name (`--use_warp`,
`--no-medoid_eval`, `--n_cond_mv 32`, ...). Sections only group them; flag names are
globally unique.
"""

from __future__ import annotations

import argparse
import dataclasses
import pathlib
from dataclasses import dataclass, field
from typing import Any, List, Literal, Optional, Tuple, Union, get_args, get_origin, get_type_hints

ModelName = Literal[
    "clifford_flow",   # the main line: conditional flow matching on Spin(3) rotors
    "mlp_flow",        # non-equivariant flow-matching baseline
    "dit_flow",        # non-equivariant flow matching with a DiT (transformer) denoiser
    "i2s_real",        # published Image2Sphere, adapted to this harness
    "wignerd",         # Lee & Cho 2024 (arXiv 2411.00543): Image2Sphere trunk regressing Wigner-D coefficients
    "i2s",             # in-repo I2S with a GA head (average-pooled features)
    "ga_i2s",          # in-repo I2S with the GA pixel encoder
    "tralalero",       # direct regression with a GA head
    "mlp",             # direct regression with a linear head
    "i2s_backbone",    # ResNet/ConvNeXt + conv adapter + GA head (teammates' line)
    "i2s_resnet",      # alias of i2s_backbone, kept for old command lines
    "i2s_conv_resnet",   # conv_adapter branch: adapters + ResNet-50
    "i2s_conv_convnext",  # conv_adapter branch: adapters + ConvNeXt
    "ipdf_resnet",     # Clifford implicit PDF over rotor-rotated features
    "vit_baseline",    # ViT / Depth-Anything hidden states + pooling head
    "image2pcd",       # Depth-Anything features, direct regression (I2P)
    "image2pcd_pointnet",      # Depth-Anything point cloud + PointNet regression (I2PPointNet)
    "image2pcd_late_fusion",   # Depth-Anything hidden states + point stream, late fusion (I2PLateFusion)
    "image2pcd_ipdf",  # Depth-Anything features, implicit PDF (I2P_IPDF)
    "dummynet",        # point-cloud debugging model (ModelNet10 stub)
]
EncoderName = Literal[
    "resnet", "resnet50", "resnet101", "depth_anything", "ga", "ga_canonical",
    "convnext_tiny", "convnext_small", "convnext_base", "convnext_large",
]
LossName = Literal["mse", "mse_ortho", "geodesic", "prob", "rotor", "mv_rotor"]


@dataclass
class RunConfig:
    """Where the data is, how the run is named and logged."""

    path_to_datasets: str = field(default="", metadata={"required": True})
    # modelnet10_points: ModelNet10-SO(3)'s objects and split with a point cloud as input instead of an image
    # (datasets/modelnet_points.py); needs cond_tokens=points / pointsphere, or --model dit_flow.
    # symsol_points: SYMSOL I's five shapes as point clouds, generated (datasets/symsol_points.py); uses
    # symsol_train_views / symsol_test_views per shape and points_n.
    # pascal_highsym: the high-symmetry PASCAL3D+ (tools/high_sym, datasets/pascal_highsym.py), read from highsym_dir.
    dataset: Literal["pascal", "dummynet", "modelnet10", "symsol", "modelnet10_points", "symsol_points",
                     "pascal_highsym"] = "pascal"
    platform: Literal["kaggle", "colab"] = "kaggle"
    run_name: Optional[str] = None
    path_to_checkpoint: Optional[str] = None   # evaluate this checkpoint before training
    # --pascal_sym only: load --path_to_checkpoint (the <run_name>.pre_eval.pth a run writes before its final
    # evaluation), run that final evaluation (engine/sym_eval.py) and exit without training.
    sym_eval_only: bool = False
    # --dataset pascal_highsym only: load --path_to_checkpoint (the <run_name>.final.pth a run writes before its final
    # evaluation), run that final evaluation (engine/highsym_eval.py) and exit without training.
    hs_eval_only: bool = False
    # --dataset pascal_highsym only: load --path_to_checkpoint and run the mode evaluation (engine/highsym_modes.py):
    # the whole predicted distribution on the images of symmetric models, written to <run_name>.hs_modes.npz.
    hs_modes_only: bool = False
    hs_modes_samples: int = 64     # rotations kept per image by --hs_modes_only
    hs_modes_train: int = 300      # training images of axially symmetric bottles per variant (memorisation check)
    # Continue an interrupted run from its per-epoch checkpoint (<run_name>.latest.pth: model, optimizer, scheduler,
    # EMA and the next epoch): training resumes at that epoch with the same schedule.
    resume_from: Optional[str] = None
    # Save the per-epoch checkpoint (<run_name>.latest.pth) after every epoch, not only when a session ends. Needs --run_name.
    epoch_checkpoint: bool = False
    # Time every this many-th step of an epoch after its first five (engine/timing.py), synchronised part by part (data
    # wait, transfer, backbone, head, backward, optimizer), and the evaluation batches likewise: a STEP_TIMING line per
    # epoch and an EVAL_TIMING line per evaluation (medians, rank 0), STARTUP (seconds to each start-up stage) after
    # the first epoch, COMPILED (the torch.compile'd modules) at three points. 0: off, nothing synchronised.
    step_timing: int = 0
    # End every training epoch after this many steps (short timing runs; the evaluations run as usual). 0: off.
    bench_steps: int = 0
    # How much evaluation a (timing) run does. all: as always. monitor: the per-epoch evaluations run, the final
    # evaluation and all that follows it (final_sym_evaluation, the final viz, the SYMSOL likelihood) are skipped
    # and train returns the model. none: no evaluation on any epoch either.
    bench_eval: Literal["all", "monitor", "none"] = "all"
    # --dataset pascal_highsym only (other datasets ignore it): keep the first this many validation images of each
    # variant (short timing runs). 0: the whole validation set.
    bench_eval_images: int = 0
    # End this session after this epoch (a planned segment of a run longer than one Kaggle session), saving the
    # per-epoch checkpoint; the next session continues with --resume_from. 0: train to n_epochs.
    stop_after_epoch: int = 0
    # With stop_after_epoch < n_epochs: run the final evaluation (for the n-gon data: the .final.pth weights and the
    # NGON lines per test shape) on the model as it is after that epoch, instead of ending with SEGMENT_DONE. This is
    # the short screening run of reports/gatr_ood_fix.md: the first epochs of the full run, same learning-rate schedule,
    # scored like a finished run. Off: stop_after_epoch behaves as before.
    stop_final_eval: bool = False
    # Also end the session (after saving the per-epoch checkpoint) once another epoch would no longer fit in this many
    # hours since the start of training, so a run longer than Kaggle's 12-hour session ends between epochs instead of
    # being killed by Kaggle. The run continues with --resume_from. 0: off.
    segment_hours: float = 0.0
    sanity_check: bool = False                 # one tiny batch; no checkpoint saved
    save_checkpoint: bool = True
    wandb_project: str = "3D Pose Estimation"
    wandb_entity: str = "clifforders"
    wandb_group: Optional[str] = None
    # Log flow-trajectory visualizations to W&B (needs --run_name and a flow model): every viz_every epochs a predictions table
    # (image, true / predicted rotation, error, share of noise samples within 15 deg) and the paths-in-SO(3) figure for viz_images fixed
    # validation images, and after the last epoch also a film strip and an animation. See engine/flow_viz.py.
    log_viz: bool = False
    viz_every: int = 10          # 0: only after the last epoch
    viz_images: int = 6
    # Base seed for the run. None: torch's default. Under --ddp every rank adds its rank,
    # so the flow's (t, r0) noise differs between GPUs.
    seed: Optional[int] = None


@dataclass
class TrainConfig:
    n_epochs: int = 100
    warmup_epochs: int = 5
    # Validation loss and rotation error after the first epoch, the last one and every eval_every-th in between
    # (1: every epoch). The other epochs log the training loss only.
    eval_every: int = 1
    # GLOBAL batch: under --ddp each GPU sees batch_size // world_size, so the same value is
    # the same recipe on 1, 2 or 4 GPUs. 64 is the 8.95 deg recipe (32 before it).
    batch_size: int = 64
    lr: float = 1e-4
    # Rescale lr by (batch_size / lr_reference_batch): "linear" or "sqrt". "none" keeps lr
    # as given. The 8.95 deg recipe uses sqrt: 1e-4 * sqrt(64 / 32) = 1.41e-4.
    lr_scaling: Literal["none", "linear", "sqrt"] = "sqrt"
    lr_reference_batch: int = 32
    # mse: plain MSE on the matrix; mse_ortho: MSE + orthogonality penalty (teammates' default).
    loss: LossName = "mse"
    label_smoothing: float = 0.0   # only for loss=prob
    # Samples per image for the multi-sample evaluation run after the last epoch
    # (used when Features.medoid_eval is on).
    eval_samples: int = 32
    # Per-optimizer-step decay of Features.ema (0.999: ~1000-step horizon).
    ema_decay: float = 0.999
    # adamw (default, weight decay 0.01) or sgd (momentum, Nesterov, no weight decay): the
    # Image2Sphere / Howell et al. recipe is --optimizer sgd --lr 1e-3 --lr_scaling none
    # --lr_schedule step --warmup_epochs 0 --n_epochs 40 --no-ema (SGD + Nesterov 0.9, lr x0.1 every
    # 15 epochs, batch 64, 40 epochs).
    optimizer: Literal["adamw", "sgd"] = "adamw"
    momentum: float = 0.9
    nesterov: bool = True
    # cosine: warmup, then cosine decay to 5% of the base lr. step: warmup (if any), then x lr_step_gamma
    # every lr_step_epochs epochs.
    lr_schedule: Literal["cosine", "step"] = "cosine"
    lr_step_epochs: int = 15
    lr_step_gamma: float = 0.1
    # Global gradient-norm clip; 0 turns it off. 1.0 is part of the flow recipes; Image2Sphere trains unclipped,
    # and with SGD at lr 1e-3 the clip starves its updates (loss stuck near uniform after 40 epochs).
    grad_clip: float = 1.0
    # Learning-rate multiplier for the pretrained image backbone (every parameter under a module named `backbone`),
    # for any model: the backbone gets lr * backbone_lr_mult, heads and vector field keep lr; one schedule for both (the cosine
    # schedule's floor, 5 % of the base lr, is shared, so late in a run the ratio is above the multiplier).
    # 1.0: off (one learning rate, as before). A model-agnostic recipe option: when used in a comparison it must be
    # set identically for every model compared (CLAUDE.md 5.1, rule 6).
    backbone_lr_mult: float = 1.0


@dataclass
class Features:
    """Switches for modifications of the reference pipeline.

    True  = adopted: measurably better, part of the reference recipe.
    False = experimental: not proven yet, or an ablation kept for comparison.
    """

    # ---- adopted (True) ---------------------------------------------------------
    # ImageNet-initialised, fully fine-tuned backbone (scratch: 56.8 deg vs 10.25 deg).
    pretrained_backbone: bool = True
    # Preload Pascal3D tensors into RAM (infrastructure; same numbers, faster epochs).
    ram_memory: bool = True
    # Draw FlowConfig.n_time_samples (t, r0) pairs per image per step, sharing one
    # backbone pass (8 samples/image is part of the 10.25 deg recipe).
    time_sample_batching: bool = True
    # Score the final model with TrainConfig.eval_samples draws and take the geodesic
    # medoid instead of a single draw (32 samples is what the reported numbers use).
    medoid_eval: bool = True
    # Data-parallel training over every visible GPU (torch DistributedDataParallel; the run
    # relaunches itself under torchrun). With one GPU or CPU it changes nothing. batch_size stays
    # the global batch; BatchNorm statistics are per GPU unless --sync_bn. On Kaggle T4 x2 an
    # epoch took roughly 1.5-1.6x less than on one T4 (compared across runs). --no-ddp turns it off.
    ddp: bool = True
    # Reuse the pre-built Pascal3D tensors instead of decoding every image each session
    # (~34 min): when the Kaggle dataset `syfry5suvzovvakmuj/pascal3d-ram-cache` is mounted,
    # --ram_cache_dir is picked automatically (PRE_CACHE_DIRS). The tensors come from the same
    # InMemoryDataset build a normal run does (not bit-compared with a fresh build). With
    # nothing mounted, or with use_warp / use_synth / raw_cache / fisher_prior, the run builds
    # them as before. --no-pre_cache turns it off.
    pre_cache: bool = True
    # The next four were adopted together with vector_field=gatr and batch 64 (8.95 deg, see the
    # module docstring); their separate contributions are not measured.
    # Evaluate (every epoch and at the end) and save an exponential moving average of the
    # weights (TrainConfig.ema_decay; BatchNorm statistics averaged too) instead of the last
    # iterate. The final evaluation also scores the last iterate as final_*_raw.
    ema: bool = True
    # Draw the flow's validation noise from a fixed seed, so every evaluation of the same
    # weights gives the same numbers and epoch-to-epoch changes come from the weights only.
    # Training randomness is untouched (the generator state is restored afterwards).
    fixed_val_noise: bool = True
    # Pascal3D's own augmentation (flip / up-direction jitter / bbox jitter), as Image2Sphere.
    use_warp: bool = True
    # RenderForCNN synthetic training images, 3 per real image per epoch, as Image2Sphere
    # (from the synth pack, DataConfig.synth_pack_dir; otherwise a separate download, see max_synth).
    use_synth: bool = True
    # Run CliffordFlow's ResNet backbone under bf16 autocast (channels_last); the GA heads stay
    # fp32. 120 -> 80 ms per step with FlowConfig's gatr_dense_linear + gatr_compile on an RTX Pro
    # 6000; a full run scored the same as fp32 (module docstring). GPUs without native bf16
    # (before sm_80, e.g. T4) run the backbone in fp32 anyway.
    backbone_bf16: bool = True
    # The speed options of the models without GATr (dit_flow, i2s_real, wignerd), off by default so their existing
    # recipes are untouched. torch_compile: torch.compile on DiT's vector field and condition head, and on the
    # ResNet encoder of i2s_real / wignerd (the e3nn head stays eager), AND the backbone autocast for these three
    # models: bf16 where it is native (backbone_bf16, as CliffordFlow), see backbone_fp16_fallback for the rest.
    # CliffordFlow ignores torch_compile (its GATr modules have FlowConfig.gatr_compile).
    torch_compile: bool = False
    # On a CUDA GPU without native bf16 (before sm_80: T4, P100) run the backbone under fp16 autocast instead of
    # fp32 (the trainer's GradScaler is on in that case, as in fp32). Read by CliffordFlow always, by the other three
    # models with torch_compile. Not yet timed on such a GPU: off in every recipe.
    backbone_fp16_fallback: bool = False
    # With torch_compile on dit_flow, i2s_real, wignerd: keep the backbone autocast and do not compile. Does nothing
    # without torch_compile; CliffordFlow does not read it.
    autocast_only: bool = False

    # ---- experimental (False) ---------------------------------------------------
    # With ram_memory, cache the file reads instead of augmented crops so use_warp stays
    # random per access.
    raw_cache: bool = False
    # Freeze the backbone and train only the heads.
    freeze_encoder: bool = False
    # Swap CliffordFlow's two GA heads for parameter-matched plain MLPs (43.7 deg: a
    # comparison showing the GA layers matter, not a candidate improvement).
    mlp_heads: bool = False
    # Draw the flow's source rotor r0 from a pretrained matrix Fisher head instead of the
    # uniform distribution (needs FlowConfig.fisher_checkpoint). Unfinished run only.
    fisher_prior: bool = False


@dataclass
class DataConfig:
    multiprocessing: bool = False   # spawn workers while filling the RAM cache
    max_synth: int = 0              # cap on the synthetic pool with use_synth (0 keeps all)
    cache_draws: int = 1            # augmented passes cached with ram_memory + use_warp
    # DataLoader workers per process. None: 2 (4 with raw_cache) split across GPUs, at least 1.
    num_workers: Optional[int] = None
    # Reuse the tensors ram_memory builds instead of decoding every image each session.
    ram_cache_dir: Optional[str] = None        # read pascal_{train,val}.pt from here
    ram_cache_save_dir: Optional[str] = None   # write them here after a normal build
    # Image2Sphere's training data held in RAM (Kaggle dataset `syfry5suvzovvakmuj/pascal3d-synth-pack`:
    # the real train images + 2.38M re-rendered RenderForCNN images, see datasets/packed.py). With
    # use_warp / use_synth the train set is read from here and augmented per access; picked
    # automatically when mounted (SYNTH_PACK_DIRS).
    synth_pack_dir: Optional[str] = None
    # Draw synthetic images with the pack's importance weights (restores the PASCAL3D+ viewpoint
    # distribution after the ShapeNet-v2 azimuth relabel). Off: uniform draws, as Image2Sphere.
    synth_pack_weights: bool = False
    # --dataset pascal_highsym: the directory built by tools/high_sym (index.npy + images.bin).
    highsym_dir: Optional[str] = None
    # "gpu": decode the images once and keep them on the GPU as uint8 instead of decoding per access.
    highsym_preload: Literal["none", "gpu"] = "none"
    # Reuse the decoded images of highsym_preload between sessions: read from / write to this directory.
    highsym_preload_dir: Optional[str] = None
    # The symmetrised PASCAL3D+ study (datasets/pascal_sym.py, docs/superpowers/specs/2026-11-23-pascal-sym-10pct-design.md).
    # pascal_sym: train on a stratified pascal_train_fraction of the real pack (seed pascal_split_seed),
    # pascal_views_per_epoch views per epoch; the rest of the pack plus PASCAL3D+ val is the validation set of the
    # final evaluation (engine/sym_eval.py), PASCAL3D+ val alone the per-epoch monitor. Needs --no-use_warp
    # --no-use_synth and the pack (synth_pack_dir). Crops are framed by the box's circumscribed circle.
    pascal_sym: bool = False
    # none: upright crops (the control arm). uniform: a fresh uniform in-plane roll at every training read, one fixed
    # angle per image in the monitor set.
    pascal_roll: Literal["none", "uniform"] = "none"
    pascal_train_fraction: float = 0.1
    pascal_views_per_epoch: int = 22500
    pascal_split_seed: int = 0
    # disc: show every crop through the largest disc about its centre that stays inside the photograph, so that no
    # straight photo border gives the roll away (pascal_sym.aperture_radius). none: the plain square crop.
    pascal_aperture: Literal["none", "disc"] = "none"
    # --dataset symsol: which shape subset (datasets/symsol.py SHAPE_SETS).
    # 1: the standard 5-shape benchmark (tet, cube, icosa, cone, cyl). 2/3/4: the single-shape
    # near-symmetric variants (sphereX/cylO/tetX).
    symsol_set: int = 1
    # First views per shape kept from the train / test split (None: all 45,000 / 5,000). Howell et al.'s
    # "10 % of the training data" is --symsol_train_views 4500.
    symsol_train_views: Optional[int] = None
    symsol_test_views: Optional[int] = None
    # Final grid log-likelihood of the wignerd head (engine/symsol_ll.py): test views per shape.
    symsol_ll_views: int = 5000
    # Final SYMSOL log-likelihood (engine/likelihood.py): equivalents scored per test image, ODE steps.
    points_n: int = 256              # modelnet10_points: points per cloud (a fresh subset at every training read)
    points_test_rotations: int = 4   # modelnet10_points: fixed test poses per model (ModelNet10-SO(3): 4 views)
    points_repeats: int = 1          # modelnet10_points / symsol_points: draws (poses) per model per epoch
    points_fixed_train: bool = False  # symsol_points: a fixed training set (symsol_train_views clouds per shape)
    # Score the SYMSOL log-likelihood at the end of a flow run. Off: the final evaluation reports only the
    # rotation errors (acc@15 as the primary metric, the median error as the auxiliary one); the ODE
    # likelihood of a flow is not the quantity the IPDF / Image2Sphere papers report, so it is not compared.
    symsol_likelihood: bool = True
    symsol_ll_equivalents: int = 8
    symsol_ll_steps: int = 50
    # Image2Sphere's grid log-likelihood (engine/grid_likelihood.py): the flow's P(cell) on the level-5 HEALPix grid
    # of SO(3) (2,359,296 rotations, ~1.9 deg apart), estimated from `symsol_grid_ll_samples` flow samples per image;
    # a cell with too few hits is scored by the exact density times the cell volume, capped by the count's bound.
    # This is the number the IPDF / I2S tables report. `symsol_grid_ll_views` test views per shape are scored
    # (0 = off; the first ones, so every run scores the same images).
    symsol_grid_ll_views: int = 0
    symsol_grid_ll_samples: int = 512
    symsol_grid_ll_rec_level: int = 5
    # Poses pushed through the flow at once in the grid log-likelihood (images per batch = chunk // samples).
    # The native STF field needs ~45 GB at 65536; 8192 keeps it near 6 GB.
    symsol_grid_ll_chunk: int = 65536
    # Final evaluation computes the grid log-likelihood only (no multi-sample errors, no ODE likelihood): used with
    # --resume_from on a finished run's checkpoint (whose next_epoch = n_epochs, so no training happens).
    symsol_grid_ll_only: bool = False
    # Flow each training R0 to the nearest of the image's equivalent poses instead of a random one. With a random
    # equivalent the targets of a cube (24 copies) or icosahedron (60) cancel until late in the flow, so "v = 0"
    # is nearly optimal for them; both flows learned the cone and cylinder and switched the polyhedra off (P1 all
    # three, DiT the icosahedron), see reports. With a uniform R0 every equivalent is still chosen equally often,
    # so the flow learns the same symmetric distribution and the likelihood is unchanged in meaning.
    symsol_nearest_coupling: bool = False
    # N-gon benchmarks (datasets/ngon.py, reports/ngon_benchmarks.md). symsol_shapes: comma-separated shapes to train on
    # (e.g. "pyr3,pyr4,pyr5,pyr6,pyr8"); set, it replaces symsol_set and reads <path_to_datasets>/<symsol_dir>/{train,test}/
    # <shape>.npz. symsol_test_shapes: the shapes to test on, which may differ from the training shapes (unseen n);
    # empty: the training shapes. symsol_max_tilt: keep only views whose tilt (angle between the object axis and the
    # optical axis) is at most this many degrees, in both splits; None: all views of the files.
    symsol_dir: str = "ngon_bottom"
    symsol_shapes: str = ""
    symsol_test_shapes: str = ""
    symsol_max_tilt: Optional[float] = None
    # n-gon sets only, a DIAGNOSTIC (reports/gatr_ood_fix.md, run D2), not a method: every label (train and test) is
    # replaced by R Rz(ngon_label_turn degrees), i.e. the body frame is turned about the object axis. The C_n group commutes
    # with it, so the equivalent sets and every metric stay consistent; only the body-frame convention changes.
    ngon_label_turn: float = 0.0
    # N-gon final evaluation (engine/ngon_eval.py), run before the usual final evaluation when symsol_shapes is set:
    # ngon_eval_samples rotations drawn per test image (0: skip it) for the twist spectrum and the mode shares, on the
    # first ngon_eval_views test images of every test shape, ngon_eval_batch images per forward pass.
    ngon_eval_samples: int = 32
    ngon_eval_views: int = 100
    ngon_eval_batch: int = 16
    # Roll hold-out (equivariance benchmark, datasets/symsol_roll.py, reports/equivariance_benchmark.md): train only on
    # the views whose camera roll (azimuth of the symmetry axis in the image) lies in [-symsol_roll_max, symsol_roll_max]
    # degrees; test on the whole test set, each view labelled with d_min, its SO(3)/G distance to the nearest training
    # view. The final evaluation then reports the error per d_min bin (EQB_RESULT line). Cone and cylinder only
    # (--symsol_set 5). None: off.
    symsol_roll_max: Optional[float] = None


@dataclass
class DistConfig:
    """Options for Features.ddp."""

    num_gpus: Optional[int] = None   # None: every visible GPU
    sync_bn: bool = False            # SyncBatchNorm instead of per-GPU BatchNorm statistics
    ddp_find_unused: bool = False    # only for models with parameters that get no gradient
    # NCCL peer-to-peer copies; off by default because Kaggle's T4 x2 can hang with it on.
    nccl_p2p: bool = False


@dataclass
class ModelConfig:
    name: ModelName = field(default="clifford_flow", metadata={"flag": "model"})
    encoder: EncoderName = "resnet101"  # "resnet" is an alias of resnet50; 6te3pvqa (9.46 deg) used resnet101
    # GA head widths of the other models; CliffordFlow uses FlowConfig.flow_hidden_dim.
    hidden_dim: List[int] = field(default_factory=lambda: [32])
    algebra_dim: int = 3                # Cl(algebra_dim); most GA paths need 3
    depth_anything_model: str = "depth-anything/Depth-Anything-V2-Base-hf"


@dataclass
class FlowConfig:
    """CliffordFlow options. Defaults are the reference recipe; the rest are ablations."""

    n_cond_mv: int = 64        # conditioning multivectors passed to the vector field
    n_time_samples: int = 8    # (t, r0) pairs per image (see Features.time_sample_batching)
    # Hidden widths of both GA heads (condition head and vector field). 88 refills the
    # parameter budget freed by dropping the ConvAdapter (1,292,217 non-backbone params).
    flow_hidden_dim: List[int] = field(default_factory=lambda: [88])
    # ConvAdapter pools to (adapter_grid x adapter_grid) multivectors. 9 -> 10.90 deg,
    # 7 -> 11.95 deg, 11 -> 11.31 deg (n=1 each, before the recipe fix; unconfirmed).
    adapter_grid: int = 16
    # Width of the adapter's first 1x1 conv. 96 -> 10.92 deg (unconfirmed).
    adapter_channels: int = 256
    # Hidden widths of the vector field alone (None: same as flow_hidden_dim). Paired with a
    # smaller adapter_grid this reallocates parameters; 10.49 deg (unconfirmed).
    vector_field_hidden_dim: Optional[List[int]] = None
    # Off: no ConvAdapter; the globally pooled backbone vector is reshaped into
    # backbone_channels / 8 multivectors (256 for ResNet) for the condition head, and
    # adapter_grid / adapter_channels are unused. 9.63 deg (mnpsfhmd) vs 9.46 with it
    # (6te3pvqa), n=1 each. --conv_adapter brings the adapter back.
    conv_adapter: bool = False
    # Denoiser network of the flow. "gatr" (reference recipe, 8.95 deg): the Geometric Algebra
    # Transformer (Brehmer et al. 2023) over the rotor, time and condition multivectors as tokens;
    # the condition head stays a Clifford MLP. Needs the GATr package (see models/gatr_denoiser.py).
    # "clifford": the CGENN-style Clifford MLP (the 9.63 deg recipe); the gatr_* options are
    # unused then.
    # "so3fourier": the image becomes C_f signals on SO(3) (Wigner coefficients up to so3f_lmax, image2sphere-style
    # lift + S2 -> SO(3) conv) and the velocity is read from them expressed around the pose hypothesis, exactly
    # equivariant to 90 deg turns and flips of the map (models/so3fourier_head.py). Needs cond_tokens=sphere,
    # condition_head=none, pose_tokens=rotor. Small (~0.25M after the backbone): s2 32 / so3 8 / hidden 44;
    # large (~1.1M): 64 / 16 / 124.
    # "rotorcorr" (GA-1): the same lift onto the hemisphere, no Fourier transforms; J template vectors p_j are
    # turned by the pose rotor (R p_j R~) and compared with the image's signal at the points, exp(<x_i, R p_j> - |p_j|),
    # `rc_hidden` correlations -> MLP (models/rotor_corr_head.py). Uses so3f_s2_channels / so3f_nside /
    # so3f_flip_symmetrize; needs cond_tokens=sphere, condition_head=none, pose_tokens=rotor.
    # Small (~0.25M after the backbone): s2 32 / templates 48 / hidden 103 (248,450).
    vector_field: Literal["clifford", "gatr", "so3fourier", "rotorcorr", "dit_geobias"] = "gatr"
    rc_templates: int = 48
    rc_hidden: int = 103
    rc_kappa: float = 10.0
    so3f_lmax: int = 6
    so3f_s2_channels: int = 32
    so3f_so3_channels: int = 8
    so3f_hidden: int = 44
    so3f_nside: int = 4
    so3f_flip_symmetrize: bool = True
    # False: the non-equivariant twin (same condition path, the read-out sees [c, R] instead of D(R)^T c).
    so3f_canonicalize: bool = True
    # Same choice for the condition head (backbone multivectors -> n_cond_mv condition
    # multivectors): "gatr" runs GATr over the backbone tokens plus n_cond_mv learned queries.
    # Shares the gatr_* sizes with the vector field. Not with mlp_heads or fisher_prior.
    # "none" (needs cond_tokens=so2): no condition head; the so2 head emits the n_cond_mv condition
    # multivectors itself and they go straight into the vector field.
    condition_head: Literal["clifford", "gatr", "none"] = "clifford"
    # How the backbone map becomes the condition head's 256 input multivectors. "pooled": global
    # average pool, then 8 consecutive channels are declared one multivector (the 8.95 deg
    # recipe), so the "vectors" do not rotate with the image. "so2": keep the 7x7 map, feature
    # channels stay scalars and the vector / bivector parts are feature-weighted sums of each
    # cell's in-plane direction from the image centre, plus a constant optical-axis (e3) token:
    # rotating the image by 90 deg rotates every token about e3 exactly (models/so2_head.py).
    # Without conv_adapter, fisher_prior. so2_channels = width of its first 1x1 conv.
    # "dircloud" (P1, reports/geometric_redesign.md): nothing is pooled; every cell of the 7x7 map is
    # its own GATr token, its fixed viewing direction as the vector part and dircloud_scalars
    # features as scalar channels, plus the e3 axis (models/dircloud_head.py). Needs
    # pose_tokens=frame_pin and condition_head=none.
    # "spherecloud": P1 with the SO(3)-Fourier head's sphere instead of the 7x7 cells: the 88 HEALPix hemisphere
    # points as vectors, their lifted signal (dircloud_scalars channels, not layer-normed) as scalars, plus e3
    # (models/dircloud_head.py, SphereCloudHead). Needs pose_tokens=frame_pin, condition_head=none.
    # "points" / "pointsphere" (dataset modelnet10_points): a point cloud instead of an image. "points": every point
    # is a GATr token (vector x_i, scalar |x_i|), with pose_tokens=frame_pin; "pointsphere": radial features of the
    # points as signals on the sphere -> the SO(3)-Fourier head (vector_field=so3fourier).
    # "pointcloud": the 8.95 recipe on points: condition_head=gatr compresses the cloud into n_cond_mv PGA tokens
    # (PointGATrEncoder: points as trivectors + centre vectors), vector_field=gatr reads [pose, those tokens],
    # pose_tokens=frame_pin.
    cond_tokens: Literal["pooled", "so2", "dircloud", "spherecloud", "sphere", "points", "pointsphere",
                         "pointcloud", "pointgatrsphere", "spheregatr"] = "pooled"   # sphere: so3fourier / rotorcorr
    dircloud_scalars: int = 64
    # With cond_tokens=spherecloud: HEALPix nside of the hemisphere the tokens sit on. 4: 88 points, at most 16 per
    # ring around the optical axis (azimuthal frequencies below 8); 8: 368 points, up to 32 per ring.
    dircloud_nside: int = 4
    # With cond_tokens=spherecloud and a ResNet: side of the feature map the tokens are lifted from. 7: the ResNet's
    # own map at 224 px. 14: its last stage runs at stride 1 with dilation 2 (models/encoders.dilate_last_stage; the
    # pretrained weights are kept), so the map is 14x14 and the lift's Gaussian is narrowed in proportion.
    dircloud_grid: int = 7
    # Polar front end (models/polar_front.py; reports/equivariance_benchmark.md): the image is resampled on a polar grid
    # (polar_width / 4 radii x polar_width angles) and the ResNet pads the angle axis circularly, so an image roll is a
    # cyclic shift of the feature map (exact at multiples of 360 * 16 / polar_width degrees). With
    # cond_tokens=spherecloud the tokens are the cells of the (7, polar_width / 16) polar map (PolarCloudHead) instead
    # of the HEALPix lift; with --model wignerd the image -> sphere projection reads the same cells (PolarS2Projector).
    # The last ResNet stage runs dilated (stride 16). Off by default.
    polar_front: bool = False
    polar_width: int = 448
    # sin(beta) of the outermost cell direction is polar_coverage x its radius (r_max = 1, the inscribed circle).
    polar_coverage: float = 0.9
    # With cond_tokens=dircloud: also feed a constant image-up token (-e2). Breaks P1's exact 90 deg turn
    # symmetry, keeps the flip, and lets the head read in-plane orientation from the ResNet's channels
    # (models/dircloud_head.py; reports/symsol_p1_stall.md).
    dircloud_up_token: bool = False
    so2_channels: int = 128
    # With cond_tokens=so2: also feed a constant image-up token (-e2). Breaks the in-plane SO(2) on
    # purpose (Pascal3D photos are upright) so the model has an in-plane reference from step one;
    # without it v2 sat 17 epochs at ~100 deg before learning one from the image.
    so2_up_token: bool = False
    # With cond_tokens=so2: normalise the invariant and the directional slots separately (own gains),
    # so the directional ones do not start ~20x smaller and the conditioning is not invariant at init.
    so2_split_norm: bool = False
    # How the GATr vector field sees the current pose. "rotor": one rotor token, which GATr's
    # sandwich action conjugates (R -> G R G^T), unlike a camera rotation (R -> G R).
    # "frame": three vector tokens R e1, R e2, R e3, with the velocity read out in the camera
    # frame, so GATr's symmetry is the physical one. Pairs with cond_tokens=so2; GATr only.
    # "frame_ch": the same three vectors as three channels of ONE token, so geometric products inside
    # that token can combine the pose with image directions from the first block (with "frame" the
    # read-out token holds only R e1 and starts as a pose- and image-independent constant).
    # "frame_pin" (P1, with cond_tokens=dircloud): R e2, R e3 as vectors and R e1 as the bivector
    # (R e1) e123, the velocity read out as a bivector, so the flow is exactly equivariant to
    # 90 deg turns and left-right flips of the map (GATrCloudField in models/gatr_denoiser.py).
    pose_tokens: Literal["rotor", "frame", "frame_ch", "frame_pin"] = "rotor"
    # Native persistent Cartesian STF track, seeded from image cloud geometry.
    gatr_native_stf: bool = False
    gatr_native_stf_lmax: int = 6
    gatr_native_stf_channels: int = 8
    gatr_native_stf_eval_every: int = 5
    # ---- Options of the frame_pin GATr cloud fields (GATrCloudField, NativeSTFCloudField; spherecloud / dircloud /
    # points condition tokens). ALL OFF BY DEFAULT: without them the model is stock GATr. pose3d/USAGE.md, section
    # "GATr cloud-field attention and pose options", explains them and gives the exact champion recipe.
    # gatr_attention: the similarity inside GATr's self-attention.
    #   "dot"     stock GATr (default): PGA inner product + distance-aware term + scalar product (Brehmer et al. 2023).
    #   "cosdir"  optimist1938's scaled cosine attention (models/cos_attention.py): the multivector dot product is
    #             replaced by s_h * cos(angle between the queries' and keys' vector + bivector blades), s_h a learnable
    #             inverse temperature per head and block (starts at 30). The champion SYMSOL I model uses it.
    #   "cosmv"   the same with the cosine over all invariant multivector blades (his first variant; weaker).
    #   "cosvec"  cosdir with a true angle (reports/gatr_ood_fix.md, section 6.9): cosdir normalises the vector and
    #             bivector blades of all channels of a head together, so its angular gain is s_h * rho with rho <= 1
    #             (measured 0.15-0.85 on the pose token), not s_h. cosvec takes the direction from the vector part of
    #             the head's first multivector channel only (one 3-vector), so the gain is exactly s_h, as in
    #             DiT-geobias; all other blades and channels keep GATr's dot product. Same parameters as cosdir.
    gatr_attention: Literal["dot", "cosdir", "cosmv", "cosvec"] = "dot"
    # With gatr_attention cosdir / cosmv: the start value of the inverse temperature s_h (every head and block) and the
    # cap it is clamped to. 30 / 100 are the SYMSOL I champion's values; the SYMSOL-CHILE bottom-view runs used 120 / 1000
    # (the 7- and 10-gon) and 200 / 1000 (the 13-gon), set there by the environment variables POSE3D_SYMSOL_COS_SCALE /
    # POSE3D_SYMSOL_COS_MAX. s_h stays learnable either way.
    gatr_cos_scale: float = 30.0
    gatr_cos_max: float = 100.0
    # Multi-scale heads (reports/gatr_ood_fix.md, section 6.6). > 0: the heads of every block start at inverse
    # temperatures log-spaced from gatr_cos_scale_low (head 0, widest cone) to gatr_cos_scale (last head, sharpest)
    # instead of all at gatr_cos_scale, so some heads can attend far (e.g. to the camera axis) from the start.
    # Invariant scalars only: the field stays exactly equivariant. 0: off (every head starts at gatr_cos_scale).
    gatr_cos_scale_low: float = 0.0
    # Learning-rate multiplier for the attention log-temperatures (the `log_scale` parameters of cosine attention):
    # with Adam each step moves log s by about lr, so at lr ~1e-4 s barely leaves its start value in a run. 1.0: off.
    gatr_cos_lr_mult: float = 1.0
    # Harmonics-aware attention (models/harmonic_attention.py): L > 0 adds to every attention logit
    # sum_c sum_{l=lmin..L} w_hcl <Y_l(u(q_c)), Y_l(u(k_c))> (= P_l of the cosine between the query's and key's vector
    # directions; w_hcl > 0 learnable, start at 1); lmin 1 adds cos(theta) itself. Needs gatr_attention "dot".
    # Runs with it score the validation set every gatr_native_stf_eval_every epochs. 0: off.
    gatr_harmonic_attn_lmax: int = 0
    gatr_harmonic_attn_lmin: int = 2
    # Ablation of the frame_pin pose token. "frame" (default): (R e1) e123, R e2, R e3 in 3 multivector channels, the
    # equivariant layout. "quat": the pose quaternion in ONE channel (breaks rotation equivariance on purpose; SYMSOL I:
    # polyhedra never learned). "quat_frame_seed" (native STF only): quaternion for GATr, frame axes for the STF seed.
    # "frame_polar" (reports/gatr_ood_fix.md): R e1, R e2, R e3 all as polar vectors in the 3 channels. Exactly SO(3)-
    # equivariant like "frame", but without the Pin typing that makes R e1 axial: that typing asserts the object is
    # mirror-symmetric under body e1 -> -e1 (false for odd pyramids) and keeps the pose's block-1 attention probe off R e1.
    # "frame_both": channel i carries R e_i as a vector AND its dual (R e_i) e123 as a bivector, for all three axes, so a
    # rotation about any body axis is a first-order (scalar x axis bivector) path to the read-out. SO(3)-exact, no Pin
    # flip law (like frame_polar).
    pin_pose_encoding: Literal["frame", "quat", "quat_frame_seed", "frame_polar", "frame_both"] = "frame"
    gatr_blocks: int = 4
    gatr_mv_channels: int = 8    # hidden multivector channels per token
    gatr_s_channels: int = 32    # hidden scalar channels per token
    gatr_heads: int = 4
    # Speed options of both GATr modules: the same function and weights, so checkpoints load
    # either way. dense_linear runs every EquiLinear as one dense matmul instead of GATr's einsum
    # over its 9 basis maps (whose backward is half of the vector field's step); compile runs the
    # GATr forward through torch.compile on gatr_fast_ops' primitives, as one graph (~5 min of
    # compilation per run on a fresh machine). With both, 120 vs 176 ms per training step on an
    # RTX Pro 6000 (USAGE.md, reports/flash_clifford). On by default; --no-gatr_compile skips the
    # compilation for quick debugging.
    gatr_dense_linear: bool = True
    gatr_compile: bool = True
    # Zero the GATr read-out so training starts from a zero velocity field. With frame_pin (P1) the pose token's
    # bivector channels all start as copies of the pose bivector (R e1) e123, so a zero read-out leaves exactly one
    # learnable direction and no gradient anywhere upstream; under a uniform pose prior (SYMSOL) its expected
    # gradient is zero and the flow never leaves v = 0. --no-gatr_zero_readout keeps GATr's own initialisation, so
    # every layer gets a gradient from the first step; the initial velocity is then a constant body-frame spin
    # about e1 (~0.3 rad over the flow), which leaves the uniform starting distribution unchanged.
    gatr_zero_readout: bool = True
    # P1 (frame_pin): an equivariant LayerNorm before the GATr read-out, as DiT's norm_final. Without it P1
    # switched the SYMSOL polyhedra off by shrinking their hidden state ~15x, which starved their gradients
    # (reports/symsol_p1_stall.md). Exactly equivariant: the turn and flip symmetries are unchanged.
    gatr_final_norm: bool = False
    # Four optional invariant-scalar inputs of the GATr cloud field (GATrCloudField, pose_tokens=frame_pin with the
    # sphere cloud; reports/gatr_ood_fix.md section 6.5). Each feeds only rotation-invariant scalars, so the field stays
    # exactly equivariant; none carries the order n, the group or a band limit. All off by default.
    # gatr_time_embed K > 0: every token also gets sin(pi k t), cos(pi k t), k = 1..K, of the flow time t in [0, 1]
    #   (the plain field sees t as one raw scalar; DiT has a sinusoidal time embedding in every block).
    # gatr_content_gate: the image-content scalars of every cloud token are multiplied by a gate per channel that
    #   is a linear function of 8-frequency time features and starts at 0, so the field starts blind to the image and
    #   opens the content per flow time (the counterpart of DiT's adaLN-Zero gates).
    # gatr_pooled_context: the mean of the (gated) content scalars over the cloud is given to every token, the pose
    #   token included (the counterpart of DiT's pooled context, which is added to its time embedding).
    # gatr_axis_scalars K > 0: every cloud token gets cos(k theta), k = 1..K, with theta the angle between its
    #   direction and the optical-axis token e3 (the last token of the sphere cloud): its place relative to the camera
    #   axis as scalars, so the image encoder need not be used to write a position code.
    gatr_time_embed: int = 0
    gatr_content_gate: bool = False
    gatr_pooled_context: bool = False
    gatr_axis_scalars: int = 0
    # The camera's optical axis as a raw multivector channel (same field and tokens as the four options above; CLAUDE.md
    # 5.3). The sphere cloud's last token is the optical axis e3; the plain field can reach it only by attention, and
    # at inverse temperature ~120 the pose token gives it <= 1 % weight (reports/gatr_ood_fix.md 6.5), so the image
    # encoder ends up writing "angle to the axis" into the token content. 1: that token's multivector (the vector e3)
    # is copied into a 4th multivector channel of every token, the pose token included; 2: the vector plus its dual
    # bivector e3 e123 (the frame_both layout). Nothing is precomputed: inner products such as <x_j, e3> or <R e_i, e3>
    # (x_j a cloud direction, R e_i a pose axis) are formed by the field's own geometric products. Exactly
    # SO(3)-equivariant; adds one input channel to GATr's first linear layer. 0: off.
    gatr_axis_channel: int = 0
    # With pose_tokens=frame_pin: give every condition token the spherical harmonics (l <= L) of its vector part in
    # the current pose's frame as extra invariant scalars (49 for L = 6): explicit high angular frequencies in the
    # pose for the GATr field (the test of reports/frequency_hypothesis_ru.md). 0 = off.
    gatr_pose_harmonics: int = 0
    # Spherical GATr (models/gatr_denoiser.SphericalActivation): L > 0 adds, after every GATr block of the P1 field
    # (pose_tokens=frame_pin), the spherical harmonics up to degree L of each token's vector directions, fed through an
    # MLP back as a residual to its scalars and vectors (not equivariant). 0: plain GATr. Only with pose_tokens=frame_pin.
    gatr_spherical_lmax: int = 0
    # Spherical-attention GATr (models/gatr_denoiser.SphericalAttention): L > 0 adds, after every GATr block of the P1
    # field (pose_tokens=frame_pin), self-attention between tokens on the spherical harmonics (degrees 0..L) of each
    # token's vector directions, fed back through a LayerNorm + MLP as a residual. Alternative to gatr_spherical_lmax.
    gatr_spherical_attn_lmax: int = 0
    # True: per-degree attention weights and invariant read-out, exactly O(3)-equivariant. False: plain multi-head
    # attention on the raw harmonic components and a full multivector update (not equivariant).
    gatr_spherical_attn_equivariant: bool = True
    # cond_tokens=pointgatrsphere (GA-encoder + Fourier hybrid, vector_field=so3fourier): a GATr encoder of
    # gatr_enc_blocks blocks (gatr_mv/s_channels, gatr_heads) gives every point so3f_s2_channels invariant weights
    # for the harmonics at its own direction (models/so3fourier_head.py, PointGATrSphereHead).
    gatr_enc_blocks: int = 2
    # ---- the two-tower model (experimental, models/stf_track.py) -------------------------------------------------
    # Add a second feature track of symmetric traceless Cartesian tensors (STF) of ranks 2..stf_lmax next to the
    # multivectors. Multivectors only hold degree 0 and 1 of SO(3); an STF tensor of rank l is the degree-l irrep
    # (2l + 1 numbers), so the flow can depend on the rotor with degree l >= 2 (reports/ga_high_degree_irreps.md,
    # CliffordSTF, arXiv 2606.29584). The grade-1 parts of the condition multivectors build the tensors by the
    # closed-form recursion STF_l(S, v); the tensors come back to the grade-1 parts by contraction (a residual) and
    # reach the GATr vector field as invariant scalars of the rotor token. Needs vector_field=gatr, cond_tokens=pooled
    # and pose_tokens=rotor (the defaults). Off: the reference model, bit for bit.
    stf_track: bool = False
    # Highest STF rank (2..6); rank l holds stf_channels tensors of 2l + 1 independent components each.
    stf_lmax: int = 3
    stf_channels: int = 8
    # How the vector field sees the tensors S_l and the current rotation matrix R (stf_track.stf_invariants):
    # "gram": <S_c, R S_c'> between the channels (invariant when everything is conjugated by one rotation, GATr's own
    # symmetry, so the whole flow keeps the equivariance of the control); "frame": the components of R^T S_c, S in
    # the body frame of R (invariant when S and R are rotated from the left; not under conjugation).
    stf_inject: Literal["gram", "frame"] = "gram"
    # Path to Liu et al.'s Pascal3D+ matrix Fisher checkpoint (state_dict_119.pkl);
    # used only with Features.fisher_prior.
    fisher_checkpoint: Optional[str] = None
    # --model dit_flow: the transformer baseline (see models/dit_flow.py). Both heads are this
    # wide; n_cond_mv sets its number of condition tokens. 112 keeps the two heads near
    # CliffordFlow's ~1.13M non-backbone parameters.
    dit_dim: int = 112
    dit_blocks: int = 4
    dit_heads: int = 4
    dit_mlp_ratio: float = 4.0
    # --vector_field dit_geobias: the fixed gain s of its attention bias s * cos(angle(R d_h, x_j)) (models/dit_geobias.py).
    # exp(s cos) weights spherical-harmonic degree l by about exp(-l(l+1) / (2 s)), so s sets the angular bandwidth
    # (degrees up to about sqrt(2 s) pass): 30 (the default, the hsym / psym runs) passes l <~ 8; l = 13 needs s ~ 100+.
    dit_geobias_scale: float = 30.0
    # 0: DiT sees the pose as its rotation matrix. L > 0: as the Wigner-D matrices D^l(R), l = 1..L (no symmetry
    # constraint): isolates the harmonic pose description of --vector_field so3fourier from its equivariance.
    dit_pose_lmax: int = 0
    # DiT reads the SO(3)-Fourier head's input: 1x1 conv (so3f_s2_channels) + lift onto the so3f_nside hemisphere
    # points, one token per point (features + direction), instead of the pooled backbone vector.
    dit_sphere_tokens: bool = False
    # --model mlp_flow sizes (defaults: the original MLPFlow, ~1.28M params after a ResNet-50 with its conv
    # adapter). --no-mlp_conv_adapter feeds the pooled backbone vector, as DiTFlow.
    mlp_cond_hidden: int = 210
    mlp_cond_features: int = 512
    mlp_field_hidden: int = 128
    mlp_conv_adapter: bool = True


@dataclass
class I2SConfig:
    """Image2Sphere-family options (i2s, i2s_real, ga_i2s and the I2S-style heads)."""

    lmax: int = 6
    rec_level: int = 3
    n_mv: int = 8
    ga_pool_hw: Tuple[int, int] = (28, 28)
    temperature: float = 1.0
    # i2s_real: SO(3) HEALPix level of the evaluation grid (argmax and SYMSOL log-likelihood). 3 is upstream's
    # default (36,864 rotations, 7.5 deg); the paper evaluates on 5 (2.36M rotations, 1.875 deg), a 4.3 GB
    # Wigner matrix that is built in chunks on the GPU, so it needs a card with room for it.
    i2s_eval_rec_level: int = 3
    # i2s_real: apply ImageNet normalisation to the [0, 1] inputs.
    i2s_normalize: bool = True
    # i2s_real, wignerd: requires_grad False on net.feature_sphere.bias, the one parameter of the Image2Sphere trunk
    # that takes no part in the forward, so DDP does not need find_unused_parameters. Off: unchanged.
    i2s_freeze_unused: bool = False
    # wignerd: weights w_l of the frequency-domain MSE (paper eq. 4; the paper does not spell them out).
    # "unit": 1 / (2l+1)^2, so every degree's block of the target has unit squared norm (flat_wigner scales
    # degree l by sqrt(2l+1)); "uniform": all 1, which lets the high degrees dominate.
    wigner_loss_weights: Literal["unit", "uniform"] = "unit"
    # wignerd: "sum" adds the weighted squared errors of the 455 coefficients, "mean" divides that by 455 (torch's MSELoss default).
    # The paper writes the sum (eq. 4) and calls it MSE, and its lr 0.1 only makes sense against one of the two scales.
    wigner_loss_reduction: Literal["sum", "mean"] = "sum"


@dataclass
class IPDFConfig:
    """Implicit-PDF options (image2pcd_ipdf, ipdf_resnet)."""

    pe_freqs: int = 4
    n_train_queries: int = 4096
    grad_ascent_steps: int = 100
    grad_ascent_lr: float = 1e-4
    # image2pcd / image2pcd_ipdf: freeze the Depth-Anything backbone (distinct from
    # Features.freeze_encoder, which applies to the flow/I2S encoders).
    freeze_backbone: bool = True
    ipdf_n_queries: int = 511   # ipdf_resnet: negative rotors per image


@dataclass
class PointCloudConfig:
    """Depth-Anything point-cloud regressors (image2pcd_pointnet, image2pcd_late_fusion)."""

    i2p_n_points: int = 2048
    # image2pcd_late_fusion: False zeroes the depth channel (the depth ablation, 10.12 deg,
    # beat the run with depth, 10.74 deg).
    i2p_use_depth: bool = True


@dataclass
class ViTConfig:
    """`--model vit_baseline`."""

    vit_backbone_type: Literal["vit", "depth_anything_v2"] = "vit"
    vit_model_name: str = "google/vit-base-patch16-224-in21k"
    vit_layers: List[int] = field(default_factory=lambda: [-1, -3, -6, -9])
    freeze_vit: bool = True
    vit_pooling_type: Literal["mean", "attention", "transformer_attention", "convolution", "ga"] = "mean"
    vit_num_transformer_layers: int = 1
    vit_transformer_nhead: int = 8
    vit_transformer_ff_dim: int = 1024
    vit_transformer_dropout: float = 0.1
    vit_ga_input_features: int = 196
    vit_ga_hidden_dim: List[int] = field(default_factory=lambda: [32])
    vit_ga_readout_type: Literal["scalar", "mean", "linear", "grade", "rotor"] = "linear"


@dataclass
class I2SBackboneConfig:
    """`--model i2s_backbone` (alias `i2s_resnet`); `ipdf_resnet` reuses the backbone flags."""

    i2s_resnet_output_mode: Literal[
        "auto", "rotation_matrix", "fourier", "rotor", "multivector_rotor"] = "auto"
    i2s_resnet_backbone_name: Literal["resnet50", "convnext_tiny"] = "resnet50"
    i2s_resnet_pretrained_backbone: bool = True
    i2s_resnet_freeze_backbone: bool = True
    i2s_resnet_use_positional_encoding: bool = True
    i2s_resnet_mv_per_position: int = 1
    i2s_resnet_adapter_mid_channels: int = 0
    i2s_resnet_adapter_high_channels: int = 0
    i2s_resnet_adapter_output_size: int = 16
    i2s_resnet_ga_head_type: Literal[
        "tralalero", "transformer_like", "reduced", "residual_gp"] = "tralalero"
    i2s_resnet_ga_head_mixing_layer: Literal["gp", "mvlinear", "linear"] = "gp"
    i2s_resnet_ga_num_blocks: int = 2
    i2s_resnet_ga_head_dropout: float = 0.0
    i2s_resnet_ga_head_use_layer_norm: bool = False


@dataclass
class I2SConvConfig:
    """`--model i2s_conv_resnet | i2s_conv_convnext` (the conv_adapter branch)."""

    i2s_conv_variant: Literal["tiny", "small", "base", "large"] = "tiny"   # ConvNeXt only
    i2s_conv_output_mode: Literal["auto", "rotation_matrix", "fourier", "rotor", "vector_proj"] = "auto"
    i2s_conv_pretrained_backbone: bool = True
    i2s_conv_freeze_backbone: bool = True
    i2s_conv_use_positional_encoding: bool = True
    i2s_conv_adapter_type: Literal["conv", "mlp_block", "linear", "geometric", "inc"] = "conv"
    i2s_conv_head_type: Literal["ga", "mlp"] = "ga"


SECTIONS = (
    "run", "train", "features", "data", "distributed", "model", "flow",
    "i2s", "ipdf", "pointcloud", "vit", "i2s_backbone", "i2s_conv",
)


@dataclass
class Config:
    run: RunConfig = field(default_factory=RunConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    features: Features = field(default_factory=Features)
    data: DataConfig = field(default_factory=DataConfig)
    distributed: DistConfig = field(default_factory=DistConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    i2s: I2SConfig = field(default_factory=I2SConfig)
    ipdf: IPDFConfig = field(default_factory=IPDFConfig)
    pointcloud: PointCloudConfig = field(default_factory=PointCloudConfig)
    vit: ViTConfig = field(default_factory=ViTConfig)
    i2s_backbone: I2SBackboneConfig = field(default_factory=I2SBackboneConfig)
    i2s_conv: I2SConvConfig = field(default_factory=I2SConvConfig)

    # Set at runtime, not a flag.
    device: Any = None
    rank: int = 0
    world_size: int = 1

    @property
    def eval_samples(self) -> int:
        return self.train.eval_samples if self.features.medoid_eval else 1

    @property
    def per_gpu_batch_size(self) -> int:
        return self.train.batch_size // self.world_size

    @property
    def effective_lr(self) -> float:
        """train.lr rescaled by the batch size when lr_scaling asks for it."""
        t = self.train
        ratio = t.batch_size / t.lr_reference_batch
        if t.lr_scaling == "linear":
            return t.lr * ratio
        if t.lr_scaling == "sqrt":
            return t.lr * ratio ** 0.5
        return t.lr

    @property
    def n_time_samples(self) -> int:
        return self.flow.n_time_samples if self.features.time_sample_batching else 1

    def to_dict(self) -> dict:
        """Nested plain-dict view (for checkpoints and W&B); excludes the runtime device."""
        return {name: dataclasses.asdict(getattr(self, name)) for name in SECTIONS}


def _flag(section_field: dataclasses.Field) -> str:
    return section_field.metadata.get("flag", section_field.name)


def _unwrap_optional(tp):
    if get_origin(tp) is Union:
        args = [a for a in get_args(tp) if a is not type(None)]
        if len(args) == 1:
            return args[0], True
    return tp, False


def _add_flag(parser: argparse.ArgumentParser, fld: dataclasses.Field, hints: dict):
    tp, _ = _unwrap_optional(hints[fld.name])
    name = "--" + _flag(fld)
    default = (fld.default_factory() if fld.default_factory is not dataclasses.MISSING
               else fld.default)
    kwargs: dict = {"default": default, "dest": _flag(fld)}
    if fld.metadata.get("required"):
        kwargs["required"] = True

    origin = get_origin(tp)
    if tp is bool:
        parser.add_argument(name, action=argparse.BooleanOptionalAction, **kwargs)
        return
    if origin is Literal:
        choices = get_args(tp)
        parser.add_argument(name, type=type(choices[0]), choices=choices, **kwargs)
        return
    if origin in (list, List, tuple, Tuple):
        inner = get_args(tp)[0]
        nargs = len(get_args(tp)) if origin in (tuple, Tuple) else "+"
        parser.add_argument(name, type=inner, nargs=nargs, **kwargs)
        return
    parser.add_argument(name, type=tp, **kwargs)


def _summary(cls) -> Optional[str]:
    """First docstring line, ignoring the signature string dataclass generates when there is none."""
    doc = cls.__doc__
    if not doc or doc.startswith(cls.__name__ + "("):
        return None
    return doc.strip().splitlines()[0]


def create_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train / evaluate a 3D pose (SO(3)) estimator. Defaults are the reference recipe.")
    seen: set = set()
    for name, cls in _section_classes().items():
        hints = get_type_hints(cls)
        group = parser.add_argument_group(name, _summary(cls))
        for fld in dataclasses.fields(cls):
            flag = _flag(fld)
            if flag in seen:
                raise ValueError(f"duplicate flag --{flag}")
            seen.add(flag)
            _add_flag(group, fld, hints)
    return parser


def _section_classes() -> dict:
    hints = get_type_hints(Config)
    return {name: hints[name] for name in SECTIONS}


# Where Kaggle mounts the pre-built Pascal3D tensors (pascal_train.pt / pascal_val.pt) of the dataset
# `syfry5suvzovvakmuj/pascal3d-ram-cache`; the first directory holding both files is used.
PRE_CACHE_DIRS = (
    "/kaggle/input/pascal3d-ram-cache",
    "/kaggle/input/datasets/syfry5suvzovvakmuj/pascal3d-ram-cache",
)


# Where Kaggle mounts `syfry5suvzovvakmuj/pascal3d-synth-pack` (DataConfig.synth_pack_dir).
SYNTH_PACK_DIRS = (
    "/kaggle/input/pascal3d-synth-pack",
    "/kaggle/input/datasets/syfry5suvzovvakmuj/pascal3d-synth-pack",
)


def _auto_synth_pack(cfg: Config) -> None:
    """Point --synth_pack_dir at the mounted pack when the run asks for warp / synthetic data."""
    f, d = cfg.features, cfg.data
    if d.synth_pack_dir or cfg.run.dataset != "pascal" or not (f.use_warp or f.use_synth or d.pascal_sym):
        return
    for directory in SYNTH_PACK_DIRS:
        if (pathlib.Path(directory) / "synth_index.npy").exists():
            d.synth_pack_dir = directory
            print(f"synth pack: training data from {directory}")
            return


def _auto_pre_cache(cfg: Config) -> None:
    """Point --ram_cache_dir at the mounted pre-built tensors (Features.pre_cache)."""
    f, d = cfg.features, cfg.data
    if d.ram_cache_dir or not f.pre_cache:
        return
    # The tensors are one un-augmented pass over the images with no class labels, so they only
    # stand in for a normal build when nothing per-access is asked of the data.
    # With the synth pack the train set comes from the pack, so the cache only serves validation,
    # which use_warp / use_synth do not touch.
    per_access = (f.use_warp or f.use_synth) and not d.synth_pack_dir
    if (cfg.run.dataset != "pascal" or cfg.run.sanity_check or not f.ram_memory or per_access
            or f.raw_cache or f.fisher_prior or d.cache_draws != 1):
        return
    for directory in PRE_CACHE_DIRS:
        path = pathlib.Path(directory)
        if (path / "pascal_train.pt").exists() and (path / "pascal_val.pt").exists():
            d.ram_cache_dir = directory
            print(f"pre_cache: using the pre-built Pascal3D tensors in {directory}")
            return


def parse_args(argv: Optional[List[str]] = None) -> Config:
    """Parse command-line flags into a Config."""
    parser = create_argparser()
    ns = vars(parser.parse_args(argv))
    cfg = Config()
    for name, cls in _section_classes().items():
        values = {}
        for fld in dataclasses.fields(cls):
            value = ns[_flag(fld)]
            if get_origin(_unwrap_optional(get_type_hints(cls)[fld.name])[0]) in (tuple, Tuple) and value is not None:
                value = tuple(value)
            values[fld.name] = value
        setattr(cfg, name, cls(**values))
    _auto_synth_pack(cfg)
    _auto_pre_cache(cfg)
    if cfg.run.epoch_checkpoint and not cfg.run.run_name:
        raise ValueError("--epoch_checkpoint needs --run_name (the checkpoint is <run_name>.latest.pth)")
    return cfg
