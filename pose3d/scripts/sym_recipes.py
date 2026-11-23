"""The recipes of the symmetrised PASCAL3D+ 10 % study (docs/superpowers/specs/2026-11-23-pascal-sym-10pct-design.md).

Four models, one protocol (SYMSOL I 10 %'s): 10 % of the real training images, 40 epochs of 22,500 views, global batch
64, AdamW, lr 1e-4 x sqrt(batch / 32), cosine decay, no warmup, no EMA, ResNet-50 (ImageNet). Two arms on the same
images: `roll` (a fresh uniform in-plane roll at every read) and `upright` (the control).

    flags("gatr_cos", "roll")  ->  the command-line flags of `python -m pose3d`, without paths and worker counts
"""

MODELS = ("gatr_cos", "dit", "i2s", "wignerd")
ARMS = ("roll", "upright")

DATA = ["--dataset", "pascal", "--pascal_sym", "--pascal_train_fraction", "0.1", "--pascal_views_per_epoch", "22500",
        "--no-use_warp", "--no-use_synth", "--no-pre_cache"]
TRAIN = [
    "--encoder", "resnet50", "--no-ema", "--fixed_val_noise",
    "--batch_size", "64", "--n_epochs", "40", "--optimizer", "adamw", "--lr", "1e-4", "--lr_scaling", "sqrt",
    "--lr_schedule", "cosine", "--warmup_epochs", "0", "--eval_every", "5", "--i2s_eval_rec_level", "5",
    "--ddp", "--sync_bn",
    "--no-save_checkpoint",      # the run keeps <run_name>.pre_eval.pth (weights only), written before the final evaluation
]

ARM = {"roll": ["--pascal_roll", "uniform"], "upright": ["--pascal_roll", "none"]}
# The crop: "none" is the plain square (the photograph's border is visible in most crops and tells the roll), "disc"
# shows it through the largest disc that stays inside the photograph (datasets/pascal_sym.py). Each has its own runs.
APERTURE = {"none": ([], "psym10"), "disc": (["--pascal_aperture", "disc"], "psym10d")}

MODEL = {
    # GATr-cos: the Pascal kernel syfry5suvzovvakmuj/pascal-full-gatr-cosdir-h8-l4x4 (cosine attention through
    # --gatr_attention instead of its environment switch).
    "gatr_cos": ["--model", "clifford_flow", "--vector_field", "gatr", "--condition_head", "none",
                 "--cond_tokens", "spherecloud", "--pose_tokens", "frame_pin", "--gatr_mv_channels", "16",
                 "--gatr_s_channels", "128", "--gatr_heads", "8", "--no-gatr_zero_readout",
                 "--gatr_attention", "cosdir"],
    # DiT: syfry5suvzovvakmuj/resnet-dit-seed1 passes no architecture flag, i.e. config.py's defaults (dim 112,
    # 4 blocks, 4 heads, 64 condition tokens).
    "dit": ["--model", "dit_flow"],
    # Image2Sphere: the AdamW recipe of notebooks/i2s-symsol-runner.ipynb keeps the default gradient clip (1.0).
    # --ddp_find_unused: upstream's net.feature_sphere.bias takes no part in the forward, and DDP refuses a parameter
    # without a gradient otherwise (both Image2Sphere-trunk models; their earlier runs here were single-GPU).
    "i2s": ["--model", "i2s_real", "--grad_clip", "1.0", "--ddp_find_unused"],
    # Wigner-D: its own recipes (notebooks/wignerd-runner-offline.ipynb, wignerd-symsol-runner-offline.ipynb) never
    # clip and use the unit-weighted sum over the 455 coefficients (reports/wignerd_reproduction.md).
    "wignerd": ["--model", "wignerd", "--grad_clip", "0", "--wigner_loss_weights", "unit",
                "--wigner_loss_reduction", "sum", "--ddp_find_unused"],
}

# Speed options that are ON in the recipe (Features.torch_compile; GATr-cos has dense + compile + bf16 by default).
# Edited only from measurements: reports/pascal_sym_speed.md.
SPEED = {"gatr_cos": [], "dit": ["--torch_compile"], "i2s": ["--torch_compile"], "wignerd": ["--torch_compile"]}
SLOW = ["--no-gatr_dense_linear", "--no-gatr_compile", "--no-backbone_bf16"]


def model_flags(model: str, fast: bool = True) -> list[str]:
    """The model, optimiser and speed flags without the dataset (scripts/time_models.py builds from these)."""
    return [*MODEL[model], *TRAIN, *(SPEED[model] if fast else SLOW)]


def flags(model: str, arm: str, seed: int = 0, fast: bool = True, aperture: str = "none") -> list[str]:
    """fast=False: the same recipe with every speed option off (the timing baseline)."""
    return [*model_flags(model, fast), *DATA, *ARM[arm], *APERTURE[aperture][0], "--seed", str(seed)]


def run_name(model: str, arm: str, seed: int, aperture: str = "none") -> str:
    return f"{APERTURE[aperture][1]}_{model}_{arm}_s{seed}"
