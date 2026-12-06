"""The recipes of the symmetrised PASCAL3D+ 10 % study (docs/superpowers/specs/2026-11-23-pascal-sym-10pct-design.md).

Four models, one protocol (SYMSOL I 10 %'s): 10 % of the real training images, 40 epochs of 22,500 views, global batch
64, AdamW, lr 1e-4 x sqrt(batch / 32), cosine decay, no warmup, no EMA, ResNet-50 (ImageNet). Two arms on the same
images: `roll` (a fresh uniform in-plane roll at every read) and `upright` (the control).

    flags("gatr_cos", "roll")  ->  the command-line flags of `python -m pose3d`, without paths and worker counts
"""

MODELS = ("gatr_cos", "dit", "i2s", "wignerd")
# Opt-in recipes outside the study's four models (not in MODELS, so the study's reports and timings never list them):
# the size-matched "universal" pair of reports/universal_gatr_plan.md, section 2.2. Selected only by name
# (make_sym_kernel.py --model gatr_u | dit_geobias_u).
UNIVERSAL = ("gatr_u", "dit_geobias_u")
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
# The universal pair's shared image tokens: the sphere cloud (HEALPix hemisphere points with 64 scalar channels each,
# plus the optical axis) at nside 8 lifted from a 14 x 14 ResNet map (368 tokens), read by a pinned-frame pose token.
_U_TOKENS = ["--model", "clifford_flow", "--condition_head", "none", "--cond_tokens", "spherecloud",
             "--pose_tokens", "frame_pin", "--dircloud_scalars", "64", "--dircloud_nside", "8", "--dircloud_grid", "14"]
MODEL.update({
    # GATr U: the 2026-11-15 SYMSOL field (8 multivector + 32 scalar channels, 8 heads, cosdir attention with a
    # learnable inverse temperature started at 30 and capped at 100; 0.096 M field parameters) with the frame_both
    # pose encoding (each rotated camera axis as a vector plus its dual bivector).
    "gatr_u": [*_U_TOKENS, "--vector_field", "gatr", "--gatr_mv_channels", "8", "--gatr_s_channels", "32",
               "--gatr_heads", "8", "--no-gatr_zero_readout", "--gatr_attention", "cosdir",
               "--gatr_cos_scale", "30", "--gatr_cos_max", "100", "--pin_pose_encoding", "frame_both"],
    # DiT-geobias small: the size-matched transformer field (dim 21, 8 heads, 4 blocks, MLP ratio 4; 0.097 M) on the
    # same tokens, with the fixed attention-bias gain s = 30 (models/dit_geobias.py).
    "dit_geobias_u": [*_U_TOKENS, "--vector_field", "dit_geobias", "--dit_dim", "21", "--dit_heads", "8",
                      "--dit_blocks", "4", "--dit_mlp_ratio", "4", "--dit_geobias_scale", "30"],
})
# Flags placed after TRAIN (so they win over it), per model. The universal pair replaces the cosine decay by one
# x0.1 step at 75 % of the 40 epochs, for both of its models.
AFTER_TRAIN = {m: ["--lr_schedule", "step", "--lr_step_epochs", "30"] for m in UNIVERSAL}

# Speed options that are ON in the recipe (Features.torch_compile; GATr-cos has dense + compile + bf16 by default).
# Edited only from measurements: reports/pascal_sym_speed.md.
SPEED = {"gatr_cos": [], "dit": ["--torch_compile"], "i2s": ["--torch_compile"], "wignerd": ["--torch_compile"],
         "gatr_u": [], "dit_geobias_u": []}
SLOW = ["--no-gatr_dense_linear", "--no-gatr_compile", "--no-backbone_bf16"]


def model_flags(model: str, fast: bool = True) -> list[str]:
    """The model, optimiser and speed flags without the dataset (scripts/time_models.py builds from these)."""
    return [*MODEL[model], *TRAIN, *AFTER_TRAIN.get(model, []), *(SPEED[model] if fast else SLOW)]


def flags(model: str, arm: str, seed: int = 0, fast: bool = True, aperture: str = "none") -> list[str]:
    """fast=False: the same recipe with every speed option off (the timing baseline)."""
    return [*model_flags(model, fast), *DATA, *ARM[arm], *APERTURE[aperture][0], "--seed", str(seed)]


def run_name(model: str, arm: str, seed: int, aperture: str = "none") -> str:
    return f"{APERTURE[aperture][1]}_{model}_{arm}_s{seed}"
