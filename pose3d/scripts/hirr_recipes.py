"""Recipes of the high-irreps n-gon benchmark (reports/high_irreps_benchmark.md): flags(recipe, regime, seed).

Models (all ResNet-50, AdamW 1e-4 with sqrt lr scaling, cosine schedule, batch 64, one GPU, no EMA):
  gatr_cos   Scaled GATr: the GATr field with cosine-directed attention (--gatr_attention cosdir) and a learnable
             inverse temperature per head and block, started at 120 and capped at 1000 (the SYMSOL-Chile bottom-view
             recipe); sphere-cloud tokens on the nside-8 HEALPix hemisphere (368 tokens) from the 14 x 14 feature map.
  dit_s30    DiT-geobias: a DiT field whose attention logits get s cos(angle(R d_h, x_j)); s = 30 (hsym / psym runs).
  dit_s120   the same with s = 120 (angular bandwidth ~ sqrt(2 s) ~ 15 >= 13), so the bias does not cap the degree.
  wd6, wd14  Wigner-D regression (Lee & Cho 2024) with L = 6 and L = 14; trained without a grid, validated on the
             level-4 SO(3) grid (the level-5 matrix is 42 GB at L = 14; scripts/hirr_eval.py refines the argmax).
Regimes (datasets/ngon.py renders, data set elizavetak0zlova/high-irreps-ngon):
  bottom     hirr_bottom: pyr4..pyr13, only the turn about the axis.
  tilt30/60/90  hirr_tilt<cap>: pyr4..pyr13 + prism7, prism10, poses uniform on SO(3) with tilt <= cap.
Returns (flags, watchdog minutes).
"""

PYR = ",".join(f"pyr{n}" for n in range(4, 14))
REGIMES = {
    "bottom": ["--symsol_dir", "hirr_bottom", "--symsol_shapes", PYR],
    **{f"tilt{c}": ["--symsol_dir", f"hirr_tilt{c}", "--symsol_shapes", PYR + ",prism7,prism10"] for c in (30, 60, 90)},
}
DATA = ["--dataset", "symsol", "--symsol_test_views", "300", "--no-use_warp", "--no-use_synth", "--no-ddp",
        "--batch_size", "64", "--optimizer", "adamw", "--lr", "1e-4", "--lr_scaling", "sqrt", "--lr_schedule", "cosine",
        "--warmup_epochs", "0", "--no-ema", "--encoder", "resnet50", "--symsol_likelihood", "--symsol_ll_equivalents", "1"]
FLOW = ["--model", "clifford_flow", "--cond_tokens", "spherecloud", "--pose_tokens", "frame_pin", "--condition_head", "none",
        "--dircloud_scalars", "64", "--dircloud_nside", "8", "--dircloud_grid", "14", "--gatr_mv_channels", "8",
        "--gatr_s_channels", "32", "--no-gatr_zero_readout", "--gatr_heads", "8", "--fixed_val_noise", "--eval_samples", "8"]
DIT = ["--vector_field", "dit_geobias", "--dit_dim", "21", "--dit_heads", "8", "--dit_blocks", "4", "--dit_mlp_ratio", "4"]
WD = ["--model", "wignerd", "--grad_clip", "0", "--wigner_loss_weights", "unit", "--wigner_loss_reduction", "sum",
      "--i2s_eval_rec_level", "4"]
MODELS = {
    "gatr_cos": FLOW + ["--vector_field", "gatr", "--gatr_attention", "cosdir", "--gatr_cos_scale", "120",
                        "--gatr_cos_max", "1000"],
    "dit_s30": FLOW + DIT + ["--dit_geobias_scale", "30"],
    "dit_s120": FLOW + DIT + ["--dit_geobias_scale", "120"],
    "wd6": WD + ["--lmax", "6"],
    "wd14": WD + ["--lmax", "14"],
}


def flags(recipe: str, regime: str, seed: int, epochs: int = 10, eval_every: int = 2):
    if recipe not in MODELS:
        raise ValueError(f"recipe is one of {sorted(MODELS)}, got {recipe!r}")
    if regime not in REGIMES:
        raise ValueError(f"regime is one of {sorted(REGIMES)}, got {regime!r}")
    args = [*MODELS[recipe], *DATA, *REGIMES[regime], "--seed", str(seed), "--n_epochs", str(epochs),
            "--eval_every", str(eval_every)]
    return args, 120
