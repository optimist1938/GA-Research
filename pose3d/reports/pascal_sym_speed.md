# Speed of the four recipes of the symmetrised PASCAL3D+ 10 % study

> **Correction, 2026-11-26.** The "predict" columns of the synthetic tables below are NOT the 32-sample medoid for
> the two flows (GATr-cos, DiT): `scripts/time_models.py` read `predict.__code__.co_varnames` of a method wrapped by
> `torch.no_grad()` and so never passed `n_samples`; it timed one sample. The real 32-sample evaluation is 12 times
> (GATr-cos) and 5 - 6 times (DiT) slower, which is the gap the section "What the real runs took" reports. The
> training-step columns are right for one GPU without DDP; the runs used four ranks with SyncBN. Both effects are
> measured in `reports/highsym_speed.md`, section 4. The script is fixed (tests/test_time_models.py).

Measured 2026-11-23 by `scripts/time_models.py` in the Kaggle kernel `syfry5suvzovvakmuj/psym-timing-l4x4`
(4 x NVIDIA L4, 48 CPUs, torch 2.10.0+cu128, code at 91e5378 / bb4aa6e). Synthetic batches, one GPU, no DDP: a step is
timed at the per-GPU batch of the recipe (global batch 64 / 4 GPUs = 16 images), and prediction time per image is
already divided by the 4 GPUs that share the validation set. Flows predict with the 32-sample medoid, 20 Euler steps;
Image2Sphere and Wigner-D with the argmax over the level-5 grid.

Modes: `base` = every speed option off; `compile` = dense EquiLinear + `torch.compile` (GATr-cos), `--torch_compile`
(the other three), backbone in fp32; `fast` = `compile` + the ResNet-50 under bf16 autocast (the recipe).

| model | mode | train step, ms | predict, ms / image | compile, s | max abs diff vs base | median angle vs base |
|---|---|---|---|---|---|---|
| GATr-cos | base | 296.5 | 10.37 | 4 | | |
| GATr-cos | compile | 185.7 | 4.26 | 318 | 6.0e-08 | 0.000° |
| GATr-cos | fast | 147.6 | 4.20 | 45 | 8.3e-05 | 0.000° |
| DiT | base | 87.4 | 1.52 | 0 | | |
| DiT | compile | 85.9 | 1.10 | 59 | 6.0e-08 | 0.000° |
| DiT | fast | 50.9 | 0.99 | 1 | 4.5e-05 | 0.000° |
| Image2Sphere | base | 79.7 | 0.63 | 7 | | |
| Image2Sphere | compile | 73.2 | 0.54 | 78 | 0 | 0.000° |
| Image2Sphere | fast | 45.2 | 0.43 | 80 | 3.1e-02 | 0.000° |
| Wigner-D | base | 88.5 | 0.64 | 7 | | |
| Wigner-D | compile | 81.8 | 0.55 | 7 | 0 | 0.000° |
| Wigner-D | fast | 55.4 | 0.42 | 7 | 3.1e-02 | 0.000° |

The comparison with `base` uses the same weights, images and noise, one sample per image. The 3.1e-02 of the two grid
models under bf16 is one of eight images moving to the neighbouring grid rotation (1.875° apart) on a randomly
initialised network, whose scores are nearly flat; the median angle is 0.

## Acceptance (plan, task 6)

An option stays in the recipe when it improves the training step or the prediction by at least 5 % and the outputs
agree (fp32: max abs diff <= 1e-3; autocast: median angle <= 0.1°).

| model | compile: train / predict | + bf16: train / predict | kept |
|---|---|---|---|
| GATr-cos | -37 % / -59 % | -21 % / -1 % | dense + compile + bf16 (the defaults) |
| DiT | -2 % / -28 % | -41 % / -10 % | `--torch_compile` (compile for prediction, bf16 for training) |
| Image2Sphere | -8 % / -14 % | -38 % / -20 % | `--torch_compile` |
| Wigner-D | -8 % / -14 % | -32 % / -24 % | `--torch_compile` |

## Forecast per run on 4 x L4

hours = (14,062 steps x train step + 2 x 17,843 images x predict) / 3.6e6 + compile / 3600

| model | base, h | recipe, h | speed-up |
|---|---|---|---|
| GATr-cos | 1.26 | 0.63 | 2.0x |
| DiT | 0.36 | 0.21 | 1.7x |
| Image2Sphere | 0.32 | 0.20 | 1.6x |
| Wigner-D | 0.35 | 0.22 | 1.6x |

Eight runs (4 models x 2 arms): about 2.5 h with the recipes, 4.6 h without. Both stop conditions of the plan (one run
over 10 h, all runs over 90 h) are far away. Not in the forecast: data loading, start-up (dependencies, packing the
validation photographs) and the DDP overhead; the smoke kernel measures a real epoch.

## What the real runs took

The sixteen runs of the study (4 x L4, DDP with 4 processes, the recipes above; journal in
[pascal_sym_runs.md](pascal_sym_runs.md)) were 3 to 5 times longer than the forecast:

| model | forecast, h | real, h | train step: forecast -> real, ms | predict: forecast -> real, ms / image |
|---|---|---|---|---|
| GATr-cos | 0.63 | 1.82 - 1.85 | 148 -> 235 | 4.2 -> 52 - 66 |
| DiT | 0.21 | 0.74 | 51 -> 150 | 1.0 -> 5.4 - 6.0 |
| Image2Sphere | 0.20 | 0.86 - 1.05 | 45 -> 203 | 0.43 -> 0.6 - 1.3 |
| Wigner-D | 0.22 | 1.02 - 1.07 | 55 -> 242 | 0.42 -> 0.7 - 1.2 |

Real train step = an epoch after the first (82.5 / 52.6 / 71.5 / 85.0 s) over its 352 steps, so it includes the data
loading and whatever an epoch costs besides its steps. Real predict = one variant of the final evaluation over its
17,843 images, wall time with the four GPUs working together.

What this does and does not say:

* The forecast timed the networks alone, on one GPU, on synthetic batches. It was wrong as a forecast of a run, and by
  far the most for the final evaluation of the two flows: 12 to 16 times for GATr-cos (35 minutes of each 1.8 h run),
  about 6 times for DiT. The loader is not what holds GATr-cos back there: DiT is served the same images ten times
  faster.
* Start-up is 4 to 19 minutes (GATr-cos: about 19, most of it before the first epoch ends), against the 0.75 - 5
  minutes of compilation measured in the timing kernel.
* The cause was not looked for: by then the campaign was running and the budget stops (10 h per run, 90 h in all) were
  far away. Not tested, in the order I would test them: the compiled field falling back to eager code under DDP or
  after the switch from training to evaluation; the two Image2Sphere-trunk models paying for `find_unused_parameters`;
  the loaders' workers of four processes competing for the CPUs.
* No run was made with the speed options off, so the gain of the options in a real run is not measured. The table at
  the top (synthetic batches) remains the only evidence for them.

## Not adopted

Two trainer changes of the plan were never timed on their own (the kernel above ran both in every mode, `base`
included): fused AdamW and dropping the GradScaler in fp32 / bf16. By the acceptance rule an unmeasured option is not
in, and both would also have changed every existing recipe of the repository (the scaler skips a step whose gradients
are not finite), so the trainer keeps the default AdamW and its scaler. The step times above therefore flatter the
real trainer by the cost of those two, a few per cent at most.

## 2 x T4

The same script in the kernel `avgurpetrovich/psym-timing-t4x2` (2 x Tesla T4, same code as the L4 kernel; it left
Kaggle's queue only after the L4 runs had been planned, so the study did not use it). T4 has no native bf16: `fast`
here is `compile` + the ResNet-50 under fp16 autocast (`--backbone_fp16_fallback`). Per-GPU batch 32, prediction time
divided by the 2 GPUs.

| model | mode | train step, ms | predict, ms / image | compile, s | max abs diff vs base | median angle vs base |
|---|---|---|---|---|---|---|
| GATr-cos | base | 1229.3 | 12.69 | 9 | | |
| GATr-cos | compile | 971.9 | 10.28 | 304 | 1.2e-07 | 0.000° |
| GATr-cos | fast (fp16) | 588.0 | 7.96 | 5 | 2.4e-05 | 0.000° |
| DiT | base | 480.2 | 2.74 | 0 | | |
| DiT | compile | 527.6 | 2.51 | 65 | 1.2e-07 | 0.000° |
| DiT | fast (fp16) | 183.9 | 1.50 | 1 | 3.7e-06 | 0.000° |
| Image2Sphere | base | 419.7 | 2.41 | 13 | | |
| Image2Sphere | compile | 420.5 | 2.15 | 66 | 0 | 0.000° |
| Image2Sphere | fast (fp16) | 150.4 | 1.11 | 84 | 0 | 0.000° |
| Wigner-D | base | 446.4 | 3.13 | 14 | | |
| Wigner-D | compile | 387.6 | 2.15 | 13 | 0 | 0.000° |
| Wigner-D | fast (fp16) | 159.1 | 1.43 | 14 | 0 | 0.000° |

On T4 the backbone in fp16 is worth far more than compilation: the training step is 2.1 to 2.8 times faster than
`base`, prediction 1.6 to 2.2 times, and the predictions agree. The fallback stays off in the recipes all the same:
what was timed is 35 steps on a randomly initialised network, and no run has been trained with it (fp16 goes through
the GradScaler, bf16 does not), so its effect on accuracy is unknown.
