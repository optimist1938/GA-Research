# Speed of the four recipes of the symmetrised PASCAL3D+ 10 % study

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

## Not adopted

Two trainer changes of the plan were never timed on their own (the kernel above ran both in every mode, `base`
included): fused AdamW and dropping the GradScaler in fp32 / bf16. By the acceptance rule an unmeasured option is not
in, and both would also have changed every existing recipe of the repository (the scaler skips a step whose gradients
are not finite), so the trainer keeps the default AdamW and its scaler. The step times above therefore flatter the
real trainer by the cost of those two, a few per cent at most.

## Not measured

2 x T4: the timing kernel `avgurpetrovich/psym-timing-t4x2` was still in Kaggle's queue when the L4 one finished
(T4 sessions waited more than 40 minutes that day). T4 has no native bf16, so the fp16 fallback
(`--backbone_fp16_fallback`) is untested on hardware; it is off in the recipes and the runs go to 4 x L4.
