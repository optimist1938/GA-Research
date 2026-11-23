# Run journal of the symmetrised PASCAL3D+ 10 % study

All runs: Kaggle, 4 x NVIDIA L4 (48 CPUs, torch 2.10.0+cu128), `--ddp` with 4 processes, per-GPU batch 16, 40 epochs
of 22,500 views, seed 0, launched 2026-11-23 by `scripts/make_sym_kernel.py --kind train --accel l4x4`. Each kernel
wrote `<run>.sym_eval_upright.npz` and `<run>.sym_eval_roll.npz` (17,843 validation images each); the copies used by
the reports are in `runs/pascal_sym/<kernel>/` (git-ignored) with the key log lines next to them.

Reports: [disc aperture, primary](pascal_sym_10pct_disc.md), [plain crop, secondary](pascal_sym_10pct.md).

## The two verdicts side by side

Mean of the per-class median errors on the whole validation set, degrees. FF = trained and scored upright, TT =
trained and scored with the uniform roll.

| crop | cell | GATr-cos | DiT | Image2Sphere | Wigner-D | GATr-cos minus the best other |
|---|---|---|---|---|---|---|
| disc aperture | FF | 21.36 | 19.29 | 24.49 | 20.62 | +2.07 |
| disc aperture | TT | 21.68 | 40.53 | 29.10 | 24.29 | -2.61 |
| plain | FF | 17.77 | 19.42 | 17.31 | 18.71 | +0.46 |
| plain | TT | 17.76 | 34.31 | 20.48 | 19.38 | -1.62 |

delta = gap(FF) - gap(TT): +4.68 with the aperture, +2.07 without; both above the threshold of 1, both "confirmed".

Bootstrap over the validation images (2,000 resamples within each class, the same images for every model and cell,
the best other model chosen again in each resample); it measures the validation sample only, not the spread between
training runs, of which there is one per cell:

| crop | gap(FF) | gap(TT) | delta | share of resamples with delta > 1 |
|---|---|---|---|---|
| disc aperture | +2.02 [+1.32, +2.71] | -2.64 [-3.33, -1.96] | +4.65 [+3.67, +5.65] | 1.000 |
| plain | +0.34 [-0.33, +0.88] | -1.56 [-1.99, -1.11] | +1.90 [+1.13, +2.59] | 0.989 |

In the plain crop GATr-cos does not trail on the asymmetric data to begin with (the interval of gap(FF) contains 0):
the delta there comes from the other models losing 0.7 - 15 degrees when the data are symmetrised while GATr-cos
loses nothing (17.77 -> 17.76).

## Runs

`wall` is the kernel's own clock from the first cell to the last (the `WALL` log line): unpacking the code, the tests
of the data path, packing the validation photographs, training, the final evaluation. Times are UTC.

| kernel | crop | arm | wall, s | finished | code |
|---|---|---|---|---|---|
| `syfry5suvzovvakmuj/psym10d-gatr-cos-roll-s0` | disc | roll | 6617 | 09:37 | 60fd70f |
| `syfry5suvzovvakmuj/psym10d-gatr-cos-upright-s0` | disc | upright | 6546 | before 11:50 | 60fd70f |
| `syfry5suvzovvakmuj/psym10d-dit-roll-s0` | disc | roll | 2661 | 08:52 | 60fd70f |
| `syfry5suvzovvakmuj/psym10d-dit-upright-s0` | disc | upright | 2671 | before 11:50 | 60fd70f |
| `samson12345423/psym10d-i2s-roll-s0` | disc | roll | 3787 | 09:25 | 441594e (third attempt) |
| `samson12345423/psym10d-i2s-upright-s0` | disc | upright | 3082 | before 11:50 | 441594e |
| `samson12345423/psym10d-wignerd-roll-s0` | disc | roll | 3849 | 09:27 | 441594e (second attempt) |
| `samson12345423/psym10d-wignerd-upright-s0` | disc | upright | 3801 | before 11:50 | 441594e |
| `syfry5suvzovvakmuj/psym10-gatr-cos-roll-s0` | plain | roll | 6600 | 13:47 | 60fd70f |
| `syfry5suvzovvakmuj/psym10-gatr-cos-upright-s0` | plain | upright | 6664 | about 15:45 | 60fd70f |
| `samson12345423/psym10-dit-roll-s0` | plain | roll | 2670 | 12:41 | regenerated after 441594e |
| `samson12345423/psym10-dit-upright-s0` | plain | upright | 2649 | 12:41 | regenerated after 441594e |
| `samson12345423/psym10-i2s-roll-s0` | plain | roll | 3136 | 13:36 | 441594e |
| `samson12345423/psym10-i2s-upright-s0` | plain | upright | 3125 | 14:36 | 441594e |
| `samson12345423/psym10-wignerd-roll-s0` | plain | roll | 3681 | 13:45 | 441594e |
| `samson12345423/psym10-wignerd-upright-s0` | plain | upright | 3699 | about 14:55 | 441594e |

Sixteen runs, 65,238 s = 18.1 h of wall time in all. "before 11:50", "about": Kaggle's status call answered nothing
for two stretches (about 09:40 - 11:50 and 15:52 - 18:36), so the launcher saw these kernels finish only afterwards;
the "about" times are the push time plus the kernel's own wall time.

The changes between 60fd70f and 441594e touch only the two models on the Image2Sphere trunk (`--ddp_find_unused` in
their recipes, a contiguous copy in `sync_buffers` for a buffer only they have), so the GATr-cos and DiT runs at
60fd70f are runs of the same code as later ones. The two plain-crop DiT kernels were first generated for the other
account and then regenerated for `samson12345423`, where quota was left.

## Failed attempts

| time | kernel | error | fix |
|---|---|---|---|
| 07:50 | `psym10d-i2s-roll-s0`, first attempt | DDP: "parameters that were not used in producing loss" (index 163, `net.feature_sphere.bias`: upstream Image2Sphere never uses that bias) | ed21ff9: `--ddp_find_unused` in the recipes of Image2Sphere and Wigner-D |
| 08:08 | `psym10d-i2s-roll-s0` (second attempt), `psym10d-wignerd-roll-s0` (first) | `sync_buffers`: "Tensors must be contiguous" (`net.output_wigners` is a non-contiguous buffer) | 441594e: broadcast a contiguous copy; both models then ran locally to the end as 2 DDP processes on CPU |

Neither model had run under DDP in this repository before (one GPU only), and the smoke kernel covered GATr-cos only:
the first wave of real runs was their first multi-GPU test. The launcher stops pushing at the first error, so each
failure cost one or two sessions of a few minutes.

Two smaller incidents: a push answered "Expecting value: line 1 column 1" although the kernel had started (the
launcher's state was corrected by hand before it was restarted), and the first account was shared with another
session's runs, so only one of its two GPU sessions was free at times.

## Quota

A 4 x L4 session is charged at 2.0 - 2.6 times its wall time. After the study (2026-11-23, 18:40 UTC):
`syfry5suvzovvakmuj` 35.29 h used of 30 (nothing left; it also carried another study's runs that week),
`samson12345423` 20.62 h used (9.38 h left). Both refresh on 2026-11-28.

## Where the time went

From the timestamps of the plain-crop logs (seconds; the disc runs have the same wall times):

| model | start-up until the end of epoch 1 | epoch 2 - 40, each | final evaluation, upright + rolled | forecast of the whole run |
|---|---|---|---|---|
| GATr-cos | 1,115 - 1,125 | 82 - 84 | 1,180 - 1,210 + 935 - 975 | 2,270 |
| DiT | 290 - 310 | 53 | 107 - 109 + 96 - 98 | 760 |
| Image2Sphere | 240 | 71 | 23 + 11 | 720 |
| Wigner-D | 250 | 85 | 22 + 12 | 790 |

The start-up column counts from the moment the training process prints its configuration (about 130 - 150 s into the
kernel) and holds the compilation in four processes, the first epoch and the first evaluation on the 1,309 monitor
images. See [pascal_sym_speed.md](pascal_sym_speed.md) for the comparison with the forecast.
