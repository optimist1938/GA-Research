---
benchmark: psym10d disc crop
status: primary; one seed; DiT + bias partial (rolled training only)
updated: 2026-12-05
source: git show origin/pascal-sym:pose3d/reports/pascal_sym_10pct_disc.md (also pascal_sym_runs.md)
---

# psym10d disc crop

Back to [[Equivariant benchmarks]] · Home [[README]] · Other crop: [[psym10 plain crop]] (secondary, border visible)

## Setup

**Rolled PASCAL3D+** ("psym10"): real PASCAL3D+ photographs, 10 % of the training data (1,837 training objects).
The roll and the crop are made in **one homography of the original photo**: the virtual camera is turned about its
optical axis by an angle θ, and the crop is framed by the circumscribed circle of the object's bounding box (so the
object is smaller than in Image2Sphere's crop; numbers are not comparable with published PASCAL3D+ results).

- **Training recipes** ("arms"): *upright* (θ = 0 always) or *rolled* (θ uniform in [0°, 360°), a fresh θ every time).
- **Scoring**: the upright and the rolled version of the validation set, 17,843 images each
  (part A = the held-out 90 % of the training pool, mostly ImageNet photos; part B = the PASCAL3D+ val split, PASCAL VOC photos).
- **Cells are written "train → test"**, e.g. "rolled → upright" = trained with the rolled recipe, scored on the upright validation set.
- 40 epochs of 22,500 views, 4×L4 with DDP, seed 0, last epoch (no selection on validation). One seed.
- Models: [[Models]]. Metrics: [[Metrics]].

**This page's crop:** the square crop is **masked to the largest centred disc that lies inside the photo**; the mask does not depend on θ, so the data have an exact SO(2) symmetry and the photo border cannot reveal the roll. Mean aperture radius 0.73 of the full disc. This is the **primary** variant.

**Table cells.** Each number is one training run scored on one validation variant. "not run" = no such training run
exists; "not recorded" = the run exists but this number was not extracted from it.

## Main table: MRE, whole validation set (°)

MRE = mean over the 12 classes of the per-class median rotation error, in degrees (see [[Metrics]]). Lower is better.

| model | upright → upright | upright → rolled | rolled → upright | rolled → rolled |
|---|---|---|---|---|
| GATr-cos | 21.36 | 112.13 | 21.76 | 21.68 |
| DiT | 19.29 | 109.81 | 39.19 | 40.53 |
| Image2Sphere (I2S) | 24.49 | 132.09 | 27.58 | 29.10 |
| Wigner-D | 20.62 | 118.12 | 22.72 | 24.29 |
| DiT + bias | not run | not run | 25.81 | 26.82 |

**Gap test** (from the report). gap(X) = GATr-cos MRE minus the best other model's MRE in cell X. gap(upright → upright) = +2.07 (vs DiT); gap(rolled → rolled) = −2.61 (vs Wigner-D); delta = gap(upright → upright) − gap(rolled → rolled) = +4.68 → **confirmed** (rule: delta > 1 confirmed, < −1 rejected). Bootstrap over validation images (2,000 resamples, measures the validation sample only): gap(upright → upright) +2.02 [+1.32, +2.71], gap(rolled → rolled) −2.64 [−3.33, −1.96], delta +4.65 [+3.67, +5.65], share of resamples with delta > 1 = 1.000. DiT + bias (rolled → rolled 26.82) is not part of this test and does not change it: it is 5.14° behind GATr-cos.

## Median error over all validation images (°)

| model | upright → upright | upright → rolled | rolled → upright | rolled → rolled |
|---|---|---|---|---|
| GATr-cos | 14.45 | 116.50 | 14.05 | 14.40 |
| DiT | 12.34 | 113.23 | 27.16 | 28.51 |
| Image2Sphere (I2S) | 13.06 | 132.74 | 15.16 | 15.97 |
| Wigner-D | 13.56 | 120.99 | 14.64 | 16.17 |
| DiT + bias | not run | not run | not recorded | 17.38 |

## acc@15 (share of images with error below 15°), all validation images

| model | upright → upright | upright → rolled | rolled → upright | rolled → rolled |
|---|---|---|---|---|
| GATr-cos | 0.509 | 0.042 | 0.519 | 0.513 |
| DiT | 0.553 | 0.043 | 0.339 | 0.331 |
| Image2Sphere (I2S) | 0.541 | 0.042 | 0.498 | 0.483 |
| Wigner-D | 0.534 | 0.041 | 0.507 | 0.478 |
| DiT + bias | not run | not run | not recorded | 0.460 |

## acc@30 (share of images with error below 30°), all validation images

| model | upright → upright | upright → rolled | rolled → upright | rolled → rolled |
|---|---|---|---|---|
| GATr-cos | 0.691 | 0.100 | 0.701 | 0.697 |
| DiT | 0.730 | 0.102 | 0.528 | 0.513 |
| Image2Sphere (I2S) | 0.702 | 0.096 | 0.659 | 0.648 |
| Wigner-D | 0.728 | 0.101 | 0.702 | 0.681 |
| DiT + bias | not run | not run | not recorded | not recorded |

## Part A (held-out 90 % of the training pool): MRE (°)

| model | upright → upright | upright → rolled | rolled → upright | rolled → rolled |
|---|---|---|---|---|
| GATr-cos | 21.11 | 111.79 | 21.34 | 21.23 |
| DiT | 18.99 | 109.63 | 38.17 | 39.68 |
| Image2Sphere (I2S) | 24.10 | 131.88 | 26.58 | 28.21 |
| Wigner-D | 20.02 | 117.79 | 22.10 | 23.75 |
| DiT + bias | not run | not run | not recorded | not recorded |

## Part B (PASCAL3D+ val, PASCAL VOC photos): MRE (°)

| model | upright → upright | upright → rolled | rolled → upright | rolled → rolled |
|---|---|---|---|---|
| GATr-cos | 26.59 | 119.28 | 33.16 | 32.37 |
| DiT | 24.49 | 114.86 | 53.07 | 55.52 |
| Image2Sphere (I2S) | 34.11 | 135.81 | 43.38 | 41.00 |
| Wigner-D | 29.39 | 124.74 | 35.53 | 38.67 |
| DiT + bias | not run | not run | not recorded | not recorded |

## Only crops that lie inside the photograph: MRE (°)

Restricted to validation crops that do not reach beyond the photo's border.

| model | upright → upright | upright → rolled | rolled → upright | rolled → rolled |
|---|---|---|---|---|
| GATr-cos | 23.61 | 117.31 | 25.25 | 29.61 |
| DiT | 22.55 | 112.44 | 42.35 | 45.91 |
| Image2Sphere (I2S) | 34.52 | 139.31 | 30.94 | 40.05 |
| Wigner-D | 23.77 | 126.77 | 26.14 | 30.84 |
| DiT + bias | not run | not run | not recorded | not recorded |

## Runs / kernels

Kaggle kernels (`account/kernel`), 4×L4, seed 0, launched 2026-11-23. Each wrote `<run>.sym_eval_upright.npz` and `<run>.sym_eval_roll.npz`.

| kernel | arm |
|---|---|
| `syfry5suvzovvakmuj/psym10d-gatr-cos-roll-s0` | rolled |
| `syfry5suvzovvakmuj/psym10d-gatr-cos-upright-s0` | upright |
| `syfry5suvzovvakmuj/psym10d-dit-roll-s0` | rolled |
| `syfry5suvzovvakmuj/psym10d-dit-upright-s0` | upright |
| `samson12345423/psym10d-i2s-roll-s0` | rolled |
| `samson12345423/psym10d-i2s-upright-s0` | upright |
| `samson12345423/psym10d-wignerd-roll-s0` | rolled |
| `samson12345423/psym10d-wignerd-upright-s0` | upright |
| `samson12345423/psym10d-dit-geobias-roll-s0` | rolled (DiT + bias; 907k vector-field parameters vs GATr-cos 894k) |

## Caveats

- One seed per cell; differences of about a degree between models are within what a reseed can move.
- The symmetry is the roll about the optical axis only (SO(2)); out-of-plane rotations are tested on [[hsym CAD renders]].
- The rolled recipe is also an augmentation (it never shows the same picture twice, while the upright recipe repeats each of its 1,837 crops about 12 times per epoch), so a difference between recipes mixes symmetry with regularisation.
- All models use the common protocol (AdamW, lr 1e-4·√2, cosine). Wigner-D had previously only been trained with SGD in this repo.
- DiT + bias row comes from a separate later run (`psym10d-dit-geobias-roll-s0`), not from the report above.

## Missing

- DiT + bias: upright training (upright → upright, upright → rolled) not run; for the rolled run only MRE on both sets and median / acc@15 on rolled → rolled were extracted.
- Clifford-STF: no run on this benchmark.
- More seeds (every cell is one seed).
