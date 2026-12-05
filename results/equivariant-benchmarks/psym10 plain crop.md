---
benchmark: psym10 plain crop
status: secondary; one seed; DiT + bias not run
updated: 2026-12-05
source: git show origin/pascal-sym:pose3d/reports/pascal_sym_10pct.md (also pascal_sym_runs.md)
---

# psym10 plain crop

Back to [[Equivariant benchmarks]] · Home [[README]] · Other crop: [[psym10d disc crop]] (primary, exact symmetry)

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

**This page's crop:** a **plain square crop**. Where the crop reaches beyond the photo, the photo's straight border is visible (84 % of upright crops, 91 % of rolled crops) and can reveal the roll. This is the **secondary** variant.

**Table cells.** Each number is one training run scored on one validation variant. "not run" = no such training run
exists; "not recorded" = the run exists but this number was not extracted from it.

## Main table: MRE, whole validation set (°)

MRE = mean over the 12 classes of the per-class median rotation error, in degrees (see [[Metrics]]). Lower is better.

| model | upright → upright | upright → rolled | rolled → upright | rolled → rolled |
|---|---|---|---|---|
| GATr-cos | 17.77 | 112.37 | 17.72 | 17.76 |
| DiT | 19.42 | 111.90 | 33.26 | 34.31 |
| Image2Sphere (I2S) | 17.31 | 122.51 | 19.06 | 20.48 |
| Wigner-D | 18.71 | 120.47 | 18.16 | 19.38 |
| DiT + bias | not run | not run | not run | not run |

**Gap test** (from the report). gap(X) = GATr-cos MRE minus the best other model's MRE in cell X. gap(upright → upright) = +0.46 (vs I2S); gap(rolled → rolled) = −1.62 (vs Wigner-D); delta = +2.07 → **confirmed** (rule: delta > 1). Bootstrap: gap(upright → upright) +0.34 [−0.33, +0.88], gap(rolled → rolled) −1.56 [−1.99, −1.11], delta +1.90 [+1.13, +2.59], share with delta > 1 = 0.989. GATr-cos loses nothing when the data are rolled (17.77 → 17.76); the others lose 0.7–15°.

## Median error over all validation images (°)

| model | upright → upright | upright → rolled | rolled → upright | rolled → rolled |
|---|---|---|---|---|
| GATr-cos | 11.25 | 115.83 | 11.75 | 11.79 |
| DiT | 12.35 | 114.73 | 21.05 | 21.98 |
| Image2Sphere (I2S) | 11.70 | 125.20 | 12.24 | 12.95 |
| Wigner-D | 12.84 | 122.02 | 12.49 | 13.49 |
| DiT + bias | not run | not run | not run | not run |

## acc@15 (share of images with error below 15°), all validation images

| model | upright → upright | upright → rolled | rolled → upright | rolled → rolled |
|---|---|---|---|---|
| GATr-cos | 0.581 | 0.054 | 0.573 | 0.572 |
| DiT | 0.552 | 0.044 | 0.418 | 0.401 |
| Image2Sphere (I2S) | 0.581 | 0.052 | 0.563 | 0.546 |
| Wigner-D | 0.552 | 0.045 | 0.561 | 0.536 |
| DiT + bias | not run | not run | not run | not run |

## acc@30 (share of images with error below 30°), all validation images

| model | upright → upright | upright → rolled | rolled → upright | rolled → rolled |
|---|---|---|---|---|
| GATr-cos | 0.754 | 0.119 | 0.765 | 0.760 |
| DiT | 0.728 | 0.100 | 0.590 | 0.579 |
| Image2Sphere (I2S) | 0.762 | 0.120 | 0.745 | 0.726 |
| Wigner-D | 0.756 | 0.107 | 0.770 | 0.748 |
| DiT + bias | not run | not run | not run | not run |

## Part A (held-out 90 % of the training pool): MRE (°)

| model | upright → upright | upright → rolled | rolled → upright | rolled → rolled |
|---|---|---|---|---|
| GATr-cos | 17.42 | 111.71 | 17.27 | 17.43 |
| DiT | 19.14 | 111.57 | 32.18 | 33.33 |
| Image2Sphere (I2S) | 17.11 | 122.20 | 18.59 | 19.98 |
| Wigner-D | 18.44 | 119.99 | 17.81 | 18.97 |
| DiT + bias | not run | not run | not run | not run |

## Part B (PASCAL3D+ val, PASCAL VOC photos): MRE (°)

| model | upright → upright | upright → rolled | rolled → upright | rolled → rolled |
|---|---|---|---|---|
| GATr-cos | 25.45 | 120.26 | 25.35 | 27.57 |
| DiT | 25.92 | 117.34 | 49.94 | 49.39 |
| Image2Sphere (I2S) | 28.50 | 131.33 | 30.53 | 32.79 |
| Wigner-D | 25.47 | 125.54 | 27.69 | 29.33 |
| DiT + bias | not run | not run | not run | not run |

## Only crops that lie inside the photograph: MRE (°)

Restricted to validation crops that do not reach beyond the photo's border.

| model | upright → upright | upright → rolled | rolled → upright | rolled → rolled |
|---|---|---|---|---|
| GATr-cos | 22.02 | 120.24 | 22.20 | 24.91 |
| DiT | 24.53 | 119.35 | 35.56 | 40.50 |
| Image2Sphere (I2S) | 23.39 | 127.75 | 22.40 | 26.20 |
| Wigner-D | 22.98 | 129.22 | 21.77 | 26.05 |
| DiT + bias | not run | not run | not run | not run |

## Runs / kernels

Kaggle kernels (`account/kernel`), 4×L4, seed 0, launched 2026-11-23. Each wrote `<run>.sym_eval_upright.npz` and `<run>.sym_eval_roll.npz`.

| kernel | arm |
|---|---|
| `syfry5suvzovvakmuj/psym10-gatr-cos-roll-s0` | rolled |
| `syfry5suvzovvakmuj/psym10-gatr-cos-upright-s0` | upright |
| `samson12345423/psym10-dit-roll-s0` | rolled |
| `samson12345423/psym10-dit-upright-s0` | upright |
| `samson12345423/psym10-i2s-roll-s0` | rolled |
| `samson12345423/psym10-i2s-upright-s0` | upright |
| `samson12345423/psym10-wignerd-roll-s0` | rolled |
| `samson12345423/psym10-wignerd-upright-s0` | upright |

## Caveats

- One seed per cell; differences of about a degree between models are within what a reseed can move.
- The symmetry is the roll about the optical axis only (SO(2)); out-of-plane rotations are tested on [[hsym CAD renders]].
- The rolled recipe is also an augmentation (it never shows the same picture twice, while the upright recipe repeats each of its 1,837 crops about 12 times per epoch), so a difference between recipes mixes symmetry with regularisation.
- All models use the common protocol (AdamW, lr 1e-4·√2, cosine). Wigner-D had previously only been trained with SGD in this repo.
- The visible border is a cue that breaks the exact roll symmetry; prefer [[psym10d disc crop]] for the symmetry claim.

## Missing

- DiT + bias: not run at all on the plain crop.
- Clifford-STF: no run on this benchmark.
- More seeds (every cell is one seed).
