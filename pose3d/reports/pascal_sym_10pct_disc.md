# Symmetrised PASCAL3D+, 10 % of the training data

Crop variant: disc aperture inside the photograph (no border, exact SO(2) symmetry) - primary.

Runs found: 8 (seeds [0]), up to 17843 validation images each. Cells: first letter = training arm, second = validation variant; T = rolled, F = upright. All numbers are from the last epoch; no epoch or hyper-parameter was chosen on the validation set.

## Main table: mean of the per-class median errors, whole validation set (degrees)

| model | FF | FT | TF | TT |
|---|---|---|---|---|
| gatr_cos | 21.36 | 112.13 | 21.76 | 21.68 |
| dit | 19.29 | 109.81 | 39.19 | 40.53 |
| i2s | 24.49 | 132.09 | 27.58 | 29.10 |
| wignerd | 20.62 | 118.12 | 22.72 | 24.29 |

gap(FF) = GATr-cos - dit = +2.07; gap(TT) = GATr-cos - wignerd = -2.61; delta = gap(FF) - gap(TT) = +4.68.

Verdict: **confirmed** (confirmed: delta > 1; rejected: delta < -1; otherwise more seeds are needed). GATr-cos is the best model on symmetric data only if gap(TT) < 0.

## Median error, all validation images (degrees)

| model | FF | FT | TF | TT |
|---|---|---|---|---|
| gatr_cos | 14.45 | 116.50 | 14.05 | 14.40 |
| dit | 12.34 | 113.23 | 27.16 | 28.51 |
| i2s | 13.06 | 132.74 | 15.16 | 15.97 |
| wignerd | 13.56 | 120.99 | 14.64 | 16.17 |

## Acc@15, all validation images

| model | FF | FT | TF | TT |
|---|---|---|---|---|
| gatr_cos | 0.509 | 0.042 | 0.519 | 0.513 |
| dit | 0.553 | 0.043 | 0.339 | 0.331 |
| i2s | 0.541 | 0.042 | 0.498 | 0.483 |
| wignerd | 0.534 | 0.041 | 0.507 | 0.478 |

## Acc@30, all validation images

| model | FF | FT | TF | TT |
|---|---|---|---|---|
| gatr_cos | 0.691 | 0.100 | 0.701 | 0.697 |
| dit | 0.730 | 0.102 | 0.528 | 0.513 |
| i2s | 0.702 | 0.096 | 0.659 | 0.648 |
| wignerd | 0.728 | 0.101 | 0.702 | 0.681 |

## Part A, the held-out 90 % of the training pool: mean of per-class medians

| model | FF | FT | TF | TT |
|---|---|---|---|---|
| gatr_cos | 21.11 | 111.79 | 21.34 | 21.23 |
| dit | 18.99 | 109.63 | 38.17 | 39.68 |
| i2s | 24.10 | 131.88 | 26.58 | 28.21 |
| wignerd | 20.02 | 117.79 | 22.10 | 23.75 |

## Part B, PASCAL3D+ val: mean of per-class medians

| model | FF | FT | TF | TT |
|---|---|---|---|---|
| gatr_cos | 26.59 | 119.28 | 33.16 | 32.37 |
| dit | 24.49 | 114.86 | 53.07 | 55.52 |
| i2s | 34.11 | 135.81 | 43.38 | 41.00 |
| wignerd | 29.39 | 124.74 | 35.53 | 38.67 |

## Only crops that lie inside the photograph: mean of per-class medians

| model | FF | FT | TF | TT |
|---|---|---|---|---|
| gatr_cos | 23.61 | 117.31 | 25.25 | 29.61 |
| dit | 22.55 | 112.44 | 42.35 | 45.91 |
| i2s | 34.52 | 139.31 | 30.94 | 40.05 |
| wignerd | 23.77 | 126.77 | 26.14 | 30.84 |

## Error against the roll of the validation image

![median error against the roll](pascal_sym_10pct_disc_theta.png)

## Caveats

* one seed per cell; differences of a degree or so between models are within what a reseed can move.
* The symmetry is the roll about the optical axis only, SO(2); out-of-plane rotations need the CAD renders of stage 2.
* Crops are framed by the box's circumscribed circle in both arms (the object is smaller than in Image2Sphere's crop), so the numbers are not comparable with published PASCAL3D+ results.
* Share of crops that reach beyond the photograph: 0.84 upright, 0.91 rolled; mean aperture radius 0.73 of the full disc (1.00 = no aperture). Without the aperture the photograph's straight border is visible in those crops and tells the roll.
* The validation set has two sources: mostly ImageNet images in part A, PASCAL VOC in part B.
* The rolled arm is also an augmentation: it never shows the same picture twice, while the upright arm repeats each of its 1,837 crops about 12 times per epoch. A difference between the arms mixes the effect of symmetry with that of regularisation.
* All four models use the common protocol (AdamW, lr 1e-4 x sqrt(2), cosine). Wigner-D had only been trained with SGD in this repository, so its numbers are for an optimiser it was not tuned for.
