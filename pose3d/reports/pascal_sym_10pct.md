# Symmetrised PASCAL3D+, 10 % of the training data

Crop variant: plain square crop (the spec's; the photograph's border is visible) - secondary.

Runs found: 8 (seeds [0]), up to 17843 validation images each. Cells: first letter = training arm, second = validation variant; T = rolled, F = upright. All numbers are from the last epoch; no epoch or hyper-parameter was chosen on the validation set.

## Main table: mean of the per-class median errors, whole validation set (degrees)

| model | FF | FT | TF | TT |
|---|---|---|---|---|
| gatr_cos | 17.77 | 112.37 | 17.72 | 17.76 |
| dit | 19.42 | 111.90 | 33.26 | 34.31 |
| i2s | 17.31 | 122.51 | 19.06 | 20.48 |
| wignerd | 18.71 | 120.47 | 18.16 | 19.38 |

gap(FF) = GATr-cos - i2s = +0.46; gap(TT) = GATr-cos - wignerd = -1.62; delta = gap(FF) - gap(TT) = +2.07.

Verdict: **confirmed** (confirmed: delta > 1; rejected: delta < -1; otherwise more seeds are needed). GATr-cos is the best model on symmetric data only if gap(TT) < 0.

## Median error, all validation images (degrees)

| model | FF | FT | TF | TT |
|---|---|---|---|---|
| gatr_cos | 11.25 | 115.83 | 11.75 | 11.79 |
| dit | 12.35 | 114.73 | 21.05 | 21.98 |
| i2s | 11.70 | 125.20 | 12.24 | 12.95 |
| wignerd | 12.84 | 122.02 | 12.49 | 13.49 |

## Acc@15, all validation images

| model | FF | FT | TF | TT |
|---|---|---|---|---|
| gatr_cos | 0.581 | 0.054 | 0.573 | 0.572 |
| dit | 0.552 | 0.044 | 0.418 | 0.401 |
| i2s | 0.581 | 0.052 | 0.563 | 0.546 |
| wignerd | 0.552 | 0.045 | 0.561 | 0.536 |

## Acc@30, all validation images

| model | FF | FT | TF | TT |
|---|---|---|---|---|
| gatr_cos | 0.754 | 0.119 | 0.765 | 0.760 |
| dit | 0.728 | 0.100 | 0.590 | 0.579 |
| i2s | 0.762 | 0.120 | 0.745 | 0.726 |
| wignerd | 0.756 | 0.107 | 0.770 | 0.748 |

## Part A, the held-out 90 % of the training pool: mean of per-class medians

| model | FF | FT | TF | TT |
|---|---|---|---|---|
| gatr_cos | 17.42 | 111.71 | 17.27 | 17.43 |
| dit | 19.14 | 111.57 | 32.18 | 33.33 |
| i2s | 17.11 | 122.20 | 18.59 | 19.98 |
| wignerd | 18.44 | 119.99 | 17.81 | 18.97 |

## Part B, PASCAL3D+ val: mean of per-class medians

| model | FF | FT | TF | TT |
|---|---|---|---|---|
| gatr_cos | 25.45 | 120.26 | 25.35 | 27.57 |
| dit | 25.92 | 117.34 | 49.94 | 49.39 |
| i2s | 28.50 | 131.33 | 30.53 | 32.79 |
| wignerd | 25.47 | 125.54 | 27.69 | 29.33 |

## Only crops that lie inside the photograph: mean of per-class medians

| model | FF | FT | TF | TT |
|---|---|---|---|---|
| gatr_cos | 22.02 | 120.24 | 22.20 | 24.91 |
| dit | 24.53 | 119.35 | 35.56 | 40.50 |
| i2s | 23.39 | 127.75 | 22.40 | 26.20 |
| wignerd | 22.98 | 129.22 | 21.77 | 26.05 |

## Error against the roll of the validation image

![median error against the roll](pascal_sym_10pct_theta.png)

## Caveats

* one seed per cell; differences of a degree or so between models are within what a reseed can move.
* The symmetry is the roll about the optical axis only, SO(2); out-of-plane rotations need the CAD renders of stage 2.
* Crops are framed by the box's circumscribed circle in both arms (the object is smaller than in Image2Sphere's crop), so the numbers are not comparable with published PASCAL3D+ results.
* Share of crops that reach beyond the photograph: 0.84 upright, 0.91 rolled; mean aperture radius 1.00 of the full disc (1.00 = no aperture). Without the aperture the photograph's straight border is visible in those crops and tells the roll.
* The validation set has two sources: mostly ImageNet images in part A, PASCAL VOC in part B.
* The rolled arm is also an augmentation: it never shows the same picture twice, while the upright arm repeats each of its 1,837 crops about 12 times per epoch. A difference between the arms mixes the effect of symmetry with that of regularisation.
* All four models use the common protocol (AdamW, lr 1e-4 x sqrt(2), cosine). Wigner-D had only been trained with SGD in this repository, so its numbers are for an optimiser it was not tuned for.
