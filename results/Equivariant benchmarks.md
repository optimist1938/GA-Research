# Equivariant benchmarks

MRE = mean over classes of the per-class median rotation error (°), lower is better. "A → B" = trained with recipe A, scored on test set B. One seed per cell.

## 1. psym10d: real photos, 10 % train, roll, disc crop (main)

| model | upright → upright | upright → rolled | rolled → upright | rolled → rolled |
|---|---|---|---|---|
| GATr-cos | 21.36 | 112.13 | 21.76 | **21.68** |
| Wigner-D | 20.62 | 118.12 | 22.72 | 24.29 |
| DiT + bias | — | — | 25.81 | 26.82 |
| Image2Sphere | 24.49 | 132.09 | 27.58 | 29.10 |
| DiT | 19.29 | 109.81 | 39.19 | 40.53 |

## 2. psym10: real photos, 10 % train, roll, plain crop (photo border visible)

| model | upright → upright | upright → rolled | rolled → upright | rolled → rolled |
|---|---|---|---|---|
| GATr-cos | 17.77 | 112.37 | 17.72 | **17.76** |
| Wigner-D | 18.71 | 120.47 | 18.16 | 19.38 |
| Image2Sphere | 17.31 | 122.51 | 19.06 | 20.48 |
| DiT | 19.42 | 111.90 | 33.26 | 34.31 |
| DiT + bias | — | — | — | — |

## 3. hsym: Pascal objects rendered from their 3D models, each in its original pose + 4 random 3D rotations

MRE over the whole validation set (6,545 renders), all 12 classes; a symmetric object (e.g. a bottle turned about its own axis) is scored against its nearest identical-looking pose.

| model | 10 % train | 100 % train |
|---|---|---|
| GATr-cos | **6.25** | **1.02** |
| DiT + bias | 12.32 | — |
| DiT | 14.68 | 1.74 |
| Wigner-D | 18.74 | 2.50 |
| Image2Sphere | 24.37 | 3.08 |

## 4. Bottles on real Pascal (full train, upright): plain vs symmetry-aware

| model | MRE plain | MRE sym |
|---|---|---|
| Clifford-STF | 8.65 | 8.59 |
| DiT | 8.87 | 8.80 |
| GATr-cos | 9.25 | 9.19 |
| Image2Sphere | 9.81 | 9.75 |

## 5. Zero-shot roll: full Pascal, trained upright, tested rolled (MRE by roll angle)

| model | 0–10° | 10–30° | 30–60° | 60–90° | 90–180° |
|---|---|---|---|---|---|
| GATr-cos | 7.6 | 8.0 | 16.4 | 92.1 | 157.8 |
| Clifford-STF | 7.4 | 8.6 | 17.6 | 92.5 | 157.2 |
| DiT | 7.3 | 8.8 | 17.7 | 93.2 | 156.2 |
