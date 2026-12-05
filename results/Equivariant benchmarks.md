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

## 3. hsym: untextured CAD renders, full train, random SO(3) poses

Test sets: `uniform` = random rotations, `orig` = annotated pose. "sym" = symmetry-aware scoring over 12 classes (identical-looking poses count as correct); "10 cl" = without bottle and diningtable.

| model | uniform, 10 cl | uniform, sym | orig, 10 cl | orig, sym |
|---|---|---|---|---|
| GATr-cos | **1.17** | **1.11** | **0.70** | **0.65** |
| DiT | 2.05 | 1.97 | 0.92 | 0.87 |
| Wigner-D | 2.64 | 2.82 | 1.42 | 1.38 |
| Image2Sphere | 3.44 | 3.29 | 2.41 | 2.42 |
| DiT + bias | — | — | — | — |

## 4. hsym10: same as 3, 10 % train (1,837 objects), RTX

| model | uniform, 10 cl | uniform, sym | orig, 10 cl | orig, sym |
|---|---|---|---|---|
| GATr-cos | **7.64** | **7.13** | **3.37** | **3.25** |
| DiT | 18.51 | 18.41 | 4.98 | 5.12 |
| DiT + bias | 15.92 | 15.35 | 4.54 | 4.52 |

## 5. Bottles on real Pascal (full train, upright): plain vs symmetry-aware

| model | MRE plain | MRE sym |
|---|---|---|
| Clifford-STF | 8.65 | 8.59 |
| DiT | 8.87 | 8.80 |
| GATr-cos | 9.25 | 9.19 |
| Image2Sphere | 9.81 | 9.75 |

## 6. Zero-shot roll: full Pascal, trained upright, tested rolled (MRE by roll angle)

| model | 0–10° | 10–30° | 30–60° | 60–90° | 90–180° |
|---|---|---|---|---|---|
| GATr-cos | 7.6 | 8.0 | 16.4 | 92.1 | 157.8 |
| Clifford-STF | 7.4 | 8.6 | 17.6 | 92.5 | 157.2 |
| DiT | 7.3 | 8.8 | 17.7 | 93.2 | 156.2 |
