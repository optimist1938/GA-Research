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

## 3. hsym: untextured CAD renders

Every object is rendered 5 times: once in its original Pascal pose and 4 times in random poses we added. One training per model on all renders mixed. The validation set is split into the same two parts: **random poses** (5,236 images, the hard test) and **original pose** (1,309 images).
10 cl = without bottle and diningtable · 12 cl = all classes · sym = all classes, scored to the nearest identical-looking pose (bottle turned about its axis = no error; scoring only, no relabelling).

| model        | train data | random, 10 cl | random, 12 cl | random, sym | original pose, 10 cl | original pose, 12 cl | original pose, sym |
| ------------ | ---------- | ------------- | ------------- | ----------- | ---------------- | ---------------- | -------------- |
| GATr-cos     | 10 %       | **7.64**      | **19.42**     | **7.13**    | **3.37**         | **3.45**         | **3.25**       |
| DiT + bias   | 10 %       | 15.92         | 26.34         | 15.35       | 4.54             | 5.06             | 4.52           |
| DiT          | 10 %       | 18.51         | 28.86         | 18.41       | 4.98             | 5.38             | 5.12           |
| GATr-cos     | 100 %      | **1.17**      | **9.99**      | **1.11**    | **0.70**         | **0.70**         | **0.65**       |
| Wigner-D     | 100 %      | 2.64          | 13.05         | 2.82        | 1.42             | 1.44             | 1.38           |
| DiT          | 100 %      | 2.05          | 16.26         | 1.97        | 0.92             | 0.96             | 0.87           |
| Image2Sphere | 100 %      | 3.44          | 18.64         | 3.29        | 2.41             | 2.51             | 2.42           |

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
