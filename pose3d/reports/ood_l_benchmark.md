# Benchmark 3: out-of-distribution symmetry order (OOD L)

**Question.** Does a pose-distribution model trained on regular n-gonal pyramids with n in a training set produce the
correct n-fold distribution for an n it has never seen? The comparison is with DORE (Kim, Park & Cho, *Distributional
Estimation of 3D Object Orientation*, NeurIPS 2026, [arXiv 2612.05063](https://arxiv.org/abs/2612.05063)), whose
spectral head keeps Wigner-D degrees l <= L_max and fixes L_max **before training** from the symmetries detected in the
training set.

Status: *in progress*. Every number below comes from a Kaggle kernel log; kernel refs are listed with each run.

## 1. DORE's protocol and the limitation tested here

DORE predicts the Wigner-D coefficients of an orientation density f on SO(3) up to degree L_max with an SO(3)-equivariant
point-cloud network (Vector Neurons backbone + e3nn spectral head). The facts that matter here (DORE Sec. 4.1, 4.5, 4.6,
App. D.3, F.4):

* **Symmetry vocabulary:** an automatic labeller assigns each training shape one of C_n, D_n with n <= 6 (or none).
* **Band rule (their Eq. 9):** L_sym = max{ l(G) : G labels at least 2 % of a class's training shapes }, with
  l(C_n) = l(D_n) = n, floor 2. On ShapeNet this gives L = 2/2/2/4/6/2 for airplane/car/chair/table/lamp/cellphone.
* **Why the band matters (their Prop. 1):** an n-fold orbit first becomes expressible at degree l = n. Truncated below
  n, the C_n target is the flat ridge of SO(2) about the symmetry axis: the n modes merge into a ring (their Fig. 8;
  their lamp C_6 predictions at L = 4 have azimuthal uniformity v = 1.00).
* **Test-time:** L_max is fixed by the training labels (test data never influences it). A test shape whose order exceeds
  L_max can therefore only be predicted as a ring: its turn about the axis is a guess.

So a DORE-style model trained on orders up to m = max(train n) has L = m. For a test order n > m, the best it can output
is the ring, whose nearest-equivalent error is uniform on [0, 180/n] degrees. Its **median is 90/n degrees**: 10.0 (n = 9),
9.0 (10), 8.2 (11), 7.5 (12), 6.9 (13). For n <= m (including an unseen n inside the range, here 7) the band suffices,
and whether the model transfers is an empirical question.

Our claim to test: a band-free model (Scaled GATr flow; DiT-geobias flow) can put the n modes of an unseen n in the right
place, beyond the training band.

## 2. Setup

**Data** (Kaggle dataset `ainursarimov/ngon-bottom`; generator `pose3d/pose3d/datasets/ngon.py`, renderer
`datasets/symsol_chile.py` from the SYMSOL-CHILE kernels). Regular n-gonal pyramids (apex (0,0,1), base a regular n-gon
in z = -1 at radius 1, scaled by 1/sqrt 2), rotation group C_n about the object axis e3. **Bottom view:** the pose is
R = Rz(theta), theta uniform; the base faces the camera, so the image is a filled regular n-gon (grey uint8, 224 px)
and the only unknown is the turn theta, defined modulo 360/n. 10,000 training and 1,000 test views per shape, seeded per
(view, split, shape).

**Split.** Train on pyr3, pyr4, pyr5, pyr6, pyr8. Test on pyr3..pyr13:

| split | shapes | meaning |
|---|---|---|
| in | 3, 4, 5, 6, 8 | seen in training (new views) |
| interp | 7 | unseen, inside the training range |
| extrap | 9, 10, 11, 12, 13 | unseen, above max(train n) = 8 |

**Models** (ResNet-50 ImageNet backbone, AdamW 1e-4 with sqrt batch scaling, cosine schedule, batch 64, one RTX Pro 6000,
no EMA; the full flag lists are in `pose3d/notebooks/ngon-rtx-runner.ipynb`):

| name | model | band limit |
|---|---|---|
| GATr-cos | Scaled GATr flow on Spin(3): GATr vector field with cosine-directed attention over vector + bivector parts and a learnable inverse temperature per head and block (start 120, cap 1000, the SYMSOL-CHILE bottom-view recipe); 368 sphere-cloud condition tokens (HEALPix nside 8 hemisphere, 14 x 14 feature map) | none chosen |
| DiT-geobias | DiT vector field over the same sphere-cloud tokens; attention logits plus a fixed s cos(angle(R d_h, x_j)), s = 120 (s = 30 would pass only l <~ 8: exp(s cos) weights degree l by ~exp(-l(l+1)/(2s))) | none chosen (s sets a soft one, ~sqrt(2s) ~ 15) |
| Wigner-D L=8 | Image2Sphere trunk regressing Wigner-D coefficients up to L = 8 (Lee & Cho 2024 head); **DORE-style**: L = the largest symmetry order in training | L = 8 |

DiT-geobias keeps the repo's default DiT width (dim 112, 4 heads, 4 blocks; 1.16 M parameters in the field against
GATr's 0.10 M), the recipe of the earlier hsym "DiT + bias" runs.

**Metrics** (`pose3d/pose3d/engine/ngon_eval.py`; all symbols are defined in its docstring). Per test shape, on the first
100 test images, S = 32 samples per image (a flow's raw ODE samples; for Wigner-D, draws from max(score, 0) on the
level-5 SO(3) grid):

* `ne_med`: median over samples of the nearest-equivalent error min_j angle(R^T S, Rz(2 pi j / n)) (degrees);
* `axis_med`: median angle between the predicted and true object axis;
* twist spectrum R_k = |mean_s exp(i k phi_s)|, k = 1..16, where phi_s is the twist of R^T S_s about e3. An even spread
  over the n correct poses gives R_k ~ 1 at multiples of n and ~0 elsewhere (noise floor sqrt(pi/(4S)) = 0.16); collapse
  to one pose gives R_k ~ 1 for every k; a training shape's m-fold answer gives peaks at multiples of m. `R_n` and the
  peak position `peak_k` summarise it;
* `coverage` (fraction of the n poses with at least half their fair share of samples) and `eff_modes`;
* Wigner-D only: the density's own spectrum along the ring R Rz(phi) (`ring_F_k`), free of sampling noise;
* GATr-cos only: the learned inverse temperatures at the end (`NGON_TEMPERATURE`), for the question of whether training
  on n <= 8 sharpens attention enough for l = 13;
* the usual medoid nearest-equivalent median error per class (`symsol_test_views` = 200 per shape).

## 3. Runs

| run | kernel | model | train views / shape | epochs | seed | status |
|---|---|---|---|---|---|---|
| timing pilot (RTX) | `ainursarimov/ngon-ood-pilot` (account14) | all three | 1,000 | 1 | 0 | never started (Kaggle queue); superseded by a CPU no-op |
| timing pilot (RTX) | `samson12345423/ngon-ood-pilot` (account2) | all three | 1,000 | 1 | 0 | same |
| timing pilot (T4) | `valeriykryuchin/ngon-ood-pilot-t4` (account10) | all three | 500 | 1 | 0 | same |
| main | `ainursarimov/ngon-ood-cos-s0` (account14) | GATr-cos | 10,000 | 12 | 0 | queued 16:47 UTC |
| main | `arynabiaroza/ngon-ood-dit-s0` (account11), runs in order | Wigner-D L=8, then DiT-geobias | 10,000 | 12 | 0 | queued 16:49 UTC |

One seed per model (the user's choice for now).

## 4. Results

One seed (0) per model. "medoid" = the final evaluation's median nearest-equivalent error of the medoid prediction,
100 test views per shape (degrees). Ring guess = 90/n, the median error of a model that knows the axis and guesses
the turn (what a band limit below n forces).

### 4.1 Wigner-D L = 8 (DORE-style), 12 epochs (`arynabiaroza/ngon-ood-dit-s0`, first run; 9.1 min wall, 37 s/epoch)

| | pyr3 | pyr4 | pyr5 | pyr6 | **pyr7** | pyr8 | **pyr9** | **pyr10** | **pyr11** | **pyr12** | **pyr13** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| split | in | in | in | in | interp | in | extrap | extrap | extrap | extrap | extrap |
| medoid (deg) | 0.84 | 1.18 | 1.33 | 1.33 | **22.28** | 4.31 | 7.79 | 8.04 | 5.26 | 9.30 | 6.09 |
| ring guess 90/n | 30.0 | 22.5 | 18.0 | 15.0 | 12.9 | 11.3 | 10.0 | 9.0 | 8.2 | 7.5 | 6.9 |
| density ring peak k | 3 | 4 | 5 | 6 | **6** | (2) | (6) | (2) | (4) | (2) | (4) |
| ring flatness | 0.00 | 0.00 | 0.00 | 0.00 | 0.48 | 0.85 | 0.85 | 0.88 | 0.85 | 0.86 | 0.87 |

(ring peak k in parentheses: no real peak, every |F_k| / F_0 <= 0.02, i.e. a flat ring.)

* **Seen orders 3..6:** the density along the twist ring has its peak exactly at k = n (|F_n| / F_0 = 0.77, 0.70, 0.57, 0.50).
* **Unseen pyr7 (inside the band):** the density is 6-fold (peak k = 6, |F_6| / F_0 = 0.15, |F_7| = 0.00): the model
  answers the nearest training shape's symmetry. Its error, 22.3 deg, is worse than guessing (12.9).
* **Unseen pyr9..13 (above the band):** a flat ring (flatness ~0.85, every |F_k| / F_0 <= 0.02), the band-limit failure
  of section 1; the medoid errors (5.3..9.3) are those of guessing the turn (6.9..10.0, with 100-image noise).
* **Seen pyr8:** also flat: in 12 epochs (7 min of training) the head never resolved its own top degree l = 8; the
  argmax still lands within 4.3 deg. Compute-matched controls (40 epochs; L = 16) are in 4.4.
* Its sample-based metrics (ne_med 22..58 deg, axis_med 20..46 deg) describe how broad a band-limited density is
  (samples drawn from max(score, 0)); they are not comparable with a flow's samples and are not used for the ranking.

### 4.2 DiT-geobias (s = 120), 12 epochs (`arynabiaroza/ngon-ood-dit-s0`, second run; ~150 s/epoch, 33 min wall)

| | pyr3 | pyr4 | pyr5 | pyr6 | **pyr7** | pyr8 | **pyr9** | **pyr10** | **pyr11** | **pyr12** | **pyr13** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| split | in | in | in | in | interp | in | extrap | extrap | extrap | extrap | extrap |
| medoid (deg) | 0.21 | 0.21 | 0.22 | 0.20 | **0.28** | 0.27 | **0.57** | **2.87** | **4.53** | 7.54 | 7.59 |
| ring guess 90/n | 30.0 | 22.5 | 18.0 | 15.0 | 12.9 | 11.3 | 10.0 | 9.0 | 8.2 | 7.5 | 6.9 |
| samples: ne_med | 0.24 | 0.24 | 0.23 | 0.22 | 0.32 | 0.31 | 0.67 | 2.50 | 5.09 | 6.74 | 6.90 |
| samples: axis_med | 0.15 | 0.15 | 0.14 | 0.15 | 0.20 | 0.17 | 0.29 | 0.52 | 0.56 | 0.48 | 0.42 |
| twist spectrum peak k | 3 | 4 | 5 | 6 | **7** | 8 | **9** | **10** | **11** | (4) | (4) |
| R_n | 1.00 | 1.00 | 0.99 | 0.99 | **0.99** | 0.97 | **0.89** | **0.61** | **0.34** | 0.17 | 0.18 |
| coverage | 0.97 | 0.98 | 0.90 | 0.91 | 0.88 | 0.93 | 0.88 | 0.84 | 0.78 | 0.69 | 0.58 |

(Noise floor of R_k with S = 32: 0.16. Coverage of an exactly even sampler at S = 32 drops with n by multinomial
noise alone, to ~0.8 at n = 11..13, so the coverage of 7..11 is that of an even spread.)

* **Unseen pyr7 and pyr9:** solved as well as the training shapes: the samples sit on all n correct poses (R_n 0.99 and
  0.89, peak exactly at k = n, coverage like the seen shapes), median error 0.3 / 0.6 deg.
* **pyr10, pyr11:** still the right symmetry (peak at k = n; R_n 0.61, 0.34), blurrier: 2.9 / 4.5 deg, half the ring guess.
* **pyr12, pyr13:** lost: no peak at n (R_n at the noise floor), errors at the ring-guess level; the axis stays right
  (0.4..0.5 deg). The weak excess at k = 4, 5 (R_4 0.36 / 0.43) is a 4-fold bias in the turn, not an answer of a training
  order's set (no peak at 3, 5, 6 or 8 above it).
* **Extrapolation fades with training.** Validation medoid errors for pyr11 / 12 / 13 at epochs 1, 4, 7, 10, 12:
  3.2 / 3.6 / 4.2, 6.9 / 6.7 / 6.7, 6.1 / 6.5 / 5.0, 5.5 / 5.8 / 6.7, 5.8 / 7.6 / 7.2, while pyr7 / pyr9 / pyr10 improve
  or hold (1.4 -> 0.3, 2.3 -> 0.6, 2.6 -> 2.5). Training longer on n <= 8 sharpens what it knows and erodes the far
  extrapolation.

### 4.3 GATr-cos, 12 epochs (`ainursarimov/ngon-ood-cos-s0`; ~497 s/epoch)

*(pending; epoch 1: 40.5 deg overall median)*

### 4.4 Wigner-D controls (`ngon-ood-wd-ctrl`)

*(pending: L = 8 for 40 epochs, compute-matched; L = 16 for 40 epochs, band covering every test n)*

## 5. Notes

* `tests/test_symsol_chile.py`: 6 of its 10 tests fail on this branch (they test the SYMSOL-CHILE set numbers 5..13 of
  `datasets/symsol.py`, which this branch does not carry); the renderer tests that `ngon.py` relies on pass.
