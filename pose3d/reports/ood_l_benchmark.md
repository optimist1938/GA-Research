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
| DiT-geobias | DiT vector field over the same sphere-cloud tokens; attention logits plus a fixed s cos(angle(R d_h, x_j)) with the default s = 30 (`--dit_geobias_scale`, config default; the kernels did not override it) | none chosen (the kernel exp(s cos) weights degree l of a single bias term by roughly exp(-l(l+1)/(2s)), a soft scale sqrt(2s) ~ 8 at s = 30; this is a per-layer attention kernel, not a cap on the output's degree, and 4.2 shows the model resolving order 9 regardless) |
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
| main | `ainursarimov/ngon-ood-cos-s0` (account14, version 3) | GATr-cos | 10,000 | 12 | 0 | done 17:45 UTC, 38 min |
| main | `arynabiaroza/ngon-ood-dit-s0` (account11, version 2), runs in order | Wigner-D L=8, then DiT-geobias | 10,000 | 12 | 0 | done 17:31 UTC (9 + 33 min) |
| control | `ainursarimov/ngon-ood-wd-ctrl` (account14) | Wigner-D L=8 and L=16, 40 epochs each | 10,000 | 40 | 0 | done 19:35 UTC (27 + 48 min) |
| control | `arynabiaroza/ngon-ood-cos-wide` (account11) | GATr-cos, 16 mv / 128 s channels | 10,000 | 12 | 0 | done ~19:48 UTC (72.6 min) |
| control | `ainursarimov/ngon-ood-dit-small` (account14) | DiT-geobias, dim 21, 8 heads | 10,000 | 12 | 0 | done 19:13 UTC (36 min) |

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

### 4.2 DiT-geobias (s = 30), 12 epochs (`arynabiaroza/ngon-ood-dit-s0`, second run; ~150 s/epoch, 33 min wall)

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

### 4.3 GATr-cos (Scaled GATr), 12 epochs (`ainursarimov/ngon-ood-cos-s0`; 147 s/epoch after a 497 s first epoch, 38 min wall)

| | pyr3 | pyr4 | pyr5 | pyr6 | **pyr7** | pyr8 | **pyr9** | **pyr10** | **pyr11** | **pyr12** | **pyr13** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| split | in | in | in | in | interp | in | extrap | extrap | extrap | extrap | extrap |
| medoid (deg) | 0.33 | 0.45 | 0.48 | 0.34 | **5.32** | 0.47 | **8.25** | **13.16** | **9.34** | 6.61 | 7.14 |
| ring guess 90/n | 30.0 | 22.5 | 18.0 | 15.0 | 12.9 | 11.3 | 10.0 | 9.0 | 8.2 | 7.5 | 6.9 |
| samples: ne_med | 0.42 | 0.44 | 0.45 | 0.39 | 5.27 | 0.49 | 7.80 | 13.01 | 9.43 | 7.50 | 6.95 |
| samples: axis_med | 0.24 | 0.21 | 0.21 | 0.20 | 0.30 | 0.26 | 0.30 | 0.30 | 0.29 | 0.27 | 0.28 |
| twist spectrum peak k | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | **8** | **8** | **8** |
| R_n | 0.99 | 1.00 | 0.99 | 0.99 | 0.56 | 0.95 | 0.77 | 0.57 | 0.21 | 0.17 | 0.16 |

Learned inverse temperatures at the end (start 120, cap 1000; 4 blocks x 8 heads): 103..118, median ~111. **Training on
n <= 8 did not sharpen the attention**; it drifted slightly down.

### 4.4 Phase-aware view of the samples (`scripts/ngon_posthoc.py` on the three `.ngon.npz`; `ood_l_logs/posthoc_phase_metrics.md`)

R_n only says the samples form *some* n-fold set; it does not say whether that set sits at the true turn. A_n
(aligned n-fold strength, 1 = the n-fold set at the right turn, 0 = at a random turn or absent), psi (the turn offset of
the predicted n-fold set; random gives median 90/n) and the per-image dominant order (the k in 3..16 with the largest
R_k) separate "knows the order" from "knows where the vertices are":

| model | metric | pyr7 | pyr9 | pyr10 | pyr11 | pyr12 | pyr13 |
|---|---|---|---|---|---|---|---|
| DiT-geobias | A_n | **0.99** | **0.89** | **0.61** | 0.30 | 0.08 | 0.01 |
| | median offset (deg) | 0.13 | 0.27 | 0.71 | 1.83 | 3.84 | 6.90 |
| | images whose dominant order is n | 0.95 | 1.00 | 0.99 | 0.47 | 0.05 | 0.01 |
| | ... is a training order != n | 0.00 | 0.00 | 0.00 | 0.25 | 0.80 (k = 4) | 0.91 (k = 4) |
| GATr-cos | A_n | 0.51 | 0.27 | **-0.43** | -0.12 | 0.00 | 0.00 |
| | median offset (deg) | 2.67 | 7.69 | **14.07** | 12.30 | 7.94 | 6.70 |
| | images whose dominant order is n | 0.82 | **1.00** | 0.86 | 0.06 | 0.01 | 0.00 |
| | ... is a training order != n | 0.10 | 0.00 | 0.11 | 0.54 (k = 8) | 0.76 (k = 8) | 0.58 (k = 8) |
| Wigner-D L = 8 | A_n | 0.01 | 0.00 | 0.01 | 0.00 | -0.01 | 0.00 |
| | median offset (deg) | 12.2 | 10.1 | 9.0 | 8.0 | 8.0 | 7.4 |
| random offset (90/n) | | 12.9 | 10.0 | 9.0 | 8.2 | 7.5 | 6.9 |

* **DiT-geobias** knows both the order and where the vertices are for unseen n = 7, 9, 10 (A_n 0.99 / 0.89 / 0.61, offsets
  under 1 deg), half of the 11-gon images, and gives up at 12 / 13 with a 4-fold answer (a training order).
* **GATr-cos** knows the *order* of the unseen 9- and 10-gons (dominant order = n in 100 % / 86 % of images) but puts the
  n-fold set at the wrong turn: random on pyr9 (offset 7.7 ~ 10.0), and on pyr10 **systematically half a period off**
  (offset 14.1 of at most 18, A_n = -0.43): it places the vertices where the edge midpoints are. On pyr7 it is half right
  (A_7 = 0.51). On 11..13 it answers the largest training order, 8 (memorisation).
* **Wigner-D L = 8** has no aligned n-fold component on any unseen shape (A_n ~ 0); its pyr7 density is 6-fold and its
  9..13 densities are flat rings (4.1).

### 4.5 Wigner-D controls (`ainursarimov/ngon-ood-wd-ctrl`; L = 8 then L = 16, 40 epochs each, 27 + 48 min wall)

Two questions: does the 12-epoch Wigner-D lose only for lack of training (it ran 9 min against 33-38 min for the
flows), and does it extrapolate once its band L covers every test order (L = 16 >= 13)? The L = 16 run evaluates on the
HEALPix grid of recursion level 4 instead of 5 (`--i2s_eval_rec_level 4`, for memory); everything else is as in 4.1.

Medoid error (deg) and the ring-density diagnostics ("ring" = the model's density on the circle of rotations that
share the true axis; ring_peak_k = its strongest Fourier order k, ring_flatness = min / max of the ring density, averaged
over test images, so 1 is a flat ring and 0 a ring with an empty gap):

| run | metric | pyr3 | pyr4 | pyr5 | pyr6 | pyr7 | pyr8 | pyr9 | pyr10 | pyr11 | pyr12 | pyr13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L = 8, 12 ep (4.1) | medoid | 0.84 | 1.18 | 1.33 | 1.33 | 22.3 | 4.31 | 7.79 | 8.04 | 5.26 | 9.30 | 6.09 |
| L = 8, 40 ep | medoid | 1.14 | 1.19 | 0.82 | 1.28 | 8.00 | 1.32 | 6.79 | 3.74 | 8.62 | 10.1 | 9.85 |
| L = 16, 40 ep | medoid | 1.50 | 1.62 | 1.14 | 1.74 | 5.34 | 1.43 | 10.6 | 13.9 | 4.69 | 9.94 | 7.16 |
| L = 8, 40 ep | ring_peak_k / flatness | 3 / 0.00 | 4 / 0.00 | 5 / 0.00 | 6 / 0.00 | 6 / 0.44 | 8 / 0.44 | 8 / 0.63 | 8 / 0.56 | 8 / 0.70 | 8 / 0.69 | 8 / 0.73 |
| L = 16, 40 ep | ring_peak_k / flatness | 3 / 0.00 | 4 / 0.00 | 5 / 0.00 | 6 / 0.00 | 8 / 0.00 | 8 / 0.00 | 8 / 0.00 | 8 / 0.00 | 8 / 0.09 | 8 / 0.07 | 8 / 0.01 |
| L = 8, 40 ep | A_n (sampled) | 0.29 | 0.37 | 0.22 | 0.33 | 0.02 | 0.30 | 0.02 | -0.00 | 0.01 | -0.01 | 0.01 |
| L = 16, 40 ep | A_n (sampled) | 0.31 | 0.31 | 0.26 | 0.26 | 0.02 | 0.20 | -0.01 | 0.02 | 0.00 | 0.02 | -0.00 |

(A_n of samples drawn from the grid density is low even in distribution, 0.2-0.4, because the density is broad at
this training length: ne_med of samples is 25-57 deg against a medoid of ~1 deg. The ring diagnostics and the medoid
are the meaningful Wigner-D numbers.)

* **More training does not make Wigner-D L = 8 extrapolate.** The ring for n = 9..13 stops being flat (flatness 0.85 ->
  0.6-0.7) but its peak is k = 8, the largest training order, not n; the medoid errors stay at the ring guess 90/n
  (n = 10 is 3.7, below the 9.0 guess, the others 6.8-10.1). In-distribution and the 8-gon improve (pyr8 4.3 -> 1.3).
* **A band that covers the test orders does not either.** With L = 16 every ring is structured (flatness <= 0.09) but
  always 8-fold for n >= 7 (for n = 9, 10, 11, 13: |F_8| / F_0 = 0.63, 0.60, 0.45, 0.54 against |F_n| / F_0 ~ 0.01): the head can represent a 9..13-fold ring and never learns to emit one, because no training
  shape asks for degrees above 8. Its unseen-order errors (4.7-13.9) are at or above the ring guess; for n = 10 the
  8-fold answer is worse than guessing. So DORE's band rule is a sufficient reason for failure, not the only one:
  a spectral density head trained on n <= 8 maps an unseen order to the nearest trained one whatever its L.

### 4.6 Capacity-swapped flows (`arynabiaroza/ngon-ood-cos-wide`, `ainursarimov/ngon-ood-dit-small`)

Does DiT-geobias beat GATr-cos only because its vector field is 12 x larger? Two runs swap the sizes: GATr-cos widened
to 16 multivector / 128 scalar channels (0.89 M field parameters, 77 % of DiT's 1.16 M; 12 epochs, 663 s first epoch
then ~310 s, 72.6 min wall) and DiT-geobias shrunk to dim 21 with 8 heads (0.097 M, GATr's 0.096 M; ~170 s/epoch,
36 min wall). Parameter counts are of the vector-field module alone, built locally with these flags; everything else
(encoder, tokens, s = 30, temperature start 120 / cap 1000, optimiser, data) as in 4.2 / 4.3.

| run | field params | metric | pyr7 | pyr9 | pyr10 | pyr11 | pyr12 | pyr13 |
|---|---|---|---|---|---|---|---|---|
| ring guess 90/n | | medoid | 12.9 | 10.0 | 9.0 | 8.2 | 7.5 | 6.9 |
| GATr-cos (4.3) | 0.096 M | medoid | 5.32 | 8.25 | 13.2 | 9.34 | 6.61 | 7.14 |
| GATr-cos wide | 0.89 M | medoid | 2.71 | 6.21 | 10.4 | 9.37 | 5.68 | 5.79 |
| DiT-geobias (4.2) | 1.16 M | medoid | 0.28 | 0.57 | 2.87 | 4.53 | 7.54 | 7.59 |
| DiT-geobias small | 0.097 M | medoid | 0.61 | 1.35 | 2.80 | 5.64 | 6.75 | 6.19 |
| GATr-cos (4.3) | | A_n / dom_n | 0.51 / 0.82 | 0.27 / 1.00 | -0.43 / 0.86 | -0.12 / 0.06 | 0.00 / 0.01 | 0.00 / 0.00 |
| GATr-cos wide | | A_n / dom_n | 0.78 / 0.99 | 0.15 / 0.21 | -0.14 / 0.36 | 0.00 / 0.00 | 0.06 / 0.01 | 0.03 / 0.00 |
| DiT-geobias (4.2) | | A_n / dom_n | 0.99 / 0.95 | 0.89 / 1.00 | 0.61 / 0.99 | 0.30 / 0.47 | 0.08 / 0.05 | 0.01 / 0.01 |
| DiT-geobias small | | A_n / dom_n | 0.88 / 0.82 | 0.69 / 1.00 | 0.57 / 1.00 | 0.33 / 0.64 | 0.15 / 0.12 | 0.05 / 0.07 |

(A_n = phase-aligned n-fold strength of the samples, 1 = every sample on a true equivalent, 0 = no alignment;
dom_n = share of test images whose strongest twist order is n; see 4.4.) In distribution both swapped runs match their
originals (medoid 0.26-0.38 deg on pyr3..8).

* **Capacity is not DiT's advantage.** At GATr's size DiT-geobias still recovers the order of 9- and 10-gons in every
  image and their turn half of the way (A_9 0.69, A_10 0.57), close to the large DiT; it is a little worse at 9
  (1.35 vs 0.57 deg) and the same at 10-11.
* **Capacity does not make GATr-cos extrapolate.** Nine times wider, GATr-cos interpolates the 7-gon better
  (A_7 0.51 -> 0.78, 7-fold in 99 % of images) but extrapolates *less*: the small model knew the order of 9- and
  10-gons (dom_n 1.00 / 0.86), the wide one answers 8-fold for half the 9- and 10-gons and for 76-86 % of the
  11..13-gons. Its medoid errors on 9..13 stay at the ring guess. Its attention temperatures again stay near the
  start (block medians 100-122, from 120), as in 4.3.
* Per-epoch validation of the wide run (12 epochs; median rotation error over all training shapes, deg): 11.3
  (epoch 1), 11.8 (3), 3.0 (6), 2.8 (9), 1.9 (12); train loss 3.07 -> 1.81. It was still improving, so a longer run
  might move the in-distribution numbers. The n-gon metrics are computed only after the last epoch, so whether
  extrapolation would appear with longer training is not measured here.

## 5. Comparison with DORE and conclusions (seed 0)

**Ranking on unseen orders, by aligned error (medoid, deg; lower is better; ring guess = 90/n):**

| unseen n | ring guess | Wigner-D L = 8 (DORE-style) | Wigner-D L = 8, 40 ep | Wigner-D L = 16, 40 ep | GATr-cos | GATr-cos wide | DiT-geobias | DiT-geobias small |
|---|---|---|---|---|---|---|---|---|
| 7 (interp) | 12.9 | 22.3 (6-fold answer) | 8.0 | 5.3 | 5.3 (half aligned) | 2.7 | **0.28** | 0.61 |
| 9 | 10.0 | 7.8 (flat ring) | 6.8 (8-fold ring) | 10.6 (8-fold ring) | 8.3 (9-fold, wrong turn) | 6.2 (8/9-fold mix) | **0.57** | 1.35 |
| 10 | 9.0 | 8.0 (flat ring) | 3.7 (8-fold ring) | 13.9 (8-fold ring) | 13.2 (10-fold, half a period off) | 10.4 | 2.87 | **2.80** |
| 11 | 8.2 | 5.3 (flat ring) | 8.6 | 4.7 | 9.3 (8-fold answer) | 9.4 (8-fold) | **4.53** | 5.64 |
| 12 | 7.5 | 9.3 (flat ring) | 10.1 | 9.9 | 6.6 (8-fold answer) | 5.7 (8-fold) | 7.5 (4-fold answer) | 6.75 |
| 13 | 6.9 | 6.1 (flat ring) | 9.9 | 7.2 | 7.1 (8-fold answer) | 5.8 (8-fold) | 7.6 (4-fold answer) | 6.19 |

At 12-13 every model is at the ring guess (5.7-10.1); the differences there are noise around a guessed turn.

The order that comes out is **DiT-geobias > GATr-cos ~ Wigner-D**, not the hoped-for GATr >= DiT > Wigner-D, and it
survives the controls: compute-matched and band-widened Wigner-D (4.5) and size-swapped flows (4.6).

* **DORE's limitation is real and visible.** A spectral head with the band set from the training symmetries (L = 8)
  outputs a flat ring for every test order above the band (9..13): its turn is a guess, exactly Prop. 1 of DORE.
  Widening the band does not rescue it: at L = 16 the head emits an 8-fold ring for every unseen order (4.5), so for a
  spectral density head the band rule is one cause, and never having been asked for degrees above 8 is another. Inside
  the band it still fails on the unseen 7-gon by answering the nearest training order (6). A band-free flow can do
  better: DiT-geobias recovers order *and* turn of unseen 7-, 9- and 10-gons (A_n 0.99 / 0.89 / 0.61) and half of the
  11-gons, i.e. up to ~1.4 x the largest training order, beyond any band DORE's rule would pick from these training shapes.
* **The advantage is not specific to the equivariant GATr field here.** GATr-cos learns the *order* of unseen 9- and
  10-gons (n-fold structure in 100 % / 86 % of images) but not where the vertices are, and falls back to the largest
  training order (8) beyond that; its attention temperatures did not rise during training (median ~111 from 120), so
  training on n <= 8 does not by itself sharpen it toward l = 13. Nine times the width (0.89 M) helps interpolation
  (7-gon) but not extrapolation, which gets slightly worse (4.6).
* **Why an equivariant field is not guaranteed to transfer here** (the theory of the earlier sessions): an n-fold output
  for an unseen n is guaranteed only if the symmetry acts on the input and the whole pipeline commutes with it. In the
  bottom view the n-fold symmetry is an image roll, and the ResNet -> HEALPix front end is not roll-equivariant, so any
  transfer, GATr's or DiT's, is learned rather than built in.
* **Caveats.** One seed per model (the user's choice for now), so differences of a few tenths of a degree, and
  anything at 12-13, are not resolved. Field size does not explain the DiT / GATr gap: DiT at GATr's size still
  extrapolates, GATr at ~DiT's size does not (4.6). Wigner-D at 40 epochs (27-48 min, more than the flows' 33-73 min
  only for L = 16) behaves as at 12 (4.5). All models see the same 12 epochs (Wigner-D controls: 40); none was tuned
  for extrapolation. DiT-geobias ran at the default s = 30 (an earlier draft said 120; the logged config of both DiT kernels shows
  `dit_geobias_scale=30.0`). The heuristic soft scale sqrt(2 s) ~ 8 of one bias term sits at the edge of the training
  orders, yet DiT resolves order 9 in phase (A_9 = 0.89): stacked layers and the learned logits are not limited by it.

## 6. Notes

* `tests/test_symsol_chile.py`: 6 of its 10 tests fail on this branch (they test the SYMSOL-CHILE set numbers 5..13 of
  `datasets/symsol.py`, which this branch does not carry); the renderer tests that `ngon.py` relies on pass.
