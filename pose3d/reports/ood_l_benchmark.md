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

*(to be filled from the logs)*

## 5. Notes

* `tests/test_symsol_chile.py`: 6 of its 10 tests fail on this branch (they test the SYMSOL-CHILE set numbers 5..13 of
  `datasets/symsol.py`, which this branch does not carry); the renderer tests that `ngon.py` relies on pass.
