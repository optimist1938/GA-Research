# Equivariance benchmark on SYMSOL: generalisation to unseen camera rolls

**Question.** Do roll-equivariant pose models predict the pose of views whose camera roll they never saw in training,
while a non-equivariant model cannot? The models are Scaled GATr (GATr-cos), a Wigner-D harmonic regressor and
DiT-geobias. The hoped-for order was GATr-cos ≥ Wigner-D > DiT-geobias. This report gives the order that actually
came out. The dataset was tuned only to isolate equivariance.

Branch `equivariance-benchmark`. Code:
- `pose3d/datasets/symsol_roll.py`: the split, d_min, the binned report and the roll curve;
- `pose3d/models/polar_front.py`: the shared front end;
- `scripts/make_eqb_kernel.py`: the runner notebooks;
- `scripts/equivariance_probe.py`: the CPU probe.

Data on Kaggle: `syfry5suvzovvakmuj/symsol-roll` and `samson12345423/symsol-roll` (private).

## 1. Design

### 1.1 Which rotations can be "unseen"

Only an in-plane roll, a rotation of the camera about its optical axis, acts on a 2D image as an image
transformation. An out-of-plane rotation reveals surfaces the training images never showed, so no image model can
infer it from equivariance alone. "Unseen rotations" therefore means a **held-out roll range**: training views have
roll in [−θ, θ], and the test set is SYMSOL's standard test set, which covers every roll.

Notation, used throughout:
- R is a pose in the camera frame (e1 = image columns, e2 = image rows, e3 = optical axis);
- G is the symmetry group of the shape;
- Q = Rz(α) is a camera roll by α, which maps R to QR.

### 1.2 Why only the cone and the cylinder

For a symmetric solid, a view lies in the window if *any* of its |G| equivalent poses does. So a roll window leaks.
Measured on SYMSOL I's 45k training views per shape, with the roll taken from the object z axis:

| shape | θ = 15°: train views kept | test views with d_min > 20° |
|---|---|---|
| tet | 46 % | 3 % |
| cube, icosa | more | fewer (their groups are larger) |

The cone and the cylinder do not leak. Their pose up to symmetry is the direction of their axis, a = R e3 (the
object's z axis; checked on SYMSOL's equivalents), and their roll is the image-plane azimuth of that axis:

    roll(R) = atan2(a_2, a_1).

A camera roll by φ adds φ to it. The cylinder is also symmetric end over end (a ~ −a), so its roll is taken from the
representative with a_3 ≥ 0. A 180° camera roll is *not* a symmetry of a tilted cylinder: it maps (a_1, a_2, a_3) to
(−a_1, −a_2, a_3), whereas the symmetry maps a to −a. A first version of this split had that wrong; a unit test caught it.

### 1.3 d_min, the OOD axis

Each test view is labelled with d_min, its distance in SO(3)/G to the nearest training view:

    d_min(R) = min over training views R' of the SO(3)/G distance between R and R'

This equals arccos(a·a′) for the cone and arccos|a·a′| for the cylinder, where a and a′ are the two views' axes.

Errors are reported in d_min bins (< 5°, 5–15°, 15–45°, > 45°). "OOD" means d_min > 20°.

d_min, not distance in roll, is the OOD axis. A cylinder lying near the image plane at roll 180° looks like one at
roll 0°: at θ = 30°, 16 % of the cylinder test views are more than 20° outside the window in roll but have
d_min < 20°. Views along the optical axis have no defined roll and small d_min whatever the window.

| θ | cone train | cone OOD | cyl train | cyl OOD |
|---|---|---|---|---|
| 15° | 3,804 | 73 % | 3,792 | 67 % |
| **30°** (used) | **7,666** | **65 %** | **7,499** | **57 %** |
| 45° | 11,419 | 57 % | 11,236 | 46 % |
| 60° | 15,150 | 50 % | 14,975 | 36 % |

θ = 30° is the single setting used. It must stay below 45°: a model equivariant only to 90° image turns, such as the
standard square-grid lift, would otherwise cover every roll. θ = 15° halves the data.

### 1.4 One front end for all three models

Earlier zero-shot roll tests on Pascal3D+ broke GATr-cos, Clifford-STF and DiT equally past ~45°. The square-grid
front ends (`SphereLift`, image2sphere's orthographic projector) lift a 7×7 ResNet map, which only a 90° turn
permutes. So all three models here share a **polar front end**:
- the image is resampled on a polar grid (112 radii × 448 angles);
- ResNet-50 runs with circular padding along the angle axis and a dilated last stage, giving a 7×28 map;
- an image roll is then a cyclic shift of that map, exact at multiples of 12.86°.

Each cell carries a fixed direction on the upper hemisphere:
- GATr-cos and DiT-geobias read the 196 cells (plus the optical-axis token) as tokens;
- Wigner-D projects the same cells onto spherical harmonics (`PolarS2Projector`).

This compares the *heads* on an equivariant backbone. DiT-geobias embeds the token directions linearly, so it is not
equivariant. Its attention bias, the cosine between token directions, is roll-invariant, so it is a partly
geometric control.

**Wigner-D fix.** image2sphere's score s(x, R) = ⟨Ψ(x), D(R)⟩ turns with the image by a *right* action: we measured
s(roll_Q x, R Qᵀ) = s(x, R), with error 0.0000 at 180° and 0.03 at 90°. The labels transform on the left (R → QR).
With the polar front end, the model therefore scores at Rᵀ (`WignerD.transpose_labels`). The training target is
D(Rᵀ), and the evaluation grid's rotations are transposed.

**Equivariance error at random initialisation** (`scripts/equivariance_probe.py`). The error is the change of the
output under a roll, divided by its change under an unrelated image: 0 means exactly equivariant, 1 means no better
than an unrelated image. The output is the velocity field for the flows and the score for Wigner-D.

| model, front end | 12.86° (1 cell) | 5° | 20° | 45° | 90° | 180° |
|---|---|---|---|---|---|---|
| GATr-cos, polar | 0.07 | 0.15 | 0.17 | 0.15 | 0.02 | 0.02 |
| Wigner-D, polar | 0.16 | 0.26 | 0.27 | 0.27 | 0.03 | 0.00005 |
| DiT-geobias, polar | 0.64 | 0.25 | 0.97 | 2.2 | 4.1 | 5.7 |
| GATr-cos, square grid | 1.8 | 1.3 | 1.8 | 2.0 | 3.1 | 4.0 |
| Wigner-D, square grid | 1.05 | 1.02 | 1.07 | 0.91 | 0.96 | 0.98 |

The residual at non-90° rolls comes from the bilinear resampling of the rolled test image plus the backbone's
stride-16 aliasing. The polar feature map shifted by 7 cells (90°) matches to 2·10⁻⁶; by 1 cell, to 0.026. Real
SYMSOL test views are renders, not resampled images.

A CPU check also confirmed the premise. A test view de-rolled to roll 0 matches its nearest in-window training view
equally well at every roll: L1 inside the inscribed disc is 0.003–0.004 from 0° to 180°. So there is no camera-fixed
lighting cue, and the roll sign convention is right.

### 1.5 Protocol

| | GATr-cos, DiT-geobias | Wigner-D |
|---|---|---|
| training | flow matching on Spin(3); AdamW, lr 1e-4 × √2, cosine schedule | SGD + Nesterov, lr 0.01, ×0.1 at 3/8 and 3/4 of training |
| head-specific | GATr-cos: 8 heads, cosine attention on vector + bivector parts, learnable temperature | image2sphere trunk, lmax 6 |
| prediction | medoid of 32 samples | argmax on the level-5 SO(3) grid (1.9°) |

Shared by all arms:
- batch 64, no EMA;
- no augmentation (a roll augmentation would defeat the hold-out);
- the same number of epochs;
- one model for both shapes;
- the last epoch is scored, since there is no validation split and the test set is never used for selection.

The error is to the nearest equivalent pose. Chance is about 90° for the cone and about 57° for the cylinder.

Measured at the end of every run:
1. **Binned test error**: on all 10,000 test views, per shape and d_min bin. It appears in the log as `EQB_RESULT`.
2. **Roll curve**: 100 in-distribution test views per shape (d_min < 5°, axis at least 25° from the optical axis) are
   rolled in the image by α = 0, 15, …, 345°, with labels R → Rz(α) R, and the median error is taken per α. It
   appears in the log as `EQB_ROLL_CURVE`. The image content is identical at every α, so this isolates roll.
3. **Size-matched full-roll reference**: the same arms trained on the first 7,600 views per shape at every roll.
   This is the in-distribution ceiling at the same data size.

## 2. Runs

Every kernel is an offline RTX Pro 6000 notebook generated by `scripts/make_eqb_kernel.py` at code commit `684d406234`.
Each attaches `ga-research-offline-deps`, the account's `ga-research-offline-deps-natcos`, `symsol-roll` and
`eqb-snapshot`. The split is θ = 30° (polar front end) unless stated otherwise. Times are UTC, 2026-12-05.

| kernel | arms (seed) | purpose | status |
|---|---|---|---|
| `syfry5suvzovvakmuj/eqb-canary`, `samson12345423/eqb-canary` | GATr-cos, DiT-geobias, Wigner-D (0); 1 epoch, 300 test views per shape, 5 roll-curve views | pipeline check; pushed twice because the first push queued for over 10 min | done (account1); all three exit 0 |
| `syfry5suvzovvakmuj/eqb-pilot-gatr-cos` | GATr-cos (0), 40 epochs | pilot | launched 17:24 |
| `samson12345423/eqb-pilot-dit-geobias` | DiT-geobias (0), 40 epochs | pilot | launched 17:24 |
| `syfry5suvzovvakmuj/eqb-pilot-wignerd` | Wigner-D (0), 40 epochs | pilot | launched 17:25 |

**Canary, after 1 epoch** (600 test views; median error in degrees). This is not a result, only a sign that the
pipeline measures what it should:

| model | d_min < 5° | OOD | roll curve at 0° / 90° / 180° | epoch time |
|---|---|---|---|---|
| GATr-cos | 28.0 | 22.0 | 28.7 / 18.9 / 10.6 | 376 s (first epoch, includes torch.compile) |
| DiT-geobias | 12.1 | 70.7 | 18.1 / 64.0 / 86.8 | 29 s |
| Wigner-D | 13.4 | 17.2 | 15.7 / 15.3 / 15.7 | 27 s |

## 3. Results

### 3.1 Seed 0 (pilot; θ = 30°, 40 epochs, polar front end)

Final evaluation on all 10,000 test views. Median error in degrees, acc@15 in brackets. "In-dist" = d_min < 5°, OOD =
d_min > 20°.

| model | cone in-dist | cone OOD | cyl in-dist | cyl OOD | all in-dist | **all OOD** | all views |
|---|---|---|---|---|---|---|---|
| GATr-cos | 0.49 (1.000) | 0.49 (1.000) | 0.76 (0.997) | 0.78 (0.994) | 0.58 (0.999) | **0.58 (0.997)** | 0.58 (0.998) |
| Wigner-D | 0.61 (1.000) | 0.56 (1.000) | 0.57 (1.000) | 0.55 (1.000) | 0.58 (1.000) | **0.55 (1.000)** | 0.56 (1.000) |
| DiT-geobias | 0.48 (0.999) | 72.2 (0.001) | 0.55 (0.902) | 58.8 (0.080) | 0.51 (0.949) | **66.4 (0.038)** | 50.0 (0.281) |

Roll curve: median error over 200 in-distribution views (100 per shape), rolled in the image by α:

| α (deg) | 0 | 15 | 30 | 45 | 60 | 90 | 120 | 150 | 180 | 240 | 300 | 330 | 345 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GATr-cos | 0.60 | 0.61 | 0.62 | 0.62 | 0.64 | 0.59 | 0.61 | 0.60 | 0.62 | 0.63 | 0.61 | 0.60 | 0.66 |
| Wigner-D | 0.62 | 0.62 | 0.63 | 0.61 | 0.63 | 0.55 | 0.60 | 0.59 | 0.63 | 0.63 | 0.60 | 0.59 | 0.63 |
| DiT-geobias | 0.47 | 2.70 | 6.62 | 13.3 | 25.8 | 56.0 | 78.5 | 86.4 | 88.0 | 79.5 | 27.9 | 8.21 | 2.75 |

Reproducibility. Kaggle queueing made the pilots run twice with the same seed (accounts 1/2 and 5/9). The repeats are
not bit-identical (GPU nondeterminism), but they agree:
- Wigner-D: 0.59 / 0.56 in-dist / OOD (account5) vs 0.58 / 0.55 (account1).
- GATr-cos: the same trajectory, with the same plateau near 30° until epoch 10, then convergence.

Training dynamics. GATr-cos sits at about 31° for the first 10 epochs, with acc@15 0.25 even in distribution, then
drops to 1.5° by epoch 15 and 0.57° by epoch 40. Both seed-0 repeats do this. Wigner-D is at 1.2° after 5 epochs.
DiT-geobias plateaus at about 44° on the whole test set by epoch 10. That is its in-distribution accuracy plus a
failure on every unseen roll.

## 4. Conclusions
