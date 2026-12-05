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
| `syfry5suvzovvakmuj/eqb-pilot-gatr-cos` | GATr-cos (0) | main result | done, 40.9 min |
| `samson12345423/eqb-pilot-dit-geobias` | DiT-geobias (0) | main result | done, 27.4 min |
| `syfry5suvzovvakmuj/eqb-pilot-wignerd` | Wigner-D (0) | main result | done, 16.4 min |
| `grig0ryz/eqb-pilot-gatr-cos`, `grig0ryz/eqb-pilot-wignerd`, `avgurpetrovich/eqb-pilot-dit-geobias` | the same three pilots (0) | repushed after queueing over 10 min; both copies ran (the pool cannot cancel), used as repeat runs | done |
| `syfry5suvzovvakmuj/eqb-b-wignerd` | Wigner-D (1); Wigner-D full-roll reference (0) | seed check; reference | done, 16.3 + 16.0 min |
| `grig0ryz/eqb-b-wignerd` | the same two runs | repush duplicate | done |
| `samson12345423/eqb-b-dit-geobias` | DiT-geobias (1); DiT-geobias full-roll reference (0) | seed check; reference | done, 27.2 + 26.6 min |
| `samson12345423/eqb-b-gatr-cos` | GATr-cos (1); GATr-cos full-roll reference (0) | seed check; reference | done, 38.2 + 32.5 min |
| `avgurpetrovich/eqb-gatr-cos120` | GATr-cos (0), inverse temperature start 120 / cap 1000 | temperature ablation | done, 38.6 min |

The full-roll references use θ = 180° and `--symsol_train_views 7600`, run name `eqb_<model>_polar_t180_e40_s0_ref7600`.
Total GPU time is about 8 RTX-hours, of which about 2 h are the queueing duplicates. That is over the approved ~6 h
envelope and at the 8 h cap. The project then settled on one seed per arm. Seed 1 was already running and is
reported only as a consistency check.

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

Training dynamics:
- GATr-cos stays near 31° for the first 10 epochs, with acc@15 0.25 even in distribution. It then drops to 1.5° by
  epoch 15 and to 0.57° by epoch 40. Both seed-0 copies show this plateau.
- Wigner-D is at 1.2° after 5 epochs.
- DiT-geobias levels off near 44° on the whole test set by epoch 10. That is its in-distribution accuracy combined
  with a failure on every unseen roll.

### 3.2 Size-matched full-roll references

These are the same arms trained on 7,600 views per shape at every roll (θ = 180°), which matches the θ = 30° training
size. Every test view is then in distribution: all 10,000 fall in d_min < 5°. The table gives median error on all
views.

| model | full-roll reference | θ = 30°: in-dist | θ = 30°: OOD | OOD − reference |
|---|---|---|---|---|
| GATr-cos | 0.57 (acc@15 0.991) | 0.58 | 0.58 | +0.01 |
| Wigner-D | 0.55 (same value on both copies) | 0.58 | 0.55 | 0.00 |
| DiT-geobias | 0.56 (acc@15 0.994) | 0.51 | 66.4 | +65.8 |

Wigner-D predicts by argmax over a grid with 1.9° spacing, so its errors are quantised and many medians land on the
same value (0.552°).

### 3.3 Temperature ablation (GATr-cos, seed 0)

The cosine attention scales the cosine by a learnable inverse temperature s_h per head and block. The default starts
at 30 with cap 100, the SYMSOL I champion's values. The ablation starts at 120 with cap 1000, the values of the
SYMSOL-CHILE bottom-view runs. s_h is learnable in both.

| s_h start / cap | cone OOD | cyl OOD | all in-dist | all OOD | all views | roll curve 0° / 90° / 180° | epoch 10 |
|---|---|---|---|---|---|---|---|
| 30 / 100 (default) | 0.49 | 0.78 | 0.58 | 0.58 | 0.58 | 0.60 / 0.59 / 0.62 | 31° (plateau) |
| 120 / 1000 | 0.57 | 0.95 | 0.70 | 0.70 | 0.71 | 0.69 / 0.68 / 0.70 | 3.2° |

A larger start leaves the plateau sooner but ends 0.12° worse, mostly on the cylinder. Equivariance is unaffected:
the OOD error equals the in-distribution error and the roll curve is flat.

### 3.4 Seed 1 (consistency check only)

| model | all in-dist | all OOD | all views | roll curve 0° / 90° / 180° |
|---|---|---|---|---|
| GATr-cos | 0.52 | 0.51 | 0.52 (acc@15 0.978) | 0.55 / 0.53 / 0.50 |
| Wigner-D | 0.59 | 0.55 | 0.56 | 0.58 / 0.56 / 0.58 (account1); 0.55 / 0.53 / 0.54 (account5 copy) |
| DiT-geobias | 0.55 | 74.9 | 55.4 | 0.54 / 63.5 / 85.6 |

Seed 1 gives the same picture as seed 0. Wigner-D seed 1 ran twice: on account1 the error was 0.55 on all views,
0.55 OOD; on account5 0.55 and 0.54. Repeat runs with the same seed are not bit-identical (GPU nondeterminism) but
agree to within 0.01° for the equivariant models and 1° for DiT-geobias (OOD 66.4 vs 65.5).

## 4. Conclusions

**Order on unseen rolls (OOD median error, seed 0): Wigner-D 0.55° ≈ GATr-cos 0.58° ≪ DiT-geobias 66°.** With seed 1
the order of the first two flips: GATr-cos 0.51°, Wigner-D 0.55°, DiT-geobias 75°.

1. **Both equivariant heads generalise to every unseen roll.** Their OOD error equals their in-distribution error and
   matches the full-roll reference trained on the same number of views (§3.2). Their roll curves are flat to within
   0.15° from 0° to 345° (§3.1, §3.4). Seeing only a 60° slice of rolls costs them nothing measurable.
2. **The non-equivariant control fails exactly as expected.** DiT-geobias reaches the best in-distribution error
   (0.51°), but its error rises smoothly with the roll offset: 2.7° at 15°, 13° at 45°, 56° at 90° and 88° at 180°.
   Its OOD median, 66°, is near chance: about 90° for the cone and 57° for the cylinder. The full-roll reference shows
   the model can learn every roll when
   it sees them (0.56° on every roll, acc@15 0.994), so the failure is due to the held-out rolls alone.
3. **GATr-cos versus Wigner-D is a tie, not the hoped-for GATr-cos ≥ Wigner-D.** Their order flips between seeds:
   OOD medians are 0.58 (GATr-cos) vs 0.55 (Wigner-D) for seed 0, and 0.51 vs 0.55 for seed 1. The ranking also
   depends on the shape. GATr-cos is better on the cone (OOD 0.49 / 0.44 vs Wigner-D 0.56 / 0.54); Wigner-D is better
   on the cylinder (0.55 vs 0.78 / 0.68). GATr-cos also has a heavier tail: acc@15 is 0.997 / 0.979 against 1.000,
   and the mean error is 1.2–1.6° against 0.57°. Most of that tail is on the cylinder, and it is the same in and out
   of distribution, so it is not an equivariance failure. The honest order is **GATr-cos ≈ Wigner-D > DiT-geobias**.
   On median error GATr-cos is equal or better; on the tail Wigner-D is better.
4. **The benchmark separates equivariant from non-equivariant models, and ceilings out among the equivariant ones.**
   Both equivariant heads sit at about 0.55°, under a third of the Wigner-D grid spacing (1.9°). There the
   seed-to-seed difference (0.07° for GATr-cos) is as large as the gap between the heads. Ranking equivariant heads
   against each other needs a harder version: fewer training views, a smaller θ, or harder shapes.

Caveats:
- **The comparison isolates the heads on a shared equivariant backbone.** All three models use the polar front end,
  which makes a roll an exact cyclic shift at 12.86° steps. On the standard square-grid front ends, no model here is
  roll-equivariant (§1.4 probe: equivariance error 1–4). A square-grid run (~1.1 GPU-h) was not launched, because it
  would need fresh approval.
- **DiT-geobias is a partly geometric control.** Its attention bias, the cosine between token directions, is
  roll-invariant, but its embeddings are not equivariant. The result says nothing about DiT models with equivariant
  embeddings.
- **The temperature start changes accuracy and training speed, not equivariance.** Starting s_h at 120 instead of
  30 removes GATr-cos's 10-epoch plateau at 31° but ends 0.12° worse (§3.3).
- **One seed per arm is the main result.** Seed 1 and the duplicate pushes only confirm it.
- **The data is renders.** The 0.1–0.27 equivariance residual at non-cell rolls in the probe comes from resampling
  a rolled image. It does not arise for SYMSOL's own test renders, but it bounds the roll-curve values off the
  12.86° lattice.
