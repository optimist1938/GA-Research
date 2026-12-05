---
benchmark: zero-shot roll full Pascal
status: done for 3 models (one checkpoint each); DiT + bias not run
updated: 2026-12-05
source: Kaggle kernels pepeschneyne/pascal-roll-reeval-{a,b}, syfry5suvzovvakmuj/pascal-roll-reeval-dit
---

# zero-shot roll full Pascal

Back to [[Equivariant benchmarks]] · Home [[README]]

## Setup

- **Checkpoints:** models trained **upright** (no roll) on the **full** PASCAL3D+ training set plus the synthetic
  renders.
- **Test:** PASCAL3D+ val images **rolled** (camera turned about its optical axis by an angle θ, the same homography
  idea as [[psym10d disc crop]]). Nothing is retrained: this is a zero-shot test of whether an upright-trained model
  generalises to rolled photos.
- **Roll bin** = range of |θ| the test image was rolled by, in degrees.
- Metric: class-mean median = MRE (mean over the 12 classes of the per-class median error, °); see [[Metrics]].
  Models: [[Models]].

## Overall: MRE on rolled val (°)

| model | MRE, rolled val | MRE, unrolled val |
|---|---|---|
| GATr-cos | 90.4 | not recorded here |
| Clifford-STF | 91.1 | not recorded here |
| DiT | 93.5 | 8.82 |
| DiT + bias | not run | not run |

## MRE by roll bin (°)

| model | 0–10° | 10–30° | 30–60° | 60–90° | 90–180° |
|---|---|---|---|---|---|
| GATr-cos | 7.6 | 8.0 | 16.4 | 92.1 | 157.8 |
| Clifford-STF | 7.4 | 8.6 | 17.6 | 92.5 | 157.2 |
| DiT | 7.3 | 8.8 | 17.7 | 93.2 | 156.2 |
| DiT + bias | not run | not run | not run | not run | not run |

Reading: all three models are close up to 60° of roll and fail alike beyond it; without rolled training data none of
them generalises to large rolls.

## Runs / kernels

- `pepeschneyne/pascal-roll-reeval-a`, `pepeschneyne/pascal-roll-reeval-b` (GATr-cos, Clifford-STF re-evaluation)
- `syfry5suvzovvakmuj/pascal-roll-reeval-dit` (DiT re-evaluation)

## Caveats

- One checkpoint per model; no seed spread.
- "Unrolled" values are given only where recorded (DiT 8.82°).

## Missing

- DiT + bias: not run.
- Image2Sphere and Wigner-D: not evaluated on this test.
- Unrolled MRE of GATr-cos and Clifford-STF on the same evaluation run (not copied here).
