---
benchmark: bottle rescoring real Pascal
status: done (rescoring of existing evaluations); DiT + bias not run
updated: 2026-12-05
source: pose3d/scripts/pascal_bottle_symmetry.py (data pose3d/reports/pascal_bottle_symmetry/pascal_val_cad.npz)
---

# bottle rescoring real Pascal

Back to [[Equivariant benchmarks]] · Home [[README]]

## Setup

- **Data:** real-photo PASCAL3D+ val, 1,309 images, models trained the usual (upright, full data) way.
- **Rescoring only:** the 78 bottle photos whose annotated CAD model is axially symmetric (every turn about one axis
  leaves it unchanged) are rescored **symmetry-aware**: the error is the tilt between the predicted and the labelled
  direction of the bottle's axis, so a turn about the axis is not counted. All other images keep the plain error.
  No training is changed. See [[Metrics]].
- **evaluations** = number of independent evaluation runs averaged (± = their standard deviation); flows sample, so
  repeated evaluations differ.
- MRE = mean over the 12 classes of the per-class median error (°). Models: [[Models]].

## Table

| model | evaluations | MRE plain (°) | MRE bottle-sym (°) | bottle median, plain → sym (°) |
|---|---|---|---|---|
| Clifford-STF | 5 | 8.65 ± 0.09 | 8.59 ± 0.10 | 8.02 → 7.28 |
| DiT | 5 | 8.87 ± 0.07 | 8.80 ± 0.07 | 7.70 → 6.88 |
| GATr-cos | 5 | 9.25 ± 0.27 | 9.19 ± 0.27 | 7.73 → 6.95 |
| Image2Sphere (I2S) | 1 | 9.81 | 9.75 | 7.67 → 6.91 |
| Wigner-D | not run | not run | not run | not run |
| DiT + bias | not run | not run | not run | not run |

Reading: the bottle correction moves MRE by only about 0.06° for every model and does not change the ranking.

## Runs / kernels

- Script: `pose3d/scripts/pascal_bottle_symmetry.py` (local rescoring of saved evaluation outputs).

## Caveats

- Only bottles are rescored; diningtable symmetry on real photos is not handled here.
- I2S has a single (deterministic, grid argmax) evaluation, so no ± is given.

## Missing

- DiT + bias, Wigner-D: not rescored.
- Symmetry-aware rescoring of diningtable / tvmonitor on real photos.
