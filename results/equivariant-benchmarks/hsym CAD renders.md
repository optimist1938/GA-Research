---
benchmark: hsym CAD renders
status: complete for 4 models (one seed, Wigner-D two seeds); DiT + bias not run
updated: 2026-12-05
source: git show origin/pascal-sym:pose3d/reports/highsym_training.md (training, tables) and high_symmetry_pascal3d.md (dataset)
---

# hsym CAD renders

Back to [[Equivariant benchmarks]] · Home [[README]]

## Setup

**high-symmetry-PASCAL3D+** ("hsym"): every annotated PASCAL3D+ object rendered from its own **untextured CAD model**
(lit from the camera, on black, whole object inside the circle inscribed in the frame, one fixed scale per CAD model).
Each object is rendered once in its annotated pose (**`orig`**) and four times in independent Haar-uniform SO(3)
rotations (**`uniform`**; Haar = the uniform distribution on rotations). Nothing but the object shows its orientation.

| split | objects | images |
|---|---|---|
| training | 18,371 | 91,855 (18,371 orig + 73,484 uniform) |
| validation | 1,309 | 6,545 (1,309 orig + 5,236 uniform) |

- **One recipe:** train on all `orig` + `uniform` training renders, 100 epochs, last epoch, no selection on validation.
- **Scoring:** val-`orig` (1,309 images) and val-`uniform` (5,236 images).
- **The same 79 CAD models are in training and validation**: the test is the pose, not the shape.
- Flows (GATr-cos, DiT): medoid of 32 samples, 20 Euler steps. Grid models (I2S, Wigner-D): argmax on the level-5 SO(3) grid.
- **10 classes** = without bottle and diningtable (labels ambiguous by the object's own symmetry); **12 classes** = all.
  **Symmetry-aware** = scoring only, see [[Metrics]]. Models: [[Models]].
- "Wigner-D (seed 1)" is a second Wigner-D training with another seed; shown, not part of the comparisons.

## val-`uniform`: MRE and accuracy

MRE = mean of per-class median errors (°); median = over all images (°); acc@k = share of images with error below k°.

| model | MRE, 10 classes | MRE, 12 classes | median, all images | acc@5 | acc@15 | acc@30 | images |
|---|---|---|---|---|---|---|---|
| GATr-cos | 1.17 | 9.99 | 1.10 | 0.913 | 0.931 | 0.937 | 5,236 |
| DiT | 2.05 | 16.26 | 1.77 | 0.850 | 0.921 | 0.935 | 5,236 |
| Image2Sphere | 3.44 | 18.64 | 3.33 | 0.752 | 0.905 | 0.913 | 5,236 |
| Wigner-D | 2.64 | 13.05 | 2.40 | 0.815 | 0.923 | 0.934 | 5,236 |
| Wigner-D (seed 1) | 2.59 | 14.44 | 2.38 | 0.820 | 0.921 | 0.933 | 5,236 |
| DiT + bias | not run | not run | not run | not run | not run | not run | not run |

### val-`uniform`: median error by class (°)

| model | aeroplane | bicycle | boat | bottle | bus | car | chair | diningtable | motorbike | sofa | train | tvmonitor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GATr-cos | 0.9 | 1.1 | 1.1 | 70.8 | 1.0 | 0.7 | 1.9 | 37.4 | 1.4 | 1.5 | 1.1 | 1.1 |
| DiT | 1.5 | 1.8 | 1.6 | 73.4 | 1.4 | 1.1 | 3.7 | 101.2 | 2.0 | 3.3 | 1.7 | 2.4 |
| Image2Sphere | 3.1 | 3.2 | 3.3 | 76.0 | 2.7 | 2.5 | 4.7 | 113.3 | 3.5 | 4.8 | 3.1 | 3.5 |
| Wigner-D | 2.1 | 2.2 | 2.2 | 77.4 | 2.0 | 1.5 | 4.5 | 52.7 | 2.6 | 4.1 | 2.5 | 2.7 |
| Wigner-D (seed 1) | 2.1 | 2.3 | 2.1 | 78.3 | 2.0 | 1.6 | 4.3 | 69.0 | 2.5 | 3.8 | 2.3 | 2.8 |
| DiT + bias | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |

## val-`orig`: MRE and accuracy

| model | MRE, 10 classes | MRE, 12 classes | median, all images | acc@5 | acc@15 | acc@30 | images |
|---|---|---|---|---|---|---|---|
| GATr-cos | 0.70 | 0.70 | 0.64 | 0.978 | 0.988 | 0.988 | 1,309 |
| DiT | 0.92 | 0.96 | 0.78 | 0.967 | 0.985 | 0.987 | 1,309 |
| Image2Sphere | 2.41 | 2.51 | 2.40 | 0.942 | 0.982 | 0.984 | 1,309 |
| Wigner-D | 1.42 | 1.44 | 1.37 | 0.959 | 0.986 | 0.989 | 1,309 |
| Wigner-D (seed 1) | 1.42 | 1.52 | 1.33 | 0.958 | 0.988 | 0.990 | 1,309 |
| DiT + bias | not run | not run | not run | not run | not run | not run | not run |

### val-`orig`: median error by class (°)

| model | aeroplane | bicycle | boat | bottle | bus | car | chair | diningtable | motorbike | sofa | train | tvmonitor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GATr-cos | 0.8 | 0.7 | 0.7 | 0.7 | 0.4 | 0.4 | 0.9 | 0.6 | 0.9 | 0.8 | 0.9 | 0.5 |
| DiT | 0.9 | 0.9 | 0.8 | 0.9 | 0.5 | 0.5 | 1.2 | 1.4 | 1.2 | 1.4 | 1.1 | 0.7 |
| Image2Sphere | 2.6 | 2.5 | 2.2 | 2.6 | 2.2 | 2.0 | 2.8 | 3.4 | 2.5 | 2.7 | 2.2 | 2.3 |
| Wigner-D | 1.5 | 1.3 | 1.4 | 1.6 | 1.1 | 1.1 | 1.9 | 1.5 | 1.5 | 1.6 | 1.5 | 1.2 |
| Wigner-D (seed 1) | 1.6 | 1.4 | 1.4 | 1.4 | 1.1 | 1.1 | 2.0 | 2.6 | 1.5 | 1.6 | 1.4 | 1.2 |
| DiT + bias | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |

## Bootstrap differences vs GATr-cos

Other model's MRE minus GATr-cos's MRE, degrees, with the 95 % interval from a bootstrap over validation images
(it covers the validation sample, not the spread between trainings: one seed). Positive = GATr-cos is better.

| test set and classes | DiT | Image2Sphere | Wigner-D | DiT + bias | reading |
|---|---|---|---|---|---|
| val-`uniform`, 10 classes (main) | +0.88 [+0.81, +0.93] | +2.27 [+2.15, +2.35] | +1.47 [+1.37, +1.55] | not run | GATr-cos best |
| val-`uniform`, 12 classes | +6.27 [−4.00, +12.86] | +8.65 [−1.57, +15.86] | +3.06 [−4.69, +7.93] | not run | no difference established |
| val-`orig`, 10 classes | +0.21 [+0.15, +0.32] | +1.71 [+1.59, +1.80] | +0.72 [+0.66, +0.85] | not run | GATr-cos best |
| val-`orig`, 12 classes | +0.26 [+0.19, +0.43] | +1.82 [+1.66, +15.24] | +0.74 [+0.66, +0.89] | not run | GATr-cos best |
| val-`uniform`, 12 classes, symmetry-aware | +0.85 [+0.78, +0.95] | +2.18 [+2.09, +2.29] | +1.71 [+1.59, +1.81] | not run | GATr-cos best |
| val-`uniform`, 10 classes, symmetry-aware | +0.87 [+0.80, +0.93] | +2.27 [+2.18, +2.37] | +1.49 [+1.40, +1.57] | not run | GATr-cos best |
| val-`orig`, 12 classes, symmetry-aware | +0.21 [+0.15, +0.32] | +1.77 [+1.65, +1.90] | +0.73 [+0.65, +0.88] | not run | GATr-cos best |

## Symmetry-aware scoring: plain → symmetry-aware

Each cell is "plain → symmetry-aware" (°): first the MRE over 12 and 10 classes, then the median of each class that
contains a symmetric CAD model. The plain numbers here come from a second evaluation of the saved weights
(`--hs_eval_only`), because the training campaign stored errors only, not rotations; they differ slightly from the
tables above (see "Second evaluation" below).

### val-`uniform`

| model | MRE, 12 classes | MRE, 10 classes | bottle median | diningtable median | tvmonitor median |
|---|---|---|---|---|---|
| GATr-cos | 10.20 → 1.11 | 1.17 → 1.17 | 72.6 → 0.6 | 38.0 → 1.0 | 1.1 → 1.1 |
| DiT | 16.42 → 1.97 | 2.04 → 2.04 | 74.0 → 1.1 | 102.6 → 2.1 | 2.3 → 2.3 |
| Image2Sphere | 17.56 → 3.29 | 3.45 → 3.44 | 81.8 → 2.2 | 94.5 → 2.8 | 3.6 → 3.5 |
| Wigner-D | 12.81 → 2.82 | 2.66 → 2.66 | 75.5 → 3.5 | 51.7 → 3.7 | 2.9 → 2.9 |
| Wigner-D (seed 1) | 13.07 → 2.69 | 2.57 → 2.57 | 77.4 → 3.3 | 53.8 → 3.3 | 2.8 → 2.8 |
| DiT + bias | not run | not run | not run | not run | not run |

### val-`orig`

| model | MRE, 12 classes | MRE, 10 classes | bottle median | diningtable median | tvmonitor median |
|---|---|---|---|---|---|
| GATr-cos | 0.69 → 0.65 | 0.70 → 0.70 | 0.7 → 0.4 | 0.5 → 0.5 | 0.5 → 0.5 |
| DiT | 0.94 → 0.87 | 0.91 → 0.91 | 0.9 → 0.4 | 1.2 → 0.9 | 0.7 → 0.7 |
| Image2Sphere | 2.51 → 2.42 | 2.40 → 2.40 | 2.5 → 1.9 | 3.6 → 3.1 | 2.1 → 2.1 |
| Wigner-D | 1.46 → 1.38 | 1.45 → 1.45 | 1.6 → 1.1 | 1.5 → 1.0 | 1.2 → 1.2 |
| Wigner-D (seed 1) | 1.48 → 1.45 | 1.40 → 1.40 | 1.5 → 1.3 | 2.2 → 2.1 | 1.2 → 1.2 |
| DiT + bias | not run | not run | not run | not run | not run |

### Which CAD models count as symmetric

A turn counts as a symmetry when the turned surface stays within 2 % of the model's bounding radius of itself
(`pose3d/tools/high_sym/symmetry.py`). "Every turn about one axis" (axial): error = angle between predicted and
labelled axis direction. "2 poses": error = the smaller of the two.

| CAD model | symmetry | accepted turns: largest deviation, % of the radius | smallest deviation of a refused turn, % | validation images, `orig` / `uniform` |
|---|---|---|---|---|
| bottle/01 | every turn about one axis | 0.2 | 18.8 | 12 / 48 |
| bottle/02 | every turn about one axis | 0.2 | 14.7 | 15 / 60 |
| bottle/03 | every turn about one axis | 0.2 | 23.5 | 26 / 104 |
| bottle/04 | every turn about one axis | 0.3 | 16.7 | 18 / 72 |
| bottle/06 | every turn about one axis | 0.2 | 16.6 | 7 / 28 |
| diningtable/01 | 2 poses | 1.4 | 9.0 | 5 / 20 |
| diningtable/02 | 2 poses | 1.1 | 11.6 | 0 / 0 |
| diningtable/03 | 2 poses | 1.7 | 6.9 | 0 / 0 |
| diningtable/05 | 2 poses | 0.1 | 16.1 | 0 / 0 |
| diningtable/06 | every turn about one axis | 0.7 | 28.0 | 2 / 8 |
| tvmonitor/04 | 2 poses | 1.0 | 4.5 | 9 / 36 |

Not symmetric but close to the tolerance (smallest deviation of a refused turn): diningtable/04 2.1 %, bottle/05 2.4 %.

### Second evaluation (consistency check)

| model | main value: campaign | second evaluation | images whose error differs by more than 1° |
|---|---|---|---|
| GATr-cos | 1.17 | 1.17 | 1.6 % |
| DiT | 2.05 | 2.04 | 2.1 % |
| Image2Sphere | 3.44 | 3.45 | 39.5 % |
| Wigner-D | 2.64 | 2.66 | 17.0 % |
| Wigner-D (seed 1) | 2.59 | 2.57 | 17.0 % |

## Runs / kernels

Two chains of Kaggle 2×T4 sessions, each session resuming the previous one's checkpoint
(chain a: GATr-cos + DiT, then Wigner-D seed 1; chain b: Image2Sphere + Wigner-D).

| chain | session | kernel | hours asked | quota before → after | epochs reached | ended as |
|---|---|---|---|---|---|---|
| a | 1 | `saudabubin/hsym-pack-t4x2-train-a-s01` | 10.5 | 24.02 → 19.16 | GATr-cos 10, DiT 16 | COMPLETE |
| a | 2 | `saudabubin/hsym-pack-t4x2-train-a-s02` | 10.5 | 19.16 → 8.77 | GATr-cos 31, DiT 49 | COMPLETE |
| a | 3 | `saudabubin/hsym-pack-t4x2-train-a-s03` | 8.27 | 8.77 → 0.86 | GATr-cos 46, DiT 72 | COMPLETE |
| a | 4 | `saudabubin/hsym-pack-t4x2-train-a-s04` | 10.5 | 30.0 → 19.73 | GATr-cos 67, DiT 100 | COMPLETE |
| a | 5 | `saudabubin/hsym-pack-t4x2-train-a-s05` | 10.5 | 19.73 → 9.37 | GATr-cos 87, Wigner-D (seed 1) 91 | COMPLETE |
| a | 6 | `saudabubin/hsym-pack-t4x2-train-a-s06` | 8.87 | 9.37 → 2.06 | GATr-cos 100, Wigner-D (seed 1) 100 | COMPLETE |
| b | 1 | `avgurpetrovich/hsym-pack-t4x2-train-b-s01` | 10.5 | 19.9 → 16.92 | Image2Sphere 10, Wigner-D 10 | COMPLETE |
| b | 2 | `avgurpetrovich/hsym-pack-t4x2-train-b-s02` | 10.5 | 16.92 → 6.46 | Image2Sphere 97, Wigner-D 99 | COMPLETE |
| b | 3 | `avgurpetrovich/hsym-pack-t4x2-train-b-s03` | 5.96 | 6.46 → 6.07 | Image2Sphere 100, Wigner-D 100 | COMPLETE |

Dataset: private Kaggle dataset `high-symmetry-pascal3d` (copies under `samson12345423` and `syfry5suvzovvakmuj`).

## Caveats

- One seed per model (Wigner-D: two); the intervals cover the validation sample only.
- Training holds four `uniform` renders per `orig` render.
- Same 79 CAD models in training and validation (pose test, not shape test); nine CAD models have no validation object.
- bottle and diningtable labels are ambiguous; the main value (10 classes) leaves them out.
- Backbone precision differs: DiT's ResNet-50 runs in fp32, the others' in fp16.
- Renders are another domain than photographs; the numbers do not compare with PASCAL3D+ results.
- Small validation classes: 7 dining tables, 27 sofas.

## Missing

- DiT + bias: not run on hsym.
- Clifford-STF: no run on hsym.
- More seeds for GATr-cos, DiT, Image2Sphere.
- `orig`-only and `uniform`-only training recipes: not run.
- **Relabelled hsym training** (training labels mapped to a canonical pose among identical-looking poses): planned, never run.
