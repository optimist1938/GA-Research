# Training on high-symmetry-PASCAL3D+

Four models, each trained for 100 epochs on the whole training part (18,371 `orig` + 73,484 `uniform` renders) and scored on the whole validation part (1,309 + 5,236), last epoch, no selection on the validation set. Flows: medoid of 32 samples, 20 Euler steps; grid models: argmax at level 5. Design: `docs/superpowers/specs/2026-11-26-highsym-training-design.md`.

Final evaluations found: GATr-cos, DiT, Image2Sphere, Wigner-D, Wigner-D (seed 1).

## Verdict

* val-`uniform`, 10 classes: **GATr-cos is the best of the four models**. Other model minus GATr-cos, degrees, with the 95 % interval: DiT +0.88 [+0.81, +0.93]; Image2Sphere +2.27 [+2.15, +2.35]; Wigner-D +1.47 [+1.37, +1.55].

Secondary readings:

* val-`uniform`, 12 classes: **no difference is established on one seed**. Other model minus GATr-cos, degrees, with the 95 % interval: DiT +6.27 [-4.00, +12.86]; Image2Sphere +8.65 [-1.57, +15.86]; Wigner-D +3.06 [-4.69, +7.93].
* val-`orig`, 10 classes: **GATr-cos is the best of the four models**. Other model minus GATr-cos, degrees, with the 95 % interval: DiT +0.21 [+0.15, +0.32]; Image2Sphere +1.71 [+1.59, +1.80]; Wigner-D +0.72 [+0.66, +0.85].
* val-`orig`, 12 classes: **GATr-cos is the best of the four models**. Other model minus GATr-cos, degrees, with the 95 % interval: DiT +0.26 [+0.19, +0.43]; Image2Sphere +1.82 [+1.66, +15.24]; Wigner-D +0.74 [+0.66, +0.89].

Wigner-D (seed 1): shown in the tables, not part of the verdict.

## val-`uniform`

| model | mean of class medians, 10 classes | the same, 12 classes | median, all images | acc@5 | acc@15 | acc@30 | images |
|---|---|---|---|---|---|---|---|
| GATr-cos | 1.17 | 9.99 | 1.10 | 0.913 | 0.931 | 0.937 | 5,236 |
| DiT | 2.05 | 16.26 | 1.77 | 0.850 | 0.921 | 0.935 | 5,236 |
| Image2Sphere | 3.44 | 18.64 | 3.33 | 0.752 | 0.905 | 0.913 | 5,236 |
| Wigner-D | 2.64 | 13.05 | 2.40 | 0.815 | 0.923 | 0.934 | 5,236 |
| Wigner-D (seed 1) | 2.59 | 14.44 | 2.38 | 0.820 | 0.921 | 0.933 | 5,236 |

Median error by class, degrees:

| model | aeroplane | bicycle | boat | bottle | bus | car | chair | diningtable | motorbike | sofa | train | tvmonitor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GATr-cos | 0.9 | 1.1 | 1.1 | 70.8 | 1.0 | 0.7 | 1.9 | 37.4 | 1.4 | 1.5 | 1.1 | 1.1 |
| DiT | 1.5 | 1.8 | 1.6 | 73.4 | 1.4 | 1.1 | 3.7 | 101.2 | 2.0 | 3.3 | 1.7 | 2.4 |
| Image2Sphere | 3.1 | 3.2 | 3.3 | 76.0 | 2.7 | 2.5 | 4.7 | 113.3 | 3.5 | 4.8 | 3.1 | 3.5 |
| Wigner-D | 2.1 | 2.2 | 2.2 | 77.4 | 2.0 | 1.5 | 4.5 | 52.7 | 2.6 | 4.1 | 2.5 | 2.7 |
| Wigner-D (seed 1) | 2.1 | 2.3 | 2.1 | 78.3 | 2.0 | 1.6 | 4.3 | 69.0 | 2.5 | 3.8 | 2.3 | 2.8 |

## val-`orig`

| model | mean of class medians, 10 classes | the same, 12 classes | median, all images | acc@5 | acc@15 | acc@30 | images |
|---|---|---|---|---|---|---|---|
| GATr-cos | 0.70 | 0.70 | 0.64 | 0.978 | 0.988 | 0.988 | 1,309 |
| DiT | 0.92 | 0.96 | 0.78 | 0.967 | 0.985 | 0.987 | 1,309 |
| Image2Sphere | 2.41 | 2.51 | 2.40 | 0.942 | 0.982 | 0.984 | 1,309 |
| Wigner-D | 1.42 | 1.44 | 1.37 | 0.959 | 0.986 | 0.989 | 1,309 |
| Wigner-D (seed 1) | 1.42 | 1.52 | 1.33 | 0.958 | 0.988 | 0.990 | 1,309 |

Median error by class, degrees:

| model | aeroplane | bicycle | boat | bottle | bus | car | chair | diningtable | motorbike | sofa | train | tvmonitor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GATr-cos | 0.8 | 0.7 | 0.7 | 0.7 | 0.4 | 0.4 | 0.9 | 0.6 | 0.9 | 0.8 | 0.9 | 0.5 |
| DiT | 0.9 | 0.9 | 0.8 | 0.9 | 0.5 | 0.5 | 1.2 | 1.4 | 1.2 | 1.4 | 1.1 | 0.7 |
| Image2Sphere | 2.6 | 2.5 | 2.2 | 2.6 | 2.2 | 2.0 | 2.8 | 3.4 | 2.5 | 2.7 | 2.2 | 2.3 |
| Wigner-D | 1.5 | 1.3 | 1.4 | 1.6 | 1.1 | 1.1 | 1.9 | 1.5 | 1.5 | 1.6 | 1.5 | 1.2 |
| Wigner-D (seed 1) | 1.6 | 1.4 | 1.4 | 1.4 | 1.1 | 1.1 | 2.0 | 2.6 | 1.5 | 1.6 | 1.4 | 1.2 |

10 classes: without bottle and diningtable, whose label is ambiguous by the object's own symmetry; 12 classes: all. acc@5 / 15 / 30: share of the images within that many degrees.

## Symmetry-aware error

A render shows the CAD model turned about the centre of its bounding box. When a rotation about that centre maps the model onto itself, several poses give the same picture and the plain error against one of them cannot be small. Here the error of such a model is the distance to the nearest pose that looks like the labelled one: for a model that every turn about one axis leaves unchanged, the angle between the predicted and the labelled direction of that axis; for a finite symmetry, the smallest error over its poses. Models without a symmetry keep the plain error. A turn counts as a symmetry when the turned surface stays within 2 % of the bounding radius of itself (about 2 px of the render); `pose3d/tools/high_sym/symmetry.py`.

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

Without a symmetry, but close to the tolerance (smallest deviation of a refused turn): diningtable/04 2.1 %, bottle/05 2.4 %.

* val-`uniform`, 12 classes, symmetry-aware: **GATr-cos is the best of the four models**. Other model minus GATr-cos, degrees, with the 95 % interval: DiT +0.85 [+0.78, +0.95]; Image2Sphere +2.18 [+2.09, +2.29]; Wigner-D +1.71 [+1.59, +1.81].
* val-`uniform`, 10 classes, symmetry-aware: **GATr-cos is the best of the four models**. Other model minus GATr-cos, degrees, with the 95 % interval: DiT +0.87 [+0.80, +0.93]; Image2Sphere +2.27 [+2.18, +2.37]; Wigner-D +1.49 [+1.40, +1.57].
* val-`orig`, 12 classes, symmetry-aware: **GATr-cos is the best of the four models**. Other model minus GATr-cos, degrees, with the 95 % interval: DiT +0.21 [+0.15, +0.32]; Image2Sphere +1.77 [+1.65, +1.90]; Wigner-D +0.73 [+0.65, +0.88].

val-`uniform`, plain → symmetry-aware (mean of class medians, then the median of each class with a symmetric model), degrees:

| model | 12 classes | 10 classes | bottle | diningtable | tvmonitor |
|---|---|---|---|---|---|
| GATr-cos | 10.20 → 1.11 | 1.17 → 1.17 | 72.6 → 0.6 | 38.0 → 1.0 | 1.1 → 1.1 |
| DiT | 16.42 → 1.97 | 2.04 → 2.04 | 74.0 → 1.1 | 102.6 → 2.1 | 2.3 → 2.3 |
| Image2Sphere | 17.56 → 3.29 | 3.45 → 3.44 | 81.8 → 2.2 | 94.5 → 2.8 | 3.6 → 3.5 |
| Wigner-D | 12.81 → 2.82 | 2.66 → 2.66 | 75.5 → 3.5 | 51.7 → 3.7 | 2.9 → 2.9 |
| Wigner-D (seed 1) | 13.07 → 2.69 | 2.57 → 2.57 | 77.4 → 3.3 | 53.8 → 3.3 | 2.8 → 2.8 |

val-`orig`, plain → symmetry-aware (mean of class medians, then the median of each class with a symmetric model), degrees:

| model | 12 classes | 10 classes | bottle | diningtable | tvmonitor |
|---|---|---|---|---|---|
| GATr-cos | 0.69 → 0.65 | 0.70 → 0.70 | 0.7 → 0.4 | 0.5 → 0.5 | 0.5 → 0.5 |
| DiT | 0.94 → 0.87 | 0.91 → 0.91 | 0.9 → 0.4 | 1.2 → 0.9 | 0.7 → 0.7 |
| Image2Sphere | 2.51 → 2.42 | 2.40 → 2.40 | 2.5 → 1.9 | 3.6 → 3.1 | 2.1 → 2.1 |
| Wigner-D | 1.46 → 1.38 | 1.45 → 1.45 | 1.6 → 1.1 | 1.5 → 1.0 | 1.2 → 1.2 |
| Wigner-D (seed 1) | 1.48 → 1.45 | 1.40 → 1.40 | 1.5 → 1.3 | 2.2 → 2.1 | 1.2 → 1.2 |

### The second evaluation

The campaign's arrays hold the error only, so the rotations come from a second evaluation of the weights each run saved before its own (`--hs_eval_only`, the same evaluation noise). The plain numbers of this section are the second evaluation's; every table above it is the campaign's.

| model | main value: campaign | second evaluation | images whose error differs by more than 1° |
|---|---|---|---|
| GATr-cos | 1.17 | 1.17 | 1.6 % |
| DiT | 2.05 | 2.04 | 2.1 % |
| Image2Sphere | 3.44 | 3.45 | 39.5 % |
| Wigner-D | 2.64 | 2.66 | 17.0 % |
| Wigner-D (seed 1) | 2.59 | 2.57 | 17.0 % |

## Curves

![training loss and monitor error by epoch](highsym_training_curves.png)

## Sessions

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

## Caveats

* There is one seed per model: an interval covers the sample of validation images, not the spread between trainings.
* The training set holds four `uniform` renders for each `orig` one.
* The same 79 CAD models are in the training and the validation part: the test is the pose, not the shape.
* bottle and diningtable have ambiguous labels (symmetric objects); the main value leaves them out.
* Backbone precision differs: DiT's ResNet-50 runs in fp32, the others' in fp16 (fp16 shifts DiT's result; see `reports/highsym_speed.md`, 7.4).
* Renders are another domain than photographs: the numbers do not compare with PASCAL3D+ results.
