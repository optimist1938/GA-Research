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
