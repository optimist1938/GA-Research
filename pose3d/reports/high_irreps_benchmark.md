# High-irreps benchmark (dataset 2 of 3): n-gon pyramids and prisms that need Wigner-D degree l > 6

Status: in progress (2026-12-05). Branch `high-irreps-benchmark`.

## What I think of the design

_(written before the runs; revised at the end)_

## Dataset

Kaggle: `elizavetak0zlova/high-irreps-ngon` (private). Generator: `pose3d/datasets/ngon.py` (renderer
`datasets/symsol_chile.py`). One grey uint8 npz per shape and split:
`hirr_<view>/{train,test}/<shape>.npz` with `images` (N, 224, 224), `rots` (N, 3, 3) (the rendered pose, object frame to
camera frame) and `tilt` (N,) (degrees between the object's symmetry axis and the optical axis).

| regime | shapes | poses | views per shape |
|---|---|---|---|
| `hirr_bottom` | pyr4 .. pyr13 | turn about the axis only, base facing the camera | 10,000 train / 1,000 test |
| `hirr_tilt30`, `hirr_tilt60`, `hirr_tilt90` | pyr4 .. pyr13, prism7, prism10 | uniform on SO(3) restricted to tilt <= 30 / 60 / 90 deg | 10,000 / 1,000 |

`pyr<n>`: the SYMSOL-Chile pyramid, rotation group C_n (n turns about its axis). `prism<n>`: a regular n-gonal prism,
group D_n (the n turns and n half turns, 2n elements). A pose density of an n-fold shape needs Wigner-D degree l >= n,
so n >= 7 is out of reach of an L = 6 head while pyr4 .. pyr6 are within it: those three are the low-l anchors that
show a band-limited model failing exactly at the cut-off rather than failing in general.

## Models

## Metrics

## Runs

## Results

## Order that comes out
