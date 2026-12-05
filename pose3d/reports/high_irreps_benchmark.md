# High-irreps benchmark (dataset 2 of 3): n-gon pyramids and prisms that need Wigner-D degree l > 6

Status: in progress (2026-12-05). Branch `high-irreps-benchmark`.

**One seed per configuration (seed 0), at the user's request**: differences smaller than the run-to-run spread of a
single seed cannot be told apart here.

## What I think of the design

_(written before the runs; revised at the end)_

**The idea is right, and it can be made sharp.** A regular n-gonal pyramid has rotation group C_n, so its pose
density varies with the turn about the axis only through Fourier modes e^{i k n phi} (phi the turn angle, k an
integer), i.e. through Wigner-D degree l >= n. A model whose output lives in degrees l <= L can find the axis but must
spread its mass evenly over the turn when n > L: its error is the turn-guessing level of about 90/n deg, whatever the
training. That gives a benchmark with one knob, n, and a predicted *step* for every band-limited model at n = L + 1.
What makes it a conclusion of SYMSOL-Chile rather than another shape set:

1. **One model for all n (unified).** The model must read n from the image and output an n-fold density. A fixed-L head
   cannot be tuned per shape, and a model with a learnable band (Scaled GATr's temperature) has to cover the whole
   range n = 4..13 at once.
2. **Low-l anchors in the same model.** pyr4, pyr5, pyr6 need l <= 6. If Wigner-D L = 6 solves them and fails from
   pyr7 on, the failure is the band limit, not weak training. Without anchors a bad L = 6 number is uninterpretable.
3. **A fair spectral baseline at L = 14**, not only at L = 6. If Wigner-D L = 14 also solves n = 7..13, the honest claim
   becomes "Scaled GATr needs no L to be chosen" (and costs nothing for it), not "GATr beats spectral methods".
   I expect this to be the most likely outcome in the bottom view, where the problem is effectively 2D.
4. **DiT-geobias needs the same care.** Its attention bias s cos(angle) weights degree l by about exp(-l(l+1)/(2 s)),
   s a fixed gain: at the default s = 30 degrees above ~8 are suppressed by construction, which is choosing an L.
   I run it at s = 120 (passes l ~ 15) as the fair version, s = 30 as the default.
5. **The view regime decides whether this is a 2D or a 3D problem.** Bottom view: only the turn varies, the n-gon outline
   is plainly visible, and any head with enough bandwidth should win. Bounded tilt (<= 30 / 60 / 90 deg): the axis also
   varies and the turn must be read from a foreshortened outline; full 3D (the SYMSOL-Chile 7-gon) stalled at the
   guessing level for every model, so the cap is set by a pilot.
6. **Measure the mechanism, not only the median.** The twist spectrum (defined in Metrics) shows *why* a model fails:
   a band-limited model has no peak at k = n; a model that collapsed on one pose has c_k = 1 everywhere. That
   separates "cannot represent" from "did not learn".

Expected order before running: bottom view GATr-cos ~ Wigner-D L=14 > DiT-geobias (s=120) > Wigner-D L=6 on n >= 7,
all equal on n <= 6. The user's hoped-for order GATr >= DiT-geobias > Wigner-D holds against L = 6 by construction;
against L = 14 it has to be earned, most plausibly in the tilted regimes.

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
