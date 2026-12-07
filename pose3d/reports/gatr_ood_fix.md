# Why GATr-cos transfers worse than DiT-geobias to unseen n-gon orders, and a fair fix

Benchmark: OOD-L (`reports/ood_l_benchmark.md`): bottom-view regular n-gonal pyramids, train n in {3,4,5,6,8},
unseen 7 (interpolation) and 9..13 (extrapolation). Goal: find why the Scaled GATr flow (GATr-cos) transfers worse than
DiT-geobias, then change GATr-cos, keeping it exactly equivariant and the comparison fair, so that it does at least as
well as DiT-geobias, or show honestly that it cannot.

Decisions, hypotheses, interpretations and conclusions are made by independent reviewer agents (Fable); the code,
launches and log parsing are mechanical work done separately. Every GPU run is listed with its kernel ref.

## Status

* 2026-12-05: branch `gatr-ood-fix` created from `origin/ood-l-benchmark` (`origin/cloud-infra` already
  included). Pool checked (accounts 9 and 5; account 9 has one run of another session). The n-gon renders re-hosted as
  private datasets `avgurpetrovich/ngon-bottom` and `grig0ryz/ngon-bottom`. CPU equivariance probe written
  (`scripts/gatr_field_probe.py`).
* Fable hypothesis ranking done (section 4); development protocol fixed (section 2). Implemented
  `--pin_pose_encoding frame_polar` (candidate fix D1) and `--ngon_label_turn` (diagnostic D2), both probed (section 3).
  Snapshot `068b211973` uploaded. First dev batch (D0, D0', D1, D2) approved by the user (~55 min wall, ~2 GPU-hours).
* 20:22 UTC: dev batch launched: `grig0ryz/gatr-ood-dev-cos` (D0), `grig0ryz/gatr-ood-dev-cospolar` (D1),
  `avgurpetrovich/gatr-ood-dev-dit-turn` (D0' then D2). ETA ~20:52 (D0, D1) and ~21:20 (D2).
* 20:55 UTC: D0 and D1 done (section 5). The baseline stalls at the guessing level even in distribution; the all-polar
  pose token learns every training order and transfers partly (A_7 0.48, A_8 0.66). Second Fable investigation (why
  GATr learns high degrees poorly in general, CPU field-only test) running.
* 21:10 UTC: D0' (DiT-geobias) and D2 done. DiT still leads on unseen 7 and in distribution; level on unseen 8. D2
  confirms the frame-locking predicted by the mirror law.
* 21:50 UTC: second Fable analysis done (4.4). `frame_both` implemented and probed; snapshot `30b3a64c55`. Proposed
  batch G1 (frame_both), G2 (frame_both + final norm), G4 (frame_polar on the unified pyr4..13 bottom view, the
  in-distribution stall test), plus G5 (DiT-geobias with `frame_both`: a fairness control, since DiT reads the same pose
  tensor through one linear layer and should be unaffected). Approved by the user.
* 21:59 UTC: batch 2 launched: `grig0ryz/gatr-ood-dev-cosboth` (G1), `grig0ryz/gatr-ood-dev-cosbothnorm` (G2),
  `avgurpetrovich/gatr-ood-hirrb-cospolar` (G4), `avgurpetrovich/gatr-ood-dev-ditboth` (G5). ETA ~22:20-22:32.
* 22:33 UTC: batch 2 done (section 5). **G1 (`frame_both`) transfers: A_7 0.91, A_8 0.82 (DiT-geobias 0.85-0.86 /
  0.51-0.57)**; selected by the dev rule. G4 (`frame_polar`, 10 orders at once) still stalls. Final-run plan
  declared (6.1).
* 22:58 UTC: lean plan approved and launched: F1 (OOD-L final, GATr-cos + frame_both) and H1 (high-irreps bottom view,
  GATr-cos + frame_both). Branch `origin/high-irreps-benchmark` merged for H1's recipe and evaluation.
* 23:40 UTC: **F1 done (6.2): the fixed GATr-cos transfers at least as well as DiT-geobias on OOD-L** (mean A_9..11
  0.67 vs 0.60; medoid better at 10..13, worse at 7 and 9); falsifier not triggered. H1 at epoch 7 of 10: validation
  still 12.5-12.8 deg (plateau).
* 00:10 UTC: **H1 done (6.3): null.** GATr-cos + frame_both stays at the ring guess on all ten high-irreps orders (pooled
  n >= 7: 9.34 vs 9.06 unfixed, DiT 0.30). The fix works when training covers few orders, not ten at once. Fable
  interpretation next.
* 08:58 UTC: **scope note.** OOD-L and the high-irreps bottom view are both effectively 2D (only the turn about a known axis
  varies), so F1 and H1 are claims about the n-fold turn, not 3D. No 3D test (SYMSOL-Chile 7-gon, hirr tilt30/60) has been
  run with the fixed encoding; the earlier 3D stalls were all with the old `frame` typing. Launched **E1a**
  (`grig0ryz/gatr-hirr-e1a-456`: GATr-cos + frame_both, train/test pyr4,5,6 only, 7.5k views, 10 epochs, seed 0,
  ETA ~27 min, under the approval threshold) to separate "pyr3 needed" from "high orders block". A fourth Fable agent
  leads the high-irreps investigation (mechanism, fair fix, batched plan).
* 10:07 UTC: E1a sat in the RTX queue ~70 min across four accounts (each queued copy deleted before re-pushing, never
  two at once). With the user's OK it now runs on **2xT4** (`elizavetak0zlova/gatr-hirr-e1a-456-t4x2`), DDP + SyncBN,
  global batch 64, otherwise the same recipe; ETA ~1.2-1.6 h. Hardware differs from F1/H1 (RTX), noted for comparison.
  Epoch 1 took 31 min (T4 ~14x slower than RTX), so the run needs ~5 h; at epoch 1 still at the ring guess (expected).
* 11:48 UTC: **E1a leaves the plateau.** GATr-cos + frame_both trained on pyr4,5,6 only (no pyr3), 2xT4: validation
  median at epoch 4 is 2.51 deg (pyr4 / 5 / 6: 2.74 / 2.72 / 2.13; ring guess 22.5 / 18 / 15). As predicted by Fable
  before the result (training-set gain 0.60): pyr3 is not needed; what H1 lacks is a training set dominated by
  orders whose turn pays off. Final numbers at ~13:15 UTC.
* 13:08 UTC: **E1a final** (`elizavetak0zlova/gatr-hirr-e1a-456-t4x2`, 2xT4): GATr-cos + frame_both trained on pyr4,5,6
  only reaches 0.65 / 0.66 / 0.67 deg (sample median, 32 samples; ring guess 22.5 / 18 / 15), final pooled median
  0.53 deg. pyr3 is not needed. R2-gate: race launch over accounts 5, 9, 15, 11 (`gpu_pool/race_launch.py`), all four
  copies queued since 12:49 UTC; the first watcher process died at 13:05 and was restarted in watch-only mode.
* 12:06 UTC: **R1-MS null** (6.6): multi-scale heads with movable temperatures stay at the ring guess on pyr4..13.
* 11:22 UTC: launched **R1-MS** (6.6): multi-scale heads (start 5..120) + lr x10 on the temperatures, dev run on
  pyr4..13, RTX, ETA ~45 min once running.

  Meaning of `frame_both`: the bivector part of pose channel i holds dual(R e_i), which for a rotation frame equals the
  oriented plane of the other two axes (R e2 ^ R e3, R e3 ^ R e1, R e1 ^ R e2): the plane one turns in when spinning
  about R e_i. A velocity is omega_1 B_1 + omega_2 B_2 + omega_3 B_3, so the field can output "a number read from the
  image times the object-axis plane" in one step. No information is added (the planes are products of the vectors
  already given); it shortens the path GATr would otherwise build with a geometric product. With all three axes as
  vectors, the pose's block-1 query direction is a R e1 + b R e2 + c R e3 = R d_h with a learned d_h per head, the
  equivariant form of DiT-geobias's cos(angle(R d_h, x_j)); under `frame` d_h was confined to the e2-e3 plane.

## 1. Fairness rules followed

* No symmetry leakage: no model receives n, the group or the set of equivalent poses; no hand-set harmonics or band
  limit; labels are one pose per image (the dataset's existing protocol, unchanged for every model).
* The GATr field stays exactly equivariant; the CPU probe is run after every change (section 3).
* No tuning on the final test orders: a development protocol with disjoint orders is fixed before experimenting
  (section 2); every configuration tried is recorded (section 5).
* Equal treatment: any change that is not GATr-specific is applied to DiT-geobias and Wigner-D, which are rerun.

## 2. Development protocol (fixed before any experiment; designed by Fable)

* **Dev split:** train {3,4,5,6} (7,500 views per shape, 12 epochs, seed 0); validate on unseen {7, 8}. 8 tests the even
  branch of the leading hypothesis, 7 the odd one. Orders 9..13 are not evaluated in any dev run (they are dropped from
  `--symsol_test_shapes`).
* **Metrics:** A_7, A_8 (phase-aligned n-fold strength), medoid error on 7 and 8, dominant order share, in-distribution
  medoid on 3..6, and the CPU field equivariance error.
* **Decision rule:** the configuration with the highest mean(A_7, A_8), subject to in-distribution medoid <= 0.6 deg and
  the field equivariance error at float precision; ties within 0.05 go to the fewest changes. Fixed before any final run.
* **Final:** one run per model (GATr fix, GATr-cos baseline numbers from the earlier report, DiT-geobias, Wigner-D) on the
  original split, train {3,4,5,6,8}, 12 epochs x 10,000 views, test 3..13. Order 7 was used for selection in dev (with
  a different training set), so it is reported as "dev-selected"; the headline is 9..13. Any non-GATr-specific change
  is given identically to DiT-geobias and Wigner-D.
* **Regression checks:** in-distribution orders against `ood_l_benchmark.md`, and one SYMSOL I 10% run of the selected
  GATr configuration against the recorded GATr-cos number (not used for selection).

## 3. Equivariance probe

`scripts/gatr_field_probe.py` (random weights, CPU, float32). `field` = relative change of the body velocity when every
condition token's vector part and the pose are turned by the same random Q in SO(3) (0 = exact; units: the change caused
by swapping the image for another one).

| field | config | field err |
|---|---|---|
| GATr-cos | runner `cos` (baseline) | 3.0e-05 |
| GATr-cos | `cos` + `--pin_pose_encoding frame_polar` (D1) | 1.3e-05 |
| GATr-cos | `cos` + `--pin_pose_encoding frame_both` (G1) | 6.4e-05 |
| GATr-cos | `cos` + `frame_both` + `--gatr_final_norm` (G2) | 4.5e-05 |
| DiT-geobias | runner `dit` | 61 (not equivariant, by design) |

## 4. Diagnosis

### 4.1 Leading hypothesis (Fable, from the code and a CPU probe at random initialisation)

**The pose token's Pin typing builds in a mirror law that is false for odd pyramids and hides the vertex direction.**
`_pin_velocity` (`models/clifford_flow.py`) gives GATr the pose as l = (R e1) e123 (a bivector, axial) and R e2, R e3
(vectors, polar). GATr is Pin(3,0,1)-equivariant, so a reflection M across the plane normal to R e1 leaves the pose token
unchanged; the field is therefore forced to satisfy twist(R; M.cloud) = -twist(R; cloud). That is the physical law only
for objects mirror-symmetric under body e1 -> -e1. The pyramid's vertex 0 lies on body +e1
(`datasets/symsol_chile.py`, vertices at azimuth 2 pi k / n), so that mirror is an object symmetry for even n only; for
odd n the true mirror is e2 -> -e2.

Consequences, checked numerically on a random-initialised field (`scripts/gatr_pose_typing_probe.py`):

* In block 1 a condition token's key is exactly a_c x_j (vector part only, bivector part 0), so the pose query that
  can align with a token lies in span(R e2, R e3): every head's pose-to-ring cosine has its extremum at relative azimuth
  90 or 270 deg from R e1 (mirror asymmetry <= 2e-7). DiT-geobias has a free learned axis d_h per head.
* Even n: the probe at theta +- 90 deg sees a vertex if n = 0 mod 4 and an edge midpoint if n = 2 mod 4, so the sign of
  the rule has to be memorised per n (train: 4, 8 vertex; 6 midpoint). An unseen 10-gon treated like 8 lands exactly
  half a period off, which matches A_10 = -0.43.
* Odd n: the truth violates the forced law; equilibria sit +- 90/n off unless chirality-sensitive ResNet features
  (per-n, not transferable) break the tie, matching n = 9 (right order, random turn) and n = 7 (half aligned).
* With all three axes polar (`frame_polar`), the heads' extrema spread over arbitrary azimuths.

### 4.2 Other hypotheses, ranked lower

2. **Front end not roll-equivariant** (14x14 map, HEALPix spacing ~7 deg): real and likely bounds every model at
   n >= 11-12, but shared by both flows, so it cannot explain the GATr / DiT gap. Tested only after 4.1, with the polar
   front end given to every model.
3. **Temperature cannot rise:** with Adam the log-temperature moves at most ~lr per step; with lr 1.41e-4 (sqrt scaling,
   reference batch 32), 9,375 steps and the cosine schedule, log s can move by <= ~0.66, i.e. s in ~62..233 (the cap
   1000 is unreachable). The observed drift (120 -> 103..118) is far inside that range: the gradient does not ask for
   sharper attention. The cosine is also diluted by the bivector blades (effective gain < s). "Too sharp" (5 deg kernel
   vs 7 deg grid) remains a cheap side test (s0 = 30).
4. **Other:** DiT has a global pooled-context path (`pooled_embed(cond.mean)` into AdaLN) that GATr lacks. No bug was
   found in the distance terms, read-out, loss or sampler.

### 4.3 First dev batch (launched 20:22 UTC)

| id | config (dev split) | role | prediction if 4.1 holds |
|---|---|---|---|
| D0 | `cos` | baseline | A_8 ~ 0 or negative, A_7 <= 0.5 |
| D0' | `dit` | baseline | A_7, A_8 >= 0.9 |
| D1 | `cos` + `--pin_pose_encoding frame_polar` | candidate fix: exact SO(3), no n information, GATr-specific | A_7, A_8 move towards DiT |
| D2 | `cos` + `--ngon_label_turn 90` | diagnostic only (tunes the frame convention, never a candidate) | A_7, A_8 fixed |

Note on D1: it keeps exact SO(3) equivariance but drops the Pin (flip) typing of the pose. For this data that typing is
an incorrect assumption (above); keeping a flip law would require typing R e2 as the axial axis, which builds in the
dataset's mirror convention.

### 4.4 Second analysis (Fable): why GATr learns high degrees poorly even in distribution

Evidence: in the high-irreps benchmark's bottom view (one model for pyr4..13, all seen in training; partial logs of
`elizavetak0zlova/hirr-p1-a`), GATr-cos ends at the guessing level for every n, anchors 4..6 included (21.9 .. 7.1 deg,
axis 0.08 deg, twist spectrum at the noise floor, loss flat at 2.32), while the GATr-size DiT-geobias reaches
0.22-0.47 deg (`avgurpetrovich/hirr-p1-c`). Same stall as D0.

Mechanisms (CPU, random initialisation, synthetic n-gon tokens; scripts in the session scratchpad, to be copied into
`scripts/` if used in the paper):

1. **The twist channel is closed under `frame` typing.** From its own channels the pose token generates only
   {1, R e2, R e3, R e2 R e3}, i.e. rotations about R e1. A turn about the object axis R e3 needs R e1 ^ R e2, which
   has to be assembled from a content-weighted cloud vector. Measured share of the output along (R e1, R e2, R e3):
   (1.0, 2e-8, 1e-8) for `frame`, (0.44, 0.26, 0.30) for `frame_polar`; response of the object-axis component to
   turning the polygon: 160x weaker with `frame`. The axis is still learned through the constant e3 token.
2. **The forced mirror law** (4.1) makes odd n reachable only through chirality in the ResNet features, a per-n
   memorisation that gets harder with more orders: this is why the 10-order high-irreps run stalls and the 5-order
   OOD-L run sometimes escapes.
3. **Second-order read-out under `frame_polar`:** without a bivector in the pose, every velocity is a product of two
   vectors built in the MLP, a slower start and a noisier fit (D1 0.7 vs DiT 0.3 deg in distribution).
4. Secondary: content logits are tiny next to the 120-nat cosine term (0.02-0.07 vs DiT 0.25-0.41 nats) and 2-3 of 8
   pose heads per block attend only to the pose token. The temperature is not the cause (s0 = 30 did not help on CPU).
5. Front-end roll aliasing bounds every model at n >= 11; shared, so not the gap.

Field-only CPU bench (train 4,5,6; unseen 7,8; twist regression; rel = MSE / target power, corr = correlation):
DiT s=30: 7 at 0.66 / 0.60, 8 at 0.86 / 0.38. GATr `frame`: n = 5 never learned (0.97 / 0.18), 8 anti-phase
(corr -0.60). `frame_polar`: learns 4..6, no transfer by step 750. **`frame_both`** (each pose channel carries R e_i as
a vector and its dual bivector): leaves the plateau fastest and is the only GATr variant that transfers to 7
(0.75 / 0.59), not to 8. One seed, a regression stand-in for the flow: a mechanism check, not a ranking.

## 5. Every configuration tried

Dev split unless noted: train pyr3..6 (7,500 views each), 12 epochs, seed 0, snapshot `068b211973`. ne_med = median
nearest-equivalent error of the samples (deg), A_n = phase-aligned n-fold strength, guessing level 90/n.

| # | kernel | config delta | val median per epoch (ep 1/3/6/9/12) | ne_med pyr3/4/5/6 (A_n) | pyr7 ne_med / A_7 | pyr8 ne_med / A_8 |
|---|---|---|---|---|---|---|
| D0 | `grig0ryz/gatr-ood-dev-cos` | `cos` (baseline) | 42.4 / 17.5 / 17.6 / 17.4 / 17.4 (**stalled**) | 29.1 / 22.3 / 17.8 / 15.4 (A ~0: guessing level) | 13.2 / -0.02 | 11.5 / -0.01 |
| D1 | `grig0ryz/gatr-ood-dev-cospolar` | `cos` + `--pin_pose_encoding frame_polar` | 18.4 / 4.6 / 3.0 / 2.8 / 2.4 | 0.83 / 0.66 / 0.66 / 0.64 (0.96-0.97) | 6.62 / 0.48 | 4.76 / 0.66 |
| D0' | `avgurpetrovich/gatr-ood-dev-dit-turn` (run 1) | `dit` (baseline) | final 0.30 (19.9 min wall) | 0.30 / 0.27 / 0.30 / 0.34 (0.98-1.00) | 0.75 / 0.86 | 3.86 / 0.51 |
| D2 | `avgurpetrovich/gatr-ood-dev-dit-turn` (run 2) | `cos` + `--ngon_label_turn 90` (diagnostic) | final 0.60 | 30.0 / 0.45 / 18.0 / 29.8 (0.00 / 1.00 / 0.00 / -0.99) | 12.88 / -0.01 | 0.81 / 0.96 |

| G1 | `grig0ryz/gatr-ood-dev-cosboth` | `cos` + `--pin_pose_encoding frame_both` | 18.9 / 2.19 / 1.51 / - / final 0.5 | 0.60 / 0.55 / 0.59 / 0.59 (0.97-0.98); medoid 0.38 / 0.43 / 0.40 / 0.48 | 1.48 / **0.91** (medoid 1.01) | 2.12 / **0.82** (medoid 1.93) |
| G2 | `grig0ryz/gatr-ood-dev-cosbothnorm` | G1 + `--gatr_final_norm` | 25.1 / 6.0 / 3.07 / - | 0.81 / 0.94 / 0.93 / 1.01 (0.84-0.90); medoid 0.37 / 0.64 / 0.43 / 0.59 | 3.38 / 0.65 (medoid 1.92) | 5.52 / 0.53 (medoid 4.45) |
| G5 | `avgurpetrovich/gatr-ood-dev-ditboth` | `dit` + `--pin_pose_encoding frame_both` (fairness control) | 2.49 / 1.46 / 1.28 / 1.08 | 0.29 / 0.26 / 0.26 / 0.29 (0.97-1.00); medoid 0.17 / 0.25 / 0.16 / 0.26 | 0.64 / 0.85 (medoid 0.52) | 2.82 / 0.57 (medoid 2.55) |

Unified bottom view (one model for pyr4..13, all seen; 4,000 views per shape, 10 epochs):

| # | kernel | config | val median (ep 1/3/6/9) | ne_med pyr4..13 (all A_n ~ 0) |
|---|---|---|---|---|
| G4 | `avgurpetrovich/gatr-ood-hirrb-cospolar` | `cos` + `frame_polar` | 13.3 / 12.9 / 12.7 / 12.6 (**stalled**, loss 2.32) | 22.1 / 17.9 / 15.3 / 12.9 / 11.0 / 10.0 / 9.0 / 8.6 / 7.4 / 6.9 (= 90/n) |

**Batch 2 (22:30 UTC).** `frame_both` (G1) is the best GATr configuration by the fixed rule (mean(A_7, A_8) = 0.87,
in-distribution medoid 0.38-0.48 <= 0.6): it transfers better than D1 (0.57) and better than DiT-geobias
(D0' 0.69, G5 0.71) on this metric; DiT is sharper in distribution (medoid 0.16-0.26) and on 7 by medoid (0.52 vs
1.01), GATr better on 8 (1.93 vs 2.55). The normalised read-out (G2) hurts. DiT is unaffected by `frame_both`
(G5 vs D0': A_7 0.85 vs 0.86, A_8 0.57 vs 0.51), as expected for a linear pose embedding. On the 10-order unified set
`frame_polar` still stalls (G4); `frame_both` there is untested.

**D0 never learned the turn, even for the training orders**: from epoch 3 the loss sits on a plateau (2.33) with the
axis found (0.2-0.3 deg) and the turn guessed (errors equal to 90/n). This is the same stall as the GATr-cos runs of the
high-irreps benchmark (validation 10-11 deg throughout, partial logs of `elizavetak0zlova/hirr-p1-a`), so the problem
is not only out-of-distribution. The original 5-shape OOD-L GATr-cos run did escape it (in-distribution 0.3-0.5 deg).
With the all-polar pose token (D1) the model leaves the plateau by epoch 3 and learns every training order.

**D1 against DiT-geobias (D0'):** in distribution DiT is about twice as sharp (0.3 vs 0.7 deg). On unseen 8 the two are
level (A_8 0.66 for D1 vs 0.51; error 4.8 vs 3.9 deg); on unseen 7 DiT is far ahead (A_7 0.86 vs 0.48). The pose
typing was a real defect but not the whole gap.

**D2 (diagnostic, old pose typing, every label turned by 90 deg about the axis):** the n-fold order is learned for every
n (dominant order = n in 95-100 % of images), but for every n where 90 deg is not a symmetry each image is off by
exactly (90 deg mod 360/n), folded to the nearest equivalent: 30.0 (n = 3), 18.0 (5), 29.8 (6), 12.9 (7), with
acc@5 = 0. For n = 4 and 8, where the turn is itself a symmetry, it is solved (0.45 deg; unseen 8 at 0.81 deg,
A_8 = 0.96). So the frame_pin field can only output frames in one fixed relation to the polygon's mirror axes, as the
mirror law of 4.1 predicts; it cannot follow a change of body-frame convention.

## 6. Final comparison

### 6.1 Plan, declared before launch (Fable, after batch 2)

**Selected GATr configuration (frozen):** `cos` + `--pin_pose_encoding frame_both` (G1). It won the dev rule
(mean(A_7, A_8) = 0.87 vs D1 0.57, G2 0.59; in-distribution medoid 0.38-0.48 deg; field equivariance error 6.4e-5).
`frame_both` was proposed after the D0/D1 dev numbers; this is within the protocol because selection used only dev
orders 7 and 8 with training on 3..6, and no pyr3..6 dev run ever evaluated 9..13. G4 trained and evaluated on 9..13
in distribution, with the non-selected `frame_polar`, and was not used for selection; the same applies to U1 below.

**Final runs** (original split: train pyr3,4,5,6,8, 10,000 views, 12 epochs, seed 0, test pyr3..13; snapshot
`30b3a64c55`):

| # | run | ETA |
|---|---|---|
| F1 | GATr-cos + `frame_both` | ~38 min |
| F2 | DiT-geobias + `frame_both` (the encoding is readable by DiT, so it gets it too), then Wigner-D L = 8 | ~33 + 9 min |
| F3 | DiT-geobias with the default `frame` encoding (GATr is compared with the best DiT of F2, F3 and the earlier report) | ~33 min |
| U1 | unified bottom view pyr4..13, GATr-cos + `frame_both`, 4,000 views, 10 epochs (the in-distribution stall test, G4's twin) | ~29 min |

The GATr-cos baseline numbers are reused from `ood_l_benchmark.md` 4.3.

**Headline metrics (declared now):** A_n and medoid error on 9..13, and the mean of A_9, A_10, A_11 (the orders DiT
resolves). Order 7 is reported as dev-selected.

**Falsifier:** the claim "GATr-cos + frame_both transfers at least as well as DiT-geobias" fails if its mean A over
9, 10, 11 is below the best DiT run's by more than seed and 100-image noise (~0.05-0.1), or it loses on medoid at a
majority of 9..13, or it wins only while failing the in-distribution limit (medoid > 0.6 deg) or the SYMSOL check.

**Still required before claiming a fix:** the SYMSOL I 10% regression run of the frozen config (champion recipe of
`USAGE.md` + `frame_both`; reference 3.08 deg overall, kernel `arynabiaroza/symsol-gatr-spherecloud-cosdir-h8`; pass:
<= ~3.5 deg with no polyhedron collapsing). Estimated 1.5-2.5 h on one RTX; temperature flags and dataset location to
be checked first; separate approval. Optional robustness replicate: seed 1 of F1 and F2.

**Capacity caveat:** DiT-geobias has 1.16 M field parameters, GATr-cos 0.10 M.

**Decision (user, 22:55 UTC): lean plan.** Only the frozen GATr configuration is run; DiT-geobias and Wigner-D are
compared through their existing runs of the same recipe and data (`ood_l_benchmark.md` 4.1, 4.2; `high_irreps_benchmark.md`).
Why this reuse is fair: Wigner-D has no pose token, so `frame_both` does not touch it; DiT reads the pose through one
linear layer, for which the duals add nothing, and the dev control G5 measured no effect (A_7 0.85 vs 0.86, A_8 0.57
vs 0.51). The remaining objection, that DiT never ran with `frame_both` on 9..13, is stated here rather than removed.

| # | kernel | run | ETA |
|---|---|---|---|
| F1 | `grig0ryz/gatr-ood-final-cosboth` | OOD-L original split, GATr-cos + `frame_both`, snapshot `30b3a64c55` | ~23:36 UTC |
| H1 | `avgurpetrovich/gatr-ood-hirr-cosboth` | high-irreps bottom view, the benchmark's `gatr_cos` recipe + `frame_both`, its own evaluation (`scripts/hirr_eval.py`), code `3f54266` (this branch with `origin/high-irreps-benchmark` merged) | ~00:00 UTC |

H1 involves no tuning on the high-irreps data: the configuration was frozen on OOD-L dev orders.

### 6.2 F1 result: OOD-L, original split (`grig0ryz/gatr-ood-final-cosboth`, seed 0)

Medoid median error (deg; 200 test views per shape). DiT-geobias, Wigner-D and the GATr-cos baseline are the runs of
`ood_l_benchmark.md` (same recipe, data and seed). Ring guess = 90/n.

| | pyr3 | pyr4 | pyr5 | pyr6 | **pyr7** | pyr8 | **pyr9** | **pyr10** | **pyr11** | **pyr12** | **pyr13** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| split | in | in | in | in | interp (dev-selected) | in | extrap | extrap | extrap | extrap | extrap |
| ring guess 90/n | 30.0 | 22.5 | 18.0 | 15.0 | 12.9 | 11.3 | 10.0 | 9.0 | 8.2 | 7.5 | 6.9 |
| **GATr-cos + frame_both (F1)** | 0.26 | 0.41 | 0.32 | 0.39 | 0.57 | 0.48 | 0.85 | **1.98** | **2.86** | **5.78** | **4.56** |
| GATr-cos baseline (4.3) | 0.33 | 0.45 | 0.48 | 0.34 | 5.32 | 0.47 | 8.25 | 13.16 | 9.34 | 6.61 | 7.14 |
| DiT-geobias, 1.16 M (4.2) | 0.21 | 0.21 | 0.22 | 0.20 | **0.28** | 0.27 | **0.57** | 2.87 | 4.53 | 7.54 | 7.59 |
| DiT-geobias small, 0.097 M (4.6) | | | | | 0.61 | | 1.35 | 2.80 | 5.64 | 6.75 | 6.19 |
| Wigner-D L = 8, 12 ep (4.1) | 0.84 | 1.18 | 1.33 | 1.33 | 22.28 | 4.31 | 7.79 | 8.04 | 5.26 | 9.30 | 6.09 |

Phase-aligned n-fold strength A_n (samples) / share of images whose dominant order is n:

| | pyr7 | pyr9 | pyr10 | pyr11 | pyr12 | pyr13 |
|---|---|---|---|---|---|---|
| **GATr-cos + frame_both (F1)** | 0.92 / 0.98 | 0.82 / 1.00 | **0.73** / 1.00 | **0.47** / 0.92 | **0.29** / 0.55 | **0.18** / 0.22 |
| GATr-cos baseline | 0.51 / 0.82 | 0.27 / 1.00 | -0.43 / 0.86 | -0.12 / 0.06 | 0.00 / 0.01 | 0.00 / 0.00 |
| DiT-geobias | **0.99** / 0.95 | **0.89** / 1.00 | 0.61 / 0.99 | 0.30 / 0.47 | 0.08 / 0.05 | 0.01 / 0.01 |
| DiT-geobias small | 0.88 / 0.82 | 0.69 / 1.00 | 0.57 / 1.00 | 0.33 / 0.64 | 0.15 / 0.12 | 0.05 / 0.07 |

**Pre-declared test (6.1):** mean A over 9, 10, 11: F1 0.67 vs DiT-geobias 0.60 (small DiT 0.53), so not lower;
medoid on 9..13: F1 better at 4 of 5 orders (10, 11, 12, 13), worse at 9 (0.85 vs 0.57); in-distribution medoid
0.26-0.48 deg (<= 0.6). **The falsifier is not triggered.** The margin on mean A (+0.07) is inside the declared noise
band (0.05-0.1), so the supported claim is "at least as well as DiT-geobias", not "better". DiT stays ahead on 7
and 9 and in distribution (0.2 vs 0.3-0.4 deg); F1 is ahead from 10 on and keeps a 12-fold / 13-fold component where
every earlier model is at the ring guess (A_12 0.29, A_13 0.18). Learned temperatures 99-117 (start 120). Still
required before claiming the fix: the SYMSOL I 10% regression check. One seed.


### 6.3 H1 result: high-irreps benchmark, bottom view (`avgurpetrovich/gatr-ood-hirr-cosboth`, seed 0)

Same recipe as `gatr_cos` in `high_irreps_benchmark.md` plus `--pin_pose_encoding frame_both` (checked in the run's
config dump). Median error (deg) on the first 300 test views per shape, 32 samples, `scripts/hirr_eval.py`; other
columns from `high_irreps_benchmark.md`. Evaluation file: `reports/high_irreps/hirr_bottom_gatr_cosboth_s0.hirr.json`.

| shape | 90/n | GATr-cos | **GATr-cos + frame_both (H1)** | DiT-geobias s120 | Wigner-D L=14 |
|---|---|---|---|---|---|
| pyr4 | 22.5 | 21.85 | 22.57 | 0.33 | 0.50 |
| pyr5 | 18.0 | 18.78 | 18.66 | 0.23 | 0.58 |
| pyr6 | 15.0 | 14.58 | 14.44 | 0.28 | 0.60 |
| pyr7 | 12.9 | 12.74 | 13.42 | 0.22 | 1.75 |
| pyr8 | 11.2 | 12.01 | 12.61 | 0.31 | 2.94 |
| pyr9 | 10.0 | 9.17 | 10.02 | 0.23 | 5.51 |
| pyr10 | 9.0 | 10.05 | 9.92 | 0.31 | 8.66 |
| pyr11 | 8.2 | 7.70 | 7.45 | 0.29 | 8.08 |
| pyr12 | 7.5 | 7.39 | 7.63 | 0.44 | 7.44 |
| pyr13 | 6.9 | 7.05 | 7.23 | 0.47 | 7.11 |
| pooled n >= 7 | | 9.06 | 9.34 | 0.30 | 5.19 |

**H1 is a null result: the ring guess on every order, the same as the unfixed GATr-cos.** The twist spectrum is flat
(c_k 0.15-0.17 for all k, c_n no higher than the rest): the samples spread uniformly over the turn, so the axis is
learned and the turn is not. Validation median 11.1 / 10.8 / 11.1 / 11.1 / 11.0 / 11.1 deg at epochs 1, 2, 4, 6, 8, 10:
flat from the first epoch. Learned temperatures 101-117. The pose-encoding fix is therefore necessary (D0 vs G1) but not
sufficient: the same configuration learns the turn when trained on pyr3-6 + pyr8 (F1, 10k views per shape, 12 epochs) and does
not when trained on pyr4-13 at once (10k views per shape, 10 epochs), consistent with G4 (`frame_polar`, pyr4-13)
stalling. DiT-geobias learns this set from the same data.


### 6.4 Third Fable analysis: why H1 stalls (after F1 and H1)

Recipe comparison from the two config dumps: lr 1.41e-4 cosine, batch 64, clip 1.0, no EMA, model flags and views per
shape (10k) are identical; H1 had more steps (15,625 vs 9,375; F1 left the plateau within ~1,500). Data and code are
ruled out by G4, which ran F1's own runner and `ngon_bottom` data with pyr4..13 and stalled. **The only difference is
the training-order set**, and it is confounded: every GATr run that learned the turn had pyr3 in training, every
pyr4..13 run lacked it. Logged gradient norm is 1.0 (clip active) in every run.

CPU field-only check (no image encoder; synthetic n-gon tokens; twist regression at flow time 0.9; scripts in the
session scratchpad, `fable2/field_bench.py`, `fable3/`): GATr + `frame_both` trained on 4..13 leaves the plateau by step
~570 and fits all ten orders (velocity correlation 0.43-0.88); a same-size DiT-geobias is slower (-0.20-0.80). So the
GATr field can represent and learn ten orders; the bottleneck is in joint training with the image encoder and/or the
flow-matching loss.

| # | hypothesis | separating test |
|---|---|---|
| A | coarse-order bootstrap: low orders, pyr3 above all, drive the escape from the "axis found, turn uniform" plateau | E1 a, b |
| B | encoder co-adaptation: GATr passes little gradient to token content (content logits 0.02-0.07 nats vs the 120-nat cosine term), so image features sharpen only when coarse orders dominate | E4 |
| C | interference: high-order images block low-order learning | E1 c |
| D | too few steps | long run, lowest priority (no sign of leaving in H1) |
| E | the field cannot branch on ten orders | refuted on CPU |

Proposed next runs (none changes the model, so the probe result 6.4e-5 stands):
E1 order ladder (F1 runner, `ngon_bottom`, 10k views, 10 epochs: a pyr4,5,6 ~21 min; b pyr3..13 ~61 min; c
pyr4,5,6,11,12,13 ~35 min); E2 SYMSOL I 10% regression, the `USAGE.md` champion recipe verbatim (defaults 30/100, nside 4,
grid 7) plus `--pin_pose_encoding frame_both`, single GPU, ~1.2 h, pass <= ~3.5 deg (reference 3.08); E3 H1 warm-started
from the F1 checkpoint (needs a weights-only load flag), ~50 min; E4 GATr field on the frozen image front end of the
DiT s120 high-irreps checkpoint (needs a partial load), ~35-50 min. E3 and E4 are diagnostics, never reported results.


### 6.5 Fourth Fable analysis: the stalled encoder is a position code (measured on the H1, F1 and DiT checkpoints)

Scripts: session scratchpad `fable4/` (`tok.py`, `dissect.py`, `poscode.py`, `poscode2.py`, `amp.py`, `attn.py`,
`axisonly.py`, `fmgain.py`); CPU, the real models and the real `ngon_bottom` test renders. "Content" = the 64 scalar
channels of a sphere-cloud token (the lifted ResNet features); "e3 token" = the constant optical-axis token.

**Measurements.**

| quantity | ImageNet init | **H1 (stalled)** | F1 (learned) | DiT-geobias s120 (learned) |
|---|---|---|---|---|
| ResNet feature map: image-to-image std / mean magnitude | 1.21 | **0.064** | 0.53 | 1.06 |
| token content: image-to-image std / mean, pyr4 .. pyr13 | 0.66 .. 0.35 | **0.040 .. 0.003** | 0.23 .. 0.04 | 0.74 .. 0.22 |
| share of the image-mean content explained by the angle to e3 alone (R^2) | 0.78 | **0.97** | 0.97 | 0.13 |
| velocity change when the image is swapped, t = 0.9 (\|v\| ~ 1.6-2.1) | | **0.02** | 2.40 | |
| flow loss: real tokens / content replaced by its mean over images / content zeroed / content shuffled over positions | | **2.508 / 2.508 / 6.13 / 6.38** | 2.15 / 2.78 / 5.68 / 6.72 | |
| attention of the pose token on the e3 token | | <= 0.01 in 30 of 32 heads | same | |

1. In H1 the ResNet output no longer depends on the image (0.064 vs 1.21 at the start and 1.06 in DiT). Replacing every
   token's content by its average over images leaves the loss unchanged (2.508), while removing or spatially shuffling
   that image-independent pattern destroys the flow (6.1-6.4, worse than an untrained field). The pattern is a function
   of the token's angle to the camera axis (R^2 0.97). **The GATr field has turned the image encoder into a position
   code** ("how far from e3 is this token"), and the image itself was squeezed out as noise on that code. F1 carries
   the same code (R^2 0.97, loss 2.78 = the plateau when the image is averaged out) but kept part of the image (0.53).
2. Why GATr needs it and DiT does not. The flow must first find the camera axis in the object's frame. DiT gets the
   pose and every x_j in camera coordinates through linear layers. In GATr-cos the cosine term (inverse temperature ~110)
   ties every pose head to the cloud tokens around its own direction R d_h; the e3 token gets <= 1 % attention, and a
   cloud token carries no scalar saying where it sits relative to e3. Field-only CPU test with **no image content at
   all** (flow loss after 400 steps of 64 samples; 2.31 = "axis known, turn uniform"): plain field 3.44; plain field with
   a position code cos(k theta) written into the content 2.83; field with the invariants given directly
   (`--gatr_axis_scalars 8`, below) **2.50**. So the code is what makes the axis easy, and the encoder is the only place
   the plain model can put it.
3. Why the order set decides. Flow-matching loss at the plateau minus the optimum, per order (Monte Carlo of the exact
   posterior, `fmgain.py`; plateau 2.31 for every n, matching the logged 2.32-2.33): n = 3: 0.96, 4: 0.73, 5: 0.59,
   6: 0.49, 8: 0.36, 10: 0.28, 13: 0.22; for n >= 8 almost all of it sits at flow times t > 0.8. Mean over the training
   set: F1 {3,4,5,6,8} 0.63, dev {3,4,5,6} 0.69, E1a {4,5,6} 0.60, **H1 {4..13} 0.39**. The turn signal competes with the
   pressure that cleans the position code; with 0.6-0.7 it wins (F1, G1), with 0.39 it loses (H1, G4). In H1 the
   residual image content (0.3-4 %) is not read usefully: amplifying it 10-30x raises the loss for every order.
   Prediction made before E1a returned: E1a (0.60) leaves the plateau; pyr3 is not special beyond its larger gain.
4. Not the cause: attention collapse (H1 and F1 have the same attention pattern: 2 of 8 block-1 heads self-only, the rest
   on 5-40 cloud tokens), the temperatures (101-117 in both), the token's information (a linear read-out of
   exp(i n phi) from the n-th azimuthal harmonic of the content has R^2 >= 0.99 even in H1; the signal is there at 1 %
   amplitude). Hypothesis B of 6.4 is half right: the 120-nat cosine term does matter, but through the e3 token being
   unreachable, not through small gradients (Adam removes gradient scale).

**Fix (GATr-specific, exactly equivariant, no symmetry information): `--gatr_axis_scalars K`.** Every cloud token gets
cos(k theta_j), k = 1..K, where theta_j is the angle between its direction x_j and the e3 token; the pose token gets
<R e_i, e3>, i = 1..3 (R e_i = the i-th object axis in the camera frame). These are inner products of vectors the field
already receives; they are unchanged when the cloud, the e3 token and the pose are turned together. The encoder is
then free of the position-code job. Reserve options, implemented and probed but not the first choice:
`--gatr_time_embed K` (sin / cos(pi k t) of the flow time t, k = 1..K, on every token; the plain field sees t as one raw
scalar while the high-order signal lives at t > 0.8), `--gatr_content_gate` (content times a zero-initialised gate per
channel and flow time, DiT's adaLN-Zero) and `--gatr_pooled_context` (mean content to every token, DiT's pooled context).

Equivariance probe (`scripts/gatr_field_probe.py`, field error; `cos` + `frame_both` + the flag):

| flag | field err |
|---|---|
| none (F1 / H1 configuration) | 6.4e-05 |
| `--gatr_axis_scalars 8` | 4.7e-05 |
| `--gatr_axis_scalars 8 --gatr_time_embed 8` | 2.3e-05 |
| `--gatr_time_embed 8` | 3.6e-05 |
| `--gatr_content_gate` | 2.3e-05 |
| `--gatr_pooled_context` | 4.1e-05 |
| all four | 1.6e-05 |
| DiT-geobias (reference, not equivariant by design) | 61 |

What is not shown yet: that the fix makes the real run leave the plateau (GPU, next batch), and that it holds in the
tilted regimes.

### 6.6 R1-MS: multi-scale attention heads with a movable temperature (dev run)

Chosen by the user (from an outside review of the full report) as the first structural attempt; it targets the
locality of GATr's attention (section 6.5 / report section 6.1) without adding any input. Two new GATr-only flags,
default off:

* `--gatr_cos_scale_low L`: the 8 heads of every block start at inverse temperatures log-spaced from L to
  `--gatr_cos_scale` (here 5, 7.9, 12.4, 19.5, 30.7, 48.4, 76.2, 120) instead of all at 120, so the widest heads see
  most of the hemisphere (at s = 5 a token 90 deg away keeps weight e^-5).
* `--gatr_cos_lr_mult M`: the attention log-temperatures get their own optimiser group at lr x M (here 10), since with
  Adam each step moves log s by about lr. The cosine schedule's floor (5 % of the base lr) is shared by both groups.

Equivariance probe (`cos` + `frame_both` + low 5 + mult 10): field error 7.0e-5 (unchanged order; DiT 61).
No input, harmonic or band limit is added: the temperatures are invariant scalars; choosing their start range is the
same kind of design choice as the existing fixed start 120.

Dev protocol (fixed before the run, section 6.5): train pyr4..13, 4,000 views per shape, 10 epochs, seed 0; evaluate
only pyr4, 6, 9, 12. Success = leaves the ring guess (pooled validation ~11 deg) and the dev orders reach < 2 deg.
Kernel `grig0ryz/gatr-hirr-r1-multiscale` (RTX, snapshot b05a54c3e6), launched 11:22 UTC, ETA ~45 min once running.

**Result (null).** Kernel `avgurpetrovich/gatr-hirr-r1-multiscale-b` (re-pushed from account5 after 17 min in the queue;
the queued copy was deleted), RTX, ~2 min per epoch. Validation median per epoch 12.6, 11.9, 12.0, 11.7, 11.6, 11.7
(epochs 2..10, every 2nd; ring guess ~11): flat. Dev orders, 32 samples:

| | pyr4 | pyr6 | pyr9 | pyr12 |
|---|---|---|---|---|
| ring guess 90/n | 22.5 | 15.0 | 10.0 | 7.5 |
| nearest-equivalent median, R1-MS | 22.42 | 14.95 | 9.99 | 7.70 |
| A_n (phase-aligned n-fold strength) | 0.00 | 0.00 | -0.01 | -0.02 |

Learned temperatures at the end (per block, head 0..7): block 0 5.2 7.9 13.3 19.5 25.1 42.5 46.0 83.0; block 1 6.1 ...
122.4; block 2 9.0 ... 106.0; block 3 5.7 ... 104.4. With lr x10 the temperatures did move (the sharp heads fell from
120 to 83-122, middle heads drifted), and wide heads existed from the start, yet the model stays at the ring guess.
**Wider attention alone does not fix the stall**; the locality of attention is not sufficient as an explanation.

### 6.7 R2: zero-initialised content gate (dev run, 2xT4, running)

`elizavetak0zlova/gatr-hirr-r2-gate-t4x2`, launched 13:12 UTC 2026-12-06: GATr-cos + `frame_both` + `--gatr_content_gate`
(the image content enters through a gate that starts at zero, the analogue of DiT's adaLN-Zero), dev protocol of section
6.6, full 10 epochs, DDP over 2xT4.

Result: **collapsed** after all 10 epochs. Dev median 22.36 / 14.99 / 10.09 / 7.66 deg (pyr4 / 6 / 9 / 12; guessing
level 22.5 / 15 / 10 / 7.5); train loss 3.27, 2.37, 2.36, 2.35, 2.34, 2.34, 2.33, 2.32, 2.33, 2.33. The gate alone does
not lift the plateau even with twice the screening length.

### 6.8 Screening batch S1-S4 + C0 (designed by Fable, 2xT4, launched 14:10 UTC 2026-12-06, commit `a187cc18fa`)

Screening protocol, fixed before launch: dev protocol of 6.6 (train pyr4..13, 4,000 views, seed 0, dev pyr4/6/9/12 only),
10-epoch cosine schedule stopped after epoch 5 (`--stop_after_epoch 5 --stop_final_eval`). SOLVES: pooled dev median
below 6 deg, or epoch train loss at most 2.30 with a drop of at least 0.03. COLLAPSED: median 10.5-13 deg at every epoch,
train loss at least 2.32. Anything else is rerun for 10 epochs. GATr runs add `--backbone_fp16_fallback` (fp16 ResNet on
T4; R2 does not have it).

| run | change on top of cos + `frame_both` | status |
|---|---|---|
| S1 | `--gatr_axis_channel 2`: the optical-axis multivector (vector e3 and its dual bivector) copied as an extra channel of every token; nothing precomputed | **collapsed** |
| S2 | S1 + `--gatr_content_gate` | **collapsed** |
| S3 `[DIAGNOSTIC - NOT A METHOD]` | `--gatr_axis_scalars 1`: cos of the angle to the camera axis as an extra scalar (tests whether axis access is causal; Fable proposed K=8, reduced to K=1 because higher harmonics are a hard ban) | **collapsed** |
| S4 | `--gatr_content_gate --gatr_time_embed 8 --gatr_pooled_context` (DiT-like stabilisers, no axis input) | **collapsed** |
| C0 | DiT-geobias s=120 at matched size (0.097 M), full 10 epochs: positive control for the 5-epoch screen | **solves** (see below) |

Results (median error in degrees on the dev orders after epoch 5; guessing the turn gives 90/n = 22.5 / 15 / 10 / 7.5):

| run | pyr4 | pyr6 | pyr9 | pyr12 | train loss by epoch | verdict |
|---|---|---|---|---|---|---|
| S2 axis channel + gate | 22.04 | 15.11 | 10.15 | 7.71 | 3.07, 2.37, 2.34, 2.34, 2.34 | collapsed |
| S4 stabiliser bundle | 22.25 | 14.91 | 10.01 | 7.82 | 3.26, 2.37, 2.35, 2.34, 2.34 | collapsed |
| S1 axis channel | 22.26 | 15.03 | 10.12 | 7.70 | 3.19, 2.38, 2.37, 2.36, 2.35 | collapsed |
| S3 `[DIAGNOSTIC]` cos to camera axis | 22.39 | 15.08 | 10.03 | 7.70 | 3.12, 2.37, 2.36, 2.35, 2.35 | collapsed |

C0, matched DiT-geobias control (0.097 M, s = 120, full 10-epoch cosine run, 2xT4, about 4 h 40 min):

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| class-mean validation median (deg) | 15.00 | 14.40 | 14.52 | 5.62 | 1.86 | 1.40 | 0.95 | 0.97 | 0.73 | 0.63 |
| train loss | 2.77 | 2.38 | 2.36 | 2.29 | 2.18 | 2.12 | 2.10 | 2.08 | 2.07 | 2.06 |

Final dev read-out (100 images, 32 samples): median error 0.68 / 0.66 / 0.53 / 0.66 deg and A_n 0.97 / 0.97 / 0.89 / 0.79
on pyr4 / 6 / 9 / 12 (A_n is the n-fold alignment score of `engine/ngon_eval.py`; 1 means all predicted modes sit on the
n symmetric poses). DiT sits on the same plateau as GATr for three epochs and leaves it during epoch 4 (train loss 2.29).
So the 5-epoch screen can detect an escape (DiT is already at 1.86 deg after epoch 5), and the matched-size DiT solves
the benchmark that every GATr variant so far fails. Single seed.

The four GATr runs above sit exactly at the guessing level (A_n about 0 on every dev order). Neither the raw camera-axis channel nor the
DiT-style stabilisers move GATr off the plateau within 5 epochs. The diagnostic S3 also collapses: even handing the
field the angle to the camera axis directly does not help, so the missing axis access of 6.5 is not the cause (the
position code is a symptom). Both runs finished faster than estimated (about 1 h 50 min).

Equivariance probe (field error, float32): S1 1.7e-5, S2 3.2e-5, S3 1.7e-5, S4 2.8e-5. Any bottom-view win must still
pass SYMSOL I and tilt30 (CLAUDE.md 5.4).

### 6.9 Fifth Fable analysis (after S1-S4) and batch T

Measured on the S2, S3, S4 checkpoints (scripts in `pose3d/scripts/diagnostics/s2s4_attention_gain/`):

* The angle-to-camera-axis code still forms even when the axis is given (S2, S3), and replacing the image content by
  its mean over images leaves the loss unchanged in every run: the code is a symptom, not the cause.
* The content gate never opened (|g| about 0.01-0.02); the encoder inflated the raw content 10-34 times instead.
* GATr's effective attention gain is below the nominal s = 120: `cosdir` normalises the vector and bivector parts of
  both channels of a head together, so the pose token's logit is s rho cos(angle) with rho < 1. The measured gain (slope of
  the pose token's logits against token directions) has median about 50 per head at init (range 24-102), against
  exactly 120 for DiT-geobias. Kernel read-outs of frozen content show that orders 11-13 need a gain of about 100 or more.
* DiT's zero-initialised blocks give its encoder no gradient at step 0; GATr's encoder is pushed through a random field
  from the first step.

Batch T (same screening protocol as 6.8, commit `d4ae340e47`, 2xT4):

| run | change | status |
|---|---|---|
| T3 | `--backbone_lr_mult 0.1`: the pretrained ResNet trains at a tenth of the learning rate | **collapsed**: 22.51 / 14.76 / 10.08 / 7.79 deg on pyr4 / 6 / 9 / 12, loss 3.32, 2.38, 2.37, 2.35, 2.35 |
| C1 | matched DiT s = 120 + `--backbone_lr_mult 0.1` (required by rule 5.1.6: the change is not GATr-specific) | stopped (deleted) after T3 collapsed: a control for a failed change carries no information |
| T1 | `--gatr_attention cosvec`: the cosine direction is the vector part of one channel, so the gain equals s exactly (ruled fair by the user) | **collapsed**: 22.54 / 15.03 / 10.12 / 7.74 deg on pyr4 / 6 / 9 / 12, A_n about 0, loss 3.14, 2.40, 2.39, 2.37, 2.36 |


T1 rules out the low effective gain of `cosdir` as the cause on its own: with the gain fixed at exactly s = 120 (the same
as the DiT control C0, which leaves the plateau in epoch 4 and reaches 0.5-0.7 deg) GATr is still at the guessing level
after 5 epochs. A3 (A1 + `cosvec`) is therefore not launched. Single seed.

### 6.10 Stage A of the universal plan: A1 and its DiT twin C2 (2xT4, commit `d4ae340e47`, seed 0)

Stage A (`universal_gatr_plan.md`): the Nov 15 GATr-cos field (the run that solved SYMSOL I), with `frame_both`, a
10-epoch step schedule (learning rate times 0.1 at epoch 8) and the dev protocol of 6.6. A1 starts the attention inverse
temperature at s = 30 (learnable, cap 100); C2 is the matched small DiT-geobias (0.097 M) at s = 30 with the same
schedule, data and seed. Rule: SOLVES = pooled dev median below 2 deg and A_n above 0.8 on pyr4, 6, 9; COLLAPSED =
medians within 10 % of 90/n.

| run | pyr4 | pyr6 | pyr9 | pyr12 | A_n (pyr4 / 6 / 9 / 12) | train loss, epochs 1 / 5 / 10 | verdict |
|---|---|---|---|---|---|---|---|
| A1 GATr, s0 = 30 | 22.52 | 14.98 | 10.10 | 7.74 | 0.00 / 0.00 / -0.01 / -0.02 | 3.14 / 2.36 / 2.33 | collapsed |
| C2 DiT, s = 30 | 21.73 | 14.92 | 10.15 | 7.76 | 0.02 / -0.01 / -0.01 / -0.03 | 2.79 / 2.35 / 2.33 | collapsed |
| A2 GATr, s0 = 120 | 22.43 | 14.95 | 10.02 | 7.68 | 0.00 / 0.00 / -0.01 / -0.02 | 3.15 / 2.36 / 2.33 | collapsed |
| C0 DiT, s = 120 (6.8, cosine) | 0.68 | 0.66 | 0.53 | 0.66 | 0.97 / 0.97 / 0.89 / 0.79 | 2.77 / 2.18 / 2.06 | solves |

Both models collapse at s = 30, so this cell is a tie and says nothing about GATr against DiT: the matched DiT also needs
the sharper s = 120 on orders up to 13 (C0). At s = 120 DiT solves and every GATr variant tried so far collapses (6.7-6.9,
cosine schedule). A2 (GATr s0 = 120, step schedule; queued about 5 h, then ran 00:06-03:20 UTC on account11) also collapses: its
validation median never leaves 13.5-15.4 deg over the 10 epochs.

Stage A verdict, by the rule declared in `universal_gatr_plan.md` before launch: A1 and A2 both collapse and T1
collapsed, so no fair GATr configuration is known that solves this cell within the 10-epoch protocol. The plan stops
spending on single changes here. Its declared next step is one protocol change applied to both models alike (a longer
schedule for the GATr and DiT pair), run as a separate, declared experiment. The SYMSOL I B1 pair supports trying it:
there GATr leaves the plateau about 5 epochs later than DiT and its icosahedron error is still falling at the end. On SYMSOL I the
sibling session's B1 pair at s = 30 (`pose3d/reports/universal_matrix_3d.md` 4.3 on branch `gatr-universal-matrix`) gives GATr 1.43 deg overall against DiT 1.35,
with GATr ahead on tet and cube and behind on icosa (11.62 against 4.44). Single seed for every run here.

## 7. Independent fairness audit

(not started)
