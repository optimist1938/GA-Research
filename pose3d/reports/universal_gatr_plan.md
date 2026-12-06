# Universal GATr: one configuration for every benchmark (plan)

Status: **plan only, nothing launched** (written 2026-12-06, 19:45 UTC, branch `gatr-ood-fix`, uncommitted).
Goal (user): start from the 2026-11-15 GATr-cos SYMSOL I run and reach one GATr configuration (same parameter count and
settings) that is at least as good as the best DiT (DiT-geobias) on every benchmark we have, fairly (`CLAUDE.md`
section 5).

Terms used below:

* **GATr-cos**: the flow-matching pose model whose vector field is a Geometric Algebra Transformer with cosine
  attention (`--vector_field gatr`); 8 multivector + 32 scalar channels, 8 heads, 0.096 M field parameters.
* **`cosdir` / `cosvec`**: two forms of that attention (`--gatr_attention`). The attention logit is s cos(angle), with
  s a learnable inverse temperature per head and block ("s0" = its start value, "cap" = its upper bound). `cosdir`
  takes the cosine over the vector and bivector parts of all channels of a head under one norm, so the pose token's
  real angular gain is s rho with rho < 1 (measured median about 0.4). `cosvec` takes the cosine of one true angle
  (vector part of the head's first channel), so the gain is exactly s, as in DiT-geobias.
* **DiT-geobias**: the same flow model with a plain transformer field whose attention logits get a fixed bias
  s cos(angle(R d_h, x_j)) (R: current rotation, d_h: learned direction per head, x_j: direction of image token j).
  "small" = `--dit_dim 21 --dit_heads 8 --dit_blocks 4 --dit_mlp_ratio 4` (0.097 M, GATr's size); "large" = the
  default dim 112, 4 heads (1.16 M).
* **`frame` / `frame_both`**: pose-token encodings (`--pin_pose_encoding`). `frame_both` gives each rotated camera axis
  R e_i as a vector plus its dual bivector (fair first-order fix, `CLAUDE.md` 5.3).
* **nside / grid**: resolution of the image tokens ("sphere cloud"): HEALPix nside 4 with a 7 x 7 ResNet map (96
  tokens) or nside 8 with a 14 x 14 map (368 tokens).
* **Guess level**: 90/n degrees, the median error of a model that finds the symmetry axis of an n-gon and guesses the
  turn. A_n: phase-aligned n-fold strength of the samples (1 = correct, 0 = guessing).
* **Nov 15 architecture**: kernel `stefanychaik/symsol-gatr-spherecloud-cosdir-h8-step30`: GATr-cos, `cosdir`,
  s0 30 / cap 100, `frame`, nside 4 / grid 7, AdamW 1e-4 (sqrt scaling, global batch 64), `--lr_schedule step
  --lr_step_epochs 30`, 40 epochs.

## 0. New facts read from the pool at 19:10-19:30 UTC (not yet in the other reports)

| run | kernel | result |
|---|---|---|
| T3 (GATr-cos + `frame_both` + `--backbone_lr_mult 0.1`, high-irreps dev screen) | `pepeschneyne/gatr-hirr-t3-bblr-t4x2` | **collapsed**: dev medians 22.51 / 14.76 / 10.08 / 7.79 deg (pyr4 / 6 / 9 / 12), A_n about 0, train loss 2.347 at epoch 5, s 110-124 |
| C0 (DiT-geobias small, s = 120, same dev data, 10 epochs) | `arynabiaroza/gatr-hirr-c0-dit120-t4x2` (running, epoch 8) | pooled validation 13.0, 13.0, 13.2, **5.1**, 1.8, 1.4, 0.94, 0.98 deg at epochs 1-8; train loss 2.38, 2.36, 2.29 (epoch 4), 2.18. **DiT itself leaves the plateau only in epoch 4**, so a 5-epoch screen cannot see a GATr that is slightly slower than DiT |
| T1 (`cosvec`, s0 120) | `avgurpetrovich/gatr-hirr-t1-cosvec-t4x2` (running) | epoch 1: loss 3.14, 13.0 deg; verdict about 20:15-20:30 UTC |
| SYMSOL I 10 %, DiT-geobias small s = 120, cosine, nside 4 (sibling session) | `alexgvr1027/umx3d-symsol-dit-t4x2-f` | overall **2.11**; tet 3.35, cube 5.69, icosa 6.58, cone 0.91, cyl 1.28; class mean 3.56 |
| Nov 15 DiT kernel source | `stefanychaik/symsol-dit-spherecloud-geobias-h8-step30-l4x4` | it is the **small** DiT (dim 21, 8 heads), default s = 30, step 30: a size- and s-matched partner of the Nov 15 GATr run already exists |

Per-epoch speed on 2xT4 with 368 tokens (from these logs): GATr-cos 59 images/s (fp16 ResNet), DiT small 25 images/s
(fp32 ResNet). DiT is 2.4 times slower than GATr on T4; on the RTX card both take about 1 h per million images.

## 1. Matrix: where GATr stands today

All cells are **single seed (seed 0)** unless stated. "Fair GATr" = no banned or diagnostic option.

| benchmark | best fair GATr so far | best DiT-geobias | matched? | gap (GATr - DiT) |
|---|---|---|---|---|
| **OOD equivariance** (SYMSOL cone + cylinder, training rolls within +-30 deg, shared polar front end; median error on unseen rolls) | GATr-cos `cosdir` s0 30 / cap 100, `frame`, cosine, 40 ep: **0.58** (seed 0), 0.51 (seed 1); in-distribution 0.58. `syfry5suvzovvakmuj/eqb-pilot-gatr-cos`, `samson12345423/eqb-b-gatr-cos` | large DiT, s 30: **66.4** (seed 0), 74.9 (seed 1); in-distribution 0.51. `samson12345423/eqb-pilot-dit-geobias` | s 30 / 30, schedule, data, epochs: yes. Size: no (0.10 M vs 1.16 M). 2 seeds | **-65.8 deg: GATr wins** (DiT is not roll-equivariant). In distribution a tie (+0.07, inside seed spread). Not yet run with `frame_both` |
| **OOD-L** (bottom-view pyramids, train n = 3,4,5,6,8; unseen 9..13; mean A_9..11 and medoid error) | F1: GATr-cos `cosdir` s0 120 / cap 1000 + `frame_both`, nside 8, cosine 12 ep: mean A 0.67; medoid 0.85 / 1.98 / 2.86 / 5.78 / 4.56 (n = 9..13). `grig0ryz/gatr-ood-final-cosboth` | large DiT, **s 30**: mean A 0.60; medoid 0.57 / 2.87 / 4.53 / 7.54 / 7.59 (`arynabiaroza/ngon-ood-dit-s0`). Small DiT, s 30: mean A 0.53 | data, schedule, epochs: yes. **s: no** (GATr s0 120 nominal, effective gain about 50; DiT 30). `CLAUDE.md` 5.1.6 asks for DiT at s 120: **no such OOD-L run exists** | +0.07 mean A (inside the declared noise 0.05-0.1): "at least as good", not "better"; DiT ahead at 7 and 9 and in distribution. Claim is open until the s mismatch is repaired |
| **High-irreps, bottom view** (one model for pyr4..13, all seen; pooled median, n >= 7) | H1: GATr-cos + `frame_both`, s0 120: **9.34** = guess level on all ten orders. `avgurpetrovich/gatr-ood-hirr-cosboth`. Every variant since (G4, R1-MS, R2, S1, S2, S4, T3; diagnostic S3) also collapsed; T1 running | small DiT s 120: **0.30**; s 30: 0.34. `avgurpetrovich/hirr-p1-c` | yes (s 120 / 120, size, data, schedule, epochs) | **+9.0 deg: GATr fails** |
| **High-irreps, tilted (3D)** | tilt60, old `frame`: 9.45 (guess level). tilt30 + `frame_both`: running (`stefanychaik/umx3d-tilt30-gatr-t4x2`), **no result** | tilt60 small DiT s 120: 9.88 (guess level). tilt30: running, **no result** | yes | tilt60: no ranking (both at the guess level). tilt30: empty |
| **SYMSOL I, 10 %** (overall median; tet / cube / icosa / cone / cyl) | (a) Nov 15, `frame`, step 30, 4xL4: **1.29**; 1.54 / 2.48 / 2.23 / 0.69 / 0.92. (b) `frame_both`, cosine, 2xT4: 1.48; 1.45 / 2.63 / **18.97** / 0.72 / 1.05 (`saudic/umx3d-symsol-gatr-t4x2-b`) | (a) small DiT s 30, step 30, 4xL4: **1.33**; 3.04 / 3.37 / 4.46 / 0.74 / 0.86. (b) small DiT s 120, cosine, 2xT4: 2.11; 3.35 / 5.69 / 6.58 / 0.91 / 1.28 | (a) yes: same size, s 30 / 30, schedule, hardware, data. (b) schedule, hardware yes; s no (30 vs 120) | (a) -0.04 overall (tie), class mean 1.57 vs 2.49: GATr ahead on the three polyhedra. (b) -0.63 overall but icosahedron +12.4. `frame_both` + step: **no result** (sibling's proposed pair) |
| **Rolled Pascal** (symmetrised PASCAL3D+ 10 %, disc aperture, trained and scored with uniform roll; mean of class medians) | **wide** GATr-cos (16 + 128 channels, 0.89 M), `frame`, s0 30, nside 4, cosine 40 ep: **21.68** (plain crop 17.76). `syfry5suvzovvakmuj/psym10d-gatr-cos-roll-s0` | **no DiT-geobias run.** Plain DiT (`dit_flow`, 1.16 M): 40.53 (plain crop 34.31) | no: the baseline is not DiT-geobias, and this GATr is 9 times larger than the universal one | vs plain DiT -18.9; vs the best other model (Wigner-D) -2.6. The cell for the universal pair is **empty** |

Reading: GATr already holds SYMSOL I (matched pair a), OOD equivariance and, subject to the s repair, OOD-L. It
fails the high-irreps bottom view, has no informative 3D n-gon result, and has no DiT-geobias comparison on Pascal.
No two benchmarks used the same GATr configuration.

## 2. Configuration differences, and the proposed universal configuration

### 2.1 What the existing GATr runs used

| benchmark | attention | s0 / cap | pose encoding | tokens | channels | schedule, epochs | DiT partner |
|---|---|---|---|---|---|---|---|
| Nov 15 SYMSOL I | `cosdir` | 30 / 100 | `frame` | nside 4, grid 7 | 8 + 32 | step at 30, 40 | small, s 30 |
| SYMSOL I (sibling) | `cosdir` | 30 / 100 | `frame_both` | nside 4, grid 7 | 8 + 32 | cosine, 40 | small, s 120 |
| OOD equivariance | `cosdir` | 30 / 100 (120 / 1000 ablation: 0.12 deg worse, plateau gone) | `frame` | polar front end, 7 x 28 = 196 cells | 8 + 32 | cosine, 40 | large, s 30 |
| OOD-L (F1) | `cosdir` | 120 / 1000 | `frame_both` | nside 8, grid 14 | 8 + 32 | cosine, 12 | large and small, s 30 |
| High-irreps bottom / tilt | `cosdir` | 120 / 1000 | `frame_both` (H1, tilt30) | nside 8, grid 14 | 8 + 32 | cosine, 10 | small, s 120 and s 30 |
| Rolled Pascal | `cosdir` | 30 / 100 | `frame` | nside 4, grid 7 | **16 + 128** | cosine, 40 | plain DiT (not geobias) |

Five settings differ: s0 / cap, token resolution, pose encoding, schedule, width (plus the DiT's size and s).

### 2.2 Proposed universal pair (U)

Model settings are identical on every benchmark; data, number of epochs and evaluation stay each benchmark's protocol.

| setting | universal value | evidence | status |
|---|---|---|---|
| field | Nov 15: GATr, 8 + 32 channels, 8 heads, `--no-gatr_zero_readout` (0.096 M) | the wide model extrapolates less on OOD-L (`ood_l_benchmark.md` 4.6); Pascal's 16 + 128 is the exception to remove | fixed |
| pose encoding | `--pin_pose_encoding frame_both` | OOD-L dev D0 -> G1 (guessing -> A_7 0.91, A_8 0.82); F1; SYMSOL cosine: cube 16.5 -> 2.6, tet 3.2 -> 1.5 (hardware differs); DiT unaffected (G5) | fixed; fair (5.3) |
| schedule | `--lr_schedule step`, one drop x0.1 at 75 % of the epochs (40 -> `--lr_step_epochs 30`, 12 -> 9, 10 -> 8), **for both models** | SYMSOL icosahedron 13.79 (cosine) -> 2.23 (step), same code, hardware and encoding; the SYMSOL-Chile bottom runs left the plateau only under a constant learning rate; cosine has lost half the rate by mid-run, where DiT (C0) and GATr (E1a) were just leaving the plateau | fixed; not GATr-specific, so DiT gets it everywhere |
| s0 / cap | **30 / 100** (Nov 15), DiT at fixed **s = 30** | it is the Nov 15 value and DiT's default, so no s is raised; DiT s 30 is the DiT of every existing best result (OOD-L, equivariance, SYMSOL step, high-irreps 0.34); equivariance ablation: 30 slightly better than 120 at the end | **open (1)** |
| attention | `cosdir` (Nov 15) unless T1 solves; then `cosvec` | `cosvec` gives GATr the gain s that DiT has (accepted as fair); it has **no** GPU result yet and replaces the attention the SYMSOL result was obtained with | **open (2), decided by T1** |
| tokens | nside 8, grid 14 (368 tokens) everywhere | the n-gon benchmarks need it (a ring of nside 4 has at most 16 points: no 9..13-fold pattern); every n-gon result of both models is at this resolution | **open (3)**: untested on SYMSOL and Pascal, 4 times the cost there |
| optimiser, batch | AdamW 1e-4, sqrt scaling, global batch 64, no EMA, no warm-up (Nov 15) | shared by every benchmark already | fixed |
| matched DiT | DiT-geobias **small** (dim 21, 8 heads, 4 blocks, MLP ratio 4; 0.097 M), s 30, same tokens, schedule, data, seed; reads the default `frame` pose (G5: no effect) | size-matched; the Nov 15 DiT partner | fixed. Where the large DiT is the best existing DiT (OOD-L, equivariance) it is rerun too if GATr beats the small one |

Open choices:

1. **s.** With `cosdir` the nominal s is not the gain: s0 120 means a gain of about 50, s0 30 about 12. All GATr n-gon
   successes (F1, E1a) were at nominal 120. U keeps 30 because the user forbids raising s to win, and matches DiT at 30.
   If U at 30 fails on the n-gon gate (section 3, stage A) while the s0 120 twin passes, the evidence says the gain
   matters, and the user must rule between: (i) s0 120 / cap 1000 with DiT s 120 on **every** benchmark including SYMSOL
   (matched, costs about 0.1 deg on the equivariance benchmark), or (ii) report the n-gon failure at s 30.
   Asymmetry to state in any claim: GATr's s is learnable up to its cap, DiT's is fixed; `CLAUDE.md` 5.1.6 matches the
   start value.
2. **`cosdir` vs `cosvec`.** T1 SOLVES -> U uses `cosvec` everywhere, and `cosvec` must then pass SYMSOL I before any
   claim (it changes the Nov 15 attention). T1 COLLAPSED -> keep `cosdir`; `cosvec` is dropped (no evidence).
3. **Token resolution and the polar front end.** Strict reading of "same settings": 368 tokens everywhere. The
   equivariance benchmark defines its own shared polar front end for all models (no square-grid model is
   roll-equivariant), so there the front end is benchmark protocol, the field settings are still U. If SYMSOL at 368
   tokens regresses for both models, the alternative needs the user's ruling: resolution as a per-benchmark input
   setting (as image size is), identical for both models, field unchanged.

Fairness notes on this proposal:

* The schedule choice rests on SYMSOL I **test** numbers (there is no validation split). It is frozen here for all
  benchmarks before any U run and given to DiT too; no further choice may be made from SYMSOL or from held-out orders.
* The OOD-L claim of `gatr_ood_fix.md` 6.2 compares GATr at s0 120 with DiT at s 30; U repairs this (both at 30).
* Equivariance probe (CPU, float32, random weights, `scripts/gatr_field_probe.py`, run for this plan): U with `cosvec`,
  nside 8: field error 5.3e-5; U with `cosvec`, nside 4: 4.5e-5; U with `cosdir`: 5.8e-5; `cosvec` at s0 120: 6.1e-5.
  All pass (threshold about 1e-4).
* No banned or diagnostic flag is in U (`axis_scalars`, `pose_lmax`, `harmonic_attn_lmax`, `native_stf`,
  `label_turn`: all absent).

Flags of U (GATr): `--model clifford_flow --vector_field gatr --cond_tokens spherecloud --pose_tokens frame_pin
--condition_head none --dircloud_scalars 64 --dircloud_nside 8 --dircloud_grid 14 --gatr_mv_channels 8
--gatr_s_channels 32 --gatr_heads 8 --no-gatr_zero_readout --gatr_attention cosdir|cosvec --gatr_cos_scale 30
--gatr_cos_max 100 --pin_pose_encoding frame_both --optimizer adamw --lr 1e-4 --lr_scaling sqrt --lr_schedule step
--lr_step_epochs <0.75 x epochs> --warmup_epochs 0 --batch_size 64 --no-ema --fixed_val_noise`.
DiT: replace the GATr flags by `--vector_field dit_geobias --dit_dim 21 --dit_heads 8 --dit_blocks 4 --dit_mlp_ratio 4
--dit_geobias_scale 30`, no `--pin_pose_encoding`.

## 3. Run plan

Every run below is longer than 30 minutes: **each stage needs the user's approval**; ETAs are stated per run.
Throughput used: 2xT4 with 368 tokens: GATr 59 images/s, DiT 25 images/s, plus 15 min compilation (GATr) and the final
evaluation; RTX Pro 6000: about 1 h per million training images for either model (H1 57 min, F1 38 min per 600k).
2xT4 flags: `--ddp --sync_bn` (+ `--backbone_fp16_fallback` for GATr only). RTX accounts: 1, 2, 5, 9, 11, 14, 15
(race launch, `gpu_pool/race_launch.py`); accounts 3, 4, 12, 13 have no RTX access.

### Stage A: gate on the weakest benchmark (high-irreps bottom view, dev protocol of `gatr_ood_fix.md` 6.6)

Dev protocol: train pyr4..13, 4,000 views per shape, seed 0, evaluate only pyr4 / 6 / 9 / 12. Run the **full 10 epochs**
(C0 shows that 5 epochs are too few to judge). Generator: `scripts/make_ngon_kernel.py` (as for S1-S4, T1, T3):

```
python scripts/make_ngon_kernel.py OUT.ipynb --commit <10-char commit> --accel t4x2 \
  --train pyr4,...,pyr13 --test pyr4,pyr6,pyr9,pyr12 \
  --run 'NAME:cos:10:0:200:--symsol_train_views 4000 --pin_pose_encoding frame_both --lr_schedule step --lr_step_epochs 8 <delta>'
```

| run | delta | question | ETA 2xT4 (RTX) |
|---|---|---|---|
| A1 | `--gatr_cos_scale 30 --gatr_cos_max 100` (= U with `cosdir`) | does U leave the plateau? | 2.3 h (0.4 h) |
| A2 | none (s0 120 / cap 1000, the H1 recipe with the step schedule) | is the schedule alone enough? separates s from schedule | 2.3 h (0.4 h) |
| A3 | A1 + `--gatr_attention cosvec` | only if T1 solves or is borderline | 2.3 h (0.4 h) |
| C2 | model `dit` with `--dit_dim 21 --dit_heads 8 --dit_blocks 4 --dit_mlp_ratio 4 --dit_geobias_scale 30 --lr_schedule step --lr_step_epochs 8 --symsol_train_views 4000` | matched DiT under the new schedule (positive control) | 4.8 h (0.4 h) |

Stage A total: about 12 GPU-h on 2xT4, about 1.6 h on RTX. Already covered: T1 (`cosvec`, s0 120, cosine), C0 (DiT
s 120, cosine), C1 (DiT + backbone lr x0.1; its GATr twin T3 collapsed, so C1 is now moot).

### Stage B: the matrix with the frozen pair (one GATr run + one DiT run per row, seed 0)

| # | benchmark | generator and job | ETA GATr / DiT on 2xT4 | ETA each on RTX | covered elsewhere |
|---|---|---|---|---|---|
| B1 | SYMSOL I 10 %, 40 ep | `scripts/make_matrix_kernel.py` (branch `gatr-universal-matrix`) `--job NAME=gatr_both:symsol1:0:"--lr_schedule step --lr_step_epochs 30"` and `dit_s120:symsol1:0:"--dit_geobias_scale 30 --lr_schedule step --lr_step_epochs 30"`; for strict U add `--dircloud_nside 8 --dircloud_grid 14` (and `--gatr_cos_scale 30 --gatr_cos_max 100` is already the default there) | nside 4: 2.4 h / 2.6 h; nside 8: about 6 h / 11.5 h (two sessions) | nside 8: about 1.3 h | **sibling session**: its proposed step-30 pair is U at nside 4 if its DiT runs at s 30 instead of 120 (ask it to switch or add). Only the nside 8 pair is new here |
| B2 | OOD-L, 12 ep | `make_ngon_kernel.py` default split, `--run 'u_oodl_gatr:cos:12:0:150:--pin_pose_encoding frame_both --gatr_cos_scale 30 --gatr_cos_max 100 --lr_schedule step --lr_step_epochs 9'`, `--run 'u_oodl_dit:dit:12:0:150:--dit_dim 21 --dit_heads 8 --dit_blocks 4 --dit_mlp_ratio 4 --dit_geobias_scale 30 --lr_schedule step --lr_step_epochs 9'`; large DiT: the same without the four size flags | 3.4 h / 7.3 h (large DiT about 7.5 h) | 0.65 h | none |
| B3 | High-irreps bottom, 10 ep, full | `scripts/make_hirr_kernel.py --job u_hirrb_gatr=gatr_cos:bottom:0:"--pin_pose_encoding frame_both --gatr_cos_scale 30 --gatr_cos_max 100 --lr_schedule step --lr_step_epochs 8"` and `u_hirrb_dit=dit_s30:bottom:0:"--lr_schedule step --lr_step_epochs 8"` (RTX only; includes `scripts/hirr_eval.py`) | 5.3 h / 12 h (two sessions, via `make_matrix_kernel.py`-style segments) | 1.0 h | none. **Run only if stage A passes** |
| B4 | High-irreps tilt30, 10 ep | `make_matrix_kernel.py --job NAME=gatr_both:tilt30:0:"--gatr_cos_scale 30 --gatr_cos_max 100 --lr_schedule step --lr_step_epochs 8"`, `dit_s120:tilt30:0:"--dit_geobias_scale 30 --lr_schedule step --lr_step_epochs 8"` | 6.5 h / 14.5 h (two sessions) | 1.2 h | **sibling session** runs the cosine, s 120 pair now (about 32 GPU-h). Wait for it: if both are at the guess level (as on tilt60), tilt30 cannot rank models and B4 is not run as is |
| B5 | OOD equivariance, 40 ep | first merge `origin/equivariance-benchmark` (13 files: `symsol_roll.py`, `polar_front.py`, trainer hooks) and rerun the tests and the probe; `scripts/make_eqb_kernel.py --arms gatr_cos@0,dit_geobias@0 --theta 30 --epochs 40 --extra "--lr_schedule step --lr_step_epochs 30"` with per-arm additions (`--pin_pose_encoding frame_both` for GATr; the four size flags for DiT: the generator's `--extra` applies to every arm, so two kernels) | about 2.5 h / 5 h (no T4 measurement; estimate) | 0.7 h / 0.45 h (measured) | none |
| B6 | Rolled Pascal 10 %, disc aperture, roll arm, 40 ep | `scripts/make_sym_kernel.py --kind train --arm roll --aperture disc --accel t4x2`; add two recipes to `scripts/sym_recipes.py` first (`gatr_u`: the `gatr_cos` recipe with 8 + 32 channels and the U flags; `dit_geobias_u`: `--model clifford_flow --vector_field dit_geobias` + size flags + spherecloud tokens), since the existing `dit` recipe is the plain `dit_flow` | about 6.5 h / 12 h (two sessions) at nside 8; about 2.5 h / 3.5 h at nside 4 | not offered by the generator (T4x2 or 4xL4 at twice the quota rate) | none |

GPU-hours (quota-hours; 2xT4 and RTX both count 1 per wall-clock hour):

| | RTX where possible | 2xT4 only |
|---|---|---|
| stage A (3-4 runs) | 1.6 | 12 |
| B1 nside 8 pair | 2.6 | 17.5 |
| B2 (+ large DiT) | 1.3 (+0.65) | 10.7 (+7.5) |
| B3 | 2.0 | 17.3 |
| B4 | 2.4 | 21 |
| B5 | 1.2 | 7.5 |
| B6 (T4 in both columns) | 18.5 | 18.5 |
| **total, seed 0** | **about 30** | **about 112** |
| second seed for every cell whose gap is inside noise (estimate: half the cells) | +15 | +55 |

Pool: 345 GPU-h spare until 2026-12-12 (14 of 15 accounts reachable); five kernels running now (T1, C0, C1 and the
sibling's two tilt30 runs, which will use about 32 h). The plan fits with a wide margin; prefer RTX for every DiT run
(DiT is 2.4 times slower than GATr on T4), with the 15-minute re-push and 40-minute downgrade rules of `CLAUDE.md`.

Priority order:

1. Read T1 (about 20:15-20:30 UTC), C0, C1. No cost.
2. Stage A (A1, A2, C2; A3 by the T1 rule). Cheapest falsifier of the whole universal claim.
3. B1: the sibling's step-30 pair at nside 4 (ask for DiT s 30), then the nside 8 pair. This is the 3D gate of
   `CLAUDE.md` 5.4 and the benchmark the architecture comes from.
4. B2 (cheap; repairs the s mismatch of the only n-gon result GATr holds).
5. B5 (cheap on RTX; needs the merge).
6. B3 (only after stage A passes), B4 (only after the sibling's tilt30 result), B6 (most expensive, lowest risk).

Monitoring per `CLAUDE.md` 3: every 15 minutes until a kernel is seen running, then hourly.

## 4. Risks and decision rules

| # | risk | why | decision rule |
|---|---|---|---|
| 1 | **High-irreps bottom view collapses again** (most likely failure) | nine GATr variants stayed at the guess level on ten orders at once; mean turn signal 0.39 vs 0.6-0.7 where GATr learns (`gatr_ood_fix.md` 6.5) | Stage A, per run after 10 epochs: SOLVES = pooled dev median < 2 deg and A_n > 0.8 on pyr4, 6, 9; COLLAPSED = medians within 10 % of 90/n. A1 solves -> freeze U (s 30). A1 collapses, A2 solves -> ruling on s needed (open choice 1). Both collapse and T1 collapsed -> no fair configuration is known; stop spending on this cell, report it as a failure of the 10-epoch protocol, and offer one protocol change applied to both models (30 epochs, 4 GPU-h on RTX for the pair) as a separate, declared experiment |
| 2 | `cosvec` unlocks n-gons but hurts SYMSOL | it replaces the Nov 15 attention; never trained on SYMSOL | B1 with `cosvec`: pass if overall <= DiT + 0.15 deg and no polyhedron above 1.5 times the Nov 15 value (tet 1.54, cube 2.48, icosa 2.23). Fail -> the universal claim cannot use `cosvec`; back to rule 1 |
| 3 | SYMSOL icosahedron plateau with `frame_both` | cosine run: 18.97; step fixed it only with `frame` (single seed) | sibling's step-30 pair: icosa <= 5 deg -> keep; else run seed 1 before blaming the encoding, since the plateau exit time is seed-sensitive |
| 4 | 368 tokens hurt or do not help SYMSOL / Pascal, at 4 times the cost | untested for either model | compare B1 nside 8 with the nside 4 pair for **both** models; if both regress, ask for the ruling of open choice 3 |
| 5 | s 30 loses GATr's OOD-L edge at n = 10..13 | F1 was at nominal 120 | B2 falsifier as declared in `gatr_ood_fix.md` 6.1: mean A_9..11 not below the best DiT by more than 0.1, medoid not worse at a majority of 9..13, in-distribution medoid <= 0.6 deg. Fail at 30 while F1 holds at 120 -> same ruling as rule 1 |
| 6 | Rolled Pascal: the small GATr is 9 times smaller than the one that won; DiT-geobias, unlike plain DiT, may learn rolls it sees (it does on SYMSOL: full-roll reference 0.56 deg) | no DiT-geobias Pascal run exists | B6: GATr mean of class medians <= DiT + 1 deg (the study's own threshold); inside +-1 deg -> seed 1 for both before any claim |
| 7 | tilt30 ranks nothing | on tilt60 every model is at the guess level after 10 epochs | wait for the sibling's result; if both are at 90/n, mark the cell "no ranking" and do not claim 3D n-gon success; the 3D gate then rests on SYMSOL I alone, which must be said |
| 8 | step schedule changes results that were obtained with cosine (F1, equivariance) | untested outside SYMSOL | B2 and B5 are the reruns; DiT gets the same schedule, so the comparison stays matched either way |
| 9 | single seeds | every cell is seed 0 | never write "better" when the margin is inside: 0.1 mean A (OOD-L), 0.1 deg (equivariance, in distribution), 0.15 deg overall (SYMSOL), 1 deg (Pascal); run seed 1 for such cells |
| 10 | RTX queue | E1a waited 70 min | race launch on accounts with RTX access; downgrade to 2xT4 after 40 min with the T4 ETA above and a new approval if it exceeds the approved time |

Checklist before each launch (`CLAUDE.md` 5.4): print the full command and `git diff pose3d/pose3d/`; rerun the probe
after the equivariance-benchmark merge and after any model edit; DiT on the same split, data, schedule, s and
hardware; no claim from the 2D bottom views without B1; state the seed count.
