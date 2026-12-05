---
benchmark: overview
status: index
updated: 2026-12-05
source: pages below
---

# Equivariant benchmarks

Home [[README]] · [[Models]] · [[Metrics]]

Benchmarks that test whether rotation-equivariant pose models (GATr-cos, Clifford-STF) gain over non-equivariant ones
(DiT, DiT + bias) and spectral SO(3) heads (Image2Sphere, Wigner-D) when the data carry a symmetry.

| page | data | what it tests | headline (lower is better) |
|---|---|---|---|
| [[psym10d disc crop]] | real photos, 10 %, roll + disc mask (exact SO(2)) | roll symmetry, primary | rolled → rolled MRE: GATr-cos 21.68, Wigner-D 24.29, DiT + bias 26.82, I2S 29.10, DiT 40.53 |
| [[psym10 plain crop]] | real photos, 10 %, roll, square crop | roll symmetry, border cue visible | rolled → rolled MRE: GATr-cos 17.76, Wigner-D 19.38, I2S 20.48, DiT 34.31 |
| [[hsym CAD renders]] | untextured CAD renders, orig + Haar-uniform | full SO(3) poses, self-symmetric objects | val-uniform 10-class MRE: GATr-cos 1.17, DiT 2.05, Wigner-D 2.64, I2S 3.44 |
| [[zero-shot roll full Pascal]] | real photos, upright training, rolled test | roll generalisation without roll data | all models ≈ 90° MRE; fail beyond 60° roll |
| [[bottle rescoring real Pascal]] | real photos, PASCAL3D+ val | symmetry-aware scoring of bottles | ranking unchanged: STF 8.59, DiT 8.80, GATr-cos 9.19, I2S 9.75 |

MRE = mean of per-class median errors in degrees; "train → test" cells; see [[Metrics]].
