---
updated: 2026-12-05
---

# Models

Home [[README]] · [[Metrics]] · [[Equivariant benchmarks]]

All models predict the 3D rotation (pose) of an object from one image. "Flow" models generate rotation samples by
flow matching (a learned vector field moved from noise to the pose); "grid" models score a fixed grid of rotations and
take the highest (argmax).

| name | short | one-line definition |
|---|---|---|
| GATr-cos | GATr-cos | Geometric Algebra Transformer with learnable-temperature cosine attention; flow matching on Spin(3) (unit quaternions / rotors, the double cover of SO(3)). The equivariant model under test. |
| DiT | DiT | Plain non-equivariant transformer (Diffusion Transformer style) used as the flow's vector field. |
| DiT + bias | DiT + bias | DiT with a fixed attention bias of 30·cos(angle between the pose token's direction and the image token's direction): the non-equivariant control with sharp, geometry-aware attention. |
| Image2Sphere | I2S | Image features projected onto the sphere S², then a spectral S²→SO(3) convolution head with harmonics up to degree ℓ ≤ 6; prediction = argmax over an SO(3) grid. |
| Wigner-D | Wigner-D | Spectral head that outputs Wigner-D coefficients (the SO(3) analogue of Fourier coefficients) of the pose distribution; prediction = argmax over an SO(3) grid. |
| Clifford-STF | STF | Two-tower Clifford flow: the GATr flow plus a second feature track of symmetric traceless Cartesian tensors (STF, ranks 2..L, carrying the degree-ℓ ≥ 2 spherical-harmonic components (irreducible representations of SO(3)) that multivectors cannot hold; after CliffordSTF, arXiv 2606.29584), injected into the GATr vector field as invariants of the current rotor. Appears only on [[zero-shot roll full Pascal]] and [[bottle rescoring real Pascal]]. |

"not run" in any table means that model was never trained or evaluated on that benchmark cell.
