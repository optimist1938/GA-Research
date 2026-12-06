#set page(paper: "a4", margin: (x: 2cm, y: 1.8cm), numbering: "1")
#set text(font: "New Computer Modern", size: 10.5pt)
#set par(justify: true)
#set heading(numbering: "1.")
#show heading.where(level: 1): set text(size: 12.5pt)
#let note(body) = block(fill: luma(240), inset: 8pt, radius: 3pt, width: 100%, body)
#let tbl(..args) = table(stroke: 0.4pt + luma(180), ..args)

#align(center)[
  #text(size: 17pt, weight: "bold")[GATr on high-order symmetries: full state of the investigation] \
  #v(2pt)
  #text(fill: luma(90))[6 December 2026 · branch `gatr-ood-fix` · all results one seed] \
  #text(size: 9pt)[Repository (public): #link("https://github.com/optimist1938/GA-Research/tree/gatr-ood-fix")[github.com/optimist1938/GA-Research/tree/gatr-ood-fix] · all sources in §9]
]

#note[
  *One-paragraph summary.* A geometric (equivariant) transformer, GATr, learns to read the turn of an $n$-sided
  pyramid when trained on low $n$, and then even transfers to larger $n$ better than a DiT baseline. Trained on
  $n = 4..13$ at once, the same model learns nothing, while DiT learns everything. We measured that in the failed
  model the image encoder has stopped encoding the image: its output is 97% the same for every picture. *Why* this
  happens is not settled; two candidate causes are described in §6, with tests planned in §8.
]

= The task
A camera sees a pyramid whose base is a regular $n$-gon ("pyr$n$"). The model must output the pyramid's rotation
$R in "SO"(3)$. Turning the pyramid about its axis by $360 degree slash n$ gives the same picture, so the answer is
only defined up to these $n$ turns; the error is measured against the nearest equivalent pose.

- *Bottom view* (used everywhere below): the camera looks straight at the base, so only the turn about the axis varies.
  This is effectively a *2D* problem; no 3D-tilted test has been run with the fixed model yet.
- *Guessing level*: a model that finds the axis but cannot read the turn spreads its guesses over one $360 degree slash n$
  sector; its median error is about $90 degree slash n$ (30° at $n=3$, 6.9° at $n=13$).
- *Metric*: median over test views of the rotation error (degrees) of the model's point estimate (medoid of 32 samples).
- *Why "high irreps"*: a probability density over rotations with an $n$-fold pattern needs Wigner-D (rotation
  harmonic) degree $>= n$; large $n$ means high-degree structure.

= The models
All models are *flow-matching* models on rotations: a network $v(R, t, "image")$ (the *vector field*) predicts a
velocity that transports random rotations ($t = 0$) to the target pose ($t = 1$). They share the same image front end:

- *Image encoder*: ResNet-50 (ImageNet init) → 14×14 feature map.
- *Sphere-cloud tokens*: 368 directions $x_j$ on the camera-facing hemisphere (HEALPix grid, nside 8); each token
  carries its direction $x_j$ as a 3D vector plus 64 *content* numbers read from the feature map. One extra token
  holds the camera (optical) axis $e_3$. A *pose token* carries the current rotation $R$.

#tbl(columns: (auto, 1fr), align: (left, left),
  table.header([*model*], [*what it is*]),
  [*GATr-cos*], [Geometric Algebra Transformer over $"Cl"(3,0)$ multivectors: exactly rotation-equivariant
   (rotating all inputs rotates the output). Attention logit between tokens $i, j$:
   $s_h cos angle(q_i, k_j)$, where $q_i, k_j$ are the learned query/key multivectors (vector and bivector parts) and
   $s_h$ a learnable scale per head, started at 120, capped at 1000, stored as a logarithm. 0.096 M field parameters.],
  [*DiT-geobias*], [A standard Diffusion Transformer (not equivariant). Attention logits get an added bias
   $s cos angle(R d_h, x_j)$ ($d_h$ a learned direction per head, $s$ fixed: 30 or 120). Blocks are *adaLN-Zero*:
   each block's update is multiplied by a gate that starts at exactly 0 (§6.2). 1.16 M field parameters.],
  [*Wigner-D*], [Regresses the coefficients of the pose density in Wigner-D functions up to a chosen degree $L$
   (6, 8 or 14); cannot represent an $n$-fold pattern with $n > L$.],
)

== The pose-encoding fix (done)
GATr receives the rotation $R$ through its three rotated axes $R e_1, R e_2, R e_3$ ($e_i$ = coordinate axes).

- *Old encoding* `frame`: $R e_1$ as a bivector, $R e_2, R e_3$ as vectors. Measured: this built in a false mirror
  rule and closed the "turn" output channel at initialisation (output share along the turn: $2 times 10^(-8)$).
  GATr then sat at the guessing level even on trained shapes.
- *Fixed encoding* `frame_both`: each $R e_i$ as a vector *plus* its dual bivector (the plane of the other two axes).
  First-order geometry only; no symmetry information. Field stays exactly equivariant (probe error
  $6.4 times 10^(-5)$; DiT, not equivariant: 61).

= Results
#figure(image("../figures/results_by_order.png", width: 100%),
  caption: [Median error per shape (log scale). Dashed: guessing level. Shaded columns: shapes in the training set.])

#tbl(columns: 6, align: (left, right, right, right, right, right),
  table.header([*shape*], [*guess*], [*GATr fixed, OOD-L (F1)*], [*GATr fixed, high-irreps (H1)*], [*DiT, OOD-L*], [*DiT, high-irreps*]),
  [pyr3], [30.0], [0.26 (seen)], [--], [0.21 (seen)], [--],
  [pyr4], [22.5], [0.41 (seen)], [22.57], [0.21 (seen)], [0.33],
  [pyr5], [18.0], [0.32 (seen)], [18.66], [0.22 (seen)], [0.23],
  [pyr6], [15.0], [0.39 (seen)], [14.44], [0.20 (seen)], [0.28],
  [pyr7], [12.9], [0.57], [13.42], [0.28], [0.22],
  [pyr8], [11.2], [0.48 (seen)], [12.61], [0.27 (seen)], [0.31],
  [pyr9], [10.0], [0.85], [10.02], [0.57], [0.23],
  [pyr10], [9.0], [*1.98*], [9.92], [2.87], [0.31],
  [pyr11], [8.2], [*2.86*], [7.45], [4.53], [0.29],
  [pyr12], [7.5], [*5.78*], [7.63], [7.54], [0.44],
  [pyr13], [6.9], [*4.56*], [7.23], [7.59], [0.47],
)
In H1 every shape is in the training set. OOD-L: 12 epochs, 10k views per shape; high-irreps: 10 epochs, 10k views per
shape; same optimiser (AdamW, lr $1.41 times 10^(-4)$ cosine, batch 64). DiT uses $s = 30$ on OOD-L and $s = 120$ on high-irreps.

- *OOD-L*: below 1° both models have solved the shape (the guessing level is 7--30°). Where it gets hard (pyr10--13),
  the fixed GATr is better than DiT; at pyr12--13 DiT is back at the guessing level. A test declared before the run
  (mean phase-aligned $n$-fold strength over pyr9--11: GATr 0.67 vs DiT 0.60) passed.
- *High-irreps*: the fixed GATr stays at the guessing level on *every* shape, even pyr4--6 which it learns easily in
  OOD-L. An earlier GATr run with a different encoding on pyr4--13 (G4) stalled the same way. DiT solves all ten.

#figure(image("../figures/hirr_training_curves.png", width: 68%),
  caption: [Validation error during high-irreps training (all shapes pooled; guessing ≈ 11°).])

= The paradox
Same model, same optimiser, same renders. F1 never saw pyr10--13 and reaches 2--6° on them; H1 trained on them and
cannot even read pyr4. The only difference between the runs is the set of training shapes (checked from both config
dumps; a code or data difference is ruled out by G4, which used F1's own runner and data).

= What we measured: the encoder stops encoding the image
#figure(image("../figures/h1_token_content.png", width: 88%),
  caption: [Token content handed to the vector field for three pictures, per model. Centre of each disc = camera axis.
  Colour = the main direction (PC1) of the 64 content numbers. Last column = what is left after subtracting the
  average over 80 pictures.])

#tbl(columns: 5, align: (left, right, right, right, right),
  table.header([*measurement (CPU, real checkpoints, real test images)*], [*ImageNet init*], [*GATr H1*], [*GATr F1*], [*DiT*]),
  [share of token variation that depends on the image], [69%], [*3%*], [18%], [57%],
  [ResNet feature map, picture-to-picture std / mean], [1.21], [*0.064*], [0.53], [1.06],
  [content explained by the angle to the camera axis alone ($R^2$)], [0.78], [*0.97*], [0.97], [0.13],
  [prediction change when the picture is swapped ($t = 0.9$)], [--], [*0.02*], [2.40], [--],
  [flow loss with real content / content averaged over pictures], [--], [*2.508 / 2.508*], [2.15 / 2.78], [--],
)
In H1 replacing the image content by its average over all pictures does not change the loss at all: the model is
effectively blind and can only guess the turn. Caveat: part of the ring pattern is simply "inside vs outside the
polygon", which is the same in every picture; the decisive part is the image-specific detail (the corners).

= Why? Two candidate causes (not settled)
== Candidate 1: GATr cannot fetch the angle to the camera axis
Let $theta_j$ be the angle between token direction $x_j$ and the camera axis $e_3$. GATr's attention is sharply local:
with $s approx 120$ a token $30 degree$ away gets weight $e^(-16)$ relative to one in the query direction, so each
head sees only a ≈10° cone. An image token cannot bring $e_3$ (up to 90° away) into itself, and the scale cannot be
learned down far enough (log-parameterised, Adam: reachable range ≈62--233). The encoder is then pushed to write
$theta_j$ into the content (the 97% $R^2$ above), and image detail is suppressed as noise.

*Why the order set would matter*: keeping the image pays off only if reading the turn pays off. Exact flow-matching
loss gain from learning the turn: 0.96 ($n = 3$), 0.73 (4), 0.49 (6), 0.28 (10), 0.22 (13). Training-set average:
F1 0.63, H1 0.39. Hypothesis: at ≈0.6 the image survives, at 0.39 it is suppressed.

*Objection (from the PI)*: in the bottom view the object axis $R e_3$ is aligned with $e_3$, so the pose token's
attention, which compares $R e_i$ with $x_j$, already gives $cos angle(R e_3, x_j) approx cos theta_j$. So for the pose
token the angle is reachable; the argument only holds for the image tokens themselves, and whether the model needs
per-token $theta_j$ is not established. Supporting evidence is weak: a field-only CPU test (no image) learned faster
with $theta_j$ supplied (loss 2.50 vs 3.44 after 400 steps, one seed).

== Candidate 2: DiT protects its encoder at the start, GATr does not
In DiT every block computes $x <- x + g dot "Block"(x)$, where the gate $g$ is produced by a layer initialised to zero,
and the output layer is zero-initialised too. At step 0 the image has *exactly* no effect on the output (measured:
change on picture swap $< 5 times 10^(-5)$), so no gradient reaches the ResNet; it is only reshaped once the gates open,
i.e. once the image helps. GATr's recipe uses a non-zero read-out (swap effect 0.002 at step 0): the encoder gets
gradient immediately, while the turn is still unreadable, and is reshaped into whatever lowers the loss now
(the fixed pattern). This fits DiT's encoder staying close to ImageNet (57% vs 69%) and H1's collapsing (3%).

= Fixes under consideration
#tbl(columns: (auto, 1fr, auto), align: (left, left, left),
  table.header([*fix*], [*what it does*], [*status*]),
  [cos θ scalar], [each image token gets $cos theta_j = chevron.l x_j, e_3 chevron.r$, the pose token
   $chevron.l R e_i, e_3 chevron.r$; inner products of vectors GATr already has (`--gatr_axis_scalars 1`)],
   [implemented, probe $1.7 times 10^(-5)$],
  [content gate], [image content multiplied by a zero-initialised gate per channel and flow time, as in DiT (`--gatr_content_gate`)],
   [implemented, probe $2.3 times 10^(-5)$],
  [multi-scale heads], [heads start at different scales $s$ (some near-global), all learnable; the attention code
   already supports log-spaced initial scales], [option, not tested],
  [movable scale], [re-parameterise $s$ so training can reach low values], [option],
  [axis channel], [give every token the vector $e_3$ as an extra multivector channel; GATr computes the angle itself], [option],
  [~~cos $k theta$, $k = 1..8$~~], [hand-picked harmonics with a cut-off], [*rejected* as unfair],
)

= Status and plan
- *Running*: E1a, the fixed GATr trained on pyr4--6 only (no pyr3), on 2×T4 (RTX queue was full). Tests whether
  pyr3 is needed (candidate 1 predicts it learns: gain 0.60). After epoch 1 (352 steps) it is at the guessing level,
  as expected that early; T4 is ≈14× slower than RTX, so it ends ≈18:20 Moscow time.
- *Proposed (awaiting approval)*: R1 = pyr4--13 with the cos θ scalar, R1' = with the content gate (≈35 min each on
  RTX). Whichever escapes the plateau identifies the cause. Then R3 = the real high-irreps run with the winning fix
  (≈49 min), R4 = SYMSOL I regression check on real 3D shapes (≈1.2 h), then a 3D tilted test (tilt30) for GATr and DiT.
- *Selection protocol (fixed in advance)*: dev runs train on pyr4--13 and select only on pyr4, 6, 9, 12; the
  headline is the untouched pyr5, 7, 8, 10, 11, 13.

#note[
  *Fairness rules followed throughout.* The model never receives $n$, the symmetry group or the set of equivalent
  poses; no hand-set harmonics or band limit; one label per image; the GATr field stays exactly equivariant (checked
  numerically after every change); no tuning on test shapes; any change that is not GATr-specific goes to DiT and
  Wigner-D as well; baselines are never weakened.
]

= Sources (GitHub, branch `gatr-ood-fix`)
#let B = "https://github.com/optimist1938/GA-Research/blob/gatr-ood-fix/"
#let T = "https://github.com/optimist1938/GA-Research/tree/gatr-ood-fix/"
#let L(path) = link(B + path)[#raw(path)]
#let D(path) = link(T + path)[#raw(path + "/")]
Raw files for programmatic fetching: `https://raw.githubusercontent.com/optimist1938/GA-Research/gatr-ood-fix/<path>`.
The branch moves as work continues; this report was written at commit `c8542a2` or later.

#tbl(columns: (0.9fr, 1.3fr), align: (left, left),
  table.header([*what*], [*path*]),
  [Project rules for agents], L("CLAUDE.md"),
  [Full investigation log: every run, config, kernel, metric], L("pose3d/reports/gatr_ood_fix.md"),
  [High-irreps benchmark (design, DiT / Wigner-D / old GATr results)], L("pose3d/reports/high_irreps_benchmark.md"),
  [OOD-L benchmark (baselines for F1)], L("pose3d/reports/ood_l_benchmark.md"),
  [Per-shape evaluation files (H1, DiT, Wigner-D, old GATr)], D("pose3d/reports/high_irreps"),
  [This report (source, PDF) and the short explainer], D("pose3d/reports/explainers"),
  [Figures], D("pose3d/reports/figures"),
  [GATr vector field (`GATrCloudField`, new flags)], L("pose3d/pose3d/models/gatr_denoiser.py"),
  [Cosine-directed attention (`ScaledAttention`, scale $s$)], L("pose3d/pose3d/models/cos_attention.py"),
  [Flow model, pose encodings (`frame`, `frame_both`)], L("pose3d/pose3d/models/clifford_flow.py"),
  [DiT (adaLN-Zero blocks) and DiT-geobias], [#L("pose3d/pose3d/models/dit_flow.py"), #L("pose3d/pose3d/models/dit_geobias.py")],
  [All config flags with explanations], L("pose3d/pose3d/config.py"),
  [n-gon renderer / dataset], L("pose3d/pose3d/datasets/ngon.py"),
  [Equivariance probe], L("pose3d/scripts/gatr_field_probe.py"),
  [High-irreps recipes and kernel generator], [#L("pose3d/scripts/hirr_recipes.py"), #L("pose3d/scripts/make_hirr_kernel.py")],
  [OOD-L / E1a kernel generator], L("pose3d/scripts/make_ngon_kernel.py"),
  [Diagnostic scripts behind §5--6 (CPU)], D("pose3d/scripts/diagnostics/h1_encoder_collapse"),
  [SYMSOL champion recipe (for the regression check)], L("pose3d/USAGE.md"),
)
