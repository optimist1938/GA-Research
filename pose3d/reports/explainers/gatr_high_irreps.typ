#set page(paper: "a4", margin: (x: 2cm, y: 1.8cm))
#set text(font: "New Computer Modern", size: 10.5pt)
#set par(justify: true)
#show heading.where(level: 1): set text(size: 12pt)
#let note(body) = block(fill: luma(240), inset: 8pt, radius: 3pt, width: 100%, body)

#align(center)[
  #text(size: 16pt, weight: "bold")[Why GATr fails on the high-irreps benchmark] \
  #text(fill: luma(100))[and what we want to try next · 6 Dec 2026]
]

= The task in one paragraph
The camera looks straight at the base of a pyramid with $n$ sides ("pyr$n$"). The model must predict the
pyramid's rotation. Turning the pyramid by $360 degree slash n$ gives the same picture, so a model that
cannot read the turn from the image can only guess, and its median error is then about $90 degree slash n$
(the *guessing level*). All numbers below are median rotation errors in degrees; lower is better.

= Same model, two training sets, opposite results
#table(
  columns: 6, align: (left, right, right, right, right, right), stroke: 0.4pt + luma(180),
  table.header([*shape*], [*guess*], [*GATr, F1*], [*GATr, H1*], [*DiT, high-irreps*], [*trained on?*]),
  [pyr3], [30.0], [0.26], [--], [--], [F1],
  [pyr4], [22.5], [0.41], [22.57], [0.33], [F1, H1],
  [pyr5], [18.0], [0.32], [18.66], [0.23], [F1, H1],
  [pyr6], [15.0], [0.39], [14.44], [0.28], [F1, H1],
  [pyr7], [12.9], [0.57], [13.42], [0.22], [H1],
  [pyr8], [11.2], [0.48], [12.61], [0.31], [F1, H1],
  [pyr9], [10.0], [0.85], [10.02], [0.23], [H1],
  [pyr10], [9.0], [1.98], [9.92], [0.31], [H1],
  [pyr11], [8.2], [2.86], [7.45], [0.29], [H1],
  [pyr12], [7.5], [5.78], [7.63], [0.44], [H1],
  [pyr13], [6.9], [4.56], [7.23], [0.47], [H1],
)
*F1* trains GATr on pyr3--6 and pyr8: it learns them *and* transfers to orders it never saw.
*H1* trains the identical GATr on pyr4--13: it stays at the guessing level everywhere, even on pyr4--6.
*DiT* learns the pyr4--13 set without trouble. Everything is the bottom view, i.e. a 2D turn, not full 3D.

= What actually happens: the encoder stops looking at the image
#figure(image("../figures/h1_token_content.png", width: 72%), placement: auto)
Each disc shows what the ResNet hands to the vector field for its 368 image tokens (centre = camera axis),
for three different pictures. *Image-dependent share* = how much of that output changes from picture to picture.

#table(
  columns: 5, align: (left, right, right, right, right), stroke: 0.4pt + luma(180),
  table.header([], [*ImageNet init*], [*GATr H1 (stalled)*], [*GATr F1 (learned)*], [*DiT*]),
  [image-dependent share], [69%], [*3%*], [18%], [57%],
  [prediction change when the picture is swapped], [--], [*0.02*], [2.40], [--],
)
In H1, replacing every token by its average over all pictures leaves the loss unchanged (2.508 → 2.508):
the model is effectively blind. It cannot see the corners of the polygon, so it can only guess the turn.
(Part of the ring pattern is simply "inside vs outside the polygon", the same in every picture; what matters is
the image-specific part, last column.)

= Why (our best explanation, not yet proven)
GATr needs to know, for each token, the angle $theta_j$ between its direction $x_j$ and the camera axis $e_3$.
It could compute it from vectors it already has, but its attention almost never looks at the camera-axis token.
So training makes the encoder carry that information instead, and image detail gets suppressed as noise.
Keeping the image only pays off if reading the turn pays off, and that payoff shrinks with $n$
(exact flow-matching gain of learning the turn: 0.96 at $n=3$, 0.49 at $n=6$, 0.22 at $n=13$).
Averaged over the training set it is 0.63 for F1 but only 0.39 for H1: in H1 suppression wins.
DiT computes $theta_j$ itself (only 13% of its encoder output is explained by $theta_j$, against 97% in GATr),
so its encoder keeps the image.

= Proposed fix
Give GATr the inner products it fails to form by itself:
$cos theta_j = chevron.l x_j, e_3 chevron.r$ for every image token, and $chevron.l R e_i, e_3 chevron.r$ ($i = 1,2,3$)
for the pose token, where $R$ is the current rotation and $R e_i$ the object's $i$-th axis in camera coordinates.
#note[
  *Fair:* no $n$, no symmetry group, no hand-picked harmonics or cut-off (a single inner product, like the
  `frame_both` encoding); GATr-only, so DiT and Wigner-D are untouched; the field stays exactly equivariant
  (probe error $1.7 times 10^(-5)$). Fable's first version with $cos k theta$, $k = 1..8$, was rejected as
  hand-set harmonics.
]

= Next steps (need approval; nothing launched yet)
#table(
  columns: 3, align: (left, left, right), stroke: 0.4pt + luma(180),
  table.header([*step*], [*what*], [*ETA*]),
  [running], [E1a: GATr trained on pyr4--6 only (does it learn without pyr3?)], [done \~14:30 MSK],
  [CPU], [quick field-only test: does $cos theta_j$ alone speed up learning?], [free],
  [R1], [pyr4--13 with the fix; select on pyr4, 6, 9, 12 only], [\~35 min],
  [R3], [if R1 escapes: the real high-irreps run, H1 recipe + fix], [\~49 min],
  [R4], [SYMSOL I check that the fix does not hurt real 3D shapes], [\~1.2 h],
)
If R1 still stalls, the explanation is wrong and we stop there. One seed throughout.
