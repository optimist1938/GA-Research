---
updated: 2026-12-05
---
****
# Metrics

Home [[README]] · [[Models]] · [[Equivariant benchmarks]]

**Rotation error** of one image: the geodesic angle, in degrees, between the predicted rotation R̂ and the labelled
rotation R, i.e. arccos((trace(R̂ᵀR) − 1)/2). All metrics below are built from it. Lower error is better; higher
accuracy is better.

| metric | definition |
|---|---|
| MRE (°) | Mean of the per-class median error: take the median error within each object class, then average over the classes (12 PASCAL3D+ classes unless stated). Also called "class-mean median". The main number of every page. |
| median (°) | Median error over all images pooled, ignoring classes ("micro median"). |
| acc@5 / acc@15 / acc@30 | Share of images (0–1) whose error is below 5° / 15° / 30°. |
| 10 classes | MRE over 10 classes: drops bottle and diningtable, whose labels are ambiguous because the objects are symmetric. |
| 12 classes | MRE over all 12 classes. |
| train → test | Cell label: training recipe → validation variant, e.g. "rolled → upright". |
| not run / not recorded | not run = no such training or evaluation exists; not recorded = it exists but the number was not extracted. |

## Symmetry-aware error (scoring only)

For CAD models that look identical under some rotations, the error is measured to the **nearest identical-looking
pose** instead of the single labelled pose:

- **Axial** (every turn about one axis leaves the model unchanged): the 5 axial bottle CAD models (bottle/01, 02, 03,
  04, 06) and diningtable/06. Error = angle between the predicted and the labelled direction of that axis.
- **Two poses** (a half turn leaves it unchanged): diningtable/01, 02, 03, 05 and tvmonitor/04. Error = the smaller of
  the two errors.
- A turn counts as a symmetry when the turned surface stays within **2 % of the model's bounding radius** of itself.
- All other models keep the plain error.

This changes **scoring only**. It is *not* relabelled training (the training labels are untouched) and *not* nearest
coupling (flow training does not pair noise with the nearest symmetric copy of the label).
