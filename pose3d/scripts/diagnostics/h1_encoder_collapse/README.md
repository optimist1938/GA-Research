# Diagnostics of the H1 stall (encoder collapse)

CPU scripts behind section 6.5 of `pose3d/reports/gatr_ood_fix.md` and the report
`pose3d/reports/explainers/gatr_high_irreps_full.pdf`. They were run from `pose3d/` with `PYTHONPATH=.` in a
session scratchpad, so absolute paths inside them (local copy of the `ngon_bottom` renders, downloaded Kaggle
checkpoints) must be edited before reuse:

* `lib.py` — shared harness: builds the high-irreps recipes on CPU, loads the H1 / F1 / DiT checkpoints
  (Kaggle kernel outputs `avgurpetrovich/gatr-ood-hirr-cosboth`, `grig0ryz/gatr-ood-final-cosboth`,
  `avgurpetrovich/hirr-p1-c`), batches of the n-gon renders.
* `tok.py` (linear decodability of the turn from tokens), `dissect.py` (loss with content averaged / zeroed /
  shuffled), `poscode.py`, `poscode2.py` (position code), `amp.py` (amplifying residual image content), `attn.py`
  (attention of the pose token), `axisonly.py` (field-only test with/without the angle to the camera axis),
  `fmgain.py` (exact flow-matching gain of learning the turn per order), `joint.py` (short joint CPU training).
* `tokviz.py` + `plot.py` — the token-content figure (`reports/figures/h1_token_content.png`);
  `results.py` — `results_by_order.png` and `hirr_training_curves.png`.
