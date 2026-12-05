# Why GATr-cos transfers worse than DiT-geobias to unseen n-gon orders, and a fair fix

Benchmark: OOD-L (`reports/ood_l_benchmark.md`): bottom-view regular n-gonal pyramids, train n in {3,4,5,6,8},
unseen 7 (interpolation) and 9..13 (extrapolation). Goal: find why the Scaled GATr flow (GATr-cos) transfers worse than
DiT-geobias, then change GATr-cos, keeping it exactly equivariant and the comparison fair, so that it does at least as
well as DiT-geobias, or show honestly that it cannot.

Decisions, hypotheses, interpretations and conclusions are made by independent reviewer agents (Fable); the code,
launches and log parsing are mechanical work done separately. Every GPU run is listed with its kernel ref.

## Status

* 2026-12-05 20:30 UTC: branch `gatr-ood-fix` created from `origin/ood-l-benchmark` (`origin/cloud-infra` already
  included). Pool checked (accounts 9 and 5; account 9 has one run of another session). The n-gon renders re-hosted as
  private datasets `avgurpetrovich/ngon-bottom` and `grig0ryz/ngon-bottom`. CPU equivariance probe written
  (`scripts/gatr_field_probe.py`). Hypothesis ranking and development protocol: in progress.

## 1. Fairness rules followed

* No symmetry leakage: no model receives n, the group or the set of equivalent poses; no hand-set harmonics or band
  limit; labels are one pose per image (the dataset's existing protocol, unchanged for every model).
* The GATr field stays exactly equivariant; the CPU probe is run after every change (section 3).
* No tuning on the final test orders: a development protocol with disjoint orders is fixed before experimenting
  (section 2); every configuration tried is recorded (section 5).
* Equal treatment: any change that is not GATr-specific is applied to DiT-geobias and Wigner-D, which are rerun.

## 2. Development protocol

(to be fixed before the first experiment)

## 3. Equivariance probe

`scripts/gatr_field_probe.py` (random weights, CPU, float32). `field` = relative change of the body velocity when every
condition token's vector part and the pose are turned by the same random Q in SO(3) (0 = exact; units: the change caused
by swapping the image for another one).

| field | config | field err |
|---|---|---|
| GATr-cos | runner `cos` (baseline) | 3.0e-05 |
| DiT-geobias | runner `dit` | 61 (not equivariant, by design) |

## 4. Diagnosis

(in progress)

## 5. Every configuration tried

| # | kernel | model / config delta | train / dev orders | epochs | result |
|---|---|---|---|---|---|

## 6. Final comparison

(not started)

## 7. Independent fairness audit

(not started)
