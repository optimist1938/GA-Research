# Speed of the four models on high-symmetry-PASCAL3D+

Sections 1 - 6 are stage 1, the diagnosis (2026-11-25). Section 7 is stage 2 on 2 x T4 (2026-11-26); the 4 x L4 part of
stage 2 follows when the quota of its accounts returns (2026-11-28).

Spec: `docs/superpowers/specs/2026-11-25-highsym-speed-design.md`; brief:
`docs/tasks/2026-11-25-speed-optimization-tz.md`. Journal of the runs, the accounts and the quota:
[highsym_speed_journal.md](highsym_speed_journal.md).

Everything below is measured through the real trainer (`python -m pose3d --dataset pascal_highsym`) under DDP on the
real dataset, by `scripts/highsym_bench.py` (kernels from `scripts/make_speed_kernel.py`), code at e0c85ea / 39c674c.
A configuration is two epochs cut after N steps (`--bench_steps`), the monitor evaluation after each and the final
evaluation with 32 samples, on the first 128 images of each validation variant. The recipe is stage 1's
(`scripts/sym_recipes.py`: model, optimiser and speed flags) with the data replaced; loader workers per rank follow
stage 1's kernels, `max(2, min(6, (CPUs − 2) // GPUs))`.

How to read the numbers:

* **step** is the mean of the unsynchronised steps of the second epoch after its first five (`plain_ms`): what an
  epoch really costs. The parts are medians over the steps measured with CUDA synchronised at each part's edges
  (every 10th step); they add up to the measured step within 0.2 %, and the measured steps cost the epoch less than
  0.1 %.
* **backbone** is the ResNet-50's forward only. **backward** is the whole backward pass, the ResNet's and the head's.
* Evaluation is in ms per image with all ranks working together. With 256 images there are 4 batches per rank, fewer
  than the loader's prefetch, so the evaluation's data wait is 0 by construction: these runs cannot show a data-bound
  evaluation.
* The same configuration repeated in one kernel differs by 0.2 - 1.5 %; in another kernel (another machine) by up to
  10 %. Differences are read inside one kernel.

## 1. 2 x T4, the recipe as it is ("before")

2 x Tesla T4, 4 CPUs, 31 GB, per-GPU batch 32, 2 loader workers per rank. T4 has no native bf16 and the fp16 fallback
is off in the recipe, so the ResNet runs in fp32; `compile` is on (GATr-cos: dense EquiLinear + compiled field; the
others: `--torch_compile`).

Training step, ms (D1 kernel; in brackets the same configuration in the D2 kernels, other machines):

| model | step | data wait | to GPU | backbone | head | backward | optimiser | images / s | epoch of 1,435 steps |
|---|---|---|---|---|---|---|---|---|---|
| GATr-cos | 941 (844) | 0.4 | 2.0 | 134 | 178 | 585 | 18 | 68 (76) | 22.5 min (20.2) |
| DiT | 466 (424) | 0.4 | 3.1 | 136 | 31 | 280 | 14 | 137 (151) | 11.1 min (10.1) |
| Image2Sphere | 520 (470) | 0.4 | 3.4 | 137 | 51 | 313 | 13 | 123 (136) | 12.4 min (11.2) |
| Wigner-D | 508 (499) | 0.4 | 3.4 | 136 | 62 | 293 | 12 | 126 (128) | 12.1 min (11.9) |

Evaluation, ms per image, and start-up, seconds (D1; the page cache was cold for GATr-cos, which ran first):

| model | 1 sample | 32 samples | first training step done | first monitor batch | first val-loss pass | first 32-sample batch |
|---|---|---|---|---|---|---|
| GATr-cos | 10.2 | 221.8 | 358 (327 warm) | 149 | 153 | 162 |
| DiT | 3.0 | 25.6 | 120 | 41 | 20 | 1.8 |
| Image2Sphere | 2.4 | (argmax) 2.4 | 76 | 13 | 15 | |
| Wigner-D | 2.3 | (argmax) 2.3 | 64 | 13 | 4 | |

What the table says:

* **On a T4 the step is the ResNet-50 in fp32.** Its forward is 26 - 29 % of the step of DiT, Image2Sphere and
  Wigner-D and the backward pass another 56 - 62 %; the heads are 7 - 12 %. For GATr-cos the field is the larger half
  (head 178 ms, and about 300 of the 585 ms of backward).
* **The data path is 0.1 % of the step.** The wait for a batch is 0.4 ms with two workers per rank, the copy to the
  GPU 2 - 3 ms.
* **The 32 samples of a flow cost 22 times one sample for GATr-cos and 8.5 times for DiT.** GATr-cos's field takes
  13.7 s for one batch of 32 images (1,024 poses, 20 Euler steps). The final evaluation of 6,545 images is about
  24 minutes for GATr-cos on 2 x T4 and under 3 minutes for DiT.
* **Start-up is compilation.** GATr-cos compiles for about 5.5 minutes before its first step and again for 2.5
  minutes at each new shape of the evaluation: the monitor, the validation loss, the 32-sample evaluation; some
  13 minutes per session. The reasons dynamo gives are the change of grad mode (training to evaluation) and the
  number of poses (256 in training, 32 with one sample, 1,024 with 32). The recompile limit is never reached and the
  compiled calls stay in place.

## 2. 2 x T4, one change at a time

Step, ms; each column is one kernel, each row one change against `base` of the same kernel. `repeat` is `base` run
again (the noise).

| change | DiT | Image2Sphere | Wigner-D | GATr-cos |
|---|---|---|---|---|
| base | 424 | 470 | 499 | 844 |
| repeat | 423 | 463 | 496 | |
| dataset on the GPU (`--highsym_preload gpu`) | 417 | | | |
| `find_unused_parameters` off (`--i2s_freeze_unused`) | | 467 | 495 | |
| no compile | 437 | 414 | 435 | 1,229 |
| DDP without SyncBN | 383 | 375 | 379 | 861 (b) |
| one GPU, the same per-GPU batch | 371 | 335 | 339 | 851 (b) |

(b): GATr-cos's last two ran in a second kernel, so they compare with each other, not with 844.

* **`find_unused_parameters` costs nothing measurable** (- 0.6 %, - 0.8 %, inside the noise). The suspicion of the
  brief is rejected on this hardware.
* **SyncBN costs 10 % for DiT, 20 % for Image2Sphere, 24 % for Wigner-D.** It is part of the protocol (global batch
  64), so it stays; the number says where the time is.
* **With SyncBN, `--torch_compile` makes Image2Sphere and Wigner-D 12 - 13 % slower** than no compilation at all (470
  against 414, 499 against 435). Their compiled part is the ResNet encoder, and under SyncBN dynamo cuts it into 25
  graphs with 44 recompilations (2 graphs and 2 recompilations without SyncBN, and then the backbone's forward falls
  from 131 to 86 ms). The recipe's compile flag for these two models was chosen on synthetic single-GPU timings,
  where there is no SyncBN. For DiT only the two small transformers are compiled: - 3 %, below the 5 % rule.
* **For GATr-cos compilation is worth 31 %** of the step (1,229 to 844 ms) and 31 % of the 32-sample evaluation (285
  to 196 ms per image), for about 290 s more start-up: it pays for itself within the first epoch.
* **DDP itself** (DDP without SyncBN against one GPU): 12 ms for DiT, 10 ms for GATr-cos, 40 ms for Image2Sphere
  and Wigner-D. For those two the head doubles under DDP (24 to 52 ms, 29 to 59 ms), and not because of
  `find_unused_parameters`. Not measured: why. The suspect is the head's CPU-side work competing with the loader
  workers for the 4 CPUs.
* **The dataset on the GPU changes the step by - 1.7 %**, inside the noise, as the 0.1 % share predicted. It works
  under DDP on CUDA (the copy to the GPU reads 0.0 ms), its batches equal the loader's bit for bit on a T4
  (`PRELOAD_EQUAL ... max_abs_diff=0` in the canaries), and decoding the 98,400 images costs about 16 s of start-up.
* **Ranks do not disturb each other in evaluation**: one rank alone needs exactly twice the two-rank time per image
  (DiT 5.4 against 2.8 ms, GATr-cos 18.4 against 9.2; 413 against 196 with 32 samples).
* **Inductor's cache on disk carries over between runs on one machine**: the first DiT configuration of a kernel
  reaches its first step at 118 s, the later ones at 45 - 62 s (Image2Sphere 79 to 58 s). Not seen for GATr-cos
  (227, 315, 327 s).

## 3. 4 x L4, the recipe as it is ("before")

4 x NVIDIA L4, 48 CPUs, per-GPU batch 16, 6 loader workers per rank, ResNet under bf16 autocast, compile on. One
kernel on the 2.2 h that were left on account2; the rest of the L4 tables waits for the quota of 2026-11-28.

| model | step, ms | data wait | to GPU | backbone | head | backward | optimiser | images / s | epoch of 1,435 steps | stage 1: real / forecast step |
|---|---|---|---|---|---|---|---|---|---|---|
| GATr-cos | 231 | 0.3 | 1.7 | 51 | 46 | 120 | 17 | 277 | 5.5 min | 235 / 148 |
| DiT | 142 | 0.2 | 1.7 | 48 | 14 | 64 | 14 | 451 | 3.4 min | 150 / 51 |
| Image2Sphere | 191 | 0.2 | 1.7 | 64 | 44 | 67 | 13 | 335 | 4.6 min | 203 / 45 |
| Wigner-D | 227 | 0.3 | 1.7 | 64 | 79 | 68 | 11 | 282 | 5.4 min | 242 / 55 |

| model | 1 sample, ms / image | 32 samples | first training step done, s | first monitor batch | first val-loss pass | first 32-sample batch |
|---|---|---|---|---|---|---|
| GATr-cos | 4.4 | 52.2 | 294 | 115 | 120 | 117 |
| DiT | 1.1 | 5.6 | 107 | 25 | 12 | 0.4 |
| Image2Sphere | 0.5 | (argmax) 0.5 | 96 | 7 | 15 | |
| Wigner-D | 0.5 | (argmax) 0.5 | 75 | 7 | 3 | |

DiT, one change at a time (a second kernel, the same hardware):

| | step, ms | backbone | head | backward | optimiser |
|---|---|---|---|---|---|
| one GPU, batch 16, no DDP | 60 | 11 | 13 | 24 | 13 |
| DDP on 4 GPUs without SyncBN | 91 | 12 | 17 | 48 | 14 |
| DDP with SyncBN (the recipe) | 141 | 49 | 14 | 64 | 14 |

* **Four L4s under DDP with SyncBN are 1.7 times one L4**, not 4 times: one GPU alone does 16 images in 60 ms
  (267 images / s), the four together 64 images in 141 ms (454 images / s).
* **DDP's gradient exchange costs 31 ms a step** (the backward pass goes from 24 to 48 ms), **SyncBN another 50 ms**
  (the ResNet's forward from 12 to 49 ms, the backward from 48 to 64 ms). Together they are 57 % of DiT's step.
  The trainer starts NCCL with peer-to-peer transfers off unless `--nccl_p2p` is given
  (`engine/distributed.py::setup`); that flag has not been timed.
* **The optimiser is 11 - 17 ms, 5 - 10 % of the step** on this hardware (3 % on a T4).
* **Burn of quota: about 3 times wall time** (1.77 h for some 31 - 34 minutes of two sessions), not the 2.0 - 2.6 the
  brief assumed.

## 4. Why stage 1's forecast was wrong

Stage 1 forecast the runs from `scripts/time_models.py` (synthetic batches, one GPU, no DDP) and the real runs on
4 x L4 were 3 to 5 times longer (`reports/pascal_sym_speed.md`). Both halves of that are now explained by
measurements.

**The evaluation of the flows.** `time_models.py::_predict` passes `n_samples` only when the name is in
`model.predict.__code__.co_varnames`. `predict` is wrapped by `@torch.no_grad()`, and the wrapper's `co_varnames` are
`('args', 'kwargs')` (checked for `CliffordFlow` and `DiTFlow`). So the script timed one sample and reported it as the
32-sample medoid. On 2 x T4 the synthetic "32 samples" of GATr-cos were 10.28 ms per image; the real evaluation with
one sample is 10.2 ms and with 32 samples 221.8 ms. On 4 x L4 the forecast was 4.2 ms: the real evaluation with one
sample is 4.4 ms, with 32 samples 52.2 ms (stage 1: 52 - 66). DiT: forecast 1.0, one sample 1.1, 32 samples 5.6
(stage 1: 5.4 - 6.0). The forecast never contained the 32 samples.

**The training step.** The synthetic step has one GPU, no DDP and no SyncBN; the runs had four ranks and SyncBN.
With CAD renders instead of stage 1's photographs (data wait 0.2 ms, copy to the GPU 1.7 ms) the step on 4 x L4 is
stage 1's real step within 2 - 6 % for all four models, so stage 1's data path (JPEG decode and warp of photographs,
24 workers) is not where the time went. For DiT the chain is measured link by link: forecast 51 ms, one GPU through
the real trainer 60 ms, DDP without SyncBN 91 ms, with SyncBN 141 ms, stage 1's run 150 ms. For Image2Sphere and
Wigner-D there is one more link, seen on 2 x T4: under SyncBN the compiled encoder is cut into 25 - 26 graphs and
runs slower than uncompiled code.

The suspicions of the brief and of the spec, each with its number:

| suspicion | verdict | number |
|---|---|---|
| the compiled field falls back to eager code under DDP or after the switch to evaluation | rejected | compiled calls in place at build, training and evaluation on both hardware types; 6 - 16 recompilations (grad mode, number of poses), limit never reached; compile is worth 31 % of GATr-cos's step under DDP on 2 x T4 |
| `find_unused_parameters` (Image2Sphere, Wigner-D) | rejected on 2 x T4 | - 0.6 %, - 0.8 %; not yet run on 4 x L4 |
| the loaders' workers competing for the CPUs | rejected | data wait 0.2 - 0.4 ms of a 142 - 941 ms step on both hardware types; and the step does not depend on which dataset is read |
| compilation in each of the DDP processes | start-up only | GATr-cos reaches its first step after 294 s (L4) / 327 s (T4) and compiles 115 - 160 s more at each new shape of the evaluation; no effect on the steady step |
| the gap is one constant per step plus `find_unused` (spec) | half right | the constant is DDP's gradient exchange and SyncBN (81 ms for DiT on 4 x L4); the extra of the Image2Sphere trunk is the fragmented compiled encoder, not `find_unused` |
| ranks disturbing each other in the evaluation (spec) | rejected | one rank alone needs 2.0 x (T4) and 4.0 x (L4) the all-rank time per image: per-rank speed is the same |
| the evaluation of the flows slower than even uncompiled synthetic code (spec) | explained | the synthetic number was one sample, not 32 |

Not measured: the same one-change table on 4 x L4 for GATr-cos, Image2Sphere and Wigner-D (quota), and stage 1's own
data path with the timers. After the result above the second is no longer needed to explain the gap.

## 5. What to speed up, in the order of the measured share

Shares of the steady step; an option whose part is below 5 % of the step cannot pass the acceptance rule and is not
measured.

| # | candidate | where | the part it attacks | share of the step |
|---|---|---|---|---|
| 1 | one training per GPU with batch 64 (no DDP, no SyncBN; BatchNorm over 64 images on one GPU is the protocol's statistics), several models sharing a session | 4 x L4 | DDP's exchange + SyncBN | 57 % for DiT; 4 GPUs give 1.7 x one today |
| 2 | fp16 for the ResNet (`--backbone_fp16_fallback`), checked by a training run | 2 x T4 | ResNet forward + backward in fp32 | 80 - 90 % for DiT, Image2Sphere, Wigner-D; about 45 % for GATr-cos |
| 3 | no compilation of the encoder under SyncBN for Image2Sphere and Wigner-D (needs the autocast decoupled from `--torch_compile`) | both | the encoder cut into 25 graphs | measured - 12 %, - 13 % on 2 x T4 by dropping compile |
| 4 | NCCL peer-to-peer (`--nccl_p2p`), if DDP stays | 4 x L4 | the same 57 % as #1 | not timed |
| 5 | fused AdamW | 4 x L4 | optimiser | 5 - 10 % on L4; 3 % on T4 (below the rule there) |
| 6 | evaluation of the flows: field calls for 32 samples (condition tokens copied 32 times), batch of the evaluation | both | 21 monitor evaluations + the final one | per run on 2 x T4, GATr-cos: about 24 min final + 23 min of monitors against 34 - 37 h of training: 2 %; below the rule unless the training gets several times faster |
| 7 | compile cache between sessions; fewer shapes of the evaluation | both | start-up | GATr-cos: 10 - 13 min per session; matters with several sessions per run |
| - | the data path (`--highsym_preload gpu`, workers) | both | data wait + copy | 0.1 - 1.3 %: not measured further at these step times; to revisit only if #1 / #2 make the step several times shorter |
| - | `--i2s_freeze_unused` | 2 x T4 | | measured: no gain |
| - | compile of DiT's transformers | 2 x T4 | | measured: - 3 %, below the rule |

Number 1 changes how the hardware is used, not the model or the protocol; its statistics equal SyncBN's at the global
batch of 64, which the equality check of stage 2 has to show on the same weights and images.

At the stage-1 recipe the two hardware types deliver the same work per quota hour: 2 x T4 does 151 images / s for DiT
at a burn of 1.0, 4 x L4 does 451 at a burn of 3.0. One hundred epochs of the four models are 90 - 97 quota hours on
2 x T4 (GATr-cos 34 - 37 h, DiT 17 - 19 h, Image2Sphere 19 - 21 h, Wigner-D 20 h of training alone) and about 95 on
4 x L4 (9.2 + 5.7 + 7.6 + 9.0 = 31.5 h of sessions at 3.0).

## 6. Quota of stage 1 and what is left

Used: 2.15 h on 2 x T4 (canaries, smoke, D1, D2) and 1.77 h on 4 x L4 (D1 and the DiT kernel), 3.9 h of the 8 h of
the stage. Left on account2 until 2026-11-28: 0.46 h.

Not done:

* The one-change tables on 4 x L4 for GATr-cos, Image2Sphere and Wigner-D (the spec's D3): about 2 h of L4 quota,
  possible from 2026-11-28.
* Stage 1's data path with the timers: dropped as unnecessary for the explanation (section 4); a ruling to confirm.
* Why the head of Image2Sphere and Wigner-D doubles under DDP on 2 x T4 (40 ms, 8 % of the step).
* The synthetic series was not re-run; the synthetic numbers quoted are those of 2026-11-23
  (`reports/pascal_sym_speed.md`), same hardware types, model code unchanged.
* RTX Pro 6000 is not granted to the accounts tried and is out of the hardware choice.

## 7. Stage 2 on 2 x T4: what is accepted

Plan: `docs/superpowers/plans/2026-11-26-highsym-speed-stage2.md`. Code at 47e1a49 (the last pack of 7.4 at 1be20e6,
which adds one log line). Series `s2-layout-<model>` and `s2-options-<model>` of `scripts/highsym_bench.py`: the real
trainer on the real dataset, two epochs of 100 steps (GATr-cos 60), the second one read. An option and its reference
run in one kernel, twice each, all first runs before all repeats.

How to read the numbers of this section:

* **images / s is the session's**: all the processes of the configuration together, first run / repeat.
* **gain** is `1 - time per image with the option / without it` on the means of the two runs; **noise** is the larger
  relative difference between the two runs of one configuration. An option is accepted on speed when the gain is at
  least 5 % and above the noise.
* A speed verdict is only half: the result must not change. 7.1 has the check of the layout, 7.4 the check of fp16.

### 7.1 Layout: one training per GPU instead of DDP

`ddp` is stage 1's layout: one training over both GPUs, 32 images per GPU, SyncBN. `solo` is two independent trainings
in one session, each on its own GPU with all 64 images of the batch, no DDP and no SyncBN (`--num_gpus 1` and
`CUDA_VISIBLE_DEVICES=k`). The trainer's code is the same in both; only the launch differs. fp32, stage 1's speed flags.

| model | ddp, images / s | solo, images / s | gain | noise | speed | step of one solo process, ms | peak memory of a GPU |
|---|---|---|---|---|---|---|---|
| GATr-cos | 77.1 / 77.0 | 83.7 / 83.7 | 7.9 % | 0.15 % | accept | 1,532 / 1,527 | 12.3 GB of 15 |
| DiT | 141.9 / 145.4 | 165.5 / 168.0 | 13.9 % | 2.4 % | accept | 815 / 735 | 10.3 GB |
| Image2Sphere | 131.4 / 134.8 | 186.4 / 188.6 | 29.0 % | 2.6 % | accept | 682 / 692 | 10.4 GB |
| Wigner-D | 131.3 / 135.8 | 186.8 / 190.8 | 29.3 % | 3.4 % | accept | 676 / 695 | 10.4 GB |

* Two processes at once are as fast as one alone on the session (`solo_alone`: 809, 683, 660 ms for DiT,
  Image2Sphere, Wigner-D): the GPUs do not get in each other's way, and 4 CPUs feed both (data wait 0.3 - 0.4 ms).
* Image2Sphere and Wigner-D gain most because under SyncBN their compiled encoder recompiles 44 times and under `solo`
  once (stage 1's finding 3 disappears with the layout).
* What `solo` means for a run: an epoch of one model takes longer on the clock (it has one GPU), and the session
  trains two models at once. The unit that matters is quota per model-epoch (7.5). It needs the trainings in pairs:
  four models are two sessions.

**Result check** (`scripts/highsym_equal.py --check solo`, kernel `hsym-equal-t4x2`): the same weights and the same 32
images through one process (BatchNorm over the 32) and through 2 DDP ranks with SyncBN (16 + 16), in float64. Relative
differences:

| model | conditioning output | gradient | BatchNorm buffers | control: the ranks without SyncBN |
|---|---|---|---|---|
| GATr-cos | 2.6e-14 | 2.9e-14 | 1.3e-15 | 0.58 |
| DiT | 3.8e-14 | 5.3e-13 | 1.3e-15 | 0.72 |
| Image2Sphere | 6.0e-15 | 4.3e-14 | 1.3e-15 | 0.11 |
| Wigner-D | 6.0e-15 | 2.8e-14 | 1.3e-15 | 0.11 |

One process with the whole batch computes what DDP + SyncBN computes; the control shows the check can fail. In float32
the same check gave 4.6e-05 for the output, 1.5e-06 for the buffers and 9.4e-03 for the gradient (DiT, 64 images):
rounding, which the backward pass amplifies (on a CPU, rounding alone moves the float32 gradient 4 - 40 times more
than the output). The check does not cover the order of the data: `solo` shuffles one stream of 64, `ddp` two of 32,
so a `solo` run is another draw of the same training, not a bit-copy of a `ddp` run.

### 7.2 Options on top of `solo`

| model | option | reference, images / s | with the option | gain | noise | speed | step of one process, ms | peak memory |
|---|---|---|---|---|---|---|---|---|
| GATr-cos | fp16 ResNet (`--backbone_fp16_fallback`) | 78.6 / 78.5 | 109.0 / 109.1 | 28.0 % | 0.1 % | accept | 1,165 - 1,181 | 9.7 GB |
| DiT | fp16 ResNet | 165.3 / 167.1 | 406.1 / 405.8 | 59.1 % | 1.1 % | accept | 306 - 326 | 5.2 GB |
| Image2Sphere | fp16 ResNet | 187.3 / 186.0 | 492.0 / 507.3 | 62.6 % | 3.1 % | accept | 242 - 277 | 7.8 GB |
| Wigner-D | fp16 ResNet | 172.0 / 171.4 | 433.0 / 436.8 | 60.5 % | 0.9 % | accept | 286 - 304 | 7.7 GB |
| Image2Sphere | no compile of the encoder (`--autocast_only`) | 187.3 / 186.0 | 176.8 / 177.5 | - 5.3 % | | reject | | |
| Wigner-D | no compile of the encoder | 172.0 / 171.4 | 163.6 / 164.0 | - 4.8 % | | reject | | |
| Image2Sphere | no compile, on top of fp16 | 492.0 / 507.3 | 490.5 / 490.1 | - 1.9 % | | reject | | |
| Wigner-D | no compile, on top of fp16 | 433.0 / 436.8 | 441.8 / 433.3 | + 0.6 % | | reject | | |

* fp16 for the ResNet is the largest single gain on a T4, as stage 1's shares said (80 - 90 % of the step was the
  ResNet in fp32). For GATr-cos the backbone goes from 220 to 68 ms and the field is now three quarters of the step.
* Not compiling the encoder helped under SyncBN (stage 1) and costs 5 % under `solo`, where the encoder compiles
  once: with the layout changed the option has nothing left to fix.

### 7.3 Not measured, with the reason

| option | why not |
|---|---|
| `--highsym_preload gpu`, more workers | data wait 0.3 - 0.4 ms in every configuration: under 0.2 % of the shortest step |
| fused AdamW, no GradScaler | the optimiser part is 12 - 17 ms: 1.4 % (GATr-cos), 4.0 % (Wigner-D), 4.5 % (DiT), 5.1 % (Image2Sphere) of the fp16 step; an option that does not remove the whole part cannot reach 5 %. GradScaler has to stay with fp16 in any case |
| `--nccl_p2p` | applies to DDP only; no model stays on `ddp` |
| the layout series under fp16 | `solo` won in fp32 for every model; under fp16 the step is shorter and the memory lower, which only raises the share of what DDP and SyncBN cost |
| autocast of the whole GATr-cos network | not measured by a ruling: the authors of L-GATr advise against half precision in the geometric layers; a proposal for the user (stage 2's closing list) |

### 7.4 Does fp16 change the result: the short training

The spec's check for an option that changes the arithmetic: two epochs of the real training in the layout `solo`, the
recipe on seeds 0 and 1 and the recipe with fp16 on seed 0; fp16 passes when on each of six numbers (training loss,
validation loss and the monitor evaluation's error `mre`, after epochs 1 and 2) it is no further from the recipe's
seed 0 than the recipe's seed 1 is (`scripts/highsym_trial.py`). Kernels `hsym-pack-t4x2-*`; every run ended with exit
code 0. Each cell is epoch 1 / epoch 2; `n of 6` is how many of the six comparisons pass.

| model | run | training loss | validation loss | `mre`, degrees | rule |
|---|---|---|---|---|---|
| Wigner-D | recipe, seed 0 | 4.488 / 2.222 | 3.246 / 1.984 | 14.71 / 7.56 | |
| | recipe, seed 1 | 4.343 / 2.026 | 3.036 / 1.830 | 13.20 / 7.12 | |
| | fp16, seed 0 | 4.359 / 2.139 | 3.184 / 1.935 | 14.57 / 7.37 | **pass**, 6 of 6: between the two seeds everywhere |
| GATr-cos | recipe, seed 0 | 2.855 / 0.815 | 1.253 / 0.779 | 15.20 / 8.10 | |
| | recipe, seed 1 | 3.045 / 0.853 | 1.302 / 0.765 | 16.92 / 7.40 | |
| | fp16, seed 0 | 2.866 / 0.785 | 1.242 / 0.739 | 15.08 / 7.59 | **fail**, 5 of 6: the validation loss of epoch 2 is below both seeds |
| Image2Sphere | recipe, seed 0 | 6.869 / 4.097 | 5.426 / 4.178 | 15.80 / 8.90 | |
| | recipe, seed 1 | 6.858 / 4.073 | 5.444 / 4.126 | 15.44 / 8.86 | |
| | fp16, seed 0 | 6.891 / 4.055 | 5.359 / 4.056 | 15.04 / 8.46 | **fail**, 0 of 6 |
| | fp16, seed 1 | 6.791 / 4.034 | 5.297 / 4.094 | 14.26 / 8.97 | fail against seed 1, 1 of 6 |
| DiT | recipe, seed 0 | 3.685 / 1.712 | 2.738 / 1.315 | 66.26 / 17.48 | |
| | recipe, seed 1 | 3.706 / 1.734 | 2.824 / 1.359 | 73.30 / 18.51 | |
| | fp16, seed 0 | 3.899 / 1.881 | 2.919 / 1.464 | 71.79 / 19.69 | **fail**, 1 of 6 |
| | fp16, seed 1 | 3.780 / 1.884 | 2.921 / 1.461 | 77.66 / 20.12 | fail against seed 1, 1 of 6 |

How to read the verdicts:

* **The rule is noisy with two seeds.** If fp16 were just another draw of the same training, each of the six
  comparisons would pass with probability one half, and the ratio of the two distances is heavy-tailed (above 10 in
  about 5 % of the cases). A fail is a reason to look, not a finding. The second fp16 seed for Image2Sphere and DiT
  (one extra kernel, 0.33 quota hours) was run to tell a shift from a draw.
* **DiT: fp16 shifts the result for the worse.** Both fp16 runs are worse than both runs of the recipe on every number
  of epoch 2: training loss 1.881 and 1.884 against 1.712 and 1.734, validation loss 1.464 and 1.461 against 1.315
  and 1.359, error 19.7 and 20.1 degrees against 17.5 and 18.5. The gap (0.16 in the loss) is seven times the spread
  inside either pair. fp16 is rejected for DiT.
* **Image2Sphere: no sign of harm.** The fp16 losses are slightly lower than the recipe's in both runs (validation
  4.06 and 4.09 against 4.18 and 4.13), and the error of epoch 2 straddles the recipe's (8.46 and 8.97 against 8.90
  and 8.86). The two fp16 seeds differ from each other by 0.5 degrees, the two recipe seeds by 0.04: the recipe's
  pair happened to be close, which is what makes the rule fail.
* **GATr-cos: no sign of harm**, one fp16 run: the error lies between the seeds, the losses are at or below the lower
  one.
* **Not the GradScaler.** The trainer makes a new GradScaler every epoch; its scale starts at 65,536 and halves at
  each step skipped for a non-finite gradient. After the epochs of the seed-1 runs it was 8,192 and 16,384 for DiT
  and 4,096 and 16,384 for Image2Sphere (`GRAD_SCALE`, printed with `--step_timing` since 1be20e6): two to four steps
  of 1,436 skipped, and the scale stays high. Why DiT alone is sensitive is not known. It is the one model that reads
  the ResNet's 7 x 7 x 2,048 output without a conv adapter; that is a guess, not a measurement.

Two epochs with the cosine schedule squeezed into them are not a hundred: the check says whether the trainings start
alike, not where they end.

**A question this opens for 4 x L4.** There the recipe (through `--torch_compile`) runs the ResNet of DiT,
Image2Sphere and Wigner-D in bf16, which has fewer mantissa bits than fp16 (8 against 11) and fp32's range. That is
stage 1's recipe, not an option of this work, and it has not had a check like this one for these three models. The
4 x L4 part of stage 2 will run it for DiT (bf16 against `--no-backbone_bf16`, two seeds each, four trainings in one
session, about 0.6 quota hours); it also tells whether DiT minds the precision or fp16's range.

### 7.5 What an epoch costs

Training time of one epoch of one model in session seconds (which on 2 x T4 are quota seconds): the session's time
divided by the trainings it runs. From the bench (91,855 images / images per second of the session), and in brackets
from the full second epoch of the short trainings (`train_s` of a process / 2).

| model | ddp, fp32 (stage 1) | solo, fp32 | solo + fp16 | 100 epochs: stage 1 → solo → solo + fp16 |
|---|---|---|---|---|
| GATr-cos | 1,192 | 1,097 (1,120 and 1,207) | 842 (815) | 33.1 h → 32.3 h → 22.6 h |
| DiT | 640 | 551 (509 and 527) | 226 (223; rejected) | 17.8 h → 14.4 h → (6.2 h) |
| Image2Sphere | 690 | 490 (563 and 556) | 184 (197 and 191) | 19.2 h → 15.5 h → 5.4 h |
| Wigner-D | 688 | 487 (466 and 540) | 211 (196) | 19.1 h → 14.0 h → 5.4 h |

The hours of the last column use the full epochs (their mean), without the evaluations and the start-up; stage 3
makes the forecast. In all, training alone: 89 quota hours at stage 1's recipe, 68 hours with what the rule
accepts (`solo` for all, fp16 for Wigner-D), **48 hours with the choice of 7.6** (fp16 also for Image2Sphere and
GATr-cos).

What the full epochs add to the bench:

* The full second epoch of a process runs at - 7 % to + 13 % of the bench's step (a window of 100 steps in another
  session): the machine-to-machine spread of section 1. The bench ranks options; it forecasts an epoch to about 10 %.
* In three of the four fp32 packs the process on GPU 1 is 4 - 16 % slower than the one on GPU 0 (same code, same
  kernel). Not explained; the bench's two-process configurations did not show it. Stage 3.
* The first epoch of a session is slower per step than the second, 1 - 9 % in fp32 and 12 - 30 % with fp16, with the
  data wait unchanged (0.4 ms). Stage 3 (the forecast of a session).
* Under `solo` one training has one GPU: 100 epochs of GATr-cos in fp32 are 65 hours on the clock instead of 33, in
  the same quota. The per-epoch checkpoint of stage 1 (`--epoch_checkpoint`) is what makes that a sequence of sessions.

### 7.6 The choice on 2 x T4

`scripts/highsym_recipes.py`, `CHOICE["t4x2"]`:

| model | layout | speed flags | why |
|---|---|---|---|
| GATr-cos | solo | stage 1's + `--backbone_fp16_fallback` | fp16: + 28 % of speed; the rule fails on one number of six, no sign of harm; **accepted by the user, 2026-11-26** |
| DiT | solo | stage 1's | fp16 rejected: it shifts the result |
| Image2Sphere | solo | stage 1's + `--backbone_fp16_fallback` | fp16: + 63 % of speed; the rule fails, no sign of harm in two seeds; **accepted by the user, 2026-11-26** |
| Wigner-D | solo | stage 1's + `--backbone_fp16_fallback` | fp16 passes the rule |

By the rule alone the list would hold fp16 for Wigner-D only (68 quota hours of training for 100 epochs of the four
models); with the user's decision it is 48 hours against stage 1's 89. For GATr-cos the evidence is one fp16 run of
two epochs: the first ten epochs of the real training, which the brief sets aside to check the forecast, are also
the place to compare its curve with a fp32 one if a doubt appears.

### 7.7 Quota of stage 2 so far

9.29 quota hours of the 16.1 allowed (the spec's 12 and stage 1's unspent 4.1), all on 2 x T4: smoke kernels 0.17,
layout and its equality check 1.44, options 1.92, the six packs of the short training 5.43 (planned 4.4: the fp32
pack of GATr-cos ran 99 minutes), the extra pack 0.33. No run was longer than 2 hours. Left for 4 x L4: 6.8 hours
against an estimate of 6.
