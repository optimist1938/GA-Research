# Speed of the four models on high-symmetry-PASCAL3D+: stage 1, the diagnosis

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
