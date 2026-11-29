# Journal of the training campaign on high-symmetry-PASCAL3D+

Results: [highsym_training.md](highsym_training.md). Spec: `docs/superpowers/specs/2026-11-26-highsym-training-design.md`.
Times are UTC. Quota is the remaining weekly GPU quota of the account in hours, before and after the session; a
2 x T4 session costs quota one to one with wall time. Accounts: account3 = saudabubin (chain A), account5 =
avgurpetrovich (chain B). The campaign ran from 2026-11-26 17:26 to 2026-11-29 11:18 as one local process
(`scripts/highsym_campaign.py`, state `runs/highsym_train/campaign.json`, code pinned at 0613d59, kernels built
from 9e0f070 after session 1 of chain B, which was built from 403d2ef; the training code is the same in all three).

## Sessions

Every kernel is `hsym-pack-t4x2-train-<chain>-s<no>`, 2 x Tesla T4, one training per GPU. "Queue" is the wall time
between the push and the end that the quota does not account for.

| chain | no | pushed | ended | asked, h | quota before → after | used, h | queue, h | epochs reached | epoch, s |
|---|---|---|---|---|---|---|---|---|---|
| A | 1 | 11-26 17:45 | 11-26 22:42 | 10.5 (stop after 10 / 16 epochs) | 24.02 → 19.16 | 4.86 | 0.1 | GATr-cos 10, DiT 16 | 1611 / 1050 |
| A | 2 | 11-26 22:42 | 11-27 09:07 | 10.5 | 19.16 → 8.77 | 10.39 | 0.0 | GATr-cos 31, DiT 49 | 1680 / 1115 |
| A | 3 | 11-27 09:07 | 11-27 17:04 | 8.27 | 8.77 → 0.86 | 7.91 | 0.1 | GATr-cos 46, DiT 72 | 1777 / 1215 |
| A | 4 | 11-28 00:36 | 11-28 10:57 | 10.5 | 30.00 → 19.73 | 10.27 | 0.1 | GATr-cos 67, DiT 100 + final evaluation | 1687 / 1212 |
| A | 5 | 11-28 10:57 | 11-29 03:41 | 10.5 | 19.73 → 9.37 | 10.36 | 6.4 | GATr-cos 87, Wigner-D (seed 1) 91 | 1767 / 401 |
| A | 6 | 11-29 03:41 | 11-29 11:18 | 8.87 | 9.37 → 2.06 | 7.31 | 0.3 | GATr-cos 100 + final evaluation, Wigner-D (seed 1) 100 + final evaluation | 1711 / 377 |
| B | 1 | 11-26 17:26 | 11-26 21:27 (seen) | 10.5 (stop after 10 epochs) | 19.9 (estimate) → 16.92 | 2.98 (see below) | n/a | Image2Sphere 10, Wigner-D 10 | 370 / 374 |
| B | 2 | 11-26 21:27 | 11-27 07:56 | 10.5 | 16.92 → 6.46 | 10.46 | 0.0 | Image2Sphere 97, Wigner-D 99 | 424 / 416 |
| B | 3 | 11-27 07:56 | 11-27 08:27 | 5.96 | 6.46 → 6.07 | 0.39 | 0.1 | Image2Sphere 100, Wigner-D 100, both final evaluations | 377 / n/a |

Every session ended as COMPLETE. No stop rule fired, no chain halted, no warning was written, no job returned a
non-zero code. Quota used: chain A 51.10 h, chain B 13.83 h, 64.93 h in all (forecast about 62 h, cap 75 h).

Pool quota at the end (2026-11-29 11:21, remaining of 30 h, all refresh on 2026-12-05 00:00): account1 16.27,
account2 23.54, account3 2.06, account4 30.00, account5 30.00, account6 30.00.

## Forecast against fact

| | forecast (spec) | fact |
|---|---|---|
| GATr-cos epoch | 27 – 28 min | 26.9 – 29.6 min (1611 – 1777 s by session) |
| DiT epoch | 17 – 18 min | 17.5 – 20.3 min (1050 – 1215 s) |
| Image2Sphere epoch | 6.1 – 6.6 min | 6.2 – 7.1 min (370 – 424 s) |
| Wigner-D epoch | 6.5 – 7 min | 6.2 – 6.9 min (374 – 416 s); seed 1: 377 – 401 s |
| chain A | about 6 sessions, about 49 h | 6 sessions, 51.10 h |
| chain B | 3 sessions, about 13 h | 3 sessions, 13.83 h |
| Image2Sphere and Wigner-D ready | about 14 h after the launch | 15.0 h (2.9 h of it lost to the machine's sleep) |
| DiT ready | 1.5 – 2 days | 1.7 days |
| GATr-cos ready | 2.5 – 3 days | 2.7 days |
| final evaluation of GATr-cos (32 samples, 6,545 images, one T4) | about 43 min | about 47 min |

The epoch time differs between sessions by up to 10 % (GATr-cos) and 16 % (DiT), and is constant inside a session.
`STEP_TIMING` shows every GPU part of a step (backbone, head, backward) slower by the same factor while the data
time does not move: the session's hardware, not the loader or the code. The 20 % rule on the epoch time never fired.

## Cost of a resume

The first epoch of a session is longer than the others by the start-up of the process (dependencies, dataset index,
compilation) and the loading of the checkpoint:

| model | fresh start, s | after a resume, s |
|---|---|---|
| GATr-cos | 1043 | 416 – 486 (five resumes) |
| DiT | 246 | 142 – 229 (three) |
| Image2Sphere | 259 | 141 – 183 (two) |
| Wigner-D | 258 (seed 1: 240) | 179 (one clean reading; seed 1: 178) |

Outside the jobs a session costs at most 0.1 h of quota. Chain A paid about 0.6 h for its five resumes of GATr-cos.
Every resumed log starts with `RESUMED from … at epoch N / 100` with N one above the epoch the previous session
reached; the training loss continues without a step at every joint. The GradScaler scale of the three fp16 runs
stayed between 4,096 (one epoch of Image2Sphere) and 65,536 (the rule's threshold is 1,024).

## Events

* **2026-11-26 17:26, my mistake: a test pushed a real session.** A red run of two new tests of the campaign script
  called its `main` before the code they were written for existed, and that pass pushed
  `avgurpetrovich/hsym-pack-t4x2-train-b-s01` with the real Kaggle wrapper. The kernel had exactly the jobs of
  session 1 of chain B and the same training code, so it was kept and adopted into the state by hand (note in the
  session record). The test file now refuses the Kaggle wrapper and the kernel generator
  (`test_tests_cannot_reach_kaggle`).
* **Quota of account5 across that session.** It read 19.85 h at 17:30 and 16.92 h at 21:27, a fall of 2.93 h; the
  two jobs of the session ran 1.14 h. The other 1.8 h is not explained and was not looked into; "quota before" of
  that session is an estimate.
* **2026-11-26 18:01 – 21:26: the local machine slept.** The session had ended by then; the next one of chain B was
  pushed 2.9 h late. No quota was lost. Later joints had no such delay.
* **2026-11-27 17:04 – 2026-11-28 00:36: chain A waited for the weekly refresh** with 0.86 h left on account3 (the
  planned wait). The push came 36 minutes after the refresh: the quota call of Kaggle did not answer from 21:40 to
  00:30 (and earlier from 18:11 to 19:03); the campaign repeats the call every 6.5 minutes.
* **2026-11-28 10:57 – about 17:15: session 5 of chain A stood in Kaggle's queue for about 6.3 h.** Kaggle does not
  report when a kernel starts; the time follows from the quota (10.36 h used over 16.7 h of wall time). A queue
  costs no quota.
* **Session 5 gave GATr-cos 20 epochs instead of the 21 expected** (epoch 1767 s against 1687 s in session 4), which
  left 13 epochs and the final evaluation for session 6: 7.31 h used of the 9.37 h left on the account.
* **The spare run.** DiT finished in session 4, and its GPU carried Wigner-D with seed 1 in sessions 5 and 6 at no
  extra quota: 100 epochs and the final evaluation.
* **Report.** `scripts/highsym_report.py` reads every `*.hs_eval.npz` under the campaign's directory and refused the
  256-image arrays of the pre-launch check kernel that lay there; that directory was moved to
  `runs/highsym_evalcheck`.

## Checks of the results

* Five runs have `<run>.hs_eval.npz` with 6,545 finite rows and the same images, classes and order.
* The 70 cells of the two main tables of the report agree with the `HS_FINAL` lines of the kernels' logs to the
  rounding of the last digit.
* The monitor during training (one sample, fixed noise, whole validation part) is not the final evaluation: at
  epoch 100 it read 1.09° (GATr-cos) and 1.83° (DiT) against 1.087° and 1.809° of the 32-sample medoid on the same
  images, mean of class medians over 10 classes.
