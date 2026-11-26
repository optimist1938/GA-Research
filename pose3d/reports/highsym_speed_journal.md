# Journal of the Kaggle runs of the high-symmetry speed work

Spec: `docs/superpowers/specs/2026-11-25-highsym-speed-design.md`. Times are UTC. Quota is the remaining weekly GPU
quota of the account in hours (`kg.py <account> quota --format json`), before and after; all accounts refresh on
2026-11-28 00:00. Accounts: account3 = saudabubin, account4 = saudic, account5 = avgurpetrovich.

## Dataset copies (2026-11-25)

Private copies of `high-symmetry-pascal3d` (user consent for account3, account4, account5 only), uploaded from
`data_cache/highsym/dataset`: saudabubin ready 18:53, saudic 18:59, avgurpetrovich 19:22. `isPrivate` is true on all
three; `images.bin` is 579,261,921 bytes and `index.npy` 9,643,520 bytes on all three. The canaries below checked the
row counts and the SHA-256 of both files on each copy.

## Quota at the start (2026-11-25 18:35)

account1 0.00, account2 2.23, account3 30.00, account4 22.53, account5 28.37, account6 30.00.

## Runs

| time | account | kernel | asked for | got | session | quota before → after | result |
|---|---|---|---|---|---|---|---|
| 20:48 | account3 | hsym-canary-l4x4 | 4 x L4 | no GPU | < 1 min | 30.00 → 30.00 | error at the first cell: the accelerator was not granted |
| 20:48 | account3 | hsym-canary-rtx | RTX Pro 6000 | no GPU | < 1 min | 30.00 → 30.00 | the same |
| 20:48 | account4 | hsym-canary-t4x2 | 2 x T4 | 2 x T4 | ~2 min | 22.53 → 22.52 | rows and SHA ok, `PRELOAD_EQUAL device=cuda equal=True max_abs_diff=0` |
| 20:48 | account5 | hsym-canary-t4x2 | 2 x T4 | 2 x T4 | ~3 min | 28.37 → 28.33 (both kernels) | the same, all ok |
| 20:48 | account5 | hsym-canary-rtx | RTX Pro 6000 | 2 x T4 | ~2 min | (above) | Kaggle substitutes T4 silently: RTX is not granted |
| 20:52 | account3 | hsym-canary-t4x2 | 2 x T4 | 2 x T4 | ~1.5 min | 30.00 → 29.98 | rows and SHA ok, `PRELOAD_EQUAL` ok |
| 21:21 | account3 | hsym-bench-d1-t4x2-smoke | 2 x T4 | 2 x T4 | ~4.7 min | 29.98 → 29.92 | DiT, 20 steps: every smoke check passes |
| 21:27 | account3 | hsym-bench-d1-t4x2 | 2 x T4 | 2 x T4 | ~29 min | 29.92 → 29.45 | D1: four models, rc 0 |

What a 2 x T4 session is: 4 CPUs, 31.3 GB RAM, `/dev/shm` 14.0 GB, `/tmp` 2.5 TB free, torch 2.10.0+cu128, no native
bf16 (capability 7.5).

## Quota burn

2 x T4: 0.47 h for a 29-minute session (D1), 0.06 h for 4.7 minutes (smoke): about 1.0 x wall time.
4 x L4: about 3.0 x wall time (see the later runs below).

## Hardware available

- 2 x T4: account3, account4, account5 (80.3 h together after D1).
- 4 x L4: account1 and account2 only, from 2026-11-28 (account3 is not granted it).
- RTX Pro 6000: not granted to account3 (no GPU) or account5 (T4 instead); it drops out of the hardware choice.
- account6: no dataset copy (no consent), not probed.

## Later runs of 2026-11-25

| time | account | kernel | got | session | quota before → after | result |
|---|---|---|---|---|---|---|
| 22:00 | account3 | hsym-bench-d2-gatr-cos-t4x2-a, -b | 2 x T4 | ~19 and ~28 min | 29.45 → 28.66 | base, no_compile; one_gpu, no_syncbn: rc 0 |
| 22:00 | account4 | hsym-bench-d2-dit-t4x2-t4, hsym-bench-d2-i2s-t4x2-t4 | 2 x T4 | ~14 and ~16 min | 22.52 → 22.03 | six configurations each: rc 0 |
| 22:00 | account5 | hsym-bench-d2-wignerd-t4x2-t4 | 2 x T4 | ~16 min | 28.33 → 28.07 | six configurations: rc 0 |
| 22:30 | account2 | hsym-bench-d1-l4x4 | 4 x L4 | ~23 min | 2.23 → 1.09 | D1 on L4: four models, rc 0 |
| 22:56 | account2 | hsym-bench-d2-dit-l4x4-sync | 4 x L4 | ~8 min | 1.09 → 0.46 | base, one_gpu, no_syncbn: rc 0 |

A 4 x L4 session: 48 CPUs, native bf16, 6 loader workers per rank by stage 1's rule. Its burn: 1.77 h of quota for
31 - 34 minutes of sessions (start and end of a session included), about 3 times wall time.

Stage 1 in all: 2.15 h on 2 x T4 and 1.77 h on 4 x L4.

## Stage 2 on 2 x T4 (2026-11-26)

Quota at the start (07:35): account1 0.00, account2 0.00, account3 28.66, account4 22.03, account5 28.07. All kernels
private, offline, on the pinned image; code 47e1a49 unless said. Slugs are `hsym-<...>`; every session got 2 x T4.

| pushed | account | kernels | quota before → after | result |
|---|---|---|---|---|
| 09:05 | account3 | bench-s2-layout-dit-t4x2-smoke (code 6efc01c) | 28.66 → 28.54 | two solo processes on two GPUs, rc 0, no leftovers |
| 09:05 | account4 | equal-t4x2-smoke (code 6efc01c) | 22.03 → 21.98 | float32: gradient differs by 9.4e-03 (rounding); the check moved to float64 |
| 10:04 | account3 | bench-s2-layout-dit-t4x2, bench-s2-layout-gatr-cos-t4x2-main | 28.54 → 27.82 | rc 0 |
| 10:04 | account4 | bench-s2-layout-i2s-t4x2, equal-t4x2 | 21.98 → 21.58 | rc 0; four models equal in float64 |
| 10:04 | account5 | bench-s2-layout-wignerd-t4x2 | 28.07 → 27.75 | rc 0 |
| 10:30 | account3 | bench-s2-options-dit-t4x2, bench-s2-options-gatr-cos-t4x2 | 27.82 → 27.28 | rc 0 |
| 10:30 | account4 | bench-s2-options-i2s-t4x2 | 21.58 → 21.16 | rc 0 |
| 10:30 | account5 | bench-s2-options-wignerd-t4x2 | 27.75 → 26.79 | rc 0 (session 48 min) |
| 11:20 | account4 | pack-t4x2-fp16-dit-i2s | 21.16 → 20.82 | both trainings rc 0 |
| 11:42 | account3 | pack-t4x2-ref-gatr, pack-t4x2-fp16-wig-gatr | 27.28 → 24.35 | rc 0 (99 and 75 min of training) |
| 11:42 | account4 | pack-t4x2-ref-wig, pack-t4x2-ref-i2s | 20.82 → 19.41 | rc 0 |
| 11:42 | account5 | pack-t4x2-ref-dit | 26.79 → 24.84 | rc 0; the account also ran a session that is not this work's, so this kernel is counted by its wall time: 0.75 h |
| 13:39 | account3 | pack-t4x2-fp16-dit-i2s-s1 (code 1be20e6) | 24.35 → 24.02 | rc 0 |

A push of `pack-t4x2-ref-i2s` to account5 was refused ("Maximum batch GPU session count of 2 reached"); the same jobs
went to account4.

Stage 2 on 2 x T4 in all: 9.29 h (0.17 smoke, 1.44 layout and equality, 1.92 options, 5.43 packs, 0.33 the extra
pack). Quota at the end (14:00): account3 24.02, account4 19.41, account5 24.84.
