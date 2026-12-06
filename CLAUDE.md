# Rules for AI agents working in this repository

This list will be updated. Read it fully before starting any task.

## 1. GPU resources

GPU resources in this project are managed with the Kaggle router in [`gpu_pool/`](gpu_pool/).
Two types of GPU are available in our pool:

| GPU | Use for |
|---|---|
| RTX cards | main experiments |
| 2xT4 | side quests |

* **Always calculate an approximate ETA** of a GPU run before launching it, and state it.
* **Any operation that takes more than 30 minutes in total must be approved by a human**
  before it is started. The pool does not support cancelling operations, so a launched run
  cannot be stopped.
* **Race launch (preferred for RTX).** `pose3d-pool python3 gpu_pool/race_launch.py` pushes the same notebook to several
  accounts at once (`{user}` in a `--dataset` becomes each account's user name, so every account must hold its own copy
  of the datasets), polls them, keeps the first copy that starts running and deletes the copies still queued. Two
  copies can start within one poll; the tool reports it and both run, so keep `--poll` short (default 45 s).
* **Stuck runs.** If a launched kernel is still queued (not running) after 15 minutes, re-push the same notebook
  to another pool account with a free slot on the **same kind of accelerator** (prefer one with more quota left; attach
  that account's own copies of the datasets, uploading them first if it lacks them), and **delete the previous kernel**
  (`kaggle kernels delete -y <owner>/<slug>`) so the run is not duplicated. Deleting removes a queued kernel; do not
  rely on it to stop one that is already running. Check the re-pushed run still picks up the same code snapshot.
* **Downgrade after 40 minutes.** If an RTX run has been queued for more than 40 minutes in total across re-pushes,
  re-push it to 2xT4 instead (and delete the queued RTX kernel). Re-estimate the ETA for T4; the 30-minute approval rule
  still applies to the new ETA. `gpu_pool/launcher.py --accelerator t4` (machine shape `NvidiaTeslaT4`) gives the
  2xT4 machine; a single-process (`--no-ddp`) runner uses only one of the two GPUs, so pass `--ddp` (and `--sync_bn`)
  to use both.

## 2. Writing and mathematics

* **Never introduce a new entity without explaining what it is.** This applies to code
  (modules, classes, flags, config options), reports and documentation alike.
* **When writing mathematical formulas, define every symbol before it is used.**

## 3. Monitoring launched operations

After launching an operation, set up regular monitoring of it:

* **Every 15 minutes at the beginning**, to make sure the process actually started.
* **Then every 1 hour** for runs with a large ETA.

## 4. Literature database

Papers on Clifford / geometric-algebra machine learning are catalogued in [`literature/`](literature/)
(full guide: [`literature/README.md`](literature/README.md)).

* **`literature/papers.yaml` is the only source of truth.** `literature/site/index.html` (the searchable
  browser page), `literature/catalog.md` (the Markdown catalogue) and `literature/state.yaml` are
  generated; never edit them by hand. After any change to the YAML run `python -m ga_lit render`
  from `literature/` and commit the regenerated files together with it.
* **Use the CLI, not ad-hoc edits**, so records stay valid: `python -m ga_lit update` (sweep the
  sources for a date window), `inbox` (what awaits a decision), `accept ID --relevance core|adjacent|context
  --topics a,b --summary "..."`, `reject ID --note "..."`, `validate`, `stats`. Topic ids come from
  `literature/topics.yaml`; add a topic there before using it.
* **Before citing or surveying literature in a report**, search the database first (the browser page or
  `grep` on the YAML) and add any paper you use that is missing, with a one-line summary.
* **Triage rules.** Relevance *core* means geometric algebra is inside the model or method; *adjacent*
  means GA-related machine learning or a GA method next to a learned component; *context* means the
  paper cites or benchmarks against GA models without using one. Rejected items stay in the YAML with a
  `notes` reason so the sweep never proposes them again. Nothing is accepted automatically.
* **The daily sweep** (`.github/workflows/literature-update.yml`) commits new inbox candidates and the
  regenerated page straight to `main` and redeploys the live page. The Inbox tab of the page is the review
  queue; emptying it (accept or reject every item, then commit) is a task for a human or an agent asked to
  do it. Pull the latest `main` before editing `papers.yaml`, since the bot may have committed overnight.

## 5. Fairness and validity of experiments

These rules apply to every experiment comparing GATr with the baselines (DiT, Wigner-D) on SYMSOL, OOD-L,
High-Irreps or any other pose benchmark. Notation: $R \in \mathrm{SO}(3)$ is the object pose; $e_1, e_2, e_3$ are the
camera axes ($e_3$ is the optical axis); $n$ is the symmetry order of a shape (for example `pyr7` has $n = 7$); $G$ is
its symmetry group; $s$ is an attention inverse temperature.

### 5.1 Hard bans (any of these makes a result invalid)

1. **No symmetry or shape leakage.** The model never receives $n$, a shape class id, $G$ or the set of equivalent
   poses, at train or test time. Training uses one pose label per image.
2. **No hand-picked harmonics or frequency cutoffs.** No explicit Fourier or harmonic basis with a chosen degree:
   `cos(k*theta)` for $k > 1$, spherical harmonics $Y_{lm}$ up to a chosen $L$, Legendre polynomials $P_l$, or fixed-rank
   STF tensors, in any model claimed to be band-free.
3. **No 2D or bottom-view assumptions in the architecture.** Do not hard-code $R e_3 = e_3$, project outputs onto
   $\mathrm{SO}(2)$, restrict the velocity to the plane $R e_1 \wedge R e_2$, or assume the object sits on a fixed circle
   around $e_3$. Every method must be a valid general 3D $\mathrm{SO}(3)$ model.
4. **No silent loss of equivariance.** Every GATr change must pass the CPU $\mathrm{SO}(3)$-equivariance probe at float32
   (field error about $10^{-4}$ or below).
5. **No tuning on test orders.** Never select hyperparameters, architectures or checkpoints with held-out test shapes
   (for example `pyr9..13` in OOD-L, or the headline orders in High-Irreps). Freeze dev and test splits before running.
6. **No weakened or mismatched baselines.** Match bandwidth and temperature (if GATr starts at $s_0 = 120$, evaluate
   DiT at $s = 120$, not its default $s = 30$). Apply every change that is not GATr-specific (data, optimizer,
   schedule, backbone, loss, evaluation) identically to DiT and Wigner-D.

### 5.2 Gray zone: diagnostics only, never a reported method

Label these `[DIAGNOSTIC - NOT A METHOD]` wherever they appear:

* **Precomputed camera-axis inner products on the pose token** (for example $\langle R e_i, e_3 \rangle$ as scalars, the
  `--gatr_axis_scalars` option at any K). They are $\mathrm{SO}(3)$-invariant but act as a bottom-view shortcut,
  because the target pose there satisfies $R e_3 = e_3$. To give GATr access to $e_3$, pass the raw vector $e_3$ as a
  multivector channel or use multi-scale attention, and validate in 3D.
* **Warm starts from another checkpoint, or freezing a baseline's encoder** (for example DiT's ResNet): only to isolate
  why something failed.
* **Label-frame conventions** (for example rotating dataset labels by 90 degrees, `--ngon_label_turn`).

### 5.3 Fair changes

A change is fair when it is a general 3D $\mathrm{SO}(3)$ change, adds no task or symmetry knowledge, and makes sense
on any 3D pose dataset (SYMSOL, Pascal3D+, tilted pyramids, bottom view). Examples:

* First-order representation fixes such as `frame_both` (each rotated axis $R e_i$ as a vector plus its dual bivector).
* Standard transformer and flow-matching stabilisers the baselines already have: zero-initialised residual or content
  gates (the adaLN-Zero equivalent, `--gatr_content_gate`), sinusoidal flow-time embeddings (`--gatr_time_embed`),
  equivariant global mean pooling of invariant scalars (`--gatr_pooled_context`).
* Scale flexibility without a cutoff: multi-scale initial temperatures (`--gatr_cos_scale_low`) or a separate learning
  rate for the learnable $s$ (`--gatr_cos_lr_mult`).
* The camera axis $e_3$ as a raw multivector channel (every camera has an optical axis; GATr already gets it as a token).

### 5.4 Checklist before any GPU launch or claim

Print and verify all five:

1. **Command and diff.** The full `python -m pose3d ...` command and `git diff pose3d/pose3d/`; confirm that no banned
   or legacy flag is active (`axis_scalars`, `pose_lmax`, `harmonic_attn_lmax`, `native_stf`, `label_turn`, pose or
   spherical harmonics options).
2. **Equivariance.** The CPU probe error after every model edit.
3. **Fair baselines.** DiT and Wigner-D on the same split, data and compute, with matched bandwidth.
4. **3D generality gate.** Never claim a fix works from 2D bottom-view pyramids alone. A winning fix must pass the
   SYMSOL I (3D) regression check (no worse overall, ideally better on `cube` / `icosa`) and a 3D tilted-pyramid check
   (`tilt30` or `tilt60`).
5. **Statistical honesty.** Report the seed count, flag single-seed results, and never claim "better than baseline"
   when the margin is inside single-seed or test-set noise.
