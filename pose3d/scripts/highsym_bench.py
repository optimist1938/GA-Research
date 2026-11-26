"""Short timed runs of the real trainer on high-symmetry-PASCAL3D+: the series of the speed work (stage 1, the
diagnosis; stage 2, the speed-ups).

    python scripts/highsym_bench.py --series d1 --root <dataset> --out DIR [--steps 150] [--images 128] [--only dit]
    python scripts/highsym_bench.py --series s2-options-i2s --layout solo --options fp16 eager fp16_eager --root ..
    python scripts/highsym_bench.py --check_preload --root <dataset>

A configuration is a recipe of scripts/sym_recipes.py on --dataset pascal_highsym, two epochs cut at --steps steps,
both evaluated on the first --images images of each variant (and the final evaluation), with --step_timing
(pose3d/engine/timing.py) and TORCH_LOGS=recompiles, run in one of two layouts:
  ddp   one `python -u -m pose3d ...` subprocess on every GPU (the recipe's DDP), run name bench_<label>, output in
        <out>/bench_<model>_<label>.log
  solo  one subprocess a GPU, all started at once, each with the recipe plus --num_gpus 1 (the recipe's global batch in
        one process); process k sees GPU k alone (CUDA_VISIBLE_DEVICES=k), run name bench_<label>_p<k>, output in
        <out>/bench_<model>_<label>_p<k>.log. One process failing (out of GPU memory, say) stops the others: the
        configuration did not happen, the survivors would time a machine with GPUs to spare
Only the timing lines are echoed, each whole (those of a group's processes may interleave). Every configuration that
does not change the DataLoader workers runs with stage 1's count per rank or process (default_workers, as
make_sym_kernel's RUN cell passes it).
A failure or a timeout is recorded in `rc` and `error` and the series goes on; an error of the bench itself while it
processes a configuration is recorded the same way. The bench is a child subreaper: after each configuration it kills
and waits for whatever that configuration left below it (on a timeout the whole tree of every process, torchrun's ranks
included, and otherwise the ranks a dead torchrun agent orphaned), so the next one starts on free GPUs. It also owns
the preload directories: a configuration's process gets POSE3D_PRELOAD_DIR=<base>/pose3d_highsym_bench_<bench pid>
(process k of solo: that path + _p<k>, each its own copy of the preload; base: /dev/shm when it has 6 GB free for each
process of the series' largest configuration, else the temporary directory), removed after the configuration;
nothing else is removed. A killed process still running 30 s later (stuck in the kernel) is given up with rc null and
its pid printed. Each process starts with POSE3D_T0 set to the moment the bench starts it (train.main keeps it), so
STARTUP counts its interpreter's start and imports too. After every configuration <out>/bench.json is rewritten
(standard JSON: a measured nan or inf is null): one dict per configuration (label, model, compare_to, repeat_of,
layout, procs (its number of processes), flags, workers, rc, wall_s, error, host, the fields of parse_log of process
0, per_proc, bench, img_s and mem_mb). `per_proc` holds the numbers of each process, `bench` their
mean over the processes (null where none has one), the numbers of the line

    BENCH model=dit label=base step_ms=.. data_ms=.. to_gpu_ms=.. backbone_ms=.. head_ms=.. backward_ms=.. optim_ms=.. other_ms=.. mem_mb=.. eval_ms_per_img=.. final_ms_per_img=.. start_s=..

printed after it (in the stage-2 series followed by img_s=.., the number the acceptance rule reads). step_ms is
plain_ms of the second epoch's STEP_TIMING (its unsynchronised steps), the parts and mem_mb (the peak GPU memory) are
from that line; eval_ms_per_img is ms_per_img of the last one-sample evaluation, final_ms_per_img of the multi-sample
one; start_s is STARTUP's first_step. Not measured: nan in the line, null in bench.json. `img_s` is the training images
a second of the whole configuration: each process steps through its --batch_size (the recipe's global batch) every
step_ms, summed over the processes (null when one has no step_ms, or when the configuration failed: no throughput from
a partial run); `mem_mb` the largest over the processes. `rc` is the failed process's (the first nonzero one not
stopped for another's failure), else 0; `wall_s` the longest process's; `error` the processes' errors (under solo each
after proc=<k>:). `host` is the same on every entry: n_gpus, gpus (their names), n_cpus, torch (its version),
native_bf16, and commit (POSE3D_COMMIT, which the kernel sets to the short commit of its code; null without it) and
warm_s (the seconds `warm` took; null when it did not run or failed).

Before the first configuration of a series that runs the trainer, `main` reads <root>/images.bin and <root>/index.npy
once (`warm`) and prints `WARM files=2 bytes=<n> seconds=<s>`: on a lazily fetched mount (/kaggle/input) the first
configuration would otherwise pay for the fetch in its data wait and its start-up, and the others find the files in the
page cache. Not with --dry_run, --check_preload or the synthetic series; a failure prints `WARM failed: <error>` and
the series goes on.

series
  d1                  the recipe (`base`) of each of the four models
  d2-<model>          one change at a time against the recipe: base, preload_gpu, workers1, workers2, workers8, one_gpu
                      and no_syncbn (several GPUs only), no_compile, no_autocast (GPUs with native bf16 only: elsewhere
                      the backbone runs in full precision with --backbone_bf16 or without), freeze_unused (i2s and
                      wignerd only)
  s2-layout-<model>   base (the recipe, ddp), solo (the recipe, solo) and solo_alone (one process of solo alone on GPU 0:
                      its step against a process of solo shows what the processes cost each other; read by hand), then
                      the repeats base_r and solo_r. Several GPUs only
  s2-options-<model>  ref (the recipe in --layout) and each option of --options (OPTIONS) on top of ref, in the order
                      given, then the repeats ref_r and <option>_r in the same order
  synthetic           no trainer run, scripts/time_models.py alone (what --synthetic adds after a series)
Every configuration of d1 and d2 runs in layout ddp; --layout and --options are for s2-options alone. In both stage-2
series gatr_cos runs with --bench_eval none (no validation loss, no evaluation: only its training steps are timed), and
all the first runs come before all the repeats: a slow drift of the host over the series then shows in the spread of a
run and its repeat, the noise of the acceptance rule, rather than as a gain.

`compare_to` is the label a configuration's difference is read against: base, except no_compile of dit, i2s and
wignerd on a GPU with native bf16, read against no_autocast. Dropping their --torch_compile also turns the backbone
autocast off (pose3d/models/__init__.py, _speed), so against base that row is two changes; without native bf16 the
autocast is off in base too and it is one (gatr_cos's --no-gatr_compile is one change everywhere). The workers<K>
whose K is the default count (default_workers) is the same command as base, kept on purpose as its noise repeat:
`repeat_of` is "base" there and null elsewhere. In the stage-2 series <label>_r repeats <label> (repeat_of <label>,
the same compare_to); solo is read against base, an option against the label OPTIONS names (ref, or fp16 for
fp16_eager), base and ref against themselves, and solo_alone against nothing (null).

After a stage-2 series the acceptance rule (spec, section 6) is applied to each label X read against another label C,
with t = 1 / img_s: gain = 1 - mean(t_X, t_X_r) / mean(t_C, t_C_r), noise = the larger of |t_X - t_X_r| /
mean(t_X, t_X_r) and the same for C; X is accepted when gain >= 5 % and gain > noise, else rejected, and not measured
when one of the four runs is missing, failed, hit dynamo's recompile limit (hit_recompile_limit: from there on it ran
eager, not the configuration named) or has no img_s. One line each (not measured spelt not_measured there:
one word a value), and <out>/accept.json (a list of {model, option, against, gain, noise, verdict, img_s: {X: [run,
repeat], C: [run, repeat]}}, verdict "accept", "reject" or "not measured"):

    ACCEPT model=dit option=solo against=base gain=0.214 noise=0.012 verdict=accept

--synthetic stores the TIMING lines of scripts/time_models.py in a last entry (label `synthetic`, key `synthetic`).

--check_preload: no series. The plain loaders and the --highsym_preload gpu ones of --root, on this device (CUDA when
available), with --bench_eval_images 64 and its own preload directory: the validation batches and the first 20
training batches (the same seed before each path) are compared after the plain batch is moved to the device, and one
line is printed (exit code 0 either way):

    PRELOAD_EQUAL device=cuda val_batches=2 train_batches=20 equal=True max_abs_diff=0
"""
import argparse
import contextlib
import ctypes
import glob
import itertools
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]                  # pose3d/: the trainer runs from here
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
from highsym_recipes import HIGHSYM_DATA, LAYOUTS  # noqa: E402
from sym_recipes import MODEL, MODELS, SPEED, TRAIN  # noqa: E402

from pose3d.engine.timing import STEP_PARTS, TAGS, parse_line  # noqa: E402

BENCH = ["--n_epochs", "2", "--eval_every", "1", "--step_timing", "10"]
STEPS, IMAGES, EVERY, TIMEOUT = 150, 128, 10, 1500
BATCH = int(TRAIN[TRAIN.index("--batch_size") + 1])        # the recipe's global batch
SERIES = ("d1", *(f"d2-{m}" for m in MODELS), *(f"s2-layout-{m}" for m in MODELS),
          *(f"s2-options-{m}" for m in MODELS), "synthetic")
SOLO = ["--num_gpus", "1"]                                  # a process of layout solo: the global batch on its GPU
NO_EVAL = ["--bench_eval", "none"]                          # gatr_cos in the stage-2 series
ACCEPT_GAIN = 0.05                                          # an option saves at least this share of an image's time

# The options of series s2-options-<model>: the flags added to ref, the label the option is read against, and
# applies(model, native_bf16, layout, n_gpus).
OPTIONS = {
    # The backbone autocast in fp16 where bf16 is not native (where it is, the backbone runs in bf16 already).
    "fp16": dict(flags=["--backbone_fp16_fallback"], compare_to="ref",
                 applies=lambda model, native_bf16, layout, n_gpus: not native_bf16),
    # The backbone autocast without torch.compile: the models whose recipe has --torch_compile (CliffordFlow reads no
    # --autocast_only).
    "eager": dict(flags=["--autocast_only"], compare_to="ref",
                  applies=lambda model, native_bf16, layout, n_gpus: model in ("dit", "i2s", "wignerd")),
    # Both, read against fp16, which must be in the same list.
    "fp16_eager": dict(flags=["--backbone_fp16_fallback", "--autocast_only"], compare_to="fp16",
                       applies=lambda *where: all(OPTIONS[o]["applies"](*where) for o in ("fp16", "eager"))),
    "preload_gpu": dict(flags=["--highsym_preload", "gpu"], compare_to="ref", applies=lambda *where: True),
    # NCCL's peer-to-peer transport: between the ranks of one DDP training only.
    "nccl_p2p": dict(flags=["--nccl_p2p"], compare_to="ref",
                     applies=lambda model, native_bf16, layout, n_gpus: layout == "ddp" and n_gpus > 1),
}
TRAINER = [sys.executable, "-u", "-m", "pose3d"]
SYNTHETIC = [sys.executable, "-u", "scripts/time_models.py"]
SYNTHETIC_ARGS = ["--models", *MODELS, "--steps", "30", "--warmup", "5"]      # make_sym_kernel's `timing` kernel
PRELOAD = "pose3d_highsym_bench_"                            # + the bench's pid: its preload directory
SHM, SHM_FREE = "/dev/shm", 6 * 2**30                       # the preload goes there when it has this much free
PR_SET_CHILD_SUBREAPER = 36                                 # linux/prctl.h
STOP_WAIT = 30.0                                            # seconds the bench waits for killed processes to exit
POLL = 0.1                                                  # seconds between two looks at the processes of a group
STOPPED = "stopped: "                                       # the error of a process stopped for another's failure
RECOMPILED = "Recompiling function "                         # a TORCH_LOGS=recompiles line
LIMIT_HIT = "torch._dynamo hit config."                      # dynamo gave up recompiling (recompile_limit)
ECHOED = (*TAGS, "TIMING", "TIMING_FAILED")
WARM_FILES = ("images.bin", "index.npy")                    # what the trainer reads from --root
WARM_CHUNK = 8 * 2**20                                       # bytes read at a time by `warm`
TAIL = 30                                                    # log lines kept in `error`


def recipe(model: str) -> list[str]:
    """The study's recipe of `model` on high-symmetry-PASCAL3D+ (without paths)."""
    return MODEL[model] + TRAIN + SPEED[model] + HIGHSYM_DATA


def _d2(model: str, n_gpus: int, native_bf16: bool):
    """(label, recipe flags, flags added, compare_to) of series d2-<model>."""
    base = recipe(model)
    yield "base", base, [], "base"
    yield "preload_gpu", base, ["--highsym_preload", "gpu"], "base"
    for k in (1, 2, 8):
        yield f"workers{k}", base, ["--num_workers", str(k)], "base"
    if n_gpus > 1:
        yield "one_gpu", base, ["--num_gpus", "1", "--batch_size", str(BATCH // n_gpus)], "base"    # DDP's per GPU
        yield "no_syncbn", base, ["--no-sync_bn"], "base"
    if model == "gatr_cos":
        yield "no_compile", base, ["--no-gatr_compile"], "base"
    else:       # without --torch_compile the backbone autocast is off too (models._speed): no_autocast differs by compile
        yield "no_compile", [f for f in base if f != "--torch_compile"], [], "no_autocast" if native_bf16 else "base"
    if native_bf16:     # elsewhere the backbone runs in full precision with --backbone_bf16 or without
        yield "no_autocast", base, ["--no-backbone_bf16"], "base"
    if model in ("i2s", "wignerd"):
        yield "freeze_unused", base, ["--no-ddp_find_unused", "--i2s_freeze_unused"], "base"


def _s2_layout(model: str, n_gpus: int):
    """(label, flags added, compare_to, repeat_of, layout, gpus) of series s2-layout-<model>, in the order they run:
    the first runs, then the repeats."""
    if n_gpus < 2:
        raise ValueError(f"series s2-layout-{model} needs several GPUs, not {n_gpus}")
    every, each = [list(range(n_gpus))], [[k] for k in range(n_gpus)]
    yield "base", [], "base", None, "ddp", every
    yield "solo", SOLO, "base", None, "solo", each
    yield "solo_alone", SOLO, None, None, "solo", [[0]]          # read by hand against solo's processes
    yield "base_r", [], "base", "base", "ddp", every
    yield "solo_r", SOLO, "base", "solo", "solo", each


def _s2_options(model: str, n_gpus: int, native_bf16: bool, layout: str, options: tuple):
    """(label, flags added, compare_to, repeat_of, layout, gpus) of series s2-options-<model>, in the order they run:
    ref and the options in the order given, then their repeats in the same order; ValueError naming an option that is
    unknown, given twice, does not apply here, or is read against an option not in `options`."""
    if not options:
        raise ValueError(f"series s2-options-{model} needs options (of {', '.join(OPTIONS)})")
    for name in options:
        if name not in OPTIONS:
            raise ValueError(f"unknown option {name!r}; one of {', '.join(OPTIONS)}")
        if options.count(name) > 1:
            raise ValueError(f"option {name!r} is given twice")
        if not OPTIONS[name]["applies"](model, native_bf16, layout, n_gpus):
            raise ValueError(f"option {name!r} does not apply to {model} in layout {layout} on {n_gpus} GPU(s) "
                             f"{'with' if native_bf16 else 'without'} native bf16")
        against = OPTIONS[name]["compare_to"]
        if against != "ref" and against not in options:
            raise ValueError(f"option {name!r} is read against {against!r}, which must be in the same list")
    gpus = [[k] for k in range(n_gpus)] if layout == "solo" else [list(range(n_gpus))]
    ref = SOLO if layout == "solo" else []
    first = [("ref", ref, "ref"), *((name, [*ref, *OPTIONS[name]["flags"]], OPTIONS[name]["compare_to"])
                                    for name in options)]
    for label, change, compare_to in first:
        yield label, change, compare_to, None, layout, gpus
    for label, change, compare_to in first:
        yield f"{label}_r", change, compare_to, label, layout, gpus


def _model_of(series: str, prefix: str):
    """The model of series <prefix><model>; None when `series` is not one."""
    model = series[len(prefix):] if series.startswith(prefix) else None
    return model if model in MODELS else None


def default_workers(n_cpus: int, n_gpus: int) -> int:
    """DataLoader workers per rank as stage 1's kernels ran them (make_sym_kernel's RUN cell)."""
    return max(2, min(6, (n_cpus - 2) // n_gpus))


def configs(series: str, n_gpus: int, steps: int, images: int, workers: int, timing_every: int = EVERY,
            native_bf16: bool = True, layout: str = "ddp", options=()) -> list[dict]:
    """The configurations of `series` ({label, model, flags, compare_to, repeat_of, layout, gpus}); the flags are
    those of `python -m pose3d` without the paths, the platform and the run name, and `gpus` holds one list of GPU
    numbers a process (ddp: one list with all of them). A configuration that does not set the DataLoader workers
    itself runs with `workers` per rank or process (one_gpu too: the same count per rank as base), so workers<workers>
    repeats base. `native_bf16`: whether the GPUs compute bf16 natively (no_autocast only then; fp16 only without).
    `layout` and `options` (OPTIONS) are those of series s2-options-<model>: ValueError for options or a layout other
    than ddp with another series, and for an option that does not apply (_s2_options)."""
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}; one of {LAYOUTS}")
    options = tuple(options)
    if series in SERIES and not series.startswith("s2-options-"):
        if options:
            raise ValueError(f"options are for series s2-options-<model>, not {series}")
        if layout != "ddp":
            raise ValueError(f"a layout other than ddp is for series s2-options-<model>, not {series}")
    bench = [*BENCH, "--bench_steps", str(steps), "--bench_eval_images", str(images)]
    bench[bench.index("--step_timing") + 1] = str(timing_every)
    every = [list(range(n_gpus))]
    if series == "d1":
        rows = [(model, "base", recipe(model), [], "base", None, "ddp", every) for model in MODELS]
    elif model := _model_of(series, "d2-"):
        rows = [(model, label, flags, change, compare_to, "base" if label == f"workers{workers}" else None, "ddp",
                 every) for label, flags, change, compare_to in _d2(model, n_gpus, native_bf16)]
    elif model := _model_of(series, "s2-layout-"):
        rows = [(model, label, recipe(model), *rest) for label, *rest in _s2_layout(model, n_gpus)]
    elif model := _model_of(series, "s2-options-"):
        rows = [(model, label, recipe(model), *rest)
                for label, *rest in _s2_options(model, n_gpus, native_bf16, layout, options)]
    elif series == "synthetic":
        rows = []
    else:
        raise ValueError(f"unknown series {series!r}; one of {SERIES}")
    stage2 = series.startswith("s2-")
    return [dict(label=label, model=model,
                 flags=[*flags, *bench, *(NO_EVAL if stage2 and model == "gatr_cos" else []),
                        *([] if "--num_workers" in change else ["--num_workers", str(workers)]), *change],
                 compare_to=compare_to, repeat_of=repeat_of, layout=kind, gpus=gpus)
            for model, label, flags, change, compare_to, repeat_of, kind, gpus in rows]


def native_bf16() -> bool:
    """Whether this machine's GPU computes bf16 natively, by the models' own test (sm_80 on); False on the CPU."""
    from pose3d.models.clifford_flow import _native_bf16
    return torch.cuda.is_available() and _native_bf16(torch.device("cuda"))


def warm(root: str) -> dict:
    """Read the dataset files of `root` once, sequentially in chunks, so that they sit in the page cache; {files,
    bytes, seconds}. A missing file raises FileNotFoundError naming it."""
    start = time.monotonic()
    total = 0
    for name in WARM_FILES:
        with open(os.path.join(root, name), "rb") as f:
            while chunk := f.read(WARM_CHUNK):
                total += len(chunk)
    return dict(files=len(WARM_FILES), bytes=total, seconds=time.monotonic() - start)


def host(native: bool, warm_s=None) -> dict:
    """The hardware and the code the bench runs on, stored on every entry of bench.json; `native`: native_bf16(),
    `warm_s`: the seconds of `warm`, None when it did not run."""
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return dict(n_gpus=len(gpus), gpus=gpus, n_cpus=os.cpu_count(), torch=torch.__version__, native_bf16=native,
                commit=os.environ.get("POSE3D_COMMIT") or None, warm_s=warm_s)


def parse_log(text: str) -> dict:
    """The timing lines of a configuration's log (pose3d/engine/timing.py) and dynamo's recompilations."""
    rows = {tag: [] for tag in TAGS}
    for line in text.splitlines():
        parsed = parse_line(line)
        if parsed:
            rows[parsed[0]].append(parsed[1])
    return dict(startup=rows["STARTUP"][-1] if rows["STARTUP"] else None, epochs=rows["STEP_TIMING"],
                evals=rows["EVAL_TIMING"], compiled=rows["COMPILED"], epoch_times=rows["EPOCH_TIMING"],
                metrics=rows["EPOCH_METRICS"], recompiles=text.count(RECOMPILED), hit_recompile_limit=LIMIT_HIT in text)


def _number(row: dict, key: str):
    """row[key] when it is a finite number; None when it is missing, not finite, or not a number (a rank's output
    glued onto the line)."""
    value = row.get(key)
    return value if isinstance(value, float) and math.isfinite(value) else None


def summary(parsed: dict) -> dict:
    """The numbers of the BENCH line (None: not measured)."""
    second = next((row for row in parsed["epochs"] if _number(row, "epoch") == 2), {})
    one = [row for row in parsed["evals"] if _number(row, "n_samples") == 1]
    many = [row for row in parsed["evals"] if (_number(row, "n_samples") or 0) > 1]
    numbers = {"step_ms": _number(second, "plain_ms"),
               **{f"{part}_ms": _number(second, f"{part}_ms") for part in STEP_PARTS},
               "mem_mb": _number(second, "mem_mb")}
    numbers["eval_ms_per_img"] = _number(one[-1], "ms_per_img") if one else None
    numbers["final_ms_per_img"] = _number(many[-1], "ms_per_img") if many else None
    numbers["start_s"] = _number(parsed["startup"] or {}, "first_step")
    return numbers


def mean_numbers(per_proc: list[dict]) -> dict:
    """`bench` of a configuration: each number's mean over the processes that have it (None where none has)."""
    means = {}
    for key in per_proc[0]:
        values = [numbers[key] for numbers in per_proc if numbers[key] is not None]
        means[key] = sum(values) / len(values) if values else None
    return means


def img_s(per_proc: list[dict], batch: int = BATCH):
    """Training images a second of a configuration: each process steps through `batch` images (its --batch_size, the
    global batch) every step_ms, summed over the processes; None when one has no step_ms."""
    steps = [numbers["step_ms"] for numbers in per_proc]
    if not steps or any(step is None or step <= 0 for step in steps):
        return None
    return sum(batch * 1000 / step for step in steps)


def _group_rc(results: list[tuple]):
    """The rc of a configuration's processes: the failed one's (the first nonzero one not stopped for another's
    failure), else 0."""
    failed = [(rc, error) for rc, error, _, _ in results if rc != 0]
    own = [rc for rc, error in failed if not (error or "").startswith(STOPPED)]
    return (own or [rc for rc, _ in failed] or [0])[0]


def _group_error(procs: list, results: list[tuple]):
    """The processes' errors, under solo each after proc=<k>:; None when none has one."""
    errors = [error if k is None else f"proc={k}: {error}" for k, (_, error, _, _) in zip(procs, results) if error]
    return "\n".join(errors) or None


def _shown(value) -> str:
    if value is None:
        return "nan"
    return f"{value:.3f}" if isinstance(value, (int, float)) else str(value)


def bench_line(model: str, label: str, numbers: dict) -> str:
    """The BENCH line; never raises (a value that is not a number is shown as it is)."""
    return " ".join([f"BENCH model={model} label={label}",
                     *(f"{key}={_shown(value)}" for key, value in numbers.items())])


def environment(out, n_gpus: int, preload_dir: str) -> dict:
    """The training process's environment in the kernels (make_sym_kernel's RUN cell) plus TORCH_LOGS=recompiles and
    the bench's preload directory; `n_gpus` is the machine's (a process of solo too). `run_group` sets POSE3D_T0
    when it starts each process."""
    env = dict(os.environ)
    env.update(WANDB_MODE="offline", PACKED_MMAP="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               OMP_NUM_THREADS=str(max(1, (os.cpu_count() or 1) // n_gpus)), PYTHONUNBUFFERED="1",
               POSE3D_OUT_DIR=str(out), TORCH_LOGS="recompiles", POSE3D_PRELOAD_DIR=preload_dir)
    return env


def processes(config: dict) -> list:
    """The processes of `config`: [None] under ddp (one process on the GPUs the bench sees); under solo the index k
    of each of its GPU lists (process k sees gpus[k] alone)."""
    return [None] if config["layout"] == "ddp" else list(range(len(config["gpus"])))


def _suffix(proc) -> str:
    """What process `proc` adds to its run name, log and preload directory."""
    return "" if proc is None else f"_p{proc}"


def command(config: dict, root, extra=(), proc=None) -> list[str]:
    """`python -m pose3d` of process `proc` of `config` (None: its one process under ddp)."""
    return [*TRAINER, "--path_to_datasets=/tmp", "--platform=kaggle",
            f"--run_name=bench_{config['label']}{_suffix(proc)}", f"--highsym_dir={root}", *config["flags"], *extra]


def visible(config: dict, proc: int) -> str:
    """CUDA_VISIBLE_DEVICES of process `proc` of a solo configuration."""
    return ",".join(map(str, config["gpus"][proc]))


def shell_line(config: dict, root, extra, proc) -> str:
    """The command of process `proc` as --dry_run prints it; under solo after its CUDA_VISIBLE_DEVICES."""
    line = " ".join(command(config, root, extra, proc))
    return line if proc is None else f"CUDA_VISIBLE_DEVICES={visible(config, proc)} {line}"


def bench_jobs(config: dict, root, out: Path, extra, n_gpus: int, preload: str) -> list[dict]:
    """The run_group jobs of `config`, one a process. Process k of solo sees its GPUs alone and has its own preload
    directory (<preload>_p<k>), run name and log."""
    group, name = [], f"model={config['model']} label={config['label']}"
    for k in processes(config):
        env = environment(out, n_gpus, preload + _suffix(k))
        if k is not None:
            env["CUDA_VISIBLE_DEVICES"] = visible(config, k)
        group.append(dict(cmd=command(config, root, extra, k), env=env,
                          log=out / f"bench_{config['model']}_{config['label']}{_suffix(k)}.log",
                          what=name if k is None else f"{name} proc={k}"))
    return group


def preload_base(need: int = SHM_FREE) -> str:
    """/dev/shm when it exists and has `need` bytes free, else the temporary directory."""
    if os.path.isdir(SHM) and shutil.disk_usage(SHM).free >= need:
        return SHM
    return tempfile.gettempdir()


def own_preload_dir(need: int = SHM_FREE) -> str:
    """The bench's preload directory (--highsym_preload gpu writes 4.9 GB there on the real dataset, a copy a
    process), in a base with `need` bytes free."""
    return os.path.join(preload_base(need), f"{PRELOAD}{os.getpid()}")


def remove_preload(path: str) -> None:
    """Remove the bench's preload directory `path`, and nothing else."""
    if os.path.exists(path):
        shutil.rmtree(path, ignore_errors=True)
        print(f"removed {path}", flush=True)


def _become_subreaper() -> bool:
    """Make the bench the child subreaper of its subtree: the ranks a dead torchrun agent orphans become its children,
    so it can find them. Only a warning where prctl is missing."""
    return _subreaper(1, "WARNING: not a child subreaper ({}); ranks orphaned by a configuration are not found")


def _subreaper(flag: int, warning: str) -> bool:
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(PR_SET_CHILD_SUBREAPER, flag, 0, 0, 0) == 0:
            return True
        reason = os.strerror(ctypes.get_errno())
    except (OSError, AttributeError) as e:
        reason = f"{type(e).__name__}: {e}"
    print(warning.format(reason), flush=True)
    return False


def _tree(pid: int) -> list[int]:
    """`pid` and every process below it (Linux /proc). torchrun starts its ranks in sessions of their own, so the
    configuration's process group does not hold them."""
    children = {}
    for stat in glob.glob("/proc/[0-9]*/stat"):
        try:
            with open(stat) as f:
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])       # after "pid (comm)": state, ppid, ...
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(stat.split("/")[2]))
    tree, todo = [], [pid]
    while todo:
        tree.append(todo.pop())
        todo += children.get(tree[-1], [])
    return tree


def _below_bench(before: set) -> list[int]:
    """The processes below the bench that were not there before the configuration started (the followers are
    threads of the bench: no process of their own)."""
    return [p for p in _tree(os.getpid())[1:] if p not in before]


def _kill(pids) -> None:
    for p in pids:
        with contextlib.suppress(ProcessLookupError):
            os.kill(p, signal.SIGKILL)


def _ended(pid: int) -> bool:
    """Whether `pid` is gone or a zombie (its memory, the GPUs' included, released); a zombie is reaped when it is the
    bench's own child."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            state = f.read().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return True
    if state != "Z":
        return False
    with contextlib.suppress(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)
    return True


def _stop(pids, wait: float | None = None) -> list[int]:
    """SIGKILL `pids` and wait up to `wait` seconds (STOP_WAIT) until each is gone or a zombie; the ones still
    running."""
    _kill(pids)
    deadline = time.monotonic() + (STOP_WAIT if wait is None else wait)
    pending = [p for p in pids if not _ended(p)]
    while pending and time.monotonic() < deadline:
        time.sleep(0.2)
        pending = [p for p in pending if not _ended(p)]
    return pending


def _echoed(line: str) -> bool:
    words = line.split(maxsplit=1)
    return bool(words) and words[0] in ECHOED or LIMIT_HIT in line


def _wait_all(procs: list, wait: float) -> list:
    """The rc of each of the (killed) `procs`, waiting `wait` seconds in all; None for one still running then (a
    process in uninterruptible sleep, a stuck CUDA call say, does not die of SIGKILL until it wakes)."""
    deadline, rcs = time.monotonic() + wait, []
    for proc in procs:
        try:
            rcs.append(proc.wait(timeout=max(0.0, deadline - time.monotonic())))
        except subprocess.TimeoutExpired:
            rcs.append(None)
    return rcs


def _say(line: str) -> None:
    """Print `line` in one write, then flush: the followers of a group print from several threads."""
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _follow(path, offset: int, stop: threading.Event) -> None:
    """Print the lines of `path` worth echoing as they are written, from `offset` until `stop` and the end of file."""
    rest = ""
    with open(path, errors="replace") as f:
        f.seek(offset)
        while True:
            chunk = f.read()
            if chunk:
                *lines, rest = (rest + chunk).split("\n")
                for line in lines:
                    if _echoed(line):
                        _say(line)
            elif stop.is_set():
                if rest and _echoed(rest):
                    _say(rest)
                return
            else:
                time.sleep(0.5)


def run_group(jobs: list[dict], timeout: float, fail_fast: bool = True) -> list[tuple]:
    """Run the jobs (dict(cmd, env, log, what)) at once from REPO, each with its output in its log and its
    POSE3D_T0 the moment it is started (STARTUP counts from there), echoing their timing lines; (rc, error, wall_s,
    the log's text) of each, in their order. rc is None when it did not start (or was given up, below), error None
    when it ended with rc 0; wall_s runs from its start to its end. After `timeout` seconds every process still
    running is killed with its whole tree (error `timeout after <timeout> s`). With `fail_fast`, once one fails (a
    nonzero rc, or it did not start) the others are killed with their trees (error `stopped: <its what> failed`);
    without, they run to their end. A killed process still running STOP_WAIT seconds later is given up: rc None,
    its error says so, its pid is printed (BENCH_LEFTOVER <the jobs' whats> still running after ..). Afterwards
    whatever the group left below the bench is killed and waited for (BENCH_LEFTOVER <the jobs' whats> killed=<n>).
    An error of the bench itself while the group starts or runs (a later Popen failing, say) kills everything the
    group started, then is raised."""
    start = time.monotonic()
    before = set(_tree(os.getpid()))
    n = len(jobs)
    procs, rcs, reasons, starts, ends = [None] * n, [None] * n, [None] * n, [None] * n, [None] * n
    stop, echoes, killed = threading.Event(), [], []
    with contextlib.ExitStack() as logs:
        files = [logs.enter_context(open(job["log"], "w")) for job in jobs]        # all of them before any start
        for f, job in zip(files, jobs):
            f.write(" ".join(job["cmd"]) + "\n")
            f.flush()
        try:
            for i, (f, job) in enumerate(zip(files, jobs)):
                starts[i] = time.monotonic()
                try:
                    procs[i] = subprocess.Popen(job["cmd"], stdout=f, stderr=subprocess.STDOUT,
                                                stdin=subprocess.DEVNULL, cwd=REPO, start_new_session=True,
                                                env={**job["env"], "POSE3D_T0": str(time.time())})
                except OSError as e:
                    reasons[i], ends[i] = f"{type(e).__name__}: {e}", time.monotonic()
                    continue
                echoes.append(threading.Thread(target=_follow, args=(job["log"], f.tell(), stop), daemon=True))
                echoes[-1].start()
            failed = next((i for i in range(n) if procs[i] is None), None)
            running = [i for i in range(n) if procs[i] is not None]
            while running:
                for i in running:
                    rcs[i] = procs[i].poll()
                    if rcs[i] is not None:
                        ends[i] = time.monotonic()
                        if rcs[i] != 0 and failed is None:
                            failed = i
                running = [i for i in running if rcs[i] is None]
                if not running:
                    break
                if fail_fast and failed is not None:
                    reason = f"{STOPPED}{jobs[failed]['what']} failed"
                    victims = [p for i in running for p in _tree(procs[i].pid)]     # torchrun's ranks are in it
                elif time.monotonic() - start >= timeout:
                    reason = f"timeout after {timeout:g} s"
                    victims = _below_bench(before)                                  # every tree
                else:
                    time.sleep(POLL)
                    continue
                _kill(victims)
                killed += victims
                for i, rc in zip(running, _wait_all([procs[i] for i in running], STOP_WAIT)):
                    rcs[i], ends[i] = rc, time.monotonic()
                    reasons[i] = reason if rc is not None else f"{reason}; still running {STOP_WAIT:g} s after SIGKILL"
                break
        except BaseException:           # a later start failed, say: what started must not outlive the snapshot `before`
            victims = _below_bench(before)
            _kill(victims)
            _wait_all([proc for proc in procs if proc is not None], STOP_WAIT)
            _stop(victims)
            raise
        finally:
            stop.set()
            for echo in echoes:
                echo.join()
    # Still running below the bench (zombies are reaped here, not reported): e.g. the ranks of an agent that died.
    what = ", ".join(job["what"] for job in jobs)
    left = [p for p in _below_bench(before) if p not in killed and not _ended(p)]
    if left:
        print(f"BENCH_LEFTOVER {what} killed={len(left)} pids={','.join(map(str, left))}", flush=True)
    stuck = _stop(sorted(set(killed) | set(left)))
    if stuck:
        print(f"BENCH_LEFTOVER {what} still running after {STOP_WAIT:g} s: pids={','.join(map(str, stuck))}",
              flush=True)
    results = []
    for i, job in enumerate(jobs):
        wall = ends[i] - starts[i]
        if procs[i] is None:
            results.append((None, reasons[i], wall, ""))
            continue
        text = Path(job["log"]).read_text(errors="replace")
        error = None
        if rcs[i] != 0:
            lines = [line for line in text.splitlines() if line.strip()][-TAIL:]
            error = f"{reasons[i] or f'exit code {rcs[i]}'}; last lines:\n" + "\n".join(lines)
        results.append((rcs[i], error, wall, text))
    return results


def run(cmd: list[str], env: dict, log: Path, timeout: float, what: str = ""):
    """run_group of the one job (cmd, env, log, what): its (rc, error, wall_s, the log's text)."""
    return run_group([dict(cmd=cmd, env=env, log=log, what=what)], timeout)[0]


def _save(path: Path, rows: list) -> None:
    """Rewrite bench.json (or accept.json) whole (a kernel killed by its time limit keeps the configurations already
    done)."""
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(_finite(rows), indent=1, allow_nan=False))
    os.replace(partial, path)


def _finite(value):
    """`value` with every non-finite float (a measured nan or inf) replaced by None, at any depth."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def _flag(flags: list[str], name: str):
    """The value of the last `name` in `flags` (the one that wins), None without one."""
    values = [flags[i + 1] for i, flag in enumerate(flags[:-1]) if flag == name]
    return values[-1] if values else None


def run_series(configs_: list[dict], root, out: Path, extra, timeout: float, n_gpus: int, rows: list,
               host_: dict, show_img_s: bool = False) -> None:
    """Run each configuration, appending its row to `rows` and rewriting bench.json after it. The preload base must
    hold a copy for every process of the largest group. `show_img_s`: end the BENCH line with img_s (stage 2)."""
    preload = own_preload_dir(SHM_FREE * max((len(processes(c)) for c in configs_), default=1))
    for c in configs_:
        what = f"model={c['model']} label={c['label']}"
        flags = [*c["flags"], *extra]
        procs = processes(c)
        row = dict(label=c["label"], model=c["model"], compare_to=c["compare_to"], repeat_of=c["repeat_of"],
                   layout=c["layout"], procs=len(procs), flags=flags, workers=None, rc=None, wall_s=None, error=None,
                   host=host_)
        try:
            workers = _flag(flags, "--num_workers")
            row["workers"] = int(workers) if workers is not None else None
            for k in procs:
                print(f"=== {c['model']} {c['label']}{'' if k is None else f' p{k}'}: {shell_line(c, root, extra, k)}",
                      flush=True)
            results = run_group(bench_jobs(c, root, out, extra, n_gpus, preload), timeout, fail_fast=True)
            row.update(rc=_group_rc(results), wall_s=round(max(wall for _, _, wall, _ in results), 1),
                       error=_group_error(procs, results))
            parsed = parse_log(results[0][3])
            row.update(parsed)
            per_proc = [summary(parsed), *(summary(parse_log(text)) for _, _, _, text in results[1:])]
            throughput = img_s(per_proc, int(_flag(flags, "--batch_size") or BATCH)) if row["rc"] == 0 else None
            row.update(bench=mean_numbers(per_proc), per_proc=per_proc, img_s=throughput,
                       mem_mb=max((p["mem_mb"] for p in per_proc if p["mem_mb"] is not None), default=None))
            shown = {**row["bench"], "img_s": throughput} if show_img_s else row["bench"]
            print(bench_line(c["model"], c["label"], shown), flush=True)
        except Exception:                       # the bench's own error: recorded like a failure, the series goes on
            last = traceback.format_exc().strip().splitlines()[-1]
            row["error"] = (row["error"] + "\n" if row["error"] else "") + f"bench error: {last}"
        finally:
            for k in procs:
                remove_preload(preload + _suffix(k))
        rows.append(row)
        _save(out / "bench.json", rows)
        if row["error"]:
            _failed(f"{what} rc={row['rc']}", row["error"])


def _failed(what: str, error: str) -> None:
    """BENCH_FAILED and the error, its log lines indented: never taken for the timing lines they may hold."""
    print(f"BENCH_FAILED {what}: " + error.replace("\n", "\n    | "), flush=True)


def _img_s_of(row):
    """The img_s of a bench.json row when the run ended with rc 0, did not hit dynamo's recompile limit (from there
    on it ran eager: not the configuration its label names) and measured one; else None."""
    if row is None or row.get("rc") != 0 or row.get("hit_recompile_limit"):
        return None
    value = row.get("img_s")
    numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
    return value if numeric and math.isfinite(value) and value > 0 else None


def acceptance(rows: list[dict]) -> list[dict]:
    """The verdict of the acceptance rule (the module's docstring) for each label X of the bench.json `rows` that is
    read against another label C (compare_to neither None nor X), in the order of the rows: dict(model, option=X,
    against=C, gain, noise, verdict, img_s={X: [run, repeat], C: [run, repeat]}). A missing run, a failed one, one that
    hit dynamo's recompile limit or one without img_s gives `not measured` (gain and noise None)."""
    runs = {(r.get("model"), r.get("label")): r for r in rows}
    repeats = {(r.get("model"), r["repeat_of"]): r for r in rows if r.get("repeat_of")}
    judged = {}
    for r in rows:
        x, against = r.get("repeat_of") or r.get("label"), r.get("compare_to")
        if against is not None and against != x:
            judged.setdefault((r.get("model"), x), against)
    verdicts = []
    for (model, x), against in judged.items():
        img = {label: [_img_s_of(runs.get((model, label))), _img_s_of(repeats.get((model, label)))]
               for label in (x, against)}
        if None in img[x] + img[against]:
            gain = noise = None
            verdict = "not measured"
        else:
            t_x, t_c = [1 / v for v in img[x]], [1 / v for v in img[against]]
            mean_x, mean_c = sum(t_x) / 2, sum(t_c) / 2
            gain = 1 - mean_x / mean_c
            noise = max(abs(t_x[0] - t_x[1]) / mean_x, abs(t_c[0] - t_c[1]) / mean_c)
            verdict = "accept" if gain >= ACCEPT_GAIN and gain > noise else "reject"
        verdicts.append(dict(model=model, option=x, against=against, gain=gain, noise=noise, verdict=verdict,
                             img_s=img))
    return verdicts


def accept_line(verdict: dict) -> str:
    return (f"ACCEPT model={verdict['model']} option={verdict['option']} against={verdict['against']} "
            f"gain={_shown(verdict['gain'])} noise={_shown(verdict['noise'])} "
            f"verdict={verdict['verdict'].replace(' ', '_')}")           # one word a value: not_measured


def report_acceptance(rows: list[dict], out: Path) -> None:
    """The ACCEPT lines of a stage-2 series and <out>/accept.json."""
    verdicts = acceptance(rows)
    for verdict in verdicts:
        print(accept_line(verdict), flush=True)
    _save(out / "accept.json", verdicts)


def run_synthetic(out: Path, timeout: float, rows: list, host_: dict) -> None:
    """scripts/time_models.py on synthetic batches, with make_sym_kernel's `timing` environment."""
    cmd = [*SYNTHETIC, *SYNTHETIC_ARGS]
    print(f"=== synthetic: {' '.join(cmd)}", flush=True)
    rc, error, wall, text = run(cmd, {**os.environ, "PYTHONUNBUFFERED": "1"}, out / "bench_synthetic.log", timeout,
                                "label=synthetic")
    lines = text.splitlines()
    timed = [parse_line(line, ("TIMING",)) for line in lines]
    rows.append(dict(label="synthetic", model=None, flags=SYNTHETIC_ARGS, rc=rc, wall_s=round(wall, 1), error=error,
                     host=host_, synthetic=[fields for _, fields in filter(None, timed)],
                     synthetic_failed=[line for line in lines if line.startswith("TIMING_FAILED ")]))
    _save(out / "bench.json", rows)
    if error:
        _failed(f"label=synthetic rc={rc}", error)


def _compare(plain: list, fast: list, device) -> tuple[bool, float]:
    """(equal, largest absolute difference) of two lists of batch dicts, each plain batch moved to `device` first."""
    if len(plain) != len(fast):
        return False, math.inf
    equal, diff = True, 0.0
    for x, y in zip(plain, fast):
        if set(x) != set(y):
            return False, math.inf
        for key, value in x.items():
            a, b = value.to(device), y[key]
            if a.shape != b.shape:
                return False, math.inf
            equal = equal and a.dtype == b.dtype and torch.equal(a, b)
            if a.numel():
                diff = max(diff, (a.double() - b.double()).abs().max().item())
    return equal, diff


def check_preload(root, extra=(), train_batches: int = 20, seed: int = 0) -> str:
    """The PRELOAD_EQUAL line: the plain loaders against the --highsym_preload gpu ones on this device."""
    from pose3d.config import parse_args
    from pose3d.datasets.pascal import create_dataloaders

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flags = ["--path_to_datasets=/tmp", "--dataset", "pascal_highsym", f"--highsym_dir={root}", "--no-ddp",
             "--batch_size", str(BATCH), "--bench_eval_images", "64", *extra]
    plain, fast = parse_args(flags), parse_args([*flags, "--highsym_preload", "gpu"])
    plain.device = fast.device = device
    preload, previous = own_preload_dir(), os.environ.get("POSE3D_PRELOAD_DIR")
    os.environ["POSE3D_PRELOAD_DIR"] = preload           # datasets/highsym_gpu.preload_dir writes here
    try:
        loaders = create_dataloaders(plain), create_dataloaders(fast)
        counts, equal, diff = [], True, 0.0
        for which, limit in ((1, None), (0, train_batches)):        # validation (in order), then training (shuffled)
            batches = []
            for path in loaders:
                torch.manual_seed(seed)
                batches.append(list(itertools.islice(path[which], limit)))
            same, largest = _compare(*batches, device)
            counts.append(len(batches[0]))
            equal, diff = equal and same, max(diff, largest)
    finally:
        if previous is None:
            os.environ.pop("POSE3D_PRELOAD_DIR", None)
        else:
            os.environ["POSE3D_PRELOAD_DIR"] = previous
        remove_preload(preload)
    return (f"PRELOAD_EQUAL device={device.type} val_batches={counts[0]} train_batches={counts[1]} equal={equal} "
            f"max_abs_diff={diff:.3g}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--series", choices=SERIES)
    ap.add_argument("--root", help="the dataset directory (index.npy, images.bin)")
    ap.add_argument("--out", type=Path, help="bench.json and the logs")
    ap.add_argument("--steps", type=int, default=STEPS, help="training steps an epoch (--bench_steps)")
    ap.add_argument("--images", type=int, default=IMAGES,
                    help="validation images of each variant (--bench_eval_images)")
    ap.add_argument("--timing_every", type=int, default=EVERY, help="--step_timing")
    ap.add_argument("--layout", choices=LAYOUTS, default="ddp", help="series s2-options-<model>: the layout of ref")
    ap.add_argument("--options", nargs="+", default=[], metavar="OPTION",
                    help=f"series s2-options-<model>: the options measured on top of ref, of {', '.join(OPTIONS)}")
    ap.add_argument("--only", nargs="+", metavar="NAME", help="keep the configurations with this label or model")
    ap.add_argument("--timeout", type=float, default=TIMEOUT, help="seconds a configuration may run")
    ap.add_argument("--synthetic", action="store_true", help="then scripts/time_models.py")
    ap.add_argument("--dry_run", action="store_true", help="print the commands only")
    ap.add_argument("--check_preload", action="store_true", help="compare the two data paths instead of a series")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="flags appended to every configuration (they win over it); the last option")
    a = ap.parse_args(argv)
    if a.root:
        a.root = os.path.abspath(a.root)                    # the configurations run from REPO

    if a.check_preload:
        if not a.root:
            ap.error("--check_preload needs --root")
        print(check_preload(a.root, a.extra), flush=True)
        return 0
    if not a.series or not a.out:
        ap.error("a series needs --series and --out")
    if a.series != "synthetic" and not a.root:
        ap.error(f"series {a.series} needs --root")
    n_gpus = max(1, torch.cuda.device_count())
    workers = default_workers(os.cpu_count() or 1, n_gpus)
    native = native_bf16()
    try:
        todo = configs(a.series, n_gpus, a.steps, a.images, workers, a.timing_every, native_bf16=native,
                       layout=a.layout, options=a.options)
    except ValueError as e:                     # an option that does not apply here, s2-layout on one GPU, ...
        ap.error(str(e))
    if a.only:
        todo = [c for c in todo if c["label"] in a.only or c["model"] in a.only]
        if not todo:
            ap.error(f"--only {' '.join(a.only)} keeps no configuration of series {a.series}")
    synthetic = a.synthetic or a.series == "synthetic"
    if a.dry_run:
        for c in todo:
            for k in processes(c):
                print(shell_line(c, a.root, a.extra, k))
        if synthetic:
            print(" ".join([*SYNTHETIC, *SYNTHETIC_ARGS]))
        return 0

    a.out.mkdir(parents=True, exist_ok=True)
    warm_s = None
    if todo:
        try:
            warmed = warm(a.root)
            warm_s = round(warmed["seconds"], 3)
            print(f"WARM files={warmed['files']} bytes={warmed['bytes']} seconds={warm_s:.3f}", flush=True)
        except Exception as e:                  # the series goes on, cold
            print(f"WARM failed: {type(e).__name__}: {e}", flush=True)
    facts = host(native, warm_s)
    print(f"highsym_bench: series {a.series}, {len(todo)} configurations, {n_gpus} GPU(s), {workers} workers per rank, "
          f"root {a.root}, out {a.out}", flush=True)
    subreaper = _become_subreaper()
    try:
        rows = []
        run_series(todo, a.root, a.out, a.extra, a.timeout, n_gpus, rows, facts, show_img_s=a.series.startswith("s2-"))
        if a.series.startswith("s2-"):
            report_acceptance(rows, a.out)
        if synthetic:
            run_synthetic(a.out, a.timeout, rows, facts)
    finally:
        if subreaper:                                       # leave a caller's process (a test) as it was
            _subreaper(0, "WARNING: could not stop being a child subreaper ({})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
