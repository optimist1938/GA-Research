"""Short timed runs of the real trainer on high-symmetry-PASCAL3D+: the diagnosis series of the speed work.

    python scripts/highsym_bench.py --series d1 --root <dataset> --out DIR [--steps 150] [--images 128] [--only dit]
    python scripts/highsym_bench.py --check_preload --root <dataset>

A configuration is one `python -u -m pose3d ...` subprocess: a recipe of scripts/sym_recipes.py on --dataset
pascal_highsym, two epochs cut at --steps steps, both evaluated on the first --images images of each variant (and the
final evaluation), with --step_timing (pose3d/engine/timing.py) and TORCH_LOGS=recompiles. Its output goes to
<out>/bench_<model>_<label>.log and only the timing lines are echoed. A failure or a timeout (the whole process tree
is killed) is recorded in `rc` and `error` and the series goes on; the preload directories a configuration leaves
behind are removed. After every configuration <out>/bench.json is rewritten: one dict per configuration (label,
model, flags, rc, wall_s, error, the fields of parse_log, and `bench`: the numbers of the line

    BENCH model=dit label=base step_ms=.. data_ms=.. to_gpu_ms=.. backbone_ms=.. head_ms=.. backward_ms=.. optim_ms=.. other_ms=.. eval_ms_per_img=.. final_ms_per_img=.. start_s=..

printed after it). step_ms is plain_ms of the second epoch's STEP_TIMING (its unsynchronised steps) and the parts are
from that line; eval_ms_per_img is ms_per_img of the last one-sample evaluation, final_ms_per_img of the
multi-sample one; start_s is STARTUP's first_step. Not measured: nan in the line, null in bench.json.

series
  d1           the recipe (`base`) of each of the four models
  d2-<model>   one change at a time against the recipe: base, preload_gpu, workers1, workers2, workers8, one_gpu and
               no_syncbn (several GPUs only), no_compile, no_autocast, freeze_unused (i2s and wignerd only)
  synthetic    no trainer run, scripts/time_models.py alone (what --synthetic adds after a series)

--synthetic stores the TIMING lines of scripts/time_models.py in a last entry (label `synthetic`, key `synthetic`).

--check_preload: no series. The plain loaders and the --highsym_preload gpu ones of --root, on this device (CUDA when
available), with --bench_eval_images 64: the validation batches and the first 20 training batches (the same seed
before each path) are compared after the plain batch is moved to the device, and one line is printed (exit code 0
either way):

    PRELOAD_EQUAL device=cuda val_batches=2 train_batches=20 equal=True max_abs_diff=0
"""
import argparse
import contextlib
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
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]                  # pose3d/: the trainer runs from here
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
from sym_recipes import MODEL, MODELS, SPEED, TRAIN  # noqa: E402

from pose3d.engine.timing import STEP_PARTS, TAGS, parse_line  # noqa: E402

HIGHSYM_DATA = ["--dataset", "pascal_highsym", "--no-use_warp", "--no-use_synth", "--no-pre_cache"]
BENCH = ["--n_epochs", "2", "--eval_every", "1", "--step_timing", "10"]
STEPS, IMAGES, EVERY, TIMEOUT = 150, 128, 10, 1500
BATCH = int(TRAIN[TRAIN.index("--batch_size") + 1])        # the recipe's global batch
SERIES = ("d1", *(f"d2-{m}" for m in MODELS), "synthetic")
TRAINER = [sys.executable, "-u", "-m", "pose3d"]
SYNTHETIC = [sys.executable, "-u", "scripts/time_models.py"]
SYNTHETIC_ARGS = ["--models", *MODELS, "--steps", "30", "--warmup", "5"]      # make_sym_kernel's `timing` kernel
PRELOAD = "pose3d_highsym_"                                  # prefix of the directories of --highsym_preload gpu
RECOMPILED = "Recompiling function "                         # a TORCH_LOGS=recompiles line
LIMIT_HIT = "torch._dynamo hit config."                      # dynamo gave up recompiling (recompile_limit)
ECHOED = (*TAGS, "TIMING", "TIMING_FAILED")
TAIL = 30                                                    # log lines kept in `error`


def recipe(model: str) -> list[str]:
    """The study's recipe of `model` on high-symmetry-PASCAL3D+ (without paths)."""
    return MODEL[model] + TRAIN + SPEED[model] + HIGHSYM_DATA


def _d2(model: str, n_gpus: int):
    """(label, recipe flags, flags added) of series d2-<model>."""
    base = recipe(model)
    yield "base", base, []
    yield "preload_gpu", base, ["--highsym_preload", "gpu"]
    for k in (1, 2, 8):
        yield f"workers{k}", base, ["--num_workers", str(k)]
    if n_gpus > 1:
        yield "one_gpu", base, ["--num_gpus", "1", "--batch_size", str(BATCH // n_gpus)]    # DDP's batch per GPU
        yield "no_syncbn", base, ["--no-sync_bn"]
    if model == "gatr_cos":
        yield "no_compile", base, ["--no-gatr_compile"]
    else:
        yield "no_compile", [f for f in base if f != "--torch_compile"], []
    yield "no_autocast", base, ["--no-backbone_bf16"]
    if model in ("i2s", "wignerd"):
        yield "freeze_unused", base, ["--no-ddp_find_unused", "--i2s_freeze_unused"]


def configs(series: str, n_gpus: int, steps: int, images: int, timing_every: int = EVERY) -> list[dict]:
    """The configurations of `series` ({label, model, flags}); the flags are those of `python -m pose3d` without the
    paths, the platform and the run name."""
    bench = [*BENCH, "--bench_steps", str(steps), "--bench_eval_images", str(images)]
    bench[bench.index("--step_timing") + 1] = str(timing_every)
    if series == "d1":
        rows = [(model, "base", recipe(model), []) for model in MODELS]
    elif series.startswith("d2-") and series[3:] in MODELS:
        rows = [(series[3:], label, flags, change) for label, flags, change in _d2(series[3:], n_gpus)]
    elif series == "synthetic":
        rows = []
    else:
        raise ValueError(f"unknown series {series!r}; one of {SERIES}")
    return [dict(label=label, model=model, flags=[*flags, *bench, *change]) for model, label, flags, change in rows]


def parse_log(text: str) -> dict:
    """The timing lines of a configuration's log (pose3d/engine/timing.py) and dynamo's recompilations."""
    rows = {tag: [] for tag in TAGS}
    for line in text.splitlines():
        parsed = parse_line(line)
        if parsed:
            rows[parsed[0]].append(parsed[1])
    return dict(startup=rows["STARTUP"][-1] if rows["STARTUP"] else None, epochs=rows["STEP_TIMING"],
                evals=rows["EVAL_TIMING"], compiled=rows["COMPILED"], epoch_times=rows["EPOCH_TIMING"],
                recompiles=text.count(RECOMPILED), hit_recompile_limit=LIMIT_HIT in text)


def summary(parsed: dict) -> dict:
    """The numbers of the BENCH line (None: not measured)."""
    second = next((row for row in parsed["epochs"] if row.get("epoch") == 2), {})
    one = [row for row in parsed["evals"] if row.get("n_samples") == 1]
    many = [row for row in parsed["evals"] if row.get("n_samples", 0) > 1]
    numbers = {"step_ms": second.get("plain_ms"), **{f"{part}_ms": second.get(f"{part}_ms") for part in STEP_PARTS}}
    numbers["eval_ms_per_img"] = one[-1].get("ms_per_img") if one else None
    numbers["final_ms_per_img"] = many[-1].get("ms_per_img") if many else None
    numbers["start_s"] = (parsed["startup"] or {}).get("first_step")
    return numbers


def bench_line(model: str, label: str, numbers: dict) -> str:
    return " ".join([f"BENCH model={model} label={label}",
                     *(f"{key}={'nan' if value is None else f'{value:.3f}'}" for key, value in numbers.items())])


def environment(out, n_gpus: int) -> dict:
    """The training process's environment in the kernels (make_sym_kernel's RUN cell) plus TORCH_LOGS=recompiles.
    POSE3D_T0 is not passed on: each configuration's start-up counts from its own start."""
    env = {key: value for key, value in os.environ.items() if key != "POSE3D_T0"}
    env.update(WANDB_MODE="offline", PACKED_MMAP="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               OMP_NUM_THREADS=str(max(1, (os.cpu_count() or 1) // n_gpus)), PYTHONUNBUFFERED="1",
               POSE3D_OUT_DIR=str(out), TORCH_LOGS="recompiles")
    return env


def command(config: dict, root, extra=()) -> list[str]:
    return [*TRAINER, "--path_to_datasets=/tmp", "--platform=kaggle", f"--run_name=bench_{config['label']}",
            f"--highsym_dir={root}", *config["flags"], *extra]


def preload_parents() -> list[str]:
    """Where --highsym_preload gpu puts its arrays when no directory is given (datasets/highsym_gpu.preload_dir)."""
    return ["/dev/shm", tempfile.gettempdir()]


def remove_preloads() -> None:
    """Remove the preload directories left behind (4.9 GB each on the real dataset)."""
    for parent in preload_parents():
        for path in sorted(glob.glob(os.path.join(parent, PRELOAD + "*"))):
            shutil.rmtree(path, ignore_errors=True)
            print(f"removed {path}", flush=True)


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


def _kill_tree(pid: int) -> None:
    for p in _tree(pid):
        with contextlib.suppress(ProcessLookupError):
            os.kill(p, signal.SIGKILL)


def _echoed(line: str) -> bool:
    words = line.split(maxsplit=1)
    return bool(words) and words[0] in ECHOED or LIMIT_HIT in line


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
                        print(line, flush=True)
            elif stop.is_set():
                if rest and _echoed(rest):
                    print(rest, flush=True)
                return
            else:
                time.sleep(0.5)


def run(cmd: list[str], env: dict, log: Path, timeout: float):
    """Run `cmd` from REPO with its output in `log`, echoing the timing lines; (rc, error, wall_s, the log's text).
    rc is None when it did not start, error None when it ended with rc 0."""
    start = time.monotonic()
    error = None
    with open(log, "w") as f:
        f.write(" ".join(cmd) + "\n")
        f.flush()
        try:
            proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                                    cwd=REPO, start_new_session=True)
        except OSError as e:
            return None, f"{type(e).__name__}: {e}", time.monotonic() - start, ""
        stop = threading.Event()
        echo = threading.Thread(target=_follow, args=(log, f.tell(), stop), daemon=True)
        echo.start()
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_tree(proc.pid)
            rc = proc.wait()
            error = f"timeout after {timeout:g} s"
        stop.set()
        echo.join()
    wall = time.monotonic() - start
    text = log.read_text(errors="replace")
    if rc != 0:
        lines = [line for line in text.splitlines() if line.strip()][-TAIL:]
        error = f"{error or f'exit code {rc}'}; last lines:\n" + "\n".join(lines)
    return rc, error, wall, text


def _save(path: Path, rows: list) -> None:
    """Rewrite bench.json whole (a kernel killed by its time limit keeps the configurations already done)."""
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(rows, indent=1))
    os.replace(partial, path)


def run_series(configs_: list[dict], root, out: Path, extra, timeout: float, n_gpus: int, rows: list) -> None:
    env = environment(out, n_gpus)
    for c in configs_:
        cmd = command(c, root, extra)
        print(f"=== {c['model']} {c['label']}: {' '.join(cmd)}", flush=True)
        rc, error, wall, text = run(cmd, env, out / f"bench_{c['model']}_{c['label']}.log", timeout)
        parsed = parse_log(text)
        rows.append(dict(label=c["label"], model=c["model"], flags=[*c["flags"], *extra], rc=rc,
                         wall_s=round(wall, 1), error=error, **parsed, bench=summary(parsed)))
        _save(out / "bench.json", rows)
        print(bench_line(c["model"], c["label"], rows[-1]["bench"]), flush=True)
        if error:
            _failed(f"model={c['model']} label={c['label']} rc={rc}", error)
        remove_preloads()


def _failed(what: str, error: str) -> None:
    """BENCH_FAILED and the error, its log lines indented: never taken for the timing lines they may hold."""
    print(f"BENCH_FAILED {what}: " + error.replace("\n", "\n    | "), flush=True)


def run_synthetic(out: Path, timeout: float, rows: list) -> None:
    """scripts/time_models.py on synthetic batches, with make_sym_kernel's `timing` environment."""
    cmd = [*SYNTHETIC, *SYNTHETIC_ARGS]
    print(f"=== synthetic: {' '.join(cmd)}", flush=True)
    rc, error, wall, text = run(cmd, {**os.environ, "PYTHONUNBUFFERED": "1"}, out / "bench_synthetic.log", timeout)
    lines = text.splitlines()
    timed = [parse_line(line, ("TIMING",)) for line in lines]
    rows.append(dict(label="synthetic", model=None, flags=SYNTHETIC_ARGS, rc=rc, wall_s=round(wall, 1), error=error,
                     synthetic=[fields for _, fields in filter(None, timed)],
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
        remove_preloads()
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
    todo = configs(a.series, n_gpus, a.steps, a.images, a.timing_every)
    if a.only:
        todo = [c for c in todo if c["label"] in a.only or c["model"] in a.only]
        if not todo:
            ap.error(f"--only {' '.join(a.only)} keeps no configuration of series {a.series}")
    synthetic = a.synthetic or a.series == "synthetic"
    if a.dry_run:
        for c in todo:
            print(" ".join(command(c, a.root, a.extra)))
        if synthetic:
            print(" ".join([*SYNTHETIC, *SYNTHETIC_ARGS]))
        return 0

    a.out.mkdir(parents=True, exist_ok=True)
    print(f"highsym_bench: series {a.series}, {len(todo)} configurations, {n_gpus} GPU(s), root {a.root}, "
          f"out {a.out}", flush=True)
    rows = []
    run_series(todo, a.root, a.out, a.extra, a.timeout, n_gpus, rows)
    if synthetic:
        run_synthetic(a.out, a.timeout, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
