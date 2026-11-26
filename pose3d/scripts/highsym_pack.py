"""Several real trainings at once in one Kaggle session, each on its own GPU(s).

    python scripts/highsym_pack.py --jobs jobs.json --root DIR --out DIR [--timeout S]

jobs.json is a list of {"name": str, "flags": [str], "gpus": [int]}: the trainer's flags of a training (the recipe, the
option under test, --n_epochs, ...) and the GPUs it sees (CUDA_VISIBLE_DEVICES). A name is a file name and a run name
([A-Za-z0-9_-]+); names are distinct, every job's flags set --step_timing above 0 (--step_timing N or =N: the
EPOCH_METRICS lines are printed only then), GPU sets do not overlap, GPU numbers are below the number of GPUs. All is
checked before anything starts (`check_jobs`, which a kernel generator may import too).

Each training is the bench's command (highsym_bench.TRAINER --platform=kaggle --run_name=<name> --highsym_dir=<root>
<flags>) with --num_workers of default_workers unless the flags give one, run by highsym_bench.run_group without
fail_fast: one training failing does not stop the others. Each has its own preload directory
<base>/pose3d_highsym_pack_<pid>_<name> (POSE3D_PRELOAD_DIR); they are removed when the pack ends, and nothing else is.
For the run the pack is a child subreaper, like the bench, so that nothing a training leaves behind outlives it.

<out>/pack.json lists, for each job, dict(name, gpus, flags, rc, wall_s, error, metrics, epochs, epoch_times, startup):
`metrics` are the EPOCH_METRICS rows (epoch, train_loss, val_loss, mre; null for what an epoch did not measure), the
rest is highsym_bench.parse_log's. The log of a job is <out>/pack_<name>.log. Exit code 0 when every rc is 0, else 1.
scripts/highsym_trial.py reads pack.json.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from highsym_bench import (  # noqa: E402
    SHM_FREE, TIMEOUT, TRAINER, _become_subreaper, _save, _subreaper, default_workers, environment,
    parse_log, preload_base, remove_preload, run_group)

NAME = re.compile(r"[A-Za-z0-9_-]+")
PRELOAD = "pose3d_highsym_pack_"                    # + the pack's pid + _<name>: a job's preload directory


def gpu_count() -> int:
    return torch.cuda.device_count()


def step_timing(flags: list[str]):
    """The value of the last --step_timing of `flags` (--step_timing N or --step_timing=N; the one argparse keeps), ""
    for a --step_timing without a value, None without one."""
    value = None
    for i, flag in enumerate(flags):
        if flag == "--step_timing":
            value = flags[i + 1] if i + 1 < len(flags) else ""
        elif flag.startswith("--step_timing="):
            value = flag.partition("=")[2]
    return value


def _above_zero(value) -> bool:
    try:
        return int(value) > 0
    except (TypeError, ValueError):
        return False


def check_jobs(jobs: list[dict], n_gpus: int) -> None:
    """ValueError unless `jobs` is a list of dict(name, flags, gpus) with distinct names ([A-Za-z0-9_-]+), a list of
    strings as flags that set --step_timing above 0 (without it the trainer prints no EPOCH_METRICS line and the trial
    has nothing to judge), and non-empty GPU lists of integers in range(n_gpus) that do not overlap."""
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("the jobs file must be a non-empty list")
    names, used = set(), {}
    for i, j in enumerate(jobs):
        if not isinstance(j, dict):
            raise ValueError(f"job {i} is not an object")
        name = j.get("name")
        if not isinstance(name, str) or not NAME.fullmatch(name):
            raise ValueError(f"job {i}: name {name!r} must match [A-Za-z0-9_-]+")
        if name in names:
            raise ValueError(f"name {name} is used twice")
        names.add(name)
        flags = j.get("flags")
        if not isinstance(flags, list) or not all(isinstance(f, str) for f in flags):
            raise ValueError(f"job {name}: flags must be a list of strings")
        if not _above_zero(step_timing(flags)):
            raise ValueError(f"job {name}: its flags need --step_timing above 0 (the EPOCH_METRICS lines the trial "
                             f"reads), not {step_timing(flags)!r}")
        gpus = j.get("gpus")
        if not isinstance(gpus, list) or not gpus:
            raise ValueError(f"job {name}: gpus must be a non-empty list")
        for g in gpus:
            if not isinstance(g, int) or isinstance(g, bool) or not 0 <= g < n_gpus:
                raise ValueError(f"job {name}: GPU {g!r} is not in range({n_gpus})")
            if g in used:
                raise ValueError(f"GPU {g} is in both {used[g]} and {name}")
            used[g] = name


def pack_jobs(jobs: list[dict], root: str, out: Path, n_gpus: int, base: str) -> list[dict]:
    """The run_group jobs of `jobs`; each has its preload directory under `base`."""
    workers = default_workers(os.cpu_count() or 1, n_gpus)
    group = []
    for j in jobs:
        flags = j["flags"]
        extra = [] if any(f == "--num_workers" or f.startswith("--num_workers=") for f in flags) \
            else ["--num_workers", str(workers)]
        env = environment(out, n_gpus, os.path.join(base, f"{PRELOAD}{os.getpid()}_{j['name']}"))
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, j["gpus"]))
        group.append(dict(
            cmd=[*TRAINER, "--path_to_datasets=/tmp", "--platform=kaggle", f"--run_name={j['name']}",
                 f"--highsym_dir={root}", *flags, *extra],
            env=env, log=out / f"pack_{j['name']}.log", what=j["name"]))
    return group


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=Path, required=True, help="the jobs file")
    ap.add_argument("--root", required=True, help="the dataset directory (index.npy, images.bin)")
    ap.add_argument("--out", type=Path, required=True, help="pack.json and the logs")
    ap.add_argument("--timeout", type=float, default=TIMEOUT, help="seconds the whole pack may run")
    a = ap.parse_args(argv)
    jobs = json.loads(a.jobs.read_text())
    n_gpus = gpu_count()
    check_jobs(jobs, n_gpus)
    root = os.path.abspath(a.root)                  # the trainings run from REPO
    a.out.mkdir(parents=True, exist_ok=True)
    group = pack_jobs(jobs, root, a.out, max(1, n_gpus), preload_base(SHM_FREE * len(jobs)))
    dirs = [g["env"]["POSE3D_PRELOAD_DIR"] for g in group]
    subreaper = _become_subreaper()
    try:
        results = run_group(group, a.timeout, fail_fast=False)
    finally:
        if subreaper:
            _subreaper(0, "WARNING: could not stop being a child subreaper ({})")
        for d in dirs:
            remove_preload(d)
    rows = []
    for j, (rc, error, wall, text) in zip(jobs, results):
        parsed = parse_log(text)
        rows.append(dict(name=j["name"], gpus=j["gpus"], flags=j["flags"], rc=rc, wall_s=wall, error=error,
                         metrics=parsed["metrics"], epochs=parsed["epochs"], epoch_times=parsed["epoch_times"],
                         startup=parsed["startup"]))
        print(f"PACK name={j['name']} rc={rc} wall_s={wall:.1f} epochs_with_metrics={len(parsed['metrics'])}",
              flush=True)
    _save(a.out / "pack.json", rows)
    return 0 if all(r["rc"] == 0 for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
