"""The verdict of a short training: an option on one seed against the plain recipe on two seeds.

    python scripts/highsym_trial.py --pack pack.json [pack.json ...] --base0 NAME --base1 NAME --option NAME

Reads the `metrics` of the three named runs from the pack.json files (scripts/highsym_pack.py). For each of train_loss,
val_loss and mre, at each epoch: d_opt = |option - base0| and d_seed = |base1 - base0|; the epoch is ok when
d_opt <= d_seed (the option moves the metric no more than a change of seed does). The verdict is `pass` when every
epoch of every metric is ok, `fail` when one is not, `not measured` when the runs' epochs differ or a value is missing,
null or not a finite number (the rows then name the run, the metric and the epoch).

Before any verdict the command line refuses, with a message on stderr and exit code 2: names that are not three distinct
ones; a run name found more than once in the pack files (two packs, a re-pushed kernel); a named run that is missing,
whose `rc` is not 0 or that has no `flags`; base0 and base1 whose flags differ in anything but the value of --seed, or
not in it; an option whose --seed differs from base0's, or whose flags are base0's apart from --seed. Flags are
compared as options with their values (--name v and --name=v alike, --name v1 v2 as --name=v1,v2; their order aside;
the last --seed wins). Then it prints what is judged, the options the option has and base0 has not and the reverse
(comma-separated, none when empty),

    TRIAL_FLAGS option=trial_dit_fp16_s0 added=--backbone_fp16_fallback removed=none

one TRIAL line a row and a TRIAL_VERDICT line; the exit code is 0 whatever the verdict.
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

METRICS = ("train_loss", "val_loss", "mre")
RUNS = ("base0", "base1", "option")


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _by_epoch(rows: list[dict]) -> dict:
    return {row.get("epoch"): row for row in rows}


def verdict(base0: list[dict], base1: list[dict], option: list[dict]) -> dict:
    """dict(verdict, rows) of the three runs' `metrics` rows (see the module docstring). The rows of a verdict that is
    `not measured` are the problems: dict(run, metric, epoch, problem)."""
    runs = dict(zip(RUNS, map(_by_epoch, (base0, base1, option))))
    epochs = sorted({e for run in runs.values() for e in run if e is not None}, key=float)
    problems = []
    for name, run in runs.items():
        for e in epochs:
            if e not in run:
                problems.append(dict(run=name, metric=None, epoch=e, problem="epoch missing"))
                continue
            for metric in METRICS:
                if not _number(run[e].get(metric)):
                    problems.append(dict(run=name, metric=metric, epoch=e,
                                         problem=f"not measured: {run[e].get(metric)!r}"))
    if problems or not epochs:
        return dict(verdict="not measured", rows=problems)
    rows = []
    for metric in METRICS:
        for e in epochs:
            b0, b1, op = (runs[n][e][metric] for n in RUNS)
            d_opt, d_seed = abs(op - b0), abs(b1 - b0)
            rows.append(dict(metric=metric, epoch=e, base0=b0, base1=b1, option=op, d_opt=d_opt, d_seed=d_seed,
                             ok=d_opt <= d_seed))
    return dict(verdict="pass" if all(r["ok"] for r in rows) else "fail", rows=rows)


def options(flags: list[str]) -> list[str]:
    """`flags` as options, each with its values: --name, or --name=v1[,v2 ...] for --name v1 [v2 ...] and
    --name=v1 alike."""
    groups = []
    for flag in flags:
        if flag.startswith("--") or not groups:
            name, sep, value = flag.partition("=")
            groups.append([name, *([value] if sep else [])])
        else:
            groups[-1].append(flag)
    return [name if not values else f"{name}={','.join(values)}" for name, *values in groups]


def without_seed(flags: list[str]) -> tuple[list[str], str | None]:
    """(the options of `flags` other than --seed, the value of the last --seed; None without one)."""
    rest, seed = [], None
    for option in options(flags):
        name, _, value = option.partition("=")
        if name == "--seed":
            seed = value
        else:
            rest.append(option)
    return rest, seed


def minus(a: list[str], b: list[str]) -> list[str]:
    """The options of `a` that `b` does not have (each of b's matches one of a's), in a's order."""
    left = Counter(b)
    out = []
    for item in a:
        if left[item]:
            left[item] -= 1
        else:
            out.append(item)
    return out


def _shown(options_: list[str]) -> str:
    return ",".join(options_) or "none"


def refusal(names: dict, runs: dict) -> str | None:
    """Why the three named runs (names: role -> name; runs: name -> pack.json row) cannot be judged; None when they
    can: base0 and base1 must differ in the value of --seed and nothing else, option and base0 must share the --seed
    value and differ in something else."""
    (b0, seed0), (b1, seed1), (op, seed_op) = (without_seed(runs[names[role]]["flags"]) for role in RUNS)
    if minus(b0, b1) or minus(b1, b0):
        return (f"base0 {names['base0']} and base1 {names['base1']} differ in more than --seed: base1 adds "
                f"{_shown(minus(b1, b0))} and removes {_shown(minus(b0, b1))}")
    if seed0 == seed1:
        return f"base0 {names['base0']} and base1 {names['base1']} have the same --seed ({seed0}): no change of seed"
    if seed_op != seed0:
        return f"option {names['option']} and base0 {names['base0']} have different --seed values ({seed_op}, {seed0})"
    if not (minus(op, b0) or minus(b0, op)):
        return f"option {names['option']} has the flags of base0 {names['base0']} apart from --seed: nothing to judge"
    return None


def trial_lines(name: str, result: dict) -> list[str]:
    lines = []
    for r in result["rows"]:
        if "problem" in r:
            lines.append(f"TRIAL_NOT_MEASURED run={r['run']} metric={r['metric']} epoch={r['epoch']} "
                         f"problem={r['problem'].replace(' ', '_')}")
        else:
            lines.append(f"TRIAL metric={r['metric']} epoch={r['epoch']:g} base0={r['base0']:g} base1={r['base1']:g} "
                         f"option={r['option']:g} d_opt={r['d_opt']:g} d_seed={r['d_seed']:g} ok={r['ok']}")
    lines.append(f"TRIAL_VERDICT option={name} verdict={result['verdict']}")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", nargs="+", type=Path, required=True, help="pack.json files")
    ap.add_argument("--base0", required=True, help="the plain recipe, first seed")
    ap.add_argument("--base1", required=True, help="the plain recipe, second seed")
    ap.add_argument("--option", required=True, help="the option, one seed")
    a = ap.parse_args(argv)
    names = dict(zip(RUNS, (a.base0, a.base1, a.option)))
    if len(set(names.values())) < 3:
        return _refuse(f"--base0, --base1 and --option must be three distinct names, not {' '.join(names.values())}")
    runs, found_in = {}, {}
    for path in a.pack:
        for row in json.loads(path.read_text()):
            found_in.setdefault(row["name"], []).append(str(path))
            runs[row["name"]] = row
    twice = {name: paths for name, paths in found_in.items() if len(paths) > 1}
    if twice:
        return _refuse("; ".join(f"run {name} is found more than once in the pack files ({', '.join(paths)})"
                                 for name, paths in twice.items()))
    for name in names.values():
        if name not in runs:
            return _refuse(f"no run named {name} in {', '.join(map(str, a.pack))}")
        if runs[name].get("rc") != 0:
            return _refuse(f"run {name} ended with rc {runs[name].get('rc')}, not 0")
        if not isinstance(runs[name].get("flags"), list):
            return _refuse(f"run {name} has no flags in its pack file")
    why = refusal(names, runs)
    if why:
        return _refuse(why)
    option, base0 = (without_seed(runs[names[role]]["flags"])[0] for role in ("option", "base0"))
    print(f"TRIAL_FLAGS option={a.option} added={_shown(minus(option, base0))} removed={_shown(minus(base0, option))}",
          flush=True)
    metrics = {role: runs[name]["metrics"] for role, name in names.items()}
    print("\n".join(trial_lines(a.option, verdict(metrics["base0"], metrics["base1"], metrics["option"]))), flush=True)
    return 0


def _refuse(why: str) -> int:
    print(f"highsym_trial: {why}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
