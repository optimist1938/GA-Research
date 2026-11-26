"""The verdict of a short training: an option on one seed against the plain recipe on two seeds.

    python scripts/highsym_trial.py --pack pack.json [pack.json ...] --base0 NAME --base1 NAME --option NAME

Reads the `metrics` of the three named runs from the pack.json files (scripts/highsym_pack.py). For each of train_loss,
val_loss and mre, at each epoch: d_opt = |option - base0| and d_seed = |base1 - base0|; the epoch is ok when
d_opt <= d_seed (the option moves the metric no more than a change of seed does). The verdict is `pass` when every
epoch of every metric is ok, `fail` when one is not, `not measured` when the runs' epochs differ or a value is missing,
null or not a finite number (the rows then name the run, the metric and the epoch). Prints one TRIAL line a row and
a TRIAL_VERDICT line; the exit code is 0 whatever the verdict (2 for an unknown run name).
"""
import argparse
import json
import math
import sys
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
    metrics = {}
    for path in a.pack:
        for row in json.loads(path.read_text()):
            metrics[row["name"]] = row["metrics"]
    for name in (a.base0, a.base1, a.option):
        if name not in metrics:
            print(f"highsym_trial: no run named {name} in {', '.join(map(str, a.pack))}", file=sys.stderr)
            return 2
    print("\n".join(trial_lines(a.option, verdict(metrics[a.base0], metrics[a.base1], metrics[a.option]))), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
