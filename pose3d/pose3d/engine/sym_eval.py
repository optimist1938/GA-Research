"""Final evaluation of a --pascal_sym run (the symmetrised PASCAL3D+ study): the trained model is scored once on the
whole validation set, upright and rolled, and the per-sample arrays are kept.

For each variant ("upright", "roll") rank 0 writes <out>/<run_name>.sym_eval_<variant>.npz with err (degrees), cls,
part (0 = held-out 90 % of the pack, 1 = PASCAL3D+ val), theta (radians), oob, aperture, src (the photograph's index
in its source; (part, src) identifies it across runs), and prints one line per subset:

    SYM_FINAL variant=roll subset=all median=.. class_mean=.. acc15=.. acc30=.. n=..

The report (scripts/sym_report.py) is built from the arrays; the lines are for reading a kernel log.
"""
import os
from pathlib import Path

import numpy as np

from pose3d.engine.distributed import is_main
from pose3d.engine.metrics import acc_at, evaluate_fields, per_class_median

THETA_BINS = 12                                   # 30 degrees each
FIELDS = ("cls", "part", "theta", "oob", "aperture", "src")
SUBSETS = ("all", "A", "B", "inb")


def out_dir(cfg) -> Path:
    """Where the arrays and the pre-evaluation checkpoint go: $POSE3D_OUT_DIR, else /kaggle/working on Kaggle, else
    the current directory."""
    env = os.environ.get("POSE3D_OUT_DIR")
    if env:
        path = Path(env)
        path.mkdir(parents=True, exist_ok=True)
        return path
    if cfg.run.platform == "kaggle" and os.path.isdir("/kaggle/working"):
        return Path("/kaggle/working")
    return Path(".")


def run_name(cfg) -> str:
    return cfg.run.run_name or "pascal_sym"


def _summary(err, cls) -> dict:
    return {"median": float(np.median(err)), "class_mean_median": per_class_median(err, cls)[0],
            "acc15": acc_at(err, 15), "acc30": acc_at(err, 30)}


def sym_report(a: dict) -> dict:
    """{"<subset>/<metric>": value}: subsets all, A (part 0), B (part 1), inb (crop inside the photograph); metrics
    median, class_mean_median, acc15, acc30, n. Plus "theta<k>/median", k = 0..11, the median error of the samples
    rolled by [30 k, 30 k + 30) degrees. A subset or bin without samples has no metric keys (its n is 0)."""
    err, cls = np.asarray(a["err"], dtype=np.float64), np.asarray(a["cls"]).reshape(-1)
    part, oob = np.asarray(a["part"]).reshape(-1), np.asarray(a["oob"]).reshape(-1).astype(bool)
    masks = {"all": np.ones(len(err), dtype=bool), "A": part == 0, "B": part == 1, "inb": ~oob}
    report = {}
    for name in SUBSETS:
        m = masks[name]
        report[f"{name}/n"] = int(m.sum())
        if m.any():
            report.update({f"{name}/{k}": v for k, v in _summary(err[m], cls[m]).items()})
    turn = np.mod(np.asarray(a["theta"], dtype=np.float64).reshape(-1), 2 * np.pi)
    bins = np.minimum((turn / (2 * np.pi / THETA_BINS)).astype(int), THETA_BINS - 1)
    for k in range(THETA_BINS):
        if (bins == k).any():
            report[f"theta{k:02d}/median"] = float(np.median(err[bins == k]))
    return report


def _final_loaders(cfg):
    from pose3d.datasets.pascal_sym import sym_final_loaders
    return sym_final_loaders(cfg)


def final_sym_evaluation(model, cfg, run) -> dict:
    """Score `model` on both variants of the whole validation set. Every rank must call it (the shards are joined)."""
    results = {}
    for variant, loader in _final_loaders(cfg).items():
        arrays = evaluate_fields(model, loader, cfg, cfg.eval_samples, FIELDS, progress=f"SYM_EVAL variant={variant}")
        if not is_main():
            continue
        np.savez(out_dir(cfg) / f"{run_name(cfg)}.sym_eval_{variant}.npz", **arrays)
        report = results[variant] = sym_report(arrays)
        for subset in SUBSETS:
            if report[f"{subset}/n"] == 0:
                print(f"SYM_FINAL variant={variant} subset={subset} median=nan class_mean=nan acc15=nan acc30=nan n=0",
                      flush=True)
                continue
            print(f"SYM_FINAL variant={variant} subset={subset} median={report[f'{subset}/median']:.3f} "
                  f"class_mean={report[f'{subset}/class_mean_median']:.3f} acc15={report[f'{subset}/acc15']:.4f} "
                  f"acc30={report[f'{subset}/acc30']:.4f} n={report[f'{subset}/n']}", flush=True)
        if run is not None:
            run.summary.update({f"sym_{variant}/{k}": v for k, v in report.items()})
    return results
