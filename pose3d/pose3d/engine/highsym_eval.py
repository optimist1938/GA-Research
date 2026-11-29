"""Final evaluation of a run on high-symmetry-PASCAL3D+ (--dataset pascal_highsym): the trained model is scored once on
the whole validation set and the per-image arrays are kept.

Rank 0 writes <out>/<run_name>.hs_eval.npz with err (degrees), cls, variant (0 orig, 1 uniform), src, view (the image
is (variant, src, view) of the validation split, the same across runs), cad (the number of its CAD model), pred and
rot (N x 3 x 3: the predicted and the labelled rotation, for errors that count an object's own symmetry,
pose3d/tools/high_sym/symmetry.py), and prints one line per variant and class set:

    HS_FINAL variant=uniform classes=10 median=.. class_mean=.. acc5=.. acc15=.. acc30=.. n=..

classes=10 leaves out the classes whose label is ambiguous by the object's own symmetry (AMBIGUOUS). The report
(scripts/highsym_report.py) is built from the arrays; the lines are for reading a kernel log.
"""
import os

import numpy as np

from pose3d.engine.distributed import is_main
from pose3d.engine.metrics import acc_at, evaluate_fields
from pose3d.engine.sym_eval import out_dir

FIELDS = ("cls", "variant", "src", "view")
VARIANT_NAMES = ("orig", "uniform")
AMBIGUOUS = (3, 7)                                   # bottle, diningtable
CLASS_SETS = (12, 10)
KEY = ("variant", "src", "view")


def run_name(cfg) -> str:
    return cfg.run.run_name or "pascal_highsym"


def _val_index(root: str) -> np.ndarray:
    index = np.load(os.path.join(root, "index.npy"))
    return index[index["split"] == 1]


def expected_rows(cfg, root: str) -> int:
    """Number of validation images a run scores (--bench_eval_images keeps the first of each variant)."""
    val, m = _val_index(root), cfg.run.bench_eval_images
    counts = [int((val["variant"] == v).sum()) for v in range(len(VARIANT_NAMES))]
    return sum(min(m, c) if m > 0 else c for c in counts)


def cad_of(root: str, variant, src, view) -> np.ndarray:
    """The CAD model number of each validation image (variant, src, view), from the dataset's index."""
    val = _val_index(root)
    table = {(int(v), int(s), int(w)): int(c) for v, s, w, c in zip(val["variant"], val["src"], val["view"], val["cad"])}
    out = []
    for key in zip(np.asarray(variant).tolist(), np.asarray(src).tolist(), np.asarray(view).tolist()):
        if key not in table:
            raise KeyError(f"{key} is not a validation image (variant, src, view) of {root}")
        out.append(table[key])
    return np.array(out, dtype=np.int64)


def unique_rows(arrays: dict, expected: int) -> dict:
    """One row per image, sorted by (variant, src, view). DDP shards may repeat an image (the same prediction, the
    evaluation noise being fixed per rank is not assumed: a repeat that disagrees is refused); `expected` images must
    remain."""
    keys = np.stack([np.asarray(arrays[k]).reshape(-1).astype(np.int64) for k in KEY], axis=1)
    order = np.lexsort(keys.T[::-1])
    keys, sorted_arrays = keys[order], {k: np.asarray(v)[order] for k, v in arrays.items()}
    first = np.ones(len(keys), dtype=bool)
    first[1:] = (keys[1:] != keys[:-1]).any(axis=1)
    if not first.all():
        group = np.cumsum(first) - 1
        err, cls = sorted_arrays["err"], sorted_arrays["cls"]
        head = np.flatnonzero(first)[group]
        if not (np.allclose(err, err[head], atol=1e-3) and np.array_equal(cls, cls[head])):
            raise RuntimeError("an image was scored twice with different results (duplicated across DDP shards)")
    out = {k: v[first] for k, v in sorted_arrays.items()}
    if len(out["err"]) != expected:
        raise RuntimeError(f"the evaluation scored {len(out['err'])} of {expected} validation images")
    return out


def _summary(err, cls) -> dict:
    medians = [float(np.median(err[cls == c])) for c in np.unique(cls)]
    return {"median": float(np.median(err)), "class_mean": float(np.mean(medians)), "acc5": acc_at(err, 5),
            "acc15": acc_at(err, 15), "acc30": acc_at(err, 30)}


def hs_report(arrays: dict) -> dict:
    """{"<variant>/<classes>/<metric>": value}: variant orig, uniform, all; classes 12 (every class) or 10 (without
    AMBIGUOUS); metrics median, class_mean (mean of the per-class medians), acc5, acc15, acc30, n. A cell without
    images has only its n (0)."""
    err, cls = np.asarray(arrays["err"], dtype=np.float64), np.asarray(arrays["cls"]).reshape(-1)
    variant = np.asarray(arrays["variant"]).reshape(-1)
    clear = ~np.isin(cls, AMBIGUOUS)
    report = {}
    for name, in_variant in (*((n, variant == i) for i, n in enumerate(VARIANT_NAMES)), ("all", np.ones(len(err), bool))):
        for classes in CLASS_SETS:
            mask = in_variant & clear if classes == 10 else in_variant
            report[f"{name}/{classes}/n"] = int(mask.sum())
            if mask.any():
                report.update({f"{name}/{classes}/{k}": v for k, v in _summary(err[mask], cls[mask]).items()})
    return report


def final_highsym_evaluation(model, val_loader, cfg, run) -> dict:
    """Score `model` on the validation set of `val_loader` with cfg.eval_samples draws; every rank must call it (the
    shards are joined). Returns the report on rank 0, {} elsewhere."""
    from pose3d.datasets.highsym import find_root

    arrays = evaluate_fields(model, val_loader, cfg, cfg.eval_samples, FIELDS, progress="HS_EVAL", rotations=True)
    if not is_main():
        return {}
    root = find_root(cfg)
    arrays = unique_rows(arrays, expected_rows(cfg, root))
    arrays["cad"] = cad_of(root, arrays["variant"], arrays["src"], arrays["view"])
    np.savez(out_dir(cfg) / f"{run_name(cfg)}.hs_eval.npz", **arrays)
    report = hs_report(arrays)
    for name in (*VARIANT_NAMES, "all"):
        for classes in CLASS_SETS:
            cell = f"{name}/{classes}"
            if report[f"{cell}/n"] == 0:
                print(f"HS_FINAL variant={name} classes={classes} median=nan class_mean=nan acc5=nan acc15=nan "
                      f"acc30=nan n=0", flush=True)
                continue
            print(f"HS_FINAL variant={name} classes={classes} median={report[f'{cell}/median']:.3f} "
                  f"class_mean={report[f'{cell}/class_mean']:.3f} acc5={report[f'{cell}/acc5']:.4f} "
                  f"acc15={report[f'{cell}/acc15']:.4f} acc30={report[f'{cell}/acc30']:.4f} "
                  f"n={report[f'{cell}/n']}", flush=True)
    if run is not None:
        run.summary.update({f"hs/{k}": v for k, v in report.items()})
    return report
