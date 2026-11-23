"""The report of the symmetrised PASCAL3D+ 10 % study from the arrays the runs saved.

    python scripts/sym_report.py --inputs runs/pascal_sym --out reports/pascal_sym_10pct.md

Reads <inputs>/psym10_<model>_<arm>_s<seed>.sym_eval_<variant>.npz (engine/sym_eval.py). A cell of the table is named
by (training arm, validation variant), T = rolled, F = upright:

    FF  trained upright, scored upright        FT  trained upright, scored rolled
    TF  trained rolled,  scored upright        TT  trained rolled,  scored rolled

The criterion (the spec, section 6), on the mean of the per-class median errors over the whole validation set:
gap = GATr-cos - the best of the other models; the hypothesis "GATr-cos trails only because the data are de facto
asymmetric" is confirmed when gap(TT) is smaller than gap(FF) by more than 1 degree.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sym_recipes import ARMS, MODELS  # noqa: E402

from pose3d.engine.sym_eval import THETA_BINS, sym_report  # noqa: E402

CELLS = {"FF": ("upright", "upright"), "FT": ("upright", "roll"), "TF": ("roll", "upright"), "TT": ("roll", "roll")}
MAIN = "all/class_mean_median"
THRESHOLD = 1.0                                   # degrees
def load_runs(inputs, prefix: str = "psym10") -> dict:
    """{(model, arm, seed): {variant: arrays}} of every result file under `inputs` whose run name starts with
    `prefix` (sym_recipes.APERTURE: psym10 = the plain crop, psym10d = the disc aperture)."""
    name = re.compile(rf"^{re.escape(prefix)}_({'|'.join(MODELS)})_({'|'.join(ARMS)})_s(\d+)\.sym_eval_(upright|roll)\.npz$")
    runs, seen = {}, {}
    for path in sorted(Path(inputs).rglob("*.npz")):
        m = name.match(path.name)
        if m:
            if path.name in seen:
                raise ValueError(f"two files for one run and variant: {seen[path.name]} and {path}")
            seen[path.name] = path
            with np.load(path) as saved:
                runs.setdefault((m[1], m[2], int(m[3])), {})[m[4]] = {k: saved[k] for k in saved.files}
    return runs


def check_runs(runs: dict) -> None:
    """Every run must have scored the same photographs: the same number of rows and the same (part, src) pairs in
    every array. A smoke run, a stale download or an evaluation cut short would otherwise enter the table."""
    reference = None
    for key, variants in sorted(runs.items()):
        for variant, a in sorted(variants.items()):
            who = f"{'_'.join(map(str, key))} ({variant})"
            if "src" not in a:
                raise ValueError(f"{who} has no `src` array: it was not written by this version of the evaluation")
            images = sorted(zip(a["part"].astype(int).tolist(), a["src"].astype(int).tolist()))
            if len(set(images)) != len(images):
                raise ValueError(f"{who} scored some photographs twice")
            if reference is None:
                reference = (who, images)
            elif images != reference[1]:
                raise ValueError(f"{who} and {reference[0]} did not score the same images "
                                 f"({len(images)} against {len(reference[1])} rows)")


def _cell_values(runs, model, cell, key):
    arm, variant = CELLS[cell]
    return [sym_report(v[variant]).get(key) for (m, a, _), v in sorted(runs.items())
            if m == model and a == arm and variant in v and sym_report(v[variant]).get(key) is not None]


def table(runs, key=MAIN) -> dict:
    """{model: {cell: the mean of `key` over the seeds that have that cell}}; missing cells are absent."""
    out = {}
    for model in MODELS:
        row = {cell: float(np.mean(values)) for cell in CELLS if (values := _cell_values(runs, model, cell, key))}
        if row:
            out[model] = row
    return out


def verdict(t: dict) -> dict:
    """gap_ff, gap_tt (GATr-cos minus the best other model), delta = gap_ff - gap_tt, the best other model of each
    cell, and status: confirmed (delta > 1), rejected (delta < -1) or needs_seeds. The gap is against the best of
    ALL the other models (spec, section 6): while any model lacks FF or TT the status is incomplete and `missing`
    names them."""
    missing = [m for m in MODELS if "FF" not in t.get(m, {}) or "TT" not in t.get(m, {})]
    if missing:
        return {"status": "incomplete", "missing": missing}
    others = {m: t[m] for m in MODELS if m != "gatr_cos"}
    mine = t["gatr_cos"]
    best = {cell: min(others, key=lambda m: others[m][cell]) for cell in ("FF", "TT")}
    gap_ff, gap_tt = mine["FF"] - others[best["FF"]]["FF"], mine["TT"] - others[best["TT"]]["TT"]
    delta = gap_ff - gap_tt
    status = "confirmed" if delta > THRESHOLD else "rejected" if delta < -THRESHOLD else "needs_seeds"
    return dict(gap_ff=gap_ff, gap_tt=gap_tt, delta=delta, best_other_ff=best["FF"], best_other_tt=best["TT"],
                status=status)


def _grid(runs, key, digits=2) -> list:
    t = table(runs, key)
    lines = ["| model | FF | FT | TF | TT |", "|---|---|---|---|---|"]
    for model, row in t.items():
        lines.append(f"| {model} | " + " | ".join(f"{row[c]:.{digits}f}" if c in row else "n/a" for c in CELLS) + " |")
    return lines


def _theta_figure(runs, path) -> None:
    """Median error against the roll of the validation image (30-degree bins), for both arms, on the rolled set."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    centres = (np.arange(THETA_BINS) + 0.5) * 360 / THETA_BINS
    for ax, arm in zip(axes, ("upright", "roll")):
        for model in MODELS:
            curves = [[sym_report(v["roll"]).get(f"theta{k:02d}/median", np.nan) for k in range(THETA_BINS)]
                      for (m, a, _), v in sorted(runs.items()) if m == model and a == arm and "roll" in v]
            if curves:
                ax.plot(centres, np.nanmean(np.array(curves, dtype=float), axis=0), marker="o", ms=3, label=model)
        ax.set_title(f"trained {arm}, scored on the rolled set")
        ax.set_xlabel("roll of the validation image, degrees")
        ax.set_xticks(np.arange(0, 361, 60))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("median error, degrees")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# What each run-name prefix is (sym_recipes.APERTURE) and its role in the conclusion. The disc aperture is the
# primary variant: only there is the rolled set free of the photograph's border, which tells the roll in 85-93 % of
# the plain crops. The plain crop is what the spec describes, kept as the secondary reading.
VARIANTS = {"psym10": "plain square crop (the spec's; the photograph's border is visible) - secondary",
            "psym10d": "disc aperture inside the photograph (no border, exact SO(2) symmetry) - primary"}


def render(runs: dict, figure=None, variant: str = VARIANTS["psym10"]) -> str:
    check_runs(runs)
    seeds = sorted({s for _, _, s in runs})
    v = verdict(table(runs))
    n = max((len(a["err"]) for variants in runs.values() for a in variants.values()), default=0)
    oob = {variant: float(np.mean([a["oob"].mean() for variants in runs.values() for name, a in variants.items()
                                   if name == variant] or [np.nan])) for variant in ("upright", "roll")}
    aperture = float(np.mean([a["aperture"].mean() for variants in runs.values() for a in variants.values()
                              if "aperture" in a] or [1.0]))
    lines = ["# Symmetrised PASCAL3D+, 10 % of the training data", "", f"Crop variant: {variant}.", "",
             f"Runs found: {len(runs)} (seeds {seeds}), up to {n} validation images each. Cells: first letter = "
             "training arm, second = validation variant; T = rolled, F = upright. All numbers are from the last "
             "epoch; no epoch or hyper-parameter was chosen on the validation set.", "",
             "## Main table: mean of the per-class median errors, whole validation set (degrees)", "",
             *_grid(runs, MAIN), ""]
    if v["status"] == "incomplete":
        lines += [f"Verdict: incomplete; FF or TT is missing for: {', '.join(v['missing'])}.", ""]
    else:
        lines += [f"gap(FF) = GATr-cos - {v['best_other_ff']} = {v['gap_ff']:+.2f}; "
                  f"gap(TT) = GATr-cos - {v['best_other_tt']} = {v['gap_tt']:+.2f}; "
                  f"delta = gap(FF) - gap(TT) = {v['delta']:+.2f}.", "",
                  f"Verdict: **{v['status']}** (confirmed: delta > {THRESHOLD:g}; rejected: delta < -{THRESHOLD:g}; "
                  "otherwise more seeds are needed). GATr-cos is the best model on symmetric data only if gap(TT) < 0.",
                  ""]
    for title, key, digits in (("Median error, all validation images (degrees)", "all/median", 2),
                               ("Acc@15, all validation images", "all/acc15", 3),
                               ("Acc@30, all validation images", "all/acc30", 3),
                               ("Part A, the held-out 90 % of the training pool: mean of per-class medians",
                                "A/class_mean_median", 2),
                               ("Part B, PASCAL3D+ val: mean of per-class medians", "B/class_mean_median", 2),
                               ("Only crops that lie inside the photograph: mean of per-class medians",
                                "inb/class_mean_median", 2)):
        lines += [f"## {title}", "", *_grid(runs, key, digits), ""]
    lines += ["## Error against the roll of the validation image", ""]
    if figure is not None and runs:
        _theta_figure(runs, figure)
        lines += [f"![median error against the roll]({Path(figure).name})", ""]
    lines += ["## Caveats", "",
              f"* {'one seed' if len(seeds) <= 1 else f'{len(seeds)} seeds'} per cell; differences of a degree or so "
              "between models are within what a reseed can move.",
              "* The symmetry is the roll about the optical axis only, SO(2); out-of-plane rotations need the CAD "
              "renders of stage 2.",
              "* Crops are framed by the box's circumscribed circle in both arms (the object is smaller than in "
              "Image2Sphere's crop), so the numbers are not comparable with published PASCAL3D+ results.",
              f"* Share of crops that reach beyond the photograph: {oob['upright']:.2f} upright, {oob['roll']:.2f} "
              f"rolled; mean aperture radius {aperture:.2f} of the full disc (1.00 = no aperture). Without the "
              "aperture the photograph's straight border is visible in those crops and tells the roll.",
              "* The validation set has two sources: mostly ImageNet images in part A, PASCAL VOC in part B.",
              "* The rolled arm is also an augmentation: it never shows the same picture twice, while the upright arm "
              "repeats each of its 1,837 crops about 12 times per epoch. A difference between the arms mixes the "
              "effect of symmetry with that of regularisation.",
              "* All four models use the common protocol (AdamW, lr 1e-4 x sqrt(2), cosine). Wigner-D had only been "
              "trained with SGD in this repository, so its numbers are for an optimiser it was not tuned for.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--prefix", default="psym10", help="psym10: the plain crop; psym10d: the disc aperture")
    a = ap.parse_args(argv)
    runs = load_runs(a.inputs, a.prefix)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(render(runs, figure=a.out.with_name(a.out.stem + "_theta.png"),
                            variant=VARIANTS.get(a.prefix, a.prefix)))
    print(f"{len(runs)} runs -> {a.out}; verdict: {verdict(table(runs))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
